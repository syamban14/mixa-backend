from fastapi import FastAPI, Depends, HTTPException, status, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import asyncio
import json
import os
import re
import threading
import time
import uuid
import jwt
from datetime import datetime, timedelta
from google.oauth2 import id_token
from google.auth.transport import requests as google_requests
from typing import Optional
from pydantic import BaseModel
from database import init_db, BotState, TradeHistory, AppConfig, User, Notification, OfficeDecisionLog, AgentMemory, AgentCycleState
from mixa_ai import MixaAI, load_user_ai_config
from agent_brain import (
    build_db_learning_context,
    load_user_autonomy_config,
    check_hard_safety_rails,
    coin_specialist_id,
    run_ai_internal_meeting_and_curate,
    VALID_STRATEGIES,
)
from screener import fetch_trending_tickers
from exchange_handler import (
    INDODAX_TAKER_FEE_PCT,
    IndodaxHandler,
    _parse_rupiah_nominal,
    build_persisted_balances_payload,
    compute_net_realized_pnl_pct,
    compute_weighted_entry_from_db_trades,
    get_all_tickers_idr,
    get_btc_regime_status,
    is_pair_in_maintenance,
    reconcile_position_entry_price,
    sync_external_manual_sell_history,
)
from news_scraper import NewsScraper
from onchain_radar import (
    get_macro_onchain_snapshot,
    get_coin_onchain_signal,
    format_onchain_for_prompt,
)

app = FastAPI(title="Indodax AutoTrade API (SaaS Edition)")

# Konfigurasi CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

Session = init_db()
security = HTTPBearer()

_API_BALANCE_CACHE = {}
_API_BALANCE_LOCK = threading.Lock()


def _parse_balance_json(raw: Optional[str]) -> dict:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _resolve_user_live_balance(
    db,
    user_id: str,
    states: list,
    force_refresh: bool = False,
    cache_ttl_sec: float = 25.0,
) -> dict:
    """Sinkronkan saldo live Indodax (free + used/hold + seluruh koin) dengan fallback DB ter-fresh."""
    balances_payload = {}
    source = "db_cached"
    synced_at = 0.0
    last_error = ""

    now = time.time()
    if not force_refresh:
        with _API_BALANCE_LOCK:
            cached = _API_BALANCE_CACHE.get(user_id)
            if cached and (now - float(cached.get("cached_at") or 0.0) < cache_ttl_sec):
                balances_payload = dict(cached.get("balances_payload") or {})
                source = cached.get("source") or "indodax_cached"
                synced_at = float(cached.get("synced_at") or 0.0)

    if not balances_payload:
        api_conf = db.query(AppConfig).filter_by(user_id=user_id, key="INDODAX_API_KEY").first()
        sec_conf = db.query(AppConfig).filter_by(user_id=user_id, key="INDODAX_SECRET_KEY").first()
        if api_conf and sec_conf and (api_conf.value or "").strip() and (sec_conf.value or "").strip():
            try:
                executor = IndodaxHandler(
                    api_key=api_conf.value.strip(),
                    secret_key=sec_conf.value.strip(),
                    dry_run=False,
                )
                details = executor.get_balance_details(
                    force_refresh=force_refresh,
                    cache_ttl_sec=2.0,
                )
                if details.get("ok"):
                    balances_payload = build_persisted_balances_payload(details)
                    source = "indodax_live"
                    synced_at = float(details.get("fetched_at") or time.time())
                    if states:
                        try:
                            bal_json = json.dumps(balances_payload)
                            for st in states:
                                st.balances = bal_json
                            db.commit()
                        except Exception:
                            db.rollback()
                    with _API_BALANCE_LOCK:
                        _API_BALANCE_CACHE[user_id] = {
                            "balances_payload": dict(balances_payload),
                            "source": source,
                            "synced_at": synced_at,
                            "cached_at": time.time(),
                        }
                else:
                    last_error = str(details.get("error") or "")
            except Exception as exc:
                last_error = str(exc)

    if not balances_payload and states:
        candidates = []
        for st in states:
            parsed = _parse_balance_json(getattr(st, "balances", None))
            if not parsed:
                continue
            has_nonzero = any(
                (k == "IDR" or float(v or 0.0) > 0)
                for k, v in parsed.items()
                if not str(k).startswith("_") and isinstance(v, (int, float))
            )
            if not has_nonzero and "IDR" not in parsed:
                continue
            sync_ts = float(parsed.get("_synced_at") or 0.0)
            upd_ts = st.last_update.timestamp() if getattr(st, "last_update", None) else 0.0
            active_rank = 1 if getattr(st, "is_active", 0) == 1 else 0
            candidates.append(((active_rank, sync_ts, upd_ts), parsed))
        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            balances_payload = dict(candidates[0][1])
            synced_at = float(balances_payload.get("_synced_at") or 0.0)
            source = "db_cached"

    free_map = {}
    for k, v in balances_payload.items():
        if str(k).startswith("_"):
            continue
        try:
            free_map[str(k).upper()] = float(v or 0.0)
        except (TypeError, ValueError):
            pass

    used_raw = balances_payload.get("_used") if isinstance(balances_payload.get("_used"), dict) else {}
    used_map = {}
    for k, v in used_raw.items():
        try:
            used_map[str(k).upper()] = float(v or 0.0)
        except (TypeError, ValueError):
            pass

    total_raw = balances_payload.get("_total") if isinstance(balances_payload.get("_total"), dict) else {}
    total_map = {}
    for k in set(free_map.keys()) | set(used_map.keys()) | {str(x).upper() for x in total_raw.keys()}:
        try:
            tv_raw = float(total_raw.get(k) or total_raw.get(k.lower()) or 0.0)
        except (TypeError, ValueError):
            tv_raw = 0.0
        total_map[k] = max(tv_raw, float(free_map.get(k, 0.0)) + float(used_map.get(k, 0.0)))

    idr_free = float(free_map.get("IDR", 0.0) or 0.0)
    idr_used = float(used_map.get("IDR", 0.0) or 0.0)
    idr_total = max(float(total_map.get("IDR", 0.0) or 0.0), idr_free + idr_used)

    has_crypto = any(sym != "IDR" and float(amt or 0.0) > 0 for sym, amt in total_map.items())
    price_map = get_all_tickers_idr() if has_crypto else {}
    for st in states or []:
        if st.symbol and "/" in st.symbol and float(st.current_price or 0.0) > 0:
            base_sym = st.symbol.split("/")[0].upper()
            price_map[base_sym] = float(st.current_price)

    crypto_value_idr = 0.0
    for sym, amt in total_map.items():
        if sym == "IDR" or float(amt or 0.0) <= 0:
            continue
        coin_price = float(price_map.get(sym, 0.0) or 0.0)
        if coin_price > 0:
            crypto_value_idr += float(amt) * coin_price

    total_asset_idr = idr_total + crypto_value_idr
    return {
        "balances_payload": balances_payload,
        "idr_free": round(idr_free, 2),
        "idr_used": round(idr_used, 2),
        "idr_total": round(idr_total, 2),
        "crypto_value_idr": round(crypto_value_idr, 2),
        "total_asset_idr": round(total_asset_idr, 2),
        "source": source,
        "synced_at": synced_at,
        "error": last_error,
    }


def _extract_total_coin_balance(balances_payload: dict, base_coin: str) -> float:
    """Ambil total saldo koin (free + used/hold) secara aman dari payload balances."""
    if not isinstance(balances_payload, dict) or not base_coin:
        return 0.0
    sym_u = str(base_coin).upper()
    sym_l = sym_u.lower()
    total_raw = balances_payload.get("_total")
    if isinstance(total_raw, dict):
        try:
            tv = float(total_raw.get(sym_u) or total_raw.get(sym_l) or 0.0)
            if tv > 0.0:
                return tv
        except (TypeError, ValueError):
            pass
    try:
        free_v = float(balances_payload.get(sym_u) or balances_payload.get(sym_l) or 0.0)
    except (TypeError, ValueError):
        free_v = 0.0
    used_raw = balances_payload.get("_used")
    used_v = 0.0
    if isinstance(used_raw, dict):
        try:
            used_v = float(used_raw.get(sym_u) or used_raw.get(sym_l) or 0.0)
        except (TypeError, ValueError):
            used_v = 0.0
    return max(0.0, free_v + used_v)


def _reconcile_user_states_entry_prices(
    db,
    user_id: str,
    states: list,
    live_bal: dict,
    force_trade_sync: bool = False,
) -> list:
    """
    Self-healing & sinkronisasi otomatis entry_price/total_idr_invested dari Indodax tradeHistory.
    Zero-overhead untuk posisi sehat (hanya memanggil Indodax tradeHistory jika ada anomali,
    entry_price kosong saat memegang koin, total_idr_invested tidak konsisten, atau force_trade_sync=True).
    """
    if not states or not isinstance(live_bal, dict):
        return []
    balances_payload = live_bal.get("balances_payload") or {}
    if not balances_payload:
        return []

    price_map = {}
    need_tickers = False
    for st in states:
        if not st.symbol or "/" not in st.symbol:
            continue
        base_coin = st.symbol.split("/")[0].upper()
        bal = _extract_total_coin_balance(balances_payload, base_coin)
        cp = float(st.current_price or 0.0)
        if cp > 0.0:
            price_map[base_coin] = cp
        elif bal > 0.0:
            need_tickers = True

    if need_tickers:
        for k, v in (get_all_tickers_idr() or {}).items():
            if k not in price_map and float(v or 0.0) > 0.0:
                price_map[k] = float(v)

    executor = None
    executor_checked = False
    any_changed = False
    healed_list = []
    is_live_balance = (live_bal.get("source") == "indodax_live")

    def _get_executor():
        nonlocal executor, executor_checked
        if not executor_checked:
            executor_checked = True
            api_conf = db.query(AppConfig).filter_by(user_id=user_id, key="INDODAX_API_KEY").first()
            sec_conf = db.query(AppConfig).filter_by(user_id=user_id, key="INDODAX_SECRET_KEY").first()
            if api_conf and sec_conf and (api_conf.value or "").strip() and (sec_conf.value or "").strip():
                executor = IndodaxHandler(
                    api_key=api_conf.value.strip(),
                    secret_key=sec_conf.value.strip(),
                    dry_run=False,
                )
        return executor

    for st in states:
        if not st.symbol or "/" not in st.symbol:
            continue
        base_coin = st.symbol.split("/")[0].upper()
        bal = _extract_total_coin_balance(balances_payload, base_coin)
        cur_p = float(st.current_price or price_map.get(base_coin, 0.0) or 0.0)
        est_val = bal * cur_p

        if is_live_balance and cur_p > 0.0 and est_val < 1000.0:
            cur_ep_zero = float(st.entry_price or 0.0)
            cur_sig_zero = str(st.signal or "").upper()
            if force_trade_sync or cur_ep_zero > 0.0 or cur_sig_zero == "SELL":
                exec_inst = _get_executor()
                has_open = exec_inst.has_open_orders(st.symbol) if (exec_inst is not None and cur_ep_zero > 0.0) else False
                if not has_open:
                    rec_zero = reconcile_position_entry_price(
                        st,
                        bal,
                        cur_p,
                        indodax_executor=exec_inst,
                        force_trade_sync=False,
                        has_open_orders=False,
                        allow_clear_zero_balance=True,
                    )
                    man_res = sync_external_manual_sell_history(
                        db,
                        user_id,
                        st,
                        cur_p,
                        bal,
                        has_open_orders=False,
                        old_entry_price=float(rec_zero.get("old_entry_price") or 0.0) if rec_zero.get("reason") == "cleared_empty_position" else 0.0,
                        prev_invested_idr=float(rec_zero.get("prev_total_idr_invested") or 0.0) if rec_zero.get("reason") == "cleared_empty_position" else 0.0,
                        indodax_executor=exec_inst,
                    )
                    if rec_zero.get("changed") or man_res.get("recorded") or man_res.get("signal_cleared"):
                        any_changed = True
                        if rec_zero.get("healed") or man_res.get("recorded"):
                            healed_list.append({
                                "symbol": st.symbol,
                                "old_entry_price": rec_zero.get("old_entry_price", 0.0),
                                "new_entry_price": 0.0,
                                "reason": "manual_sell_synced" if man_res.get("recorded") else rec_zero.get("reason", ""),
                            })
            continue

        if bal <= 0.0 or cur_p <= 0.0 or est_val < 10000.0:
            continue

        cur_ep = float(st.entry_price or 0.0)
        cur_inv = float(st.total_idr_invested or 0.0)
        missing_ep = cur_ep <= 0.0
        anomalous_ep = cur_ep > 0.0 and (cur_ep > cur_p * 1.25 or cur_ep < cur_p * 0.75)
        expected_inv = bal * cur_ep
        inv_mismatch = cur_ep > 0.0 and cur_inv > 0.0 and (abs(cur_inv - expected_inv) / max(1.0, expected_inv) > 0.05)

        if force_trade_sync or missing_ep or anomalous_ep or inv_mismatch:
            exec_inst = _get_executor()

            local_trades = (
                db.query(TradeHistory)
                .filter_by(user_id=user_id, symbol=st.symbol)
                .order_by(TradeHistory.timestamp.asc(), TradeHistory.id.asc())
                .all()
            )
            res = reconcile_position_entry_price(
                st,
                bal,
                cur_p,
                indodax_executor=exec_inst,
                force_trade_sync=force_trade_sync,
                has_open_orders=False,
                allow_clear_zero_balance=False,
                local_trades=local_trades,
            )
            if res.get("changed"):
                any_changed = True
                if res.get("healed"):
                    healed_list.append({
                        "symbol": st.symbol,
                        "old_entry_price": res.get("old_entry_price", 0.0),
                        "new_entry_price": res.get("new_entry_price", 0.0),
                        "reason": res.get("reason", ""),
                    })
        elif cur_ep > 0.0 and cur_inv <= 0.0:
            st.total_idr_invested = round(expected_inv, 2)
            any_changed = True

    if any_changed:
        try:
            db.commit()
        except Exception:
            db.rollback()
    return healed_list


def _fetch_user_open_orders(
    db,
    user_id: str,
    force_refresh: bool = False,
    cache_ttl_sec: float = 15.0,
) -> dict:
    """Mengambil daftar Open Limit Orders Indodax milik user dengan cache aman."""
    api_conf = db.query(AppConfig).filter_by(user_id=user_id, key="INDODAX_API_KEY").first()
    sec_conf = db.query(AppConfig).filter_by(user_id=user_id, key="INDODAX_SECRET_KEY").first()
    if not api_conf or not sec_conf or not (api_conf.value or "").strip() or not (sec_conf.value or "").strip():
        return {"ok": True, "orders": [], "fetched_at": 0.0, "error": ""}

    executor = IndodaxHandler(
        api_key=api_conf.value.strip(),
        secret_key=sec_conf.value.strip(),
        dry_run=False,
    )
    return executor.get_open_orders(force_refresh=force_refresh, cache_ttl_sec=cache_ttl_sec)

JWT_SECRET = os.getenv("JWT_SECRET", "super-secret-mixa-key-2026")
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")

def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(days=7)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, JWT_SECRET, algorithm="HS256")

def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    token = credentials.credentials
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=["HS256"])
        user_id = payload.get("sub")
        if user_id is None:
            raise HTTPException(status_code=401, detail="Token tidak valid")
        return user_id
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token kedaluwarsa")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Token tidak valid")

@app.get("/")
def read_root():
    return {"message": "AutoTrade SaaS FastAPI Server is Running 🚀"}

class GoogleLoginRequest(BaseModel):
    credential: str

@app.post("/api/auth/google")
def google_login(req: GoogleLoginRequest):
    try:
        # Jika GOOGLE_CLIENT_ID kosong, lewati verifikasi audiens untuk sementara (Dev Mode)
        if not GOOGLE_CLIENT_ID:
            idinfo = id_token.verify_oauth2_token(req.credential, google_requests.Request())
        else:
            idinfo = id_token.verify_oauth2_token(req.credential, google_requests.Request(), GOOGLE_CLIENT_ID)
            
        email = idinfo['email']
        name = idinfo.get('name', '')
        picture = idinfo.get('picture', '')
        
        db = Session()
        try:
            user = db.query(User).filter_by(email=email).first()
            if not user:
                # User baru, beri trial 30 hari
                from database import get_wib_time
                trial_end = get_wib_time() + timedelta(days=30)
                user = User(email=email, name=name, picture=picture, trial_ends_at=trial_end)
                db.add(user)
                
                # Setup default config
                default_configs = [
                    AppConfig(user_id=email, key="GEMINI_MODEL", value="gemini-2.5-flash"),
                    AppConfig(user_id=email, key="AUTO_SCREENER_ENABLED", value="False")
                ]
                db.add_all(default_configs)
            else:
                user.name = name
                user.picture = picture
            db.commit()
            
            # Cek status berlangganan/trial
            from database import get_wib_time
            now = get_wib_time()
            has_access = False
            if user.subscription_ends_at and user.subscription_ends_at > now:
                has_access = True
            elif user.trial_ends_at and user.trial_ends_at > now:
                has_access = True
                
            token = create_access_token({"sub": email})
            return {
                "token": token,
                "user": {
                    "email": email,
                    "name": name,
                    "picture": picture,
                    "has_access": has_access,
                    "trial_ends_at": user.trial_ends_at.isoformat() if user.trial_ends_at else None,
                    "subscription_ends_at": user.subscription_ends_at.isoformat() if user.subscription_ends_at else None
                }
            }
        finally:
            db.close()
    except ValueError as e:
        raise HTTPException(status_code=401, detail=f"Token Google tidak valid: {e}")

class LoginRequest(BaseModel):
    password: str

@app.post("/api/login")
def login(req: LoginRequest):
    # Backward compatibility untuk admin login tanpa Google
    admin_password = os.getenv("ADMIN_PASSWORD", "mixa2026")
    if req.password != admin_password:
        raise HTTPException(status_code=401, detail="Password salah")
    
    token = create_access_token({"sub": "admin@mixa.ai"})
    return {"token": token, "user": {"email": "admin@mixa.ai", "name": "Admin", "has_access": True}}

class CoinAddRequest(BaseModel):
    symbol: str

@app.post("/api/coin")
def add_coin(req: CoinAddRequest, user_id: str = Depends(verify_token)):
    db = Session()
    try:
        symbol = req.symbol.upper().strip()
        if not symbol.endswith('/IDR'):
            symbol += '/IDR'
            
        existing = db.query(BotState).filter_by(user_id=user_id, symbol=symbol).first()
        if existing:
            if not existing.is_active:
                existing.is_active = 1
                db.commit()
                return {"message": f"Koin {symbol} diaktifkan kembali"}
            raise HTTPException(status_code=400, detail=f"Koin {symbol} sudah ada dan aktif")
            
        new_state = BotState(user_id=user_id, symbol=symbol, is_active=1, signal="HOLD", mode="AUTO")
        db.add(new_state)
        db.commit()
        return {"message": f"Koin {symbol} berhasil ditambahkan"}
    finally:
        db.close()

@app.delete("/api/coin/{symbol_path:path}")
def remove_coin(symbol_path: str, user_id: str = Depends(verify_token)):
    db = Session()
    try:
        symbol = symbol_path.replace('%2F', '/')
        existing = db.query(BotState).filter_by(user_id=user_id, symbol=symbol).first()
        if not existing:
            raise HTTPException(status_code=404, detail="Koin tidak ditemukan")
            
        db.delete(existing)
        db.commit()
        return {"message": f"Koin {symbol} dihapus permanen"}
    finally:
        db.close()

@app.get("/api/status")
def get_bot_status(user_id: str = Depends(verify_token)):
    db = Session()
    try:
        from database import get_wib_time
        import os
        cooldown_hours = float(os.getenv('COOLDOWN_HOURS', 2.0))
        states = db.query(BotState).filter_by(user_id=user_id).all()
        live_bal = _resolve_user_live_balance(db, user_id, states, force_refresh=False)
        _reconcile_user_states_entry_prices(db, user_id, states, live_bal, force_trade_sync=False)
        shared_balances = live_bal["balances_payload"]
        cycle_rows = db.query(AgentCycleState).filter_by(user_id=user_id).all()
        cycle_map = {r.agent_id: r for r in cycle_rows}
        result = []
        maint_changed = False
        for state in states:
            cooldown_remaining_minutes = 0
            last_sell = db.query(TradeHistory).filter(TradeHistory.user_id == user_id, TradeHistory.symbol == state.symbol, TradeHistory.action == "SELL").order_by(TradeHistory.timestamp.desc()).first()
            if last_sell and last_sell.timestamp:
                elapsed = (get_wib_time() - last_sell.timestamp).total_seconds()
                if elapsed < cooldown_hours * 3600:
                    cooldown_remaining_minutes = int((cooldown_hours * 3600 - elapsed) / 60)

            maint = is_pair_in_maintenance(state.symbol)
            is_maint = bool(maint.get("is_maintenance") or maint.get("is_suspended"))
            display_signal = state.signal
            if is_maint and str(state.signal or "").upper() == "SELL":
                state.signal = "HOLD"
                display_signal = "HOLD"
                maint_changed = True

            cyc = cycle_map.get(coin_specialist_id(state.symbol))
            cyc_det = {}
            if cyc and cyc.details_json:
                try:
                    parsed_det = json.loads(cyc.details_json)
                    if isinstance(parsed_det, dict):
                        cyc_det = parsed_det
                except Exception:
                    cyc_det = {}
            
            row_balances = dict(shared_balances) if shared_balances else _parse_balance_json(state.balances)
            result.append({
                "symbol": state.symbol,
                "current_price": state.current_price,
                "signal": display_signal,
                "is_maintenance": is_maint,
                "mode": state.mode,
                "balances": row_balances,
                "idr_free": live_bal["idr_free"],
                "idr_used": live_bal["idr_used"],
                "idr_total": live_bal["idr_total"],
                "portfolio_crypto_value_idr": live_bal["crypto_value_idr"],
                "portfolio_total_asset_idr": live_bal["total_asset_idr"],
                "balance_source": live_bal["source"],
                "balance_synced_at": live_bal["synced_at"],
                "entry_price": state.entry_price,
                "take_profit_pct": state.take_profit_pct,
                "stop_loss_pct": state.stop_loss_pct,
                "strategy": state.strategy,
                "buy_amount": state.buy_amount,
                "is_active": bool(state.is_active),
                "use_trailing_stop": bool(state.use_trailing_stop),
                "trailing_stop_pct": state.trailing_stop_pct,
                "use_dynamic_roi": bool(state.use_dynamic_roi),
                "dynamic_roi_config": state.dynamic_roi_config,
                "last_buy_time": state.last_buy_time,
                "use_dca": bool(state.use_dca),
                "dca_max_orders": state.dca_max_orders,
                "dca_step_pct": state.dca_step_pct,
                "dca_volume_scale": state.dca_volume_scale,
                "dca_completed_orders": state.dca_completed_orders,
                "total_idr_invested": state.total_idr_invested,
                "highest_price_since_buy": state.highest_price_since_buy,
                "mixa_insight": state.mixa_insight,
                "use_macro_trend": bool(state.use_macro_trend),
                "use_trailing_buy": bool(state.use_trailing_buy),
                "trailing_buy_pct": state.trailing_buy_pct,
                "use_whale_radar": bool(state.use_whale_radar),
                "use_autotune": bool(state.use_autotune),
                "cooldown_remaining_minutes": cooldown_remaining_minutes,
                "ai_target_buy_price": float(cyc_det.get("target_buy_price") or 0.0),
                "ai_target_reason": str(cyc_det.get("target_buy_reason") or ""),
                "ai_allocation_pct": float(cyc_det.get("allocation_pct") or 0.0),
                "ai_allocation_reason": str(cyc_det.get("allocation_reason") or ""),
                "ai_onchain_sentiment": str(cyc_det.get("onchain_sentiment") or ""),
                "ai_dex_ratio_1h": float(cyc_det.get("dex_buy_sell_ratio_1h") or 0.0),
                "ai_onchain_summary": str(cyc_det.get("onchain_summary") or ""),
                "ai_auto_configured": bool(cyc_det.get("auto_configured", False)),
                "ai_confidence": int(cyc.confidence or 0) if cyc else 0,
                "ai_position_size_mult": float(cyc.position_size_mult or 1.0) if cyc else 1.0,
                "last_update": state.last_update.isoformat() if state.last_update else None
            })
        if maint_changed:
            try:
                db.commit()
            except Exception:
                db.rollback()
        return result
    finally:
        db.close()

class ManualTradeRequest(BaseModel):
    symbol: str
    action: str = "SELL"
    nominal_idr: float
    price: Optional[float] = None
    note: Optional[str] = ""


@app.post("/api/history/manual")
def record_manual_trade_history(req: ManualTradeRequest, user_id: str = Depends(verify_token)):
    """Mencatat atau menyesuaikan transaksi manual Indodax ke TradeHistory & menyelaraskan BotState."""
    from database import get_wib_time

    norm_sym = _normalize_office_symbol(req.symbol)
    if norm_sym == "PORTFOLIO":
        raise HTTPException(status_code=400, detail="Simbol koin tidak valid.")
    action = (req.action or "SELL").strip().upper()
    if action not in ("BUY", "SELL"):
        raise HTTPException(status_code=400, detail="action harus 'BUY' atau 'SELL'.")
    nominal_idr = float(req.nominal_idr or 0.0)
    if nominal_idr <= 0.0:
        raise HTTPException(status_code=400, detail="Nominal IDR harus lebih dari 0.")

    db = Session()
    try:
        state = db.query(BotState).filter_by(user_id=user_id, symbol=norm_sym).first()
        base_coin = norm_sym.split("/")[0].upper()
        eff_price = float(req.price or 0.0)
        if eff_price <= 0.0 and state and float(state.current_price or 0.0) > 0.0:
            eff_price = float(state.current_price)
        if eff_price <= 0.0:
            eff_price = float((get_all_tickers_idr() or {}).get(base_coin, 0.0) or 0.0)
        if eff_price <= 0.0:
            raise HTTPException(status_code=400, detail="Harga eksekusi tidak tersedia; isi harga eksekusi secara manual.")

        all_trades = (
            db.query(TradeHistory)
            .filter_by(user_id=user_id, symbol=norm_sym)
            .order_by(TradeHistory.timestamp.asc(), TradeHistory.id.asc())
            .all()
        )
        now_wib = get_wib_time()
        nominal_label = f"Manual Indodax (Rp {nominal_idr:,.0f})"

        if action == "SELL":
            last_row = all_trades[-1] if all_trades else None
            update_existing = bool(
                last_row
                and str(last_row.action or "").upper() == "SELL"
                and str(last_row.nominal or "").startswith("Manual Indodax")
                and (last_row.timestamp is None or (now_wib - last_row.timestamp).total_seconds() <= 86400)
            )
            trades_for_basis = all_trades[:-1] if update_existing else all_trades

            prev_inv = float(state.total_idr_invested or 0.0) if state else 0.0
            if prev_inv <= 0.0:
                running_buy_sum = 0.0
                for tr in trades_for_basis:
                    act_u = str(tr.action or "").strip().upper()
                    if act_u.startswith("SELL"):
                        running_buy_sum = 0.0
                    elif act_u.startswith("BUY"):
                        running_buy_sum += _parse_rupiah_nominal(tr.nominal)
                prev_inv = running_buy_sum

            eff_entry = float(state.entry_price or 0.0) if state else 0.0
            if eff_entry <= 0.0 and trades_for_basis:
                eff_entry = float(
                    compute_weighted_entry_from_db_trades(trades_for_basis, current_price=eff_price).get("entry_price") or 0.0
                )

            if prev_inv > 0.0:
                net_pnl_pct = round(((nominal_idr - prev_inv) / prev_inv) * 100.0, 2)
            elif eff_entry > 0.0 and eff_price > 0.0:
                net_pnl_pct = float(
                    compute_net_realized_pnl_pct(
                        eff_entry, eff_price, INDODAX_TAKER_FEE_PCT, INDODAX_TAKER_FEE_PCT
                    ).get("net_pnl_pct", 0.0)
                )
            else:
                net_pnl_pct = None

            if update_existing:
                last_row.price = round(eff_price, 6)
                last_row.nominal = nominal_label
                last_row.pnl_pct = net_pnl_pct
                trade_row = last_row
                mode_msg = "diperbarui"
            else:
                trade_row = TradeHistory(
                    user_id=user_id,
                    symbol=norm_sym,
                    action="SELL",
                    price=round(eff_price, 6),
                    nominal=nominal_label,
                    pnl_pct=net_pnl_pct,
                )
                db.add(trade_row)
                mode_msg = "dicatat"

            if state:
                state.entry_price = 0.0
                state.highest_price_since_buy = 0.0
                state.last_buy_time = 0.0
                state.total_idr_invested = 0.0
                state.dca_completed_orders = 0
                state.signal = "HOLD"

            spec_row = db.query(AgentCycleState).filter_by(user_id=user_id, agent_id=coin_specialist_id(norm_sym)).first()
            if spec_row:
                spec_row.state = "monitoring"
                spec_row.action = "HOLD"
                spec_row.headline = f"{norm_sym} terjual manual ({nominal_label}). Memantau peluang entry berikutnya."
                spec_row.updated_at = now_wib

            fm_row = db.query(AgentCycleState).filter_by(user_id=user_id, agent_id="fund_manager").first()
            if fm_row and fm_row.details_json:
                try:
                    fm_d = json.loads(fm_row.details_json)
                    if isinstance(fm_d, dict):
                        fm_d.pop("meeting_idr_free", None)
                        fm_d.pop("meeting_held_coins", None)
                        fm_row.details_json = json.dumps(fm_d, ensure_ascii=False)
                except Exception:
                    pass
                fm_row.updated_at = now_wib

            pnl_str = f" ({net_pnl_pct:+.2f}% net)" if net_pnl_pct is not None else ""
            msg = f"[{norm_sym}] Penjualan manual Indodax {mode_msg}: {nominal_label}{pnl_str}."
            db.add(Notification(user_id=user_id, message=msg, type="success"))
            if net_pnl_pct is not None and not update_existing:
                db.add(AgentMemory(
                    user_id=user_id,
                    symbol=norm_sym,
                    agent_role="Fund Manager",
                    memory_type="trade_reflection",
                    outcome="WIN" if net_pnl_pct >= 0 else "LOSS",
                    pnl_pct=net_pnl_pct,
                    strategy=state.strategy if state else "Manual",
                    lesson=f"Penjualan manual {norm_sym} ({nominal_label}) selesai dengan hasil {net_pnl_pct:+.2f}% net.",
                ))
        else:
            trade_row = TradeHistory(
                user_id=user_id,
                symbol=norm_sym,
                action="BUY",
                price=round(eff_price, 6),
                nominal=nominal_label,
                pnl_pct=None,
            )
            db.add(trade_row)
            if state:
                state.entry_price = round(eff_price, 6)
                state.total_idr_invested = round(nominal_idr, 2)
                state.highest_price_since_buy = max(float(state.highest_price_since_buy or 0.0), eff_price)
                state.signal = "HOLD"
            msg = f"[{norm_sym}] Pembelian manual Indodax dicatat: {nominal_label} @ Rp {eff_price:,.0f}."
            db.add(Notification(user_id=user_id, message=msg, type="info"))

        db.commit()
        db.refresh(trade_row)
        return {
            "status": "ok",
            "message": msg,
            "trade": {
                "id": trade_row.id,
                "symbol": trade_row.symbol,
                "action": trade_row.action,
                "price": trade_row.price,
                "nominal": trade_row.nominal,
                "pnl_pct": trade_row.pnl_pct,
                "timestamp": trade_row.timestamp.isoformat() if trade_row.timestamp else None,
            },
        }
    finally:
        db.close()

def _extract_trade_value_idr(price: float, nominal: str) -> float:
    """Mengekstrak nilai Rupiah dari string nominal TradeHistory (format Rp, Manual, atau qty koin)."""
    raw_nom = str(nominal or "").strip()
    val_idr = _parse_rupiah_nominal(raw_nom)
    if val_idr <= 0.0 and raw_nom:
        rp_match = re.search(r"(?i)(?:rp\.?\s*)([0-9][0-9.,]*)", raw_nom)
        if not rp_match:
            rp_match = re.search(r"(?i)([0-9][0-9.,]*)\s*idr\b", raw_nom)
        if rp_match:
            val_idr = _parse_rupiah_nominal(f"Rp {rp_match.group(1)}")
        elif not re.search(r"(?i)\b(?:rp|idr|manual)\b", raw_nom) and float(price or 0.0) > 0.0:
            m = re.search(r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)", raw_nom.replace(",", ""))
            if m:
                try:
                    qty = float(m.group(1))
                    if qty > 0.0:
                        val_idr = qty * float(price)
                except ValueError:
                    pass
    return float(val_idr) if val_idr > 0.0 else 0.0


def _compute_trade_idr_metrics(action: str, price: float, nominal: str, pnl_pct: Optional[float]) -> dict:
    """Menghitung nilai jual/beli IDR, harga beli estimasi, modal masuk, dan PnL Rupiah fallback satu baris."""
    price_f = float(price or 0.0)
    val_idr = _extract_trade_value_idr(price_f, nominal)

    act_u = str(action or "").strip().upper()
    if act_u.startswith("BUY"):
        return {
            "buy_price": round(price_f, 4) if price_f > 0.0 else None,
            "value_idr": round(val_idr, 2) if val_idr > 0.0 else None,
            "cost_basis_idr": round(val_idr, 2) if val_idr > 0.0 else None,
            "pnl_idr": None,
        }

    if val_idr > 0.0 and pnl_pct is not None:
        try:
            pct_f = float(pnl_pct)
            denom = 1.0 + (pct_f / 100.0)
            if denom > 0.01:
                cost_idr = val_idr / denom
                pnl_idr = val_idr - cost_idr
                buy_p = (price_f / denom) if price_f > 0.0 else None
                return {
                    "buy_price": round(buy_p, 2) if buy_p is not None else None,
                    "value_idr": round(val_idr, 2),
                    "cost_basis_idr": round(cost_idr, 2),
                    "pnl_idr": round(pnl_idr, 2),
                }
        except (TypeError, ValueError):
            pass

    return {
        "buy_price": None,
        "value_idr": round(val_idr, 2) if val_idr > 0.0 else None,
        "cost_basis_idr": None,
        "pnl_idr": None,
    }


def _enrich_trade_history_rows(rows: list) -> list[dict]:
    """
    Memasangkan setiap SELL secara kronologis dengan BUY / BUY (DCA ...) sebelumnya per simbol
    agar Untung/Rugi dihitung dari Harga Beli Aktual dan Modal Beli Aktual.
    """
    by_symbol: dict[str, list] = {}
    for h in rows:
        sym_key = str(getattr(h, "symbol", "") or "").upper()
        by_symbol.setdefault(sym_key, []).append(h)

    enriched: list[tuple] = []
    for sym_key, sym_rows in by_symbol.items():
        sym_rows_sorted = sorted(
            sym_rows,
            key=lambda r: (getattr(r, "timestamp", None) or datetime.min, getattr(r, "id", None) or 0),
        )
        open_buys: list[dict] = []

        for h in sym_rows_sorted:
            act_u = str(getattr(h, "action", "") or "").strip().upper()
            price_f = float(getattr(h, "price", 0.0) or 0.0)
            val_idr = _extract_trade_value_idr(price_f, getattr(h, "nominal", ""))
            ts = getattr(h, "timestamp", None)
            ts_iso = ts.isoformat() if ts else None
            row_id = getattr(h, "id", None) or 0

            if act_u.startswith("BUY"):
                if val_idr > 0.0 and price_f > 0.0:
                    open_buys.append({
                        "price": price_f,
                        "cost_idr": val_idr,
                        "qty": val_idr / price_f,
                    })
                enriched.append((
                    ts or datetime.min,
                    row_id,
                    {
                        "id": h.id,
                        "symbol": h.symbol,
                        "action": h.action,
                        "price": h.price,
                        "nominal": h.nominal,
                        "buy_price": round(price_f, 4) if price_f > 0.0 else None,
                        "pnl_pct": h.pnl_pct,
                        "value_idr": round(val_idr, 2) if val_idr > 0.0 else None,
                        "cost_basis_idr": round(val_idr, 2) if val_idr > 0.0 else None,
                        "pnl_idr": None,
                        "pnl_source": "buy_entry",
                        "timestamp": ts_iso,
                    },
                ))
            elif act_u.startswith("SELL"):
                if open_buys and val_idr > 0.0:
                    tot_cost = sum(b["cost_idr"] for b in open_buys)
                    tot_qty = sum(b["qty"] for b in open_buys)
                    wac_buy_price = (tot_cost / tot_qty) if tot_qty > 0.0 else 0.0

                    price_ratio = (price_f / wac_buy_price) if (price_f > 0.0 and wac_buy_price > 0.0) else 1.0
                    idr_ratio = (val_idr / tot_cost) if tot_cost > 0.0 else 1.0

                    if abs(idr_ratio - price_ratio) / max(price_ratio, 0.01) <= 0.25:
                        matched_buy_price = wac_buy_price
                        matched_cost = tot_cost
                    else:
                        last_b = open_buys[-1]
                        last_pr = (price_f / last_b["price"]) if (price_f > 0.0 and last_b["price"] > 0.0) else 1.0
                        last_ir = (val_idr / last_b["cost_idr"]) if last_b["cost_idr"] > 0.0 else 1.0
                        if abs(last_ir - last_pr) / max(last_pr, 0.01) <= 0.25:
                            matched_buy_price = last_b["price"]
                            matched_cost = last_b["cost_idr"]
                        else:
                            matched_buy_price = wac_buy_price
                            matched_cost = (
                                (val_idr * (matched_buy_price / price_f))
                                if (price_f > 0.0 and matched_buy_price > 0.0)
                                else tot_cost
                            )

                    pnl_idr = val_idr - matched_cost
                    actual_pnl_pct = round((pnl_idr / matched_cost) * 100.0, 2) if matched_cost > 0.0 else h.pnl_pct
                    open_buys.clear()
                    enriched.append((
                        ts or datetime.min,
                        row_id,
                        {
                            "id": h.id,
                            "symbol": h.symbol,
                            "action": h.action,
                            "price": h.price,
                            "nominal": h.nominal,
                            "buy_price": round(matched_buy_price, 4) if matched_buy_price > 0.0 else None,
                            "pnl_pct": actual_pnl_pct,
                            "value_idr": round(val_idr, 2),
                            "cost_basis_idr": round(matched_cost, 2),
                            "pnl_idr": round(pnl_idr, 2),
                            "pnl_source": "matched_buy",
                            "timestamp": ts_iso,
                        },
                    ))
                else:
                    metrics = _compute_trade_idr_metrics(h.action, h.price, h.nominal, h.pnl_pct)
                    open_buys.clear()
                    enriched.append((
                        ts or datetime.min,
                        row_id,
                        {
                            "id": h.id,
                            "symbol": h.symbol,
                            "action": h.action,
                            "price": h.price,
                            "nominal": h.nominal,
                            "buy_price": metrics["buy_price"],
                            "pnl_pct": h.pnl_pct,
                            "value_idr": metrics["value_idr"],
                            "cost_basis_idr": metrics["cost_basis_idr"],
                            "pnl_idr": metrics["pnl_idr"],
                            "pnl_source": "recorded_pnl_pct",
                            "timestamp": ts_iso,
                        },
                    ))
            else:
                metrics = _compute_trade_idr_metrics(h.action, h.price, h.nominal, h.pnl_pct)
                enriched.append((
                    ts or datetime.min,
                    row_id,
                    {
                        "id": h.id,
                        "symbol": h.symbol,
                        "action": h.action,
                        "price": h.price,
                        "nominal": h.nominal,
                        "buy_price": metrics["buy_price"],
                        "pnl_pct": h.pnl_pct,
                        "value_idr": metrics["value_idr"],
                        "cost_basis_idr": metrics["cost_basis_idr"],
                        "pnl_idr": metrics["pnl_idr"],
                        "pnl_source": "recorded_pnl_pct",
                        "timestamp": ts_iso,
                    },
                ))

    enriched.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in enriched]


@app.get("/api/history/{symbol_path:path}")
def get_trade_history(symbol_path: str, user_id: str = Depends(verify_token)):
    db = Session()
    try:
        history = (
            db.query(TradeHistory)
            .filter_by(user_id=user_id, symbol=symbol_path)
            .order_by(TradeHistory.timestamp.asc(), TradeHistory.id.asc())
            .all()
        )
        return _enrich_trade_history_rows(history)
    finally:
        db.close()


@app.get("/api/history-summary")
def get_trade_history_summary(symbol: Optional[str] = Query(default=None), user_id: str = Depends(verify_token)):
    """Ringkasan profit/rugi terealisasi dalam Rupiah berbasis Harga Beli Aktual (hari ini, per koin, total, & 7 hari)."""
    from database import get_wib_time

    norm_sym = _normalize_office_symbol(symbol) if symbol else None
    if norm_sym == "PORTFOLIO":
        norm_sym = None
    today_date = get_wib_time().strftime("%Y-%m-%d")

    db = Session()
    try:
        all_rows = (
            db.query(TradeHistory)
            .filter_by(user_id=user_id)
            .order_by(TradeHistory.timestamp.asc(), TradeHistory.id.asc())
            .all()
        )
        enriched_rows = _enrich_trade_history_rows(all_rows)
        sells = [r for r in enriched_rows if str(r.get("action") or "").strip().upper().startswith("SELL")]

        today_pnl_idr = 0.0
        today_trades = 0
        today_wins = 0
        today_losses = 0
        total_pnl_idr = 0.0
        total_trades = 0
        total_wins = 0
        total_losses = 0
        coin_today_pnl_idr = 0.0
        coin_total_pnl_idr = 0.0
        coin_total_trades = 0
        daily_map = {}

        for r in sells:
            raw_pnl_idr = r.get("pnl_idr")
            raw_pnl_pct = r.get("pnl_pct")
            pnl_idr = float(raw_pnl_idr) if raw_pnl_idr is not None else 0.0
            is_win = (raw_pnl_idr is not None and pnl_idr > 0.0) or (raw_pnl_idr is None and raw_pnl_pct is not None and float(raw_pnl_pct) > 0.0)
            is_loss = (raw_pnl_idr is not None and pnl_idr < 0.0) or (raw_pnl_idr is None and raw_pnl_pct is not None and float(raw_pnl_pct) < 0.0)
            ts_str = str(r.get("timestamp") or "")
            day_key = ts_str[:10] if len(ts_str) >= 10 else "unknown"

            total_pnl_idr += pnl_idr
            total_trades += 1
            if is_win:
                total_wins += 1
            elif is_loss:
                total_losses += 1

            if day_key == today_date:
                today_pnl_idr += pnl_idr
                today_trades += 1
                if is_win:
                    today_wins += 1
                elif is_loss:
                    today_losses += 1

            if norm_sym and str(r.get("symbol") or "").upper() == norm_sym:
                coin_total_pnl_idr += pnl_idr
                coin_total_trades += 1
                if day_key == today_date:
                    coin_today_pnl_idr += pnl_idr

            if day_key != "unknown":
                bucket = daily_map.setdefault(day_key, {"date": day_key, "pnl_idr": 0.0, "trades": 0, "wins": 0, "losses": 0})
                bucket["pnl_idr"] += pnl_idr
                bucket["trades"] += 1
                if is_win:
                    bucket["wins"] += 1
                elif is_loss:
                    bucket["losses"] += 1

        daily_breakdown = [
            {**v, "pnl_idr": round(v["pnl_idr"], 2)}
            for _, v in sorted(daily_map.items(), key=lambda kv: kv[0], reverse=True)[:7]
        ]
        win_rate_pct = round((total_wins / total_trades) * 100.0, 1) if total_trades > 0 else 0.0

        return {
            "today_date": today_date,
            "today_pnl_idr": round(today_pnl_idr, 2),
            "today_trades": today_trades,
            "today_wins": today_wins,
            "today_losses": today_losses,
            "total_pnl_idr": round(total_pnl_idr, 2),
            "total_trades": total_trades,
            "total_wins": total_wins,
            "total_losses": total_losses,
            "win_rate_pct": win_rate_pct,
            "symbol": norm_sym,
            "coin_today_pnl_idr": round(coin_today_pnl_idr, 2),
            "coin_total_pnl_idr": round(coin_total_pnl_idr, 2),
            "coin_total_trades": coin_total_trades,
            "daily_breakdown": daily_breakdown,
        }
    finally:
        db.close()

@app.get("/api/chart/{symbol_path:path}")
def get_chart_data(symbol_path: str, user_id: str = Depends(verify_token)):
    db = Session()
    try:
        state = db.query(BotState).filter_by(user_id=user_id, symbol=symbol_path).first()
        if not state or not state.chart_data:
            return []
        return json.loads(state.chart_data)
    finally:
        db.close()

class ConfigUpdate(BaseModel):
    gemini_model: Optional[str] = None
    ai_provider: Optional[str] = None
    ai_base_url: Optional[str] = None
    ai_api_key: Optional[str] = None
    ai_autonomous_enabled: Optional[bool] = None
    ai_portfolio_manager_enabled: Optional[bool] = None
    daily_max_loss_pct: Optional[float] = None
    daily_profit_target_pct: Optional[float] = None
    daily_profit_lock_enabled: Optional[bool] = None
    ai_min_confidence: Optional[int] = None
    initial_balance: Optional[float] = None
    telegram_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None
    indodax_api_key: Optional[str] = None
    indodax_secret_key: Optional[str] = None
    auto_screener_enabled: Optional[bool] = None
    max_active_coins: Optional[int] = None

@app.get("/api/config")
def get_config(user_id: str = Depends(verify_token)):
    db = Session()
    try:
        configs = db.query(AppConfig).filter_by(user_id=user_id).all()
        result = {
            "is_admin": user_id == "admin@mixa.ai",
            "gemini_model": "gemini-2.5-flash",
            "ai_provider": "google",
            "ai_base_url": "",
            "ai_api_key": "",
            "ai_autonomous_enabled": True,
            "ai_portfolio_manager_enabled": True,
            "daily_max_loss_pct": 3.0,
            "daily_profit_target_pct": 1.5,
            "daily_profit_lock_enabled": True,
            "ai_min_confidence": 60,
            "has_server_default_ai_key": bool(os.getenv("GEMINI_API_KEY", "")),
            "initial_balance": 0.0,
            "telegram_token": "",
            "telegram_chat_id": "",
            "indodax_api_key": "",
            "indodax_secret_key": "",
            "auto_screener_enabled": False,
            "max_active_coins": 5
        }
        for c in configs:
            if c.key == "GEMINI_MODEL": result["gemini_model"] = c.value
            elif c.key == "AI_PROVIDER": result["ai_provider"] = "openai_compatible" if (c.value or "").strip().lower() == "openai_compatible" else "google"
            elif c.key == "AI_BASE_URL": result["ai_base_url"] = c.value or ""
            elif c.key == "AI_API_KEY": result["ai_api_key"] = c.value or ""
            elif c.key == "AI_AUTONOMOUS_ENABLED": result["ai_autonomous_enabled"] = (c.value or "True").strip().lower() in ("true", "1", "yes", "t")
            elif c.key == "AI_PORTFOLIO_MANAGER_ENABLED": result["ai_portfolio_manager_enabled"] = (c.value or "True").strip().lower() in ("true", "1", "yes", "t")
            elif c.key == "DAILY_MAX_LOSS_PCT": result["daily_max_loss_pct"] = float(c.value) if c.value else 3.0
            elif c.key == "DAILY_PROFIT_TARGET_PCT": result["daily_profit_target_pct"] = float(c.value) if c.value not in (None, "") else 1.5
            elif c.key == "DAILY_PROFIT_LOCK_ENABLED": result["daily_profit_lock_enabled"] = (c.value or "True").strip().lower() in ("true", "1", "yes", "t")
            elif c.key == "AI_MIN_CONFIDENCE": result["ai_min_confidence"] = int(float(c.value)) if c.value else 60
            elif c.key == "INITIAL_BALANCE": result["initial_balance"] = float(c.value) if c.value else 0.0
            elif c.key == "TELEGRAM_BOT_TOKEN" and user_id == "admin@mixa.ai": result["telegram_token"] = c.value
            elif c.key == "TELEGRAM_CHAT_ID": result["telegram_chat_id"] = c.value
            elif c.key == "INDODAX_API_KEY": result["indodax_api_key"] = c.value
            elif c.key == "INDODAX_SECRET_KEY": result["indodax_secret_key"] = c.value
            elif c.key == "AUTO_SCREENER_ENABLED": result["auto_screener_enabled"] = (c.value.lower() == 'true')
            elif c.key == "MAX_ACTIVE_COINS": result["max_active_coins"] = int(c.value) if c.value else 5
        return result
    finally:
        db.close()

@app.post("/api/config")
def update_config(data: ConfigUpdate, user_id: str = Depends(verify_token)):
    norm_provider = None
    if data.ai_provider is not None:
        norm_provider = data.ai_provider.strip().lower()
        if norm_provider not in ("google", "openai_compatible"):
            raise HTTPException(status_code=400, detail="ai_provider harus 'google' atau 'openai_compatible'")

    norm_base_url = None
    if data.ai_base_url is not None:
        norm_base_url = data.ai_base_url.strip()
        if norm_base_url and not (norm_base_url.startswith("http://") or norm_base_url.startswith("https://")):
            raise HTTPException(status_code=400, detail="Custom Endpoint URL harus diawali http:// atau https://")

    norm_daily_loss = None
    if data.daily_max_loss_pct is not None:
        norm_daily_loss = round(max(0.5, min(25.0, float(data.daily_max_loss_pct))), 2)

    norm_daily_profit_target = None
    if data.daily_profit_target_pct is not None:
        norm_daily_profit_target = round(max(0.0, min(25.0, float(data.daily_profit_target_pct))), 2)

    norm_min_conf = None
    if data.ai_min_confidence is not None:
        norm_min_conf = max(30, min(95, int(data.ai_min_confidence)))

    db = Session()
    try:
        def update_or_create(key, value):
            if value is not None:
                item = db.query(AppConfig).filter_by(user_id=user_id, key=key).first()
                if not item:
                    item = AppConfig(user_id=user_id, key=key, value=str(value))
                    db.add(item)
                else:
                    item.value = str(value)

        update_or_create("GEMINI_MODEL", data.gemini_model.strip() if data.gemini_model is not None else None)
        update_or_create("AI_PROVIDER", norm_provider)
        update_or_create("AI_BASE_URL", norm_base_url)
        update_or_create("AI_API_KEY", data.ai_api_key.strip() if data.ai_api_key is not None else None)
        if data.ai_autonomous_enabled is not None:
            update_or_create("AI_AUTONOMOUS_ENABLED", str(data.ai_autonomous_enabled))
        if data.ai_portfolio_manager_enabled is not None:
            update_or_create("AI_PORTFOLIO_MANAGER_ENABLED", str(data.ai_portfolio_manager_enabled))
        if norm_daily_loss is not None:
            update_or_create("DAILY_MAX_LOSS_PCT", str(norm_daily_loss))
        if norm_daily_profit_target is not None:
            update_or_create("DAILY_PROFIT_TARGET_PCT", str(norm_daily_profit_target))
        if data.daily_profit_lock_enabled is not None:
            update_or_create("DAILY_PROFIT_LOCK_ENABLED", str(data.daily_profit_lock_enabled))
        if norm_min_conf is not None:
            update_or_create("AI_MIN_CONFIDENCE", str(norm_min_conf))
        update_or_create("INITIAL_BALANCE", data.initial_balance)
        if user_id == "admin@mixa.ai":
            update_or_create("TELEGRAM_BOT_TOKEN", data.telegram_token)
        update_or_create("TELEGRAM_CHAT_ID", data.telegram_chat_id)
        update_or_create("INDODAX_API_KEY", data.indodax_api_key)
        update_or_create("INDODAX_SECRET_KEY", data.indodax_secret_key)
        if data.auto_screener_enabled is not None:
            update_or_create("AUTO_SCREENER_ENABLED", str(data.auto_screener_enabled))
        if data.max_active_coins is not None:
            update_or_create("MAX_ACTIVE_COINS", str(data.max_active_coins))
        
        db.commit()
        return {"message": "Konfigurasi berhasil disimpan"}
    finally:
        db.close()

class AIModelsRequest(BaseModel):
    ai_provider: str = "google"
    ai_base_url: Optional[str] = ""
    ai_api_key: Optional[str] = ""


class AITestRequest(AIModelsRequest):
    gemini_model: str = "gemini-2.5-flash"


def _resolve_ai_request_inputs(data: AIModelsRequest, user_id: str) -> tuple[str, str, str]:
    norm_provider = (data.ai_provider or "google").strip().lower()
    if norm_provider not in ("google", "openai_compatible"):
        raise HTTPException(status_code=400, detail="ai_provider harus 'google' atau 'openai_compatible'")

    norm_base_url = (data.ai_base_url or "").strip()
    if norm_base_url and not (norm_base_url.startswith("http://") or norm_base_url.startswith("https://")):
        raise HTTPException(status_code=400, detail="Custom Endpoint URL harus diawali http:// atau https://")

    effective_key = (data.ai_api_key or "").strip()
    if not effective_key:
        db = Session()
        try:
            saved_cfg = load_user_ai_config(db, user_id)
            if saved_cfg["provider"] == norm_provider and saved_cfg["api_key"]:
                effective_key = saved_cfg["api_key"]
        finally:
            db.close()
    return norm_provider, norm_base_url, effective_key


@app.post("/api/config/ai_test")
def test_ai_connection(data: AITestRequest, user_id: str = Depends(verify_token)):
    norm_provider, norm_base_url, effective_key = _resolve_ai_request_inputs(data, user_id)

    res = MixaAI().test_connection(
        model_name=(data.gemini_model or "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        provider=norm_provider,
        base_url=norm_base_url,
        api_key=effective_key,
    )
    if not res["ok"]:
        raise HTTPException(status_code=400, detail=res["error"])
    return res


@app.post("/api/config/ai_models")
def list_ai_endpoint_models(data: AIModelsRequest, user_id: str = Depends(verify_token)):
    norm_provider, norm_base_url, effective_key = _resolve_ai_request_inputs(data, user_id)
    res = MixaAI().fetch_models(
        provider=norm_provider,
        base_url=norm_base_url,
        api_key=effective_key,
    )
    if not res["ok"]:
        raise HTTPException(status_code=400, detail=res["error"])
    return res

def _build_performance_analytics(db, user_id: str) -> dict:
    """Menyusun analitik performa Net-of-Fee PnL per koin/strategi, audit Veto AI, dan memori pembelajaran."""
    trades = (
        db.query(TradeHistory)
        .filter(
            TradeHistory.user_id == user_id,
            TradeHistory.action == "SELL",
            TradeHistory.pnl_pct.isnot(None),
        )
        .order_by(TradeHistory.timestamp.asc())
        .all()
    )
    states = db.query(BotState).filter_by(user_id=user_id).all()
    state_map = {s.symbol: s for s in states}
    memories = (
        db.query(AgentMemory)
        .filter_by(user_id=user_id)
        .order_by(AgentMemory.timestamp.desc())
        .all()
    )
    decisions = (
        db.query(OfficeDecisionLog)
        .filter_by(user_id=user_id)
        .order_by(OfficeDecisionLog.timestamp.desc())
        .all()
    )

    refl_queue = {}
    for m in reversed(memories):
        if m.memory_type == "trade_reflection" and m.strategy:
            key = (m.symbol, round(float(m.pnl_pct or 0.0), 2))
            refl_queue.setdefault(key, []).append(str(m.strategy))

    daily_pnl = {}
    coin_agg = {}
    strat_agg = {}
    pnls = []

    for t in trades:
        pnl = float(t.pnl_pct or 0.0)
        pnls.append(pnl)
        date_str = t.timestamp.strftime("%Y-%m-%d") if t.timestamp else "Unknown"
        if date_str not in daily_pnl:
            daily_pnl[date_str] = {"date": date_str, "total_pnl_pct": 0.0, "trade_count": 0, "win_count": 0}
        daily_pnl[date_str]["total_pnl_pct"] += pnl
        daily_pnl[date_str]["trade_count"] += 1
        if pnl > 0:
            daily_pnl[date_str]["win_count"] += 1

        sym = t.symbol or "UNKNOWN"
        if sym not in coin_agg:
            st = state_map.get(sym)
            coin_agg[sym] = {
                "symbol": sym,
                "trade_count": 0,
                "win_count": 0,
                "loss_count": 0,
                "total_pnl_pct": 0.0,
                "best_pnl_pct": pnl,
                "worst_pnl_pct": pnl,
                "current_strategy": (st.strategy if st and st.strategy else "MA Crossover"),
                "is_active": bool(st and st.is_active == 1),
            }
        ca = coin_agg[sym]
        ca["trade_count"] += 1
        if pnl > 0:
            ca["win_count"] += 1
        elif pnl < 0:
            ca["loss_count"] += 1
        ca["total_pnl_pct"] += pnl
        ca["best_pnl_pct"] = max(ca["best_pnl_pct"], pnl)
        ca["worst_pnl_pct"] = min(ca["worst_pnl_pct"], pnl)

        rkey = (sym, round(pnl, 2))
        if refl_queue.get(rkey):
            strat_name = refl_queue[rkey].pop(0)
        elif sym in state_map and state_map[sym].strategy:
            strat_name = state_map[sym].strategy
        else:
            strat_name = "MA Crossover"

        if strat_name not in strat_agg:
            strat_agg[strat_name] = {
                "strategy": strat_name,
                "trade_count": 0,
                "win_count": 0,
                "total_pnl_pct": 0.0,
            }
        sa = strat_agg[strat_name]
        sa["trade_count"] += 1
        if pnl > 0:
            sa["win_count"] += 1
        sa["total_pnl_pct"] += pnl

    daily_list = [
        {
            "date": d["date"],
            "total_pnl_pct": round(d["total_pnl_pct"], 2),
            "trade_count": d["trade_count"],
            "win_count": d["win_count"],
        }
        for d in daily_pnl.values()
    ]

    coin_breakdown = []
    for ca in coin_agg.values():
        cnt = ca["trade_count"]
        coin_breakdown.append({
            "symbol": ca["symbol"],
            "trade_count": cnt,
            "win_count": ca["win_count"],
            "loss_count": ca["loss_count"],
            "win_rate": round((ca["win_count"] / cnt * 100.0) if cnt > 0 else 0.0, 1),
            "total_pnl_pct": round(ca["total_pnl_pct"], 2),
            "avg_pnl_pct": round((ca["total_pnl_pct"] / cnt) if cnt > 0 else 0.0, 2),
            "best_pnl_pct": round(ca["best_pnl_pct"], 2),
            "worst_pnl_pct": round(ca["worst_pnl_pct"], 2),
            "current_strategy": ca["current_strategy"],
            "is_active": ca["is_active"],
        })
    coin_breakdown.sort(key=lambda item: item["total_pnl_pct"], reverse=True)

    strategy_breakdown = []
    for sa in strat_agg.values():
        cnt = sa["trade_count"]
        strategy_breakdown.append({
            "strategy": sa["strategy"],
            "trade_count": cnt,
            "win_count": sa["win_count"],
            "win_rate": round((sa["win_count"] / cnt * 100.0) if cnt > 0 else 0.0, 1),
            "total_pnl_pct": round(sa["total_pnl_pct"], 2),
            "avg_pnl_pct": round((sa["total_pnl_pct"] / cnt) if cnt > 0 else 0.0, 2),
        })
    strategy_breakdown.sort(key=lambda item: item["total_pnl_pct"], reverse=True)

    total_trades = len(pnls)
    total_wins = sum(1 for p in pnls if p > 0)
    overall_win_rate = (total_wins / total_trades * 100.0) if total_trades > 0 else 0.0
    overall_pnl = sum(pnls)
    avg_pnl = (overall_pnl / total_trades) if total_trades > 0 else 0.0
    best_pnl = max(pnls) if pnls else 0.0
    worst_pnl = min(pnls) if pnls else 0.0
    gross_wins = sum(p for p in pnls if p > 0)
    gross_losses = abs(sum(p for p in pnls if p < 0))
    profit_factor = round(gross_wins / gross_losses, 2) if gross_losses > 0 else (99.9 if gross_wins > 0 else 0.0)

    auto_approved = sum(1 for d in decisions if d.status == "auto_approved")
    auto_vetoed = sum(1 for d in decisions if d.status == "auto_vetoed")
    manual_approved = sum(1 for d in decisions if d.status == "approved")
    manual_dismissed = sum(1 for d in decisions if d.status == "dismissed")
    meetings_held = sum(1 for d in decisions if d.action_type == "ai_internal_meeting")
    buy_vetoes = sum(1 for d in decisions if d.action_type == "ai_gatekeeper_buy" and d.status == "auto_vetoed")
    dca_vetoes = sum(1 for d in decisions if d.action_type == "ai_dca_gatekeeper" and d.status == "auto_vetoed")

    recent_vetoes = [
        {
            "id": d.id,
            "symbol": d.symbol,
            "role": d.role,
            "action_type": d.action_type,
            "summary": d.summary,
            "timestamp": d.timestamp.isoformat() if d.timestamp else None,
        }
        for d in decisions
        if d.status == "auto_vetoed"
    ][:12]

    ai_audit = {
        "total_decisions": len(decisions),
        "auto_approved": auto_approved,
        "auto_vetoed": auto_vetoed,
        "manual_approved": manual_approved,
        "manual_dismissed": manual_dismissed,
        "meetings_held": meetings_held,
        "buy_vetoes": buy_vetoes,
        "dca_vetoes": dca_vetoes,
        "recent_vetoes": recent_vetoes,
    }

    outcome_counts = {"WIN": 0, "LOSS": 0, "VETO": 0, "APPROVED": 0, "NEUTRAL": 0}
    for m in memories:
        out = str(m.outcome or "NEUTRAL").upper()
        if out in outcome_counts:
            outcome_counts[out] += 1
        else:
            outcome_counts["NEUTRAL"] += 1

    learning_memories = [
        {
            "id": m.id,
            "symbol": m.symbol,
            "agent_role": m.agent_role,
            "memory_type": m.memory_type,
            "outcome": str(m.outcome or "NEUTRAL").upper(),
            "pnl_pct": m.pnl_pct,
            "strategy": m.strategy,
            "lesson": m.lesson,
            "timestamp": m.timestamp.isoformat() if m.timestamp else None,
        }
        for m in memories[:30]
    ]

    return {
        "daily_stats": daily_list,
        "summary": {
            "total_trades": total_trades,
            "win_rate": round(overall_win_rate, 1),
            "overall_pnl_pct": round(overall_pnl, 2),
            "avg_pnl_pct": round(avg_pnl, 2),
            "best_trade_pct": round(best_pnl, 2),
            "worst_trade_pct": round(worst_pnl, 2),
            "profit_factor": profit_factor,
            "total_memories": len(memories),
            "ai_auto_approved": auto_approved,
            "ai_auto_vetoed": auto_vetoed,
            "meetings_held": meetings_held,
        },
        "coin_breakdown": coin_breakdown,
        "strategy_breakdown": strategy_breakdown,
        "ai_audit": ai_audit,
        "outcome_counts": outcome_counts,
        "learning_memories": learning_memories,
    }


@app.get("/api/performance")
def get_performance(user_id: str = Depends(verify_token)):
    db = Session()
    try:
        return _build_performance_analytics(db, user_id)
    finally:
        db.close()

class TelegramTest(BaseModel):
    telegram_chat_id: str

@app.post("/api/config/telegram_test")
def test_telegram(data: TelegramTest, user_id: str = Depends(verify_token)):
    if not data.telegram_chat_id:
        raise HTTPException(status_code=400, detail="Chat ID harus diisi")
    db = Session()
    try:
        from notifier import TelegramNotifier
        test_notifier = TelegramNotifier()
        master_token, _ = test_notifier._get_credentials("admin@mixa.ai")
        
        if not master_token:
            raise HTTPException(status_code=400, detail="Admin belum mengkonfigurasi Bot Token Utama")
            
        import requests
        base_url = f"https://api.telegram.org/bot{master_token}/sendMessage"
        payload = {
            "chat_id": data.telegram_chat_id,
            "text": f"🟢 **Test Ping dari MIXA AI (SaaS)**\nHalo {user_id}! Koneksi Telegram Anda berhasil terhubung dengan Dasbor!",
            "parse_mode": "Markdown"
        }
        res = requests.post(base_url, json=payload, timeout=5)
        if not res.ok:
            raise HTTPException(status_code=400, detail=f"Gagal mengirim pesan: {res.text}")
            
        return {"message": "Test message sent successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        db.close()

class BacktestRequest(BaseModel):
    symbol: str = "BTC/IDR"
    timeframe: str = "15"
    strategy: str = "MA Crossover"
    initial_capital: float = 1000000.0
    use_dca: bool = False
    dca_max_orders: int = 3
    dca_step_pct: float = 3.0
    use_trailing_stop: bool = False
    trailing_stop_pct: float = 2.0
    fee_pct: float = 0.35
    slippage_pct: float = 0.15
    trailing_activation_pct: float = 1.5

@app.post("/api/backtest")
def run_backtest(req: BacktestRequest, user_id: str = Depends(verify_token)):
    # Logika backtest dengan estimasi biaya fee & slippage Indodax agar realistis
    try:
        from exchange_handler import (
    IndodaxHandler,
    build_persisted_balances_payload,
    get_all_tickers_idr,
    get_btc_regime_status,
)
        handler = IndodaxHandler(api_key="", secret_key="", dry_run=True)
        symbol_api = req.symbol.replace("/", "")
        
        df = handler.fetch_hidden_ohlcv(symbol=symbol_api, tf=req.timeframe, limit=1000)
        if df.empty or len(df) < 60:
            raise HTTPException(status_code=400, detail="Gagal menarik data atau data terlalu sedikit")
            
        from strategy import MovingAverageStrategy, RSIBreakoutStrategy, BollingerBandsStrategy, GridTradingStrategy
        if req.strategy == "RSI Breakout":
            strat = RSIBreakoutStrategy()
        elif req.strategy == "Bollinger Bands":
            strat = BollingerBandsStrategy()
        elif req.strategy == "Grid Trading":
            strat = GridTradingStrategy()
        else:
            strat = MovingAverageStrategy()
            
        capital = req.initial_capital
        balance = capital
        coin_held = 0.0
        entry_price = 0.0
        highest_price = 0.0
        dca_count = 0
        total_invested = 0.0
        total_fees_paid = 0.0
        trades = []
        fee_rate = max(0.0, req.fee_pct) / 100.0
        slip_rate = max(0.0, req.slippage_pct) / 100.0
        
        for i in range(50, len(df)):
            current_df = df.iloc[:i+1]
            current_row = df.iloc[i]
            current_price = float(current_row['close'])
            timestamp = current_row['timestamp']
            
            signal = strat.analyze(current_df)
            
            if coin_held > 0 and req.use_trailing_stop and entry_price > 0:
                if current_price > highest_price:
                    highest_price = current_price
                peak_pnl_pct = ((highest_price - entry_price) / entry_price) * 100
                if peak_pnl_pct >= req.trailing_activation_pct:
                    drop_pct = ((highest_price - current_price) / highest_price) * 100
                    if drop_pct >= req.trailing_stop_pct:
                        signal = "SELL"
                    
            if coin_held > 0 and signal != "SELL" and req.use_dca and dca_count < req.dca_max_orders:
                pnl_pct = ((current_price - entry_price) / entry_price) * 100
                drop_threshold = req.dca_step_pct * (dca_count + 1)
                if pnl_pct <= -drop_threshold:
                    dca_amount = float(balance * 0.5) 
                    if dca_amount > 10000:
                        exec_price = current_price * (1.0 + slip_rate)
                        fee = dca_amount * fee_rate
                        net_buy = max(0.0, dca_amount - fee)
                        balance -= dca_amount
                        total_invested += dca_amount
                        total_fees_paid += fee
                        coin_held += float(net_buy / exec_price)
                        entry_price = float(total_invested / coin_held)
                        highest_price = entry_price
                        dca_count += 1
                        trades.append({"time": str(timestamp), "type": f"DCA #{dca_count}", "price": exec_price, "amount": dca_amount, "pnl": None})
                        
            if signal == "BUY" and coin_held == 0:
                buy_amount = float(balance) 
                if buy_amount > 10000:
                    exec_price = current_price * (1.0 + slip_rate)
                    fee = buy_amount * fee_rate
                    net_buy = max(0.0, buy_amount - fee)
                    balance -= buy_amount
                    total_invested = buy_amount
                    total_fees_paid += fee
                    coin_held = float(net_buy / exec_price)
                    entry_price = float(total_invested / coin_held)
                    highest_price = current_price
                    dca_count = 0
                    trades.append({"time": str(timestamp), "type": "BUY", "price": exec_price, "amount": buy_amount, "pnl": None})
                    
            elif signal == "SELL" and coin_held > 0:
                exec_price = current_price * (1.0 - slip_rate)
                gross_sell = float(coin_held * exec_price)
                fee = gross_sell * fee_rate
                net_sell = max(0.0, gross_sell - fee)
                total_fees_paid += fee
                pnl_pct = float(((net_sell - total_invested) / total_invested) * 100) if total_invested > 0 else 0.0
                balance += net_sell
                coin_held = 0.0
                total_invested = 0.0
                entry_price = 0.0
                highest_price = 0.0
                trades.append({"time": str(timestamp), "type": "SELL", "price": exec_price, "amount": net_sell, "pnl": pnl_pct})
                
        if coin_held > 0:
            current_price = float(df.iloc[-1]['close'])
            exec_price = current_price * (1.0 - slip_rate)
            gross_sell = float(coin_held * exec_price)
            fee = gross_sell * fee_rate
            net_sell = max(0.0, gross_sell - fee)
            total_fees_paid += fee
            pnl_pct = float(((net_sell - total_invested) / total_invested) * 100) if total_invested > 0 else 0.0
            balance += net_sell
            trades.append({"time": str(df.iloc[-1]['timestamp']), "type": "SELL (END)", "price": exec_price, "amount": net_sell, "pnl": pnl_pct})
            
        net_profit = float(balance - capital)
        net_profit_pct = float((net_profit / capital) * 100)
        win_trades = len([t for t in trades if t.get('pnl') is not None and t['pnl'] > 0])
        total_closed_trades = len([t for t in trades if t.get('pnl') is not None])
        win_rate = float((win_trades / total_closed_trades * 100) if total_closed_trades > 0 else 0.0)
        
        return {
            "initial_capital": float(capital),
            "final_balance": float(balance),
            "net_profit_pct": net_profit_pct,
            "win_rate": win_rate,
            "total_trades": total_closed_trades,
            "fee_pct_per_side": float(req.fee_pct),
            "slippage_pct": float(req.slippage_pct),
            "total_fees_paid": round(total_fees_paid, 2),
            "trades": trades
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Backtest error: {str(e)}")

class BotConfigUpdate(BaseModel):
    take_profit_pct: Optional[float] = None
    stop_loss_pct: Optional[float] = None
    strategy: Optional[str] = None
    buy_amount: Optional[float] = None
    is_active: Optional[bool] = None
    entry_price: Optional[float] = None
    use_trailing_stop: Optional[bool] = None
    trailing_stop_pct: Optional[float] = None
    highest_price_since_buy: Optional[float] = None
    use_dynamic_roi: Optional[bool] = None
    dynamic_roi_config: Optional[str] = None
    last_buy_time: Optional[float] = None
    use_dca: Optional[bool] = None
    dca_max_orders: Optional[int] = None
    dca_step_pct: Optional[float] = None
    dca_volume_scale: Optional[float] = None
    dca_completed_orders: Optional[int] = None
    total_idr_invested: Optional[float] = None
    use_macro_trend: Optional[bool] = None
    use_trailing_buy: Optional[bool] = None
    trailing_buy_pct: Optional[float] = None
    trailing_buy_active: Optional[bool] = None
    trailing_buy_lowest_price: Optional[float] = None
    use_whale_radar: Optional[bool] = None
    use_autotune: Optional[bool] = None

@app.post("/api/bot-config/{symbol_path:path}")
def update_bot_config(symbol_path: str, config: BotConfigUpdate, user_id: str = Depends(verify_token)):
    db = Session()
    try:
        state = db.query(BotState).filter_by(user_id=user_id, symbol=symbol_path).first()
        if not state:
            return {"error": "Coin not found"}
            
        if config.take_profit_pct is not None:
            state.take_profit_pct = config.take_profit_pct
        if config.stop_loss_pct is not None:
            state.stop_loss_pct = config.stop_loss_pct
        if config.strategy is not None:
            state.strategy = config.strategy
        if config.buy_amount is not None:
            state.buy_amount = config.buy_amount
        if config.is_active is not None:
            state.is_active = 1 if config.is_active else 0
        if config.entry_price is not None:
            new_ep = float(config.entry_price)
            if new_ep < 0.0:
                raise HTTPException(status_code=400, detail="entry_price tidak boleh negatif")
            state.entry_price = new_ep
            if new_ep > 0.0:
                parsed_bal = _parse_balance_json(getattr(state, "balances", None))
                base_coin = state.symbol.split("/")[0].upper() if state.symbol and "/" in state.symbol else ""
                coin_bal = _extract_total_coin_balance(parsed_bal, base_coin)
                state.total_idr_invested = round(coin_bal * new_ep, 2) if coin_bal > 0.0 else 0.0
                if config.highest_price_since_buy is None:
                    state.highest_price_since_buy = max(new_ep, float(state.current_price or 0.0))
                if (state.last_buy_time or 0.0) == 0.0:
                    state.last_buy_time = time.time()
            else:
                state.total_idr_invested = 0.0
                state.last_buy_time = 0.0
                state.highest_price_since_buy = 0.0
                state.dca_completed_orders = 0
        if config.use_trailing_stop is not None:
            state.use_trailing_stop = 1 if config.use_trailing_stop else 0
        if config.trailing_stop_pct is not None:
            state.trailing_stop_pct = config.trailing_stop_pct
        if config.highest_price_since_buy is not None:
            state.highest_price_since_buy = config.highest_price_since_buy
        if config.use_dynamic_roi is not None:
            state.use_dynamic_roi = 1 if config.use_dynamic_roi else 0
        if config.dynamic_roi_config is not None:
            state.dynamic_roi_config = config.dynamic_roi_config
        if config.last_buy_time is not None:
            state.last_buy_time = config.last_buy_time
        if config.use_dca is not None:
            state.use_dca = 1 if config.use_dca else 0
        if config.dca_max_orders is not None:
            state.dca_max_orders = config.dca_max_orders
        if config.dca_step_pct is not None:
            state.dca_step_pct = config.dca_step_pct
        if config.dca_volume_scale is not None:
            state.dca_volume_scale = config.dca_volume_scale
        if config.dca_completed_orders is not None:
            state.dca_completed_orders = config.dca_completed_orders
        if config.total_idr_invested is not None:
            state.total_idr_invested = config.total_idr_invested
        if config.use_macro_trend is not None:
            state.use_macro_trend = 1 if config.use_macro_trend else 0
        if config.use_trailing_buy is not None:
            state.use_trailing_buy = 1 if config.use_trailing_buy else 0
            if not config.use_trailing_buy:
                state.trailing_buy_active = 0
        if config.trailing_buy_pct is not None:
            state.trailing_buy_pct = config.trailing_buy_pct
        if config.trailing_buy_active is not None:
            state.trailing_buy_active = 1 if config.trailing_buy_active else 0
        if config.trailing_buy_lowest_price is not None:
            state.trailing_buy_lowest_price = config.trailing_buy_lowest_price
        if config.use_whale_radar is not None:
            state.use_whale_radar = 1 if config.use_whale_radar else 0
        if config.use_autotune is not None:
            state.use_autotune = 1 if config.use_autotune else 0
            
        db.commit()
        return {"message": f"Configuration for {symbol_path} updated successfully"}
    finally:
        db.close()

@app.get("/api/logs")
def get_system_logs(user_id: str = Depends(verify_token)):
    # Logs masih global karena ditulis ke file fisik
    import os
    log_file = "logs/bot.log"
    if not os.path.exists(log_file):
        return {"logs": ["File log belum tersedia. Menunggu bot berjalan..."]}
    try:
        with open(log_file, "r") as f:
            lines = f.readlines()
            return {"logs": [line.strip() for line in lines[-200:]]}
    except Exception as e:
        return {"error": str(e)}

@app.get("/api/notifications")
def get_notifications(user_id: str = Depends(verify_token)):
    db = Session()
    try:
        from database import Notification
        unread = db.query(Notification).filter_by(user_id=user_id, is_read=0).order_by(Notification.timestamp.desc()).all()
        if len(unread) < 10:
            latest = db.query(Notification).filter_by(user_id=user_id).order_by(Notification.timestamp.desc()).limit(20).all()
            seen_ids = set()
            combined = []
            for n in unread + latest:
                if n.id not in seen_ids:
                    combined.append(n)
                    seen_ids.add(n.id)
            notifications = sorted(combined, key=lambda x: x.timestamp, reverse=True)
        else:
            notifications = unread
            
        result = []
        for n in notifications:
            result.append({
                "id": n.id,
                "message": n.message,
                "type": n.type,
                "is_read": bool(n.is_read),
                "timestamp": n.timestamp.isoformat() if n.timestamp else None
            })
        return {"notifications": result}
    finally:
        db.close()

@app.post("/api/notifications/read")
def mark_notifications_read(user_id: str = Depends(verify_token)):
    db = Session()
    try:
        from database import Notification
        db.query(Notification).filter_by(user_id=user_id, is_read=0).update({"is_read": 1})
        db.commit()
        return {"success": True}
    finally:
        db.close()

class ExtendSubRequest(BaseModel):
    email: str
    days: int

@app.get("/api/admin/users")
def get_all_users(user_id: str = Depends(verify_token)):
    if user_id != "admin@mixa.ai":
        raise HTTPException(status_code=403, detail="Akses Ditolak: Hanya Admin")
    db = Session()
    try:
        users = db.query(User).all()
        result = []
        for u in users:
            result.append({
                "email": u.email,
                "name": u.name,
                "picture": u.picture,
                "trial_ends_at": u.trial_ends_at.isoformat() if u.trial_ends_at else None,
                "subscription_ends_at": u.subscription_ends_at.isoformat() if u.subscription_ends_at else None
            })
        return result
    finally:
        db.close()

@app.post("/api/admin/extend-sub")
def extend_subscription(req: ExtendSubRequest, user_id: str = Depends(verify_token)):
    if user_id != "admin@mixa.ai":
        raise HTTPException(status_code=403, detail="Akses Ditolak: Hanya Admin")
    db = Session()
    try:
        from database import get_wib_time
        now = get_wib_time()
        user = db.query(User).filter_by(email=req.email).first()
        if not user:
            raise HTTPException(status_code=404, detail="User tidak ditemukan")
        
        current_end = user.subscription_ends_at or user.trial_ends_at or now
        if current_end < now:
            current_end = now
            
        new_end = current_end + timedelta(days=req.days)
        user.subscription_ends_at = new_end
        db.commit()
        return {"message": f"Masa aktif diperpanjang hingga {new_end.strftime('%d %b %Y')}"}
    finally:
        db.close()

@app.get("/api/admin/dashboard")
def get_admin_dashboard(user_id: str = Depends(verify_token)):
    if user_id != "admin@mixa.ai":
        raise HTTPException(status_code=403, detail="Akses Ditolak: Hanya Admin")
    
    db = Session()
    try:
        from sqlalchemy import func
        total_users = db.query(User).count()
        
        active_users = db.query(BotState.user_id).filter(BotState.is_active == 1).distinct().count()
        
        all_trades = db.query(TradeHistory).all()
        total_volume = 0.0
        
        user_pnl = {}
        
        for trade in all_trades:
            if trade.nominal:
                val_str = trade.nominal.replace('Rp', '').replace(',', '').strip()
                # Handle cases where nominal is "0.001 BTC"
                if ' ' in val_str:
                    val_str = val_str.split(' ')[0]
                try:
                    vol = float(val_str)
                    # if it's too small, maybe it was asset amount instead of IDR, ignore for volume if < 1000? 
                    # well, total_volume is an approximation
                    total_volume += vol
                except ValueError:
                    pass
                    
            if trade.pnl_pct is not None:
                uid = trade.user_id
                if uid not in user_pnl:
                    user_pnl[uid] = {'pnl_sum': 0.0, 'trade_count': 0, 'email': uid}
                user_pnl[uid]['pnl_sum'] += trade.pnl_pct
                user_pnl[uid]['trade_count'] += 1
                
        leaderboard = []
        for uid, data in user_pnl.items():
            if data['trade_count'] > 0:
                avg_pnl = data['pnl_sum']
                u_obj = db.query(User).filter_by(email=uid).first()
                name = u_obj.name if u_obj and u_obj.name else uid.split('@')[0]
                leaderboard.append({
                    "email": uid,
                    "name": name,
                    "total_pnl_pct": avg_pnl,
                    "trade_count": data['trade_count']
                })
        
        leaderboard.sort(key=lambda x: x['total_pnl_pct'], reverse=True)
        top_10 = leaderboard[:10]
        
        try:
            import psutil
            cpu_usage = psutil.cpu_percent(interval=0.1)
            ram_usage = psutil.virtual_memory().percent
        except ImportError:
            cpu_usage = 0.0
            ram_usage = 0.0
            
        return {
            "total_users": total_users,
            "active_users": active_users,
            "total_volume": total_volume,
            "leaderboard": top_10,
            "server": {
                "cpu": cpu_usage,
                "ram": ram_usage
            }
        }
    finally:
        db.close()


# ==========================================
# MIXA 3D TRADING OFFICE ENDPOINTS (ADDITIVE)
# ==========================================

def _verify_raw_token(token: str) -> str:
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=["HS256"])
        user_id = payload.get("sub")
        if not user_id:
            raise HTTPException(status_code=401, detail="Token tidak valid")
        return user_id
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token kedaluwarsa")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Token tidak valid")


def _build_office_snapshot(db, user_id: str) -> dict:
    from database import get_wib_time

    cooldown_hours = float(os.getenv("COOLDOWN_HOURS", 2.0))
    states = db.query(BotState).filter_by(user_id=user_id).all()
    active_states = [s for s in states if s.is_active == 1]

    init_conf = (
        db.query(AppConfig).filter_by(user_id=user_id, key="INITIAL_BALANCE").first()
        or db.query(AppConfig).filter_by(user_id=user_id, key="initial_balance").first()
    )
    initial_balance = float(init_conf.value) if init_conf and init_conf.value else 0.0

    screener_conf = (
        db.query(AppConfig).filter_by(user_id=user_id, key="AUTO_SCREENER_ENABLED").first()
        or db.query(AppConfig).filter_by(user_id=user_id, key="auto_screener_enabled").first()
    )
    auto_screener = bool(
        screener_conf and (screener_conf.value or "").strip().lower() in ("true", "1", "yes", "t")
    )

    max_c_conf = db.query(AppConfig).filter_by(user_id=user_id, key="MAX_ACTIVE_COINS").first()
    max_open_coins = int(max_c_conf.value) if max_c_conf and max_c_conf.value else 5

    live_bal = _resolve_user_live_balance(db, user_id, states, force_refresh=False)
    _reconcile_user_states_entry_prices(db, user_id, states, live_bal, force_trade_sync=False)
    idr_balance = live_bal["idr_total"]
    crypto_value = live_bal["crypto_value_idr"]
    live_total_map = (
        live_bal["balances_payload"].get("_total")
        if isinstance(live_bal["balances_payload"].get("_total"), dict)
        else live_bal["balances_payload"]
    )

    cooldown_count = 0
    buy_signals = []
    sell_signals = []
    recommendations = []
    coin_summaries = []
    held_coins = []
    maint_map = {}

    for state in active_states:
        base_coin = state.symbol.split("/")[0].upper()
        coin_amt = float(live_total_map.get(base_coin, 0.0) or 0.0)
        price = float(state.current_price or 0.0)
        entry = float(state.entry_price or 0.0)
        maint_info = is_pair_in_maintenance(state.symbol)
        is_maint = bool(maint_info.get("is_maintenance") or maint_info.get("is_suspended"))
        maint_map[state.symbol] = is_maint
        has_holding = (coin_amt * price >= 10000.0) or (entry > 0.0)
        if coin_amt * price >= 10000.0:
            held_coins.append(base_coin)

        eff_sig = state.signal or "HOLD"
        if is_maint or (eff_sig == "SELL" and not has_holding):
            eff_sig = "HOLD"

        pnl_pct = ((price - entry) / entry * 100.0) if (entry > 0 and price > 0) else 0.0

        cooldown_mins = 0
        last_sell = (
            db.query(TradeHistory)
            .filter(TradeHistory.user_id == user_id, TradeHistory.symbol == state.symbol, TradeHistory.action == "SELL")
            .order_by(TradeHistory.timestamp.desc())
            .first()
        )
        if last_sell and last_sell.timestamp:
            elapsed = (get_wib_time() - last_sell.timestamp).total_seconds()
            if elapsed < cooldown_hours * 3600:
                cooldown_mins = int((cooldown_hours * 3600 - elapsed) / 60)
                if cooldown_mins > 0:
                    cooldown_count += 1

        if eff_sig == "BUY":
            buy_signals.append(state.symbol)
        elif eff_sig == "SELL":
            sell_signals.append(state.symbol)

        coin_summaries.append({
            "symbol": state.symbol,
            "price": price,
            "signal": eff_sig,
            "is_maintenance": is_maint,
            "pnl_pct": round(pnl_pct, 2),
            "cooldown_mins": cooldown_mins,
            "strategy": state.strategy or "MA Crossover",
        })

        # Rekomendasi keputusan berbasis kondisi aktual
        if coin_amt > 0 and pnl_pct >= 2.0 and not state.use_trailing_stop:
            recommendations.append({
                "id": f"ts-{state.symbol}",
                "symbol": state.symbol,
                "role": "Risk Officer",
                "agent_id": "risk_officer",
                "action_type": "enable_trailing_stop",
                "severity": "medium",
                "title": f"Kunci Profit {state.symbol} (+{pnl_pct:.2f}%)",
                "summary": f"Posisi sedang profit +{pnl_pct:.2f}%, tetapi Trailing Stop belum aktif. Aktifkan proteksi 2% untuk mengamankan keuntungan.",
                "params": {"trailing_stop_pct": 2.0},
            })
        if not state.use_whale_radar:
            recommendations.append({
                "id": f"wr-{state.symbol}",
                "symbol": state.symbol,
                "role": "Risk Officer",
                "agent_id": "risk_officer",
                "action_type": "enable_whale_radar",
                "severity": "low",
                "title": f"Aktifkan Whale Radar ({state.symbol})",
                "summary": f"Pantau anomali volume & order besar otomatis pada {state.symbol} untuk mencegah jebakan likuiditas.",
                "params": {},
            })
        if coin_amt > 0 and pnl_pct <= -3.0 and not state.use_dca:
            recommendations.append({
                "id": f"dca-{state.symbol}",
                "symbol": state.symbol,
                "role": "Execution Trader",
                "agent_id": "execution_trader",
                "action_type": "enable_dca",
                "severity": "high",
                "title": f"Evaluasi DCA untuk {state.symbol} ({pnl_pct:.2f}%)",
                "summary": f"Harga turun {pnl_pct:.2f}% dari entry. Aktifkan DCA bertahap (step 3%, max 3 order) untuk menurunkan harga rata-rata.",
                "params": {"dca_max_orders": 3, "dca_step_pct": 3.0},
            })
        if not state.use_autotune:
            recommendations.append({
                "id": f"at-{state.symbol}",
                "symbol": state.symbol,
                "role": "Quant Researcher",
                "agent_id": "quant_researcher",
                "action_type": "enable_autotune",
                "severity": "low",
                "title": f"Aktifkan Autopilot 4J ({state.symbol})",
                "summary": f"Izinkan Quant Lab menyetel TP/SL {state.symbol} otomatis tiap 4 jam berdasarkan volatilitas ATR.",
                "params": {},
            })

    total_asset = idr_balance + crypto_value
    global_pnl_pct = ((total_asset - initial_balance) / initial_balance * 100.0) if initial_balance > 0 else 0.0

    if cooldown_count > 0:
        mood = "caution"
    elif len(sell_signals) > len(buy_signals) or global_pnl_pct <= -1.5:
        mood = "bearish"
    elif len(buy_signals) > 0 or global_pnl_pct >= 0.5:
        mood = "bullish"
    else:
        mood = "neutral"

    try:
        import psutil
        cpu_pct = round(psutil.cpu_percent(interval=None), 1)
        ram_pct = round(psutil.virtual_memory().percent, 1)
    except Exception:
        cpu_pct = 0.0
        ram_pct = 0.0

    notifs = (
        db.query(Notification)
        .filter_by(user_id=user_id)
        .order_by(Notification.timestamp.desc())
        .limit(5)
        .all()
    )
    latest_insight = active_states[0].mixa_insight if active_states and active_states[0].mixa_insight else "Menunggu analisis MIXA AI..."
    latest_coin = active_states[0].symbol if active_states else "-"

    recent_decisions_rows = (
        db.query(OfficeDecisionLog)
        .filter_by(user_id=user_id)
        .order_by(OfficeDecisionLog.timestamp.desc())
        .limit(8)
        .all()
    )

    cycle_rows = db.query(AgentCycleState).filter_by(user_id=user_id).all()
    cycle_map = {r.agent_id: r for r in cycle_rows}

    autonomy_cfg = load_user_autonomy_config(db, user_id)
    portfolio_ctx = build_db_learning_context(db, user_id, "PORTFOLIO")
    btc_regime = get_btc_regime_status()
    safety = check_hard_safety_rails(
        db,
        user_id,
        "PORTFOLIO",
        autonomy_cfg,
        max_open_positions=max_open_coins,
        learning_ctx=portfolio_ctx,
        btc_regime=btc_regime,
    )
    total_lessons_learned = db.query(AgentMemory).filter_by(user_id=user_id).count()
    memory_rows = (
        db.query(AgentMemory)
        .filter_by(user_id=user_id)
        .order_by(AgentMemory.timestamp.desc())
        .limit(10)
        .all()
    )

    # Kumpulkan statistik per koin & pelajaran terakhir per koin tanpa query berulang
    all_closed_sells = (
        db.query(TradeHistory)
        .filter(
            TradeHistory.user_id == user_id,
            TradeHistory.action == "SELL",
            TradeHistory.pnl_pct.isnot(None),
        )
        .all()
    )
    coin_trade_stats = {}
    for tr in all_closed_sells:
        sym = tr.symbol or ""
        if sym not in coin_trade_stats:
            coin_trade_stats[sym] = {"count": 0, "wins": 0}
        coin_trade_stats[sym]["count"] += 1
        if float(tr.pnl_pct or 0.0) > 0:
            coin_trade_stats[sym]["wins"] += 1

    latest_lesson_by_coin = {}
    all_recent_mems = (
        db.query(AgentMemory)
        .filter_by(user_id=user_id)
        .order_by(AgentMemory.timestamp.desc())
        .limit(50)
        .all()
    )
    for m in all_recent_mems:
        if m.symbol and m.symbol not in latest_lesson_by_coin:
            latest_lesson_by_coin[m.symbol] = f"[{m.outcome}] {m.lesson}"

    held_coins = sorted(set(held_coins))
    cycle_sync_dirty = False
    coin_specialists = []
    for idx, state in enumerate(active_states):
        spec_id = coin_specialist_id(state.symbol)
        base_coin = state.symbol.split("/")[0].upper()
        coin_amt = float(live_total_map.get(base_coin, 0.0) or 0.0)
        cs_price = float(state.current_price or 0.0)
        cs_entry = float(state.entry_price or 0.0)
        cs_pnl = ((cs_price - cs_entry) / cs_entry * 100.0) if (cs_entry > 0 and cs_price > 0) else 0.0
        is_maint = bool(maint_map.get(state.symbol, False))
        has_coin_holding = (coin_amt * cs_price >= 10000.0) or (cs_entry > 0.0)
        st_agg = coin_trade_stats.get(state.symbol, {"count": 0, "wins": 0})
        cs_win_rate = round((st_agg["wins"] / st_agg["count"]) * 100.0, 1) if st_agg["count"] > 0 else 0.0

        cyc = cycle_map.get(spec_id)
        cyc_det = {}
        if cyc and cyc.details_json:
            try:
                parsed_det = json.loads(cyc.details_json)
                if isinstance(parsed_det, dict):
                    cyc_det = parsed_det
            except Exception:
                cyc_det = {}

        spec_state = cyc.state if cyc else ("executing" if (state.signal in ("BUY", "SELL")) else "monitoring")
        spec_action = cyc.action if cyc else (state.signal or "HOLD")
        spec_headline = cyc.headline if (cyc and cyc.headline) else (
            f"{state.symbol} Rp {cs_price:,.0f} | Strategi {state.strategy or 'MA Crossover'} | Sinyal {state.signal or 'HOLD'}"
        )

        if is_maint:
            spec_state = "alert"
            spec_action = "HOLD"
            spec_headline = f"{state.symbol} Rp {cs_price:,.0f} | Maintenance di Indodax — eksekusi ditunda otomatis."
        elif not has_coin_holding and cyc and (
            str(cyc.action or "").upper() == "SELL" or "-> SELL" in str(cyc.headline or "")
        ):
            spec_state = "monitoring"
            spec_action = "HOLD"
            spec_headline = f"{state.symbol} Rp {cs_price:,.0f} | Posisi kosong (terjual) — memantau peluang entry berikutnya."
            cyc.state = spec_state
            cyc.action = spec_action
            cyc.headline = spec_headline
            cyc.updated_at = get_wib_time()
            cycle_sync_dirty = True

        coin_specialists.append({
            "id": spec_id,
            "symbol": state.symbol,
            "base_coin": base_coin,
            "name": f"Trader {base_coin}",
            "role": f"Coin Execution Specialist ({state.symbol})",
            "slot_index": idx,
            "state": spec_state,
            "action": spec_action,
            "is_maintenance": is_maint,
            "confidence": int(cyc.confidence or 0) if cyc else 65,
            "position_size_mult": float(cyc.position_size_mult or 1.0) if cyc else 1.0,
            "headline": spec_headline,
            "price": cs_price,
            "pnl_pct": round(cs_pnl, 2),
            "strategy": state.strategy or "MA Crossover",
            "win_rate": cs_win_rate,
            "trade_count": st_agg["count"],
            "latest_lesson": latest_lesson_by_coin.get(state.symbol, ""),
            "target_buy_price": float(cyc_det.get("target_buy_price") or 0.0),
            "target_buy_reason": str(cyc_det.get("target_buy_reason") or ""),
            "allocation_pct": float(cyc_det.get("allocation_pct") or 0.0),
            "allocation_reason": str(cyc_det.get("allocation_reason") or ""),
            "onchain_sentiment": str(cyc_det.get("onchain_sentiment") or ""),
            "dex_buy_sell_ratio_1h": float(cyc_det.get("dex_buy_sell_ratio_1h") or 0.0),
            "onchain_summary": str(cyc_det.get("onchain_summary") or ""),
            "auto_configured": bool(cyc_det.get("auto_configured", False)),
            "ai_powered": cyc is not None,
            "updated_at": cyc.updated_at.isoformat() if (cyc and cyc.updated_at) else None,
        })

    def merge_agent(default_agent: dict) -> dict:
        cyc = cycle_map.get(default_agent["id"])
        merged = dict(default_agent)
        if cyc:
            merged["state"] = cyc.state or default_agent["state"]
            if cyc.headline:
                merged["headline"] = cyc.headline
            if cyc.symbol and cyc.symbol != "PORTFOLIO":
                merged["coin_symbol"] = cyc.symbol
            merged["action"] = cyc.action or "HOLD"
            merged["confidence"] = int(cyc.confidence or 0)
            merged["position_size_mult"] = float(cyc.position_size_mult or 1.0)
            merged["ai_powered"] = True
            merged["updated_at"] = cyc.updated_at.isoformat() if cyc.updated_at else None
        else:
            merged["action"] = "HOLD"
            merged["confidence"] = 0
            merged["position_size_mult"] = 1.0
            merged["ai_powered"] = False
            merged["updated_at"] = None
        return merged

    agents = [
        merge_agent({
            "id": "fund_manager",
            "name": "Fund Manager",
            "role": "AI Fund Manager & Capital Allocator",
            "state": "briefing" if len(recommendations) > 0 else "monitoring",
            "coin_symbol": latest_coin,
            "headline": f"Total Aset Rp {total_asset:,.0f} ({global_pnl_pct:+.2f}%) | Daily PnL {safety['daily_realized_pnl_pct']:+.2f}% | {total_lessons_learned} memori DB",
        }),
        merge_agent({
            "id": "mixa_strategist",
            "name": "MIXA Strategist",
            "role": "Chief Market Strategist (Multi-AI)",
            "state": "executing" if (buy_signals or sell_signals) else "monitoring",
            "coin_symbol": latest_coin,
            "headline": latest_insight,
        }),
        merge_agent({
            "id": "execution_trader",
            "name": "Execution Trader",
            "role": "Technical & Indodax Desk",
            "state": "executing" if (buy_signals or sell_signals) else "monitoring",
            "coin_symbol": buy_signals[0] if buy_signals else (sell_signals[0] if sell_signals else latest_coin),
            "headline": f"{len(active_states)} koin aktif ({len(coin_specialists)} spesialis) | BUY: {len(buy_signals)}, SELL: {len(sell_signals)}",
        }),
        merge_agent({
            "id": "risk_officer",
            "name": "Risk Officer",
            "role": "Whale Radar & Drawdown Guard",
            "state": "alert" if (safety["circuit_breaker_triggered"] or cooldown_count > 0 or global_pnl_pct <= -1.5) else "monitoring",
            "coin_symbol": latest_coin,
            "headline": f"Cooldown: {cooldown_count} koin | Batas Rugi -{autonomy_cfg['daily_max_loss_pct']:.1f}% | Target Profit +{autonomy_cfg['daily_profit_target_pct']:.1f}%{' (LOCKED)' if safety['daily_profit_locked'] else ''} | Whale Radar: {sum(1 for s in active_states if s.use_whale_radar)}/{len(active_states)}",
        }),
        merge_agent({
            "id": "news_scout",
            "name": "News Scout",
            "role": "AI News Sentiment & Auto-Screener",
            "state": "monitoring",
            "coin_symbol": latest_coin,
            "headline": f"Auto-Screener: {'AKTIF' if auto_screener else 'MANUAL'} | Menunggu analisis berita AI",
        }),
        merge_agent({
            "id": "quant_researcher",
            "name": "Quant Researcher",
            "role": "AI Backtest & Autotune 4J",
            "state": "monitoring",
            "coin_symbol": latest_coin,
            "headline": f"Autotune aktif pada {sum(1 for s in active_states if s.use_autotune)}/{len(active_states)} koin | WR Portofolio {portfolio_ctx['portfolio_win_rate']:.1f}%",
        }),
        merge_agent({
            "id": "ops_engineer",
            "name": "Ops Engineer",
            "role": "Indodax Bridge & Server Telemetry",
            "state": "alert" if (cpu_pct > 85 or ram_pct > 85) else "monitoring",
            "coin_symbol": "-",
            "headline": f"Server CPU {cpu_pct}% | RAM {ram_pct}% | Notifikasi terbaru: {len(notifs)}",
        }),
    ]

    fm_cyc = cycle_map.get("fund_manager")
    latest_meeting = None
    ai_war_recs = []
    fm_det = {}
    if fm_cyc and fm_cyc.details_json:
        try:
            parsed_fm = json.loads(fm_cyc.details_json)
            if isinstance(parsed_fm, dict):
                fm_det = parsed_fm
                if isinstance(fm_det.get("latest_meeting"), dict):
                    latest_meeting = fm_det["latest_meeting"]
                if isinstance(fm_det.get("war_room_recommendations"), list):
                    ai_war_recs = fm_det["war_room_recommendations"]
        except Exception:
            fm_det = {}

    if fm_cyc:
        fm_hl_lower = str(fm_cyc.headline or "").lower()
        meeting_idr = fm_det.get("meeting_idr_free")
        meeting_held = fm_det.get("meeting_held_coins")
        latest_trade_row = (
            db.query(TradeHistory)
            .filter_by(user_id=user_id)
            .order_by(TradeHistory.timestamp.desc(), TradeHistory.id.desc())
            .first()
        )
        newer_trade = bool(
            latest_trade_row
            and latest_trade_row.timestamp
            and fm_cyc.updated_at
            and latest_trade_row.timestamp > fm_cyc.updated_at
        )
        fm_is_stale = bool(
            (meeting_idr is not None and abs(float(live_bal["idr_free"] or 0.0) - float(meeting_idr)) >= 10000.0)
            or (isinstance(meeting_held, list) and set(meeting_held) != set(held_coins))
            or ("di bawah minimum order" in fm_hl_lower and float(live_bal["idr_free"] or 0.0) >= 10500.0)
            or newer_trade
        )
        if fm_is_stale:
            held_label = ", ".join(held_coins) if held_coins else "Tidak ada"
            live_fm_headline = (
                f"Saldo Bebas Rp {live_bal['idr_free']:,.0f} | Total Aset Rp {total_asset:,.0f} ({global_pnl_pct:+.2f}%) | "
                f"Holding Aktif ({len(held_coins)}): {held_label} | Daily PnL {safety['daily_realized_pnl_pct']:+.2f}% — siap evaluasi siklus berikutnya."
            )
            agents[0]["headline"] = live_fm_headline
            agents[0]["action"] = "MONITORING"
            fm_cyc.headline = live_fm_headline
            fm_cyc.action = "MONITORING"
            fm_det["meeting_idr_free"] = round(float(live_bal["idr_free"] or 0.0), 2)
            fm_det["meeting_held_coins"] = list(held_coins)
            fm_cyc.details_json = json.dumps(fm_det, ensure_ascii=False)
            fm_cyc.updated_at = get_wib_time()
            cycle_sync_dirty = True

    if cycle_sync_dirty:
        try:
            db.commit()
        except Exception:
            db.rollback()

    merged_recs = []
    seen_rec_keys = set()
    dismiss_cutoff = get_wib_time() - timedelta(hours=12)
    recent_dismissed_rows = (
        db.query(OfficeDecisionLog)
        .filter(
            OfficeDecisionLog.user_id == user_id,
            OfficeDecisionLog.status == "dismissed",
            OfficeDecisionLog.timestamp >= dismiss_cutoff,
        )
        .all()
    )
    dismissed_rec_keys = {
        (_normalize_office_symbol(d.symbol), d.action_type)
        for d in recent_dismissed_rows
    }

    for rec in ai_war_recs + recommendations:
        if not isinstance(rec, dict):
            continue
        norm_rec_sym = _normalize_office_symbol(rec.get("symbol"))
        rec_copy = dict(rec)
        rec_copy["symbol"] = norm_rec_sym
        r_key = (norm_rec_sym, rec_copy.get("action_type"))
        if r_key in seen_rec_keys or r_key in dismissed_rec_keys:
            continue
        seen_rec_keys.add(r_key)
        merged_recs.append(rec_copy)

    onchain_macro = get_macro_onchain_snapshot(cached_only=True)
    if not onchain_macro.get("fetched_at"):
        ns_cyc = cycle_map.get("news_scout")
        if ns_cyc and ns_cyc.details_json:
            try:
                ns_det = json.loads(ns_cyc.details_json)
                if isinstance(ns_det, dict) and isinstance(ns_det.get("macro_onchain"), dict):
                    onchain_macro = ns_det["macro_onchain"]
            except Exception:
                pass

    open_orders_res = _fetch_user_open_orders(db, user_id, force_refresh=False, cache_ttl_sec=20.0)

    return {
        "timestamp": get_wib_time().isoformat(),
        "mood": mood,
        "total_asset_idr": round(total_asset, 0),
        "idr_balance_free": round(live_bal["idr_free"], 0),
        "idr_balance_used": round(live_bal["idr_used"], 0),
        "idr_balance_total": round(live_bal["idr_total"], 0),
        "crypto_value_idr": round(live_bal["crypto_value_idr"], 0),
        "balance_source": live_bal["source"],
        "balance_synced_at": live_bal["synced_at"],
        "open_orders": open_orders_res.get("orders", []),
        "open_orders_count": len(open_orders_res.get("orders", [])),
        "initial_balance": round(initial_balance, 0),
        "global_pnl_pct": round(global_pnl_pct, 2),
        "active_coins_count": len(active_states),
        "cooldown_count": cooldown_count,
        "coins": coin_summaries,
        "agents": agents,
        "coin_specialists": coin_specialists,
        "latest_meeting": latest_meeting,
        "onchain_macro": onchain_macro,
        "btc_regime": btc_regime,
        "recent_memories": [
            {
                "id": m.id,
                "symbol": m.symbol,
                "agent_role": m.agent_role,
                "memory_type": m.memory_type,
                "outcome": m.outcome,
                "pnl_pct": m.pnl_pct,
                "strategy": m.strategy,
                "lesson": m.lesson,
                "timestamp": m.timestamp.isoformat() if m.timestamp else None,
            }
            for m in memory_rows
        ],
        "safety_status": {
            "ai_autonomous_enabled": autonomy_cfg["ai_autonomous_enabled"],
            "ai_portfolio_manager_enabled": autonomy_cfg["ai_portfolio_manager_enabled"],
            "daily_realized_pnl_pct": safety["daily_realized_pnl_pct"],
            "daily_max_loss_pct": autonomy_cfg["daily_max_loss_pct"],
            "daily_profit_target_pct": autonomy_cfg["daily_profit_target_pct"],
            "daily_profit_lock_enabled": autonomy_cfg["daily_profit_lock_enabled"],
            "daily_profit_locked": safety["daily_profit_locked"],
            "ai_min_confidence": autonomy_cfg["ai_min_confidence"],
            "circuit_breaker_triggered": safety["circuit_breaker_triggered"],
            "open_positions_count": safety["open_positions_count"],
            "max_open_positions": max_open_coins,
            "total_lessons_learned": total_lessons_learned,
            "portfolio_win_rate": portfolio_ctx["portfolio_win_rate"],
            "btc_regime": btc_regime,
        },
        "recommendations": merged_recs[:5],
        "notifications": [
            {"id": n.id, "message": n.message, "type": n.type, "timestamp": n.timestamp.isoformat() if n.timestamp else None}
            for n in notifs
        ],
        "recent_decisions": [
            {
                "id": d.id,
                "symbol": d.symbol,
                "role": d.role,
                "action_type": d.action_type,
                "summary": d.summary,
                "status": d.status,
                "timestamp": d.timestamp.isoformat() if d.timestamp else None,
            }
            for d in recent_decisions_rows
        ],
    }


@app.get("/api/office/briefing")
def get_office_briefing(user_id: str = Depends(verify_token)):
    db = Session()
    try:
        return _build_office_snapshot(db, user_id)
    finally:
        db.close()


@app.get("/api/office/onchain")
def get_office_onchain(
    symbol: Optional[str] = Query(default=None),
    refresh: bool = Query(default=False),
    user_id: str = Depends(verify_token),
):
    macro = get_macro_onchain_snapshot(force_refresh=refresh)
    coin_sig = get_coin_onchain_signal(symbol, ttl_sec=0 if refresh else 600) if symbol else None
    return {"macro": macro, "coin": coin_sig}


@app.get("/api/office/memories")
def get_office_memories(symbol: Optional[str] = Query(default=None), user_id: str = Depends(verify_token)):
    db = Session()
    try:
        query = db.query(AgentMemory).filter_by(user_id=user_id)
        if symbol:
            query = query.filter_by(symbol=symbol)
        rows = query.order_by(AgentMemory.timestamp.desc()).limit(30).all()
        return {
            "memories": [
                {
                    "id": m.id,
                    "symbol": m.symbol,
                    "agent_role": m.agent_role,
                    "memory_type": m.memory_type,
                    "outcome": m.outcome,
                    "pnl_pct": m.pnl_pct,
                    "strategy": m.strategy,
                    "lesson": m.lesson,
                    "timestamp": m.timestamp.isoformat() if m.timestamp else None,
                }
                for m in rows
            ]
        }
    finally:
        db.close()


class OfficeAskRequest(BaseModel):
    role: str = "Chief Market Strategist"
    question: str
    symbol: Optional[str] = None


@app.post("/api/office/ask")
def ask_office_agent(req: OfficeAskRequest, user_id: str = Depends(verify_token)):
    db = Session()
    try:
        snapshot = _build_office_snapshot(db, user_id)
        ai_cfg = load_user_ai_config(db, user_id)
        learning_ctx = build_db_learning_context(db, user_id, req.symbol or "PORTFOLIO")

        onchain_block = format_onchain_for_prompt(
            req.symbol or "BTC/IDR",
            get_macro_onchain_snapshot(),
            get_coin_onchain_signal(req.symbol) if req.symbol else None,
        )

        lines = [
            f"Mood Kantor: {snapshot['mood'].upper()}",
            f"Total Aset: Rp {snapshot['total_asset_idr']:,.0f} (Global PnL: {snapshot['global_pnl_pct']:+.2f}%)",
            f"Koin Aktif ({snapshot['active_coins_count']}): " + ", ".join(
                f"{c['symbol']} Rp {c['price']:,.0f} [{c['signal']}, PnL {c['pnl_pct']:+.2f}%]"
                for c in snapshot["coins"][:6]
            ),
            onchain_block,
            learning_ctx["prompt_block"],
        ]
        if req.symbol:
            lines.append(f"Fokus Koin Diminta: {req.symbol}")

        ai = MixaAI()
        consensus = ai.get_office_consensus(
            "\n".join(lines),
            req.question,
            req.role,
            model_name=ai_cfg["model"],
            ai_config=ai_cfg,
        )
        return {"role": req.role, "question": req.question, "consensus": consensus}
    finally:
        db.close()


def _normalize_office_symbol(raw: Optional[str]) -> str:
    """Menormalisasi simbol dari War Room agar PORTFOLIO tidak berubah menjadi PORTFOLIO/IDR."""
    val = (raw or "").strip().upper().replace("_", "/")
    if not val or val in ("PORTFOLIO", "PORTFOLIO/IDR", "ALL", "-"):
        return "PORTFOLIO"
    if "/" not in val:
        val = f"{val}/IDR"
    return val


def _remove_resolved_war_room_rec(
    db,
    user_id: str,
    norm_symbol: str,
    action_type: str,
    rec_id: Optional[str] = None,
):
    """Menghapus usulan War Room yang sudah disetujui/diabaikan agar tidak muncul ulang."""
    fm_cyc = db.query(AgentCycleState).filter_by(user_id=user_id, agent_id="fund_manager").first()
    if not fm_cyc or not fm_cyc.details_json:
        return
    try:
        fm_det = json.loads(fm_cyc.details_json)
    except Exception:
        return
    if not isinstance(fm_det, dict) or not isinstance(fm_det.get("war_room_recommendations"), list):
        return

    filtered = []
    changed = False
    for item in fm_det["war_room_recommendations"]:
        if not isinstance(item, dict):
            continue
        item_sym = _normalize_office_symbol(item.get("symbol"))
        item_act = str(item.get("action_type") or "").strip()
        same_id = bool(rec_id and item.get("id") == rec_id)
        same_pair = item_sym == norm_symbol and item_act == action_type
        if same_id or same_pair:
            changed = True
            continue
        filtered.append(item)

    if changed:
        fm_det["war_room_recommendations"] = filtered
        fm_cyc.details_json = json.dumps(fm_det, ensure_ascii=False)


class OfficeDecisionRequest(BaseModel):
    symbol: str
    action_type: str
    role: str = "Risk Officer"
    summary: str = ""
    approve: bool = True
    params: Optional[dict] = None
    rec_id: Optional[str] = None


@app.post("/api/office/decision")
def resolve_office_decision(req: OfficeDecisionRequest, user_id: str = Depends(verify_token)):
    db = Session()
    try:
        params = req.params or {}
        norm_symbol = _normalize_office_symbol(req.symbol)
        applied_message = "Usulan diabaikan oleh Fund Manager."

        if req.approve:
            state = (
                None
                if norm_symbol == "PORTFOLIO"
                else db.query(BotState).filter_by(user_id=user_id, symbol=norm_symbol).first()
            )

            if req.action_type == "add_coin":
                if norm_symbol == "PORTFOLIO":
                    raise HTTPException(status_code=400, detail="Simbol PORTFOLIO tidak dapat ditambahkan sebagai koin trading.")
                if not state:
                    state = BotState(user_id=user_id, symbol=norm_symbol, is_active=1, signal="HOLD", mode="AUTO")
                    db.add(state)
                else:
                    state.is_active = 1
                if params.get("strategy") in VALID_STRATEGIES:
                    state.strategy = params["strategy"]
                if "take_profit_pct" in params:
                    state.take_profit_pct = max(1.8, min(8.0, float(params["take_profit_pct"])))
                if "stop_loss_pct" in params:
                    state.stop_loss_pct = max(1.8, min(6.0, float(params["stop_loss_pct"])))
                if "buy_amount" in params:
                    state.buy_amount = max(10500.0, float(params["buy_amount"]))
                applied_message = f"Koin {norm_symbol} ditambahkan/diaktifkan dengan strategi {state.strategy}."
            elif state is not None:
                if req.action_type == "enable_trailing_stop":
                    state.use_trailing_stop = 1
                    state.trailing_stop_pct = float(params.get("trailing_stop_pct", 2.0))
                    applied_message = f"Trailing Stop {state.trailing_stop_pct}% diaktifkan pada {norm_symbol}."
                elif req.action_type == "enable_whale_radar":
                    state.use_whale_radar = 1
                    applied_message = f"Whale Radar diaktifkan pada {norm_symbol}."
                elif req.action_type == "enable_dca":
                    state.use_dca = 1
                    state.dca_max_orders = int(params.get("dca_max_orders", 3))
                    state.dca_step_pct = float(params.get("dca_step_pct", 3.0))
                    applied_message = f"DCA (max {state.dca_max_orders} order, step {state.dca_step_pct}%) diaktifkan pada {norm_symbol}."
                elif req.action_type == "enable_autotune":
                    state.use_autotune = 1
                    applied_message = f"Autopilot 4 Jam diaktifkan pada {norm_symbol}."
                elif req.action_type == "toggle_bot_active":
                    state.is_active = 0 if state.is_active == 1 else 1
                    applied_message = f"Status bot {norm_symbol} diubah menjadi {'AKTIF' if state.is_active == 1 else 'NONAKTIF'}."
                elif req.action_type == "deactivate_coin":
                    if (state.entry_price or 0.0) > 0:
                        raise HTTPException(status_code=400, detail=f"{norm_symbol} sedang memegang posisi terbuka dan tidak boleh dinonaktifkan.")
                    state.is_active = 0
                    applied_message = f"Koin {norm_symbol} dinonaktifkan sementara."
                elif req.action_type == "delete_coin":
                    if (state.entry_price or 0.0) > 0:
                        raise HTTPException(status_code=400, detail=f"{norm_symbol} sedang memegang posisi terbuka dan tidak boleh dihapus.")
                    db.delete(state)
                    applied_message = f"Koin {norm_symbol} dihapus dari portofolio."
                elif req.action_type in ("adjust_tp_sl", "apply_ai_config"):
                    has_pos = (state.entry_price or 0.0) > 0
                    if not has_pos:
                        if params.get("strategy") in VALID_STRATEGIES:
                            state.strategy = params["strategy"]
                        if "take_profit_pct" in params:
                            state.take_profit_pct = max(1.8, min(8.0, float(params["take_profit_pct"])))
                        if "stop_loss_pct" in params:
                            state.stop_loss_pct = max(1.8, min(6.0, float(params["stop_loss_pct"])))
                        if "buy_amount" in params:
                            state.buy_amount = max(15000.0, float(params["buy_amount"]))
                        if "use_dca" in params:
                            state.use_dca = 1 if params["use_dca"] else 0
                        if "use_macro_trend" in params:
                            state.use_macro_trend = 1 if params["use_macro_trend"] else 0
                        if "use_autotune" in params:
                            state.use_autotune = 1 if params["use_autotune"] else 0
                    if params.get("use_trailing_stop"):
                        state.use_trailing_stop = 1
                        if "trailing_stop_pct" in params:
                            state.trailing_stop_pct = float(params["trailing_stop_pct"])
                    if params.get("use_whale_radar"):
                        state.use_whale_radar = 1
                    applied_message = f"Konfigurasi AI untuk {norm_symbol} diterapkan ({state.strategy}, TP {state.take_profit_pct}% / SL {state.stop_loss_pct}%)."
                else:
                    applied_message = ""
            else:
                if req.action_type == "delete_coin":
                    applied_message = f"Koin {norm_symbol} sudah tidak ada di portofolio; usulan dibersihkan."
                elif req.action_type == "deactivate_coin":
                    applied_message = f"Koin {norm_symbol} tidak aktif di Bot Management; usulan dibersihkan."
                else:
                    applied_message = ""

            if not applied_message:
                directive_text = (req.summary or "").strip() or f"Aksi {req.action_type}"
                db.add(AgentMemory(
                    user_id=user_id,
                    symbol=norm_symbol,
                    agent_role=req.role,
                    memory_type="decision_outcome",
                    outcome="APPROVED",
                    lesson=f"[Arahan Disetujui - {req.role}] {directive_text[:280]}",
                ))
                applied_message = f"Arahan {req.role} untuk {norm_symbol} disetujui dan diteruskan ke tim agen AI."

            db.add(Notification(
                user_id=user_id,
                message=f"[3D Office - {req.role}] {applied_message}",
                type="success",
            ))

        _remove_resolved_war_room_rec(db, user_id, norm_symbol, req.action_type, rec_id=req.rec_id)
        db.add(OfficeDecisionLog(
            user_id=user_id,
            symbol=norm_symbol,
            role=req.role,
            action_type=req.action_type,
            summary=req.summary or applied_message,
            status="approved" if req.approve else "dismissed",
        ))
        db.commit()

        return {
            "status": "approved" if req.approve else "dismissed",
            "message": applied_message,
            "snapshot": _build_office_snapshot(db, user_id),
        }
    finally:
        db.close()


@app.post("/api/office/curate")
def trigger_ai_internal_curation(user_id: str = Depends(verify_token)):
    """Memicu riset pasar & rapat internal tim AI untuk kurasi Bot Management & Usulan War Room."""
    db = Session()
    try:
        dry_run = os.getenv("DRY_RUN", "True").lower() in ("true", "1", "t")
        api_conf = db.query(AppConfig).filter_by(user_id=user_id, key="INDODAX_API_KEY").first()
        sec_conf = db.query(AppConfig).filter_by(user_id=user_id, key="INDODAX_SECRET_KEY").first()
        max_c_conf = db.query(AppConfig).filter_by(user_id=user_id, key="MAX_ACTIVE_COINS").first()
        max_coins = int(max_c_conf.value) if max_c_conf and max_c_conf.value else 5

        has_keys = bool(api_conf and sec_conf and api_conf.value and sec_conf.value)
        executor = IndodaxHandler(
            api_key=api_conf.value if has_keys else "",
            secret_key=sec_conf.value if has_keys else "",
            dry_run=dry_run if has_keys else True,
        )

        top_volume = fetch_trending_tickers(executor)
        try:
            latest_news = NewsScraper().fetch_latest_news(limit=5)
        except Exception:
            latest_news = []

        ai_cfg = load_user_ai_config(db, user_id)
        autonomy_cfg = load_user_autonomy_config(db, user_id)
        mixa = MixaAI()

        report = run_ai_internal_meeting_and_curate(
            mixa=mixa,
            db_session=db,
            user_id=user_id,
            indodax_executor=executor,
            top_volume=top_volume,
            max_active_coins=max_coins,
            news_list=latest_news,
            ai_config=ai_cfg,
            autonomy_cfg=autonomy_cfg,
        )
        return {
            "report": report,
            "snapshot": _build_office_snapshot(db, user_id),
        }
    finally:
        db.close()


class CancelOrderRequest(BaseModel):
    order_id: str
    symbol: str
    side: str


@app.get("/api/orders/open")
def get_open_orders_api(refresh: bool = False, user_id: str = Depends(verify_token)):
    db = Session()
    try:
        res = _fetch_user_open_orders(db, user_id, force_refresh=refresh)
        return {
            "status": "ok" if res["ok"] else "error",
            "orders": res["orders"],
            "count": len(res["orders"]),
            "fetched_at": res["fetched_at"],
            "error": res["error"],
        }
    finally:
        db.close()


@app.post("/api/orders/cancel")
def cancel_open_order_api(req: CancelOrderRequest, user_id: str = Depends(verify_token)):
    db = Session()
    try:
        api_conf = db.query(AppConfig).filter_by(user_id=user_id, key="INDODAX_API_KEY").first()
        sec_conf = db.query(AppConfig).filter_by(user_id=user_id, key="INDODAX_SECRET_KEY").first()
        if not api_conf or not sec_conf or not (api_conf.value or "").strip() or not (sec_conf.value or "").strip():
            raise HTTPException(status_code=400, detail="API Key Indodax belum diatur.")

        executor = IndodaxHandler(
            api_key=api_conf.value.strip(),
            secret_key=sec_conf.value.strip(),
            dry_run=False,
        )
        res = executor.cancel_order_by_id(req.order_id, req.symbol, req.side)
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=f"Gagal membatalkan order: {res.get('error')}")

        with _API_BALANCE_LOCK:
            _API_BALANCE_CACHE.pop(user_id, None)
        states = db.query(BotState).filter_by(user_id=user_id).all()
        live_bal = _resolve_user_live_balance(db, user_id, states, force_refresh=True)
        updated = executor.get_open_orders(force_refresh=True)

        msg = f"Order {req.side.upper()} {req.symbol} (#{req.order_id}) berhasil dibatalkan manual."
        db.add(
            OfficeDecisionLog(
                user_id=user_id,
                symbol=req.symbol,
                role="Execution Desk",
                action_type="manual_cancel_order",
                summary=msg,
                status="executed",
            )
        )
        db.add(Notification(user_id=user_id, message=msg, type="info"))
        db.commit()

        return {
            "status": "ok",
            "message": msg,
            "orders": updated.get("orders", []),
            "balance": live_bal,
        }
    finally:
        db.close()


@app.post("/api/balance/sync")
def sync_indodax_balance(user_id: str = Depends(verify_token)):
    db = Session()
    try:
        states = db.query(BotState).filter_by(user_id=user_id).all()
        live_bal = _resolve_user_live_balance(db, user_id, states, force_refresh=True)
        healed_entries = _reconcile_user_states_entry_prices(db, user_id, states, live_bal, force_trade_sync=True)
        return {
            "status": "ok" if live_bal["source"] == "indodax_live" else "fallback",
            "idr_free": live_bal["idr_free"],
            "idr_used": live_bal["idr_used"],
            "idr_total": live_bal["idr_total"],
            "crypto_value_idr": live_bal["crypto_value_idr"],
            "total_asset_idr": live_bal["total_asset_idr"],
            "source": live_bal["source"],
            "synced_at": live_bal["synced_at"],
            "healed_entries": healed_entries,
            "error": live_bal["error"],
        }
    finally:
        db.close()


@app.get("/api/office/stream")
async def stream_office_events(token: str = Query(...)):
    user_id = _verify_raw_token(token)

    async def event_generator():
        while True:
            db = Session()
            try:
                snapshot = _build_office_snapshot(db, user_id)
                yield f"data: {json.dumps(snapshot)}\n\n"
            except Exception as e:
                yield f"data: {json.dumps({'error': str(e)})}\n\n"
            finally:
                db.close()
            await asyncio.sleep(4)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
