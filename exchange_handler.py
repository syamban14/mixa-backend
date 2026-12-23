import ccxt
import pandas as pd
import logging
import requests
import time
import threading
import hashlib
import hmac
import math
import os
import re
import datetime
from contextlib import contextmanager
from urllib.parse import urlencode

try:
    import fcntl
except ImportError:
    fcntl = None

_KEY_LOCKS_GUARD = threading.Lock()
_KEY_LOCKS = {}
_LAST_NONCES = {}
_BALANCE_CACHE = {}
_OPEN_ORDERS_CACHE = {}
_TRADE_HISTORY_CACHE = {}
_TICKERS_CACHE = {"ts": 0.0, "prices": {}}
_TICKERS_LOCK = threading.Lock()

INDODAX_MAKER_FEE_PCT = 0.22
INDODAX_TAKER_FEE_PCT = 0.35
_BTC_REGIME_CACHE = {"ts": 0.0, "data": None}
_BTC_REGIME_LOCK = threading.Lock()
_PAIRS_META_CACHE = {"ts": 0.0, "meta": {}}
_PAIRS_META_LOCK = threading.Lock()


def get_indodax_pair_meta(symbol: str, cache_ttl_sec: float = 3600.0) -> dict:
    """Mengambil metadata tick size (price_precision) resmi Indodax dari /api/pairs (cache 1 jam)."""
    sym_key = (symbol or "").strip().upper()
    now = time.time()
    with _PAIRS_META_LOCK:
        cached = _PAIRS_META_CACHE.get("meta") or {}
        if cached and (now - float(_PAIRS_META_CACHE.get("ts") or 0.0) < cache_ttl_sec):
            return dict(cached.get(sym_key) or {})

    try:
        resp = requests.get("https://indodax.com/api/pairs", timeout=8)
        resp.raise_for_status()
        pairs = resp.json() or []
        meta_map = {}
        for row in pairs:
            if not isinstance(row, dict):
                continue
            ticker_id = str(row.get("ticker_id") or "").lower()
            raw_sym = str(row.get("symbol") or "").upper()
            if ticker_id.endswith("_idr"):
                norm_sym = f"{ticker_id[:-4].upper()}/IDR"
            elif raw_sym.endswith("IDR") and len(raw_sym) > 3:
                norm_sym = f"{raw_sym[:-3]}/IDR"
            else:
                continue
            try:
                p_prec = float(row.get("price_precision") or 0.0)
            except (TypeError, ValueError):
                p_prec = 0.0
            try:
                p_round = int(row.get("price_round") or 0)
            except (TypeError, ValueError):
                p_round = 0
            try:
                min_base = float(row.get("trade_min_base_currency") or 0.0)
            except (TypeError, ValueError):
                min_base = 0.0
            meta_map[norm_sym] = {
                "id": str(row.get("id") or ticker_id.replace("_", "")),
                "ticker_id": ticker_id,
                "price_precision": p_prec,
                "price_round": p_round,
                "trade_min_base_currency": min_base,
                "is_maintenance": bool(int(row.get("is_maintenance") or 0) == 1),
                "is_suspended": bool(int(row.get("is_market_suspended") or 0) == 1),
            }
        if meta_map:
            with _PAIRS_META_LOCK:
                _PAIRS_META_CACHE["ts"] = time.time()
                _PAIRS_META_CACHE["meta"] = meta_map
            return dict(meta_map.get(sym_key) or {})
    except Exception as e:
        logging.debug(f"Skip /api/pairs Indodax: {e}")

    with _PAIRS_META_LOCK:
        return dict((_PAIRS_META_CACHE.get("meta") or {}).get(sym_key) or {})


def is_pair_in_maintenance(symbol: str, cache_ttl_sec: float = 120.0) -> dict:
    """Mengecek status maintenance / suspend resmi pair Indodax (menggunakan cache /api/pairs)."""
    meta = get_indodax_pair_meta(symbol, cache_ttl_sec=cache_ttl_sec)
    if not meta:
        return {"is_maintenance": False, "is_suspended": False}
    return {
        "is_maintenance": bool(meta.get("is_maintenance", False)),
        "is_suspended": bool(meta.get("is_suspended", False)),
    }


def format_indodax_price(symbol: str, price: float, side: str = "buy", urgent: bool = False) -> tuple:
    """Membulatkan & memformat harga sesuai kelipatan price_precision resmi Indodax per pair."""
    raw_p = float(price or 0.0)
    if raw_p <= 0.0:
        return (0.0, "0")

    meta = get_indodax_pair_meta(symbol)
    tick = float(meta.get("price_precision") or 0.0)
    if tick <= 0.0:
        if raw_p >= 10_000_000.0:
            tick = 1000.0
        elif raw_p >= 100.0:
            tick = 1.0
        else:
            tick = 1e-6

    use_floor = (str(side).lower() == "buy") or bool(urgent)
    if tick >= 1.0:
        ratio = raw_p / tick
        steps = math.floor(ratio + 1e-9) if use_floor else math.ceil(ratio - 1e-9)
        aligned = max(tick, steps * tick)
        aligned_int = int(round(aligned))
        return (float(aligned_int), str(aligned_int))

    ratio = raw_p / tick
    steps = math.floor(ratio + 1e-9) if use_floor else math.ceil(ratio - 1e-9)
    aligned = max(tick, steps * tick)
    decimals = min(8, max(0, int(meta.get("price_round") or round(-math.log10(tick)))))
    aligned_rounded = round(aligned, decimals)
    price_str = f"{aligned_rounded:.{decimals}f}".rstrip("0").rstrip(".") or "0"
    return (aligned_rounded, price_str)


def compute_net_realized_pnl_pct(
    entry_price: float,
    exit_price: float,
    buy_fee_pct: float = INDODAX_TAKER_FEE_PCT,
    sell_fee_pct: float = INDODAX_TAKER_FEE_PCT,
) -> dict:
    """Hitung Gross & Net-of-Fee Realized PnL (%) setelah biaya Maker/Taker Indodax."""
    ep = float(entry_price or 0.0)
    xp = float(exit_price or 0.0)
    b_fee = max(0.0, float(buy_fee_pct or 0.0))
    s_fee = max(0.0, float(sell_fee_pct or 0.0))
    if ep <= 0 or xp <= 0:
        return {"gross_pnl_pct": 0.0, "net_pnl_pct": 0.0, "fee_pct": round(b_fee + s_fee, 3)}
    gross = ((xp - ep) / ep) * 100.0
    eff_buy = ep * (1.0 + b_fee / 100.0)
    eff_sell = xp * (1.0 - s_fee / 100.0)
    net = ((eff_sell - eff_buy) / eff_buy) * 100.0
    return {
        "gross_pnl_pct": round(gross, 2),
        "net_pnl_pct": round(net, 2),
        "fee_pct": round(b_fee + s_fee, 2),
    }


def extract_indodax_fill_metadata(
    order: dict,
    side: str,
    base_coin: str,
    fallback_price: float,
    amount_idr: float = 0.0,
    amount_base: float = 0.0,
    order_mode: str = "maker",
) -> dict:
    """Ekstrak harga fill aktual, fee IDR, dan status terisi penuh/resting dari response order Indodax."""
    ret = (
        order.get("return")
        if isinstance(order, dict) and isinstance(order.get("return"), dict)
        else (order if isinstance(order, dict) else {})
    )
    base_l = (base_coin or "").lower()
    fee_idr = float(ret.get("fee") or 0.0)
    order_id = str(ret.get("order_id") or "")
    fee_pct = INDODAX_MAKER_FEE_PCT if "maker" in (order_mode or "") else INDODAX_TAKER_FEE_PCT

    if (side or "").lower() == "buy":
        receive_base = float(ret.get(f"receive_{base_l}") or 0.0)
        spend_rp = float(ret.get("spend_rp") or 0.0)
        remain_rp = float(ret.get("remain_rp") or 0.0) if "remain_rp" in ret else 0.0
        fallback_p = float(fallback_price or 0.0)
        if receive_base > 0 and spend_rp > 0:
            raw_fill = spend_rp / receive_base
            if fallback_p > 0 and (raw_fill > fallback_p * 1.5 or raw_fill < fallback_p * 0.5):
                actual_fill_price = fallback_p
            else:
                actual_fill_price = raw_fill
        else:
            actual_fill_price = fallback_p
        is_fully_filled = (remain_rp <= 1000.0) if ("remain_rp" in ret) else True
        filled_idr = spend_rp if "spend_rp" in ret else (float(amount_idr or 0.0) if is_fully_filled else 0.0)
        return {
            "actual_fill_price": round(actual_fill_price, 6),
            "receive_base": round(receive_base, 8),
            "spend_rp": round(spend_rp, 2),
            "filled_idr": round(filled_idr, 2),
            "fee_idr": fee_idr,
            "estimated_fee_pct": fee_pct,
            "is_fully_filled": is_fully_filled,
            "remain_rp": remain_rp,
            "order_id": order_id,
            "order_mode": order_mode,
        }

    receive_rp = float(ret.get("receive_rp") or 0.0)
    remain_key = f"remain_{base_l}"
    remain_base = float(ret.get(remain_key) or 0.0) if remain_key in ret else 0.0
    sold_base = float(ret.get(f"sold_{base_l}") or 0.0)
    if sold_base <= 0 and amount_base > 0 and remain_key in ret:
        sold_base = max(0.0, float(amount_base) - remain_base)
    actual_fill_price = ((receive_rp + fee_idr) / sold_base) if (receive_rp > 0 and sold_base > 0) else float(fallback_price or 0.0)
    is_fully_filled = (remain_base <= 1e-9) if (remain_key in ret) else True
    return {
        "actual_fill_price": round(actual_fill_price, 6),
        "fee_idr": fee_idr,
        "estimated_fee_pct": fee_pct,
        "is_fully_filled": is_fully_filled,
        "remain_base": remain_base,
        "order_id": order_id,
        "order_mode": order_mode,
    }


def get_btc_regime_status(
    indodax_executor=None,
    cache_ttl_sec: float = 180.0,
    force_refresh: bool = False,
) -> dict:
    """Deteksi regime BTC/IDR (1h/4h change & EMA20) dengan cache 3 menit untuk filter risiko altcoin."""
    now = time.time()
    if not force_refresh:
        with _BTC_REGIME_LOCK:
            cached = _BTC_REGIME_CACHE.get("data")
            if cached and (now - float(_BTC_REGIME_CACHE.get("ts") or 0.0) < cache_ttl_sec):
                return dict(cached)

    with _BTC_REGIME_LOCK:
        now = time.time()
        if not force_refresh:
            cached = _BTC_REGIME_CACHE.get("data")
            if cached and (now - float(_BTC_REGIME_CACHE.get("ts") or 0.0) < cache_ttl_sec):
                return dict(cached)

        try:
            executor = indodax_executor if indodax_executor is not None else IndodaxHandler("", "", dry_run=True)
            df = executor.fetch_hidden_ohlcv("BTCIDR", tf="15", limit=32)
            if df is not None and not df.empty and len(df) >= 20:
                live_c = float(df.iloc[-1]["close"])
                last_c = float(df.iloc[-2]["close"])
                c_1h = float(df.iloc[-6]["close"])
                c_4h = float(df.iloc[-18]["close"])
                ema20 = float(df["close"].iloc[:-1].ewm(span=20, adjust=False).mean().iloc[-1])

                chg_1h = ((last_c - c_1h) / c_1h * 100.0) if c_1h > 0 else 0.0
                chg_4h = ((last_c - c_4h) / c_4h * 100.0) if c_4h > 0 else 0.0
                ema_dist = ((last_c - ema20) / ema20 * 100.0) if ema20 > 0 else 0.0

                block_alt = False
                if chg_1h <= -1.5 or chg_4h <= -3.0 or (chg_1h <= -1.0 and ema_dist <= -1.5):
                    regime = "DUMP"
                    block_alt = True
                elif chg_1h <= -0.8 or chg_4h <= -1.8:
                    regime = "CAUTION"
                elif chg_1h >= 1.2 or chg_4h >= 2.5:
                    regime = "PUMP"
                else:
                    regime = "NORMAL"

                summary = (
                    f"BTC {regime} (Live Rp {live_c:,.0f} | Close 15m Rp {last_c:,.0f} | 1j {chg_1h:+.2f}% | 4j {chg_4h:+.2f}% | vs EMA20 {ema_dist:+.2f}%)"
                    + (" — Altcoin BUY ditahan" if block_alt else "")
                )
                result = {
                    "regime": regime,
                    "block_altcoin_buy": block_alt,
                    "btc_price": round(live_c, 0),
                    "btc_live_price": round(live_c, 0),
                    "btc_close_15m": round(last_c, 0),
                    "change_1h_pct": round(chg_1h, 2),
                    "change_4h_pct": round(chg_4h, 2),
                    "ema20_distance_pct": round(ema_dist, 2),
                    "summary": summary,
                    "fetched_at": time.time(),
                }
                _BTC_REGIME_CACHE["ts"] = time.time()
                _BTC_REGIME_CACHE["data"] = dict(result)
                return result
        except Exception as e:
            logging.warning(f"Gagal membaca BTC Regime Filter: {e}")

        stale = _BTC_REGIME_CACHE.get("data")
        if stale:
            return dict(stale)

    return {
        "regime": "UNKNOWN",
        "block_altcoin_buy": False,
        "btc_price": 0.0,
        "btc_live_price": 0.0,
        "btc_close_15m": 0.0,
        "change_1h_pct": 0.0,
        "change_4h_pct": 0.0,
        "ema20_distance_pct": 0.0,
        "summary": "BTC regime tidak tersedia (fail-open)",
        "fetched_at": 0.0,
    }


def _key_hash(api_key: str) -> str:
    return hashlib.sha256((api_key or "").encode("utf-8")).hexdigest()[:16]


def _get_thread_lock(api_key: str) -> threading.RLock:
    with _KEY_LOCKS_GUARD:
        lock = _KEY_LOCKS.get(api_key)
        if lock is None:
            lock = threading.RLock()
            _KEY_LOCKS[api_key] = lock
        return lock


@contextmanager
def _indodax_private_lock(api_key: str):
    """Sinkronisasi lock per API Key antar thread dan antar proses (main.py & api.py)."""
    tlock = _get_thread_lock(api_key or "")
    tlock.acquire()
    flock_fd = None
    try:
        if fcntl is not None and api_key:
            lock_path = f"/tmp/mixa_indodax_{_key_hash(api_key)}.lock"
            try:
                flock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
                fcntl.flock(flock_fd, fcntl.LOCK_EX)
            except Exception as lock_err:
                logging.debug(f"Skip file lock Indodax: {lock_err}")
                if flock_fd is not None:
                    try:
                        os.close(flock_fd)
                    except Exception:
                        pass
                    flock_fd = None
        yield
    finally:
        if flock_fd is not None:
            try:
                fcntl.flock(flock_fd, fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                os.close(flock_fd)
            except Exception:
                pass
        tlock.release()


def _next_monotonic_nonce(api_key: str) -> int:
    """Hasilkan nonce milidetik yang selalu naik ketat per API Key (lintas thread & proses)."""
    key = api_key or ""
    now_ms = int(time.time() * 1000)
    with _KEY_LOCKS_GUARD:
        last = _LAST_NONCES.get(key, 0)
        if key:
            nonce_path = f"/tmp/mixa_indodax_{_key_hash(key)}.nonce"
            try:
                if os.path.exists(nonce_path):
                    with open(nonce_path, "r", encoding="utf-8") as f:
                        disk_last = int((f.read() or "0").strip() or 0)
                    if disk_last > last:
                        last = disk_last
            except Exception:
                pass
        nxt = now_ms if now_ms > last else last + 1
        _LAST_NONCES[key] = nxt
        if key:
            nonce_path = f"/tmp/mixa_indodax_{_key_hash(key)}.nonce"
            try:
                with open(nonce_path, "w", encoding="utf-8") as f:
                    f.write(str(nxt))
            except Exception:
                pass
        return nxt


def invalidate_balance_cache(api_key: str):
    key = api_key or ""
    with _KEY_LOCKS_GUARD:
        _BALANCE_CACHE.pop(key, None)
        _OPEN_ORDERS_CACHE.pop(key, None)
        for cache_key in [k for k in _TRADE_HISTORY_CACHE if k[0] == key]:
            _TRADE_HISTORY_CACHE.pop(cache_key, None)


def compute_weighted_average_entry(
    prev_qty: float,
    prev_entry_price: float,
    added_qty: float,
    fill_price: float,
    added_cost_idr: float = 0.0,
) -> tuple:
    """
    Hitung harga beli rata-rata tertimbang (WAC) secara matematis aman hanya dari kuantitas yang BENAR-BENAR terisi.
    Menjamin harga rata-rata baru selalu berada di antara [min(prev, fill), max(prev, fill)] dan tidak pernah
    menggelembung akibat order DCA/Maker yang belum terisi atau saldo koin tidak bertambah.
    Returns: (new_avg_price, new_total_qty, new_total_cost_idr)
    """
    p_qty = max(0.0, float(prev_qty or 0.0))
    p_ep = max(0.0, float(prev_entry_price or 0.0))
    a_qty = max(0.0, float(added_qty or 0.0))
    f_price = max(0.0, float(fill_price or 0.0))
    a_cost_raw = max(0.0, float(added_cost_idr or 0.0))

    if a_qty <= 0.0:
        return (round(p_ep, 6), round(p_qty, 8), round(p_qty * p_ep, 2))

    if a_cost_raw > 0.0:
        implied_fill = a_cost_raw / a_qty
        if f_price > 0.0 and (implied_fill > f_price * 1.5 or implied_fill < f_price * 0.5):
            eff_add_price = f_price
            eff_add_cost = a_qty * f_price
        else:
            eff_add_price = implied_fill
            eff_add_cost = a_cost_raw
    else:
        eff_add_price = f_price
        eff_add_cost = a_qty * f_price

    if eff_add_price <= 0.0:
        return (round(p_ep, 6), round(p_qty, 8), round(p_qty * p_ep, 2))

    if p_qty <= 0.0 or p_ep <= 0.0:
        return (round(eff_add_price, 6), round(a_qty, 8), round(eff_add_cost, 2))

    new_qty = p_qty + a_qty
    new_cost = (p_qty * p_ep) + eff_add_cost
    new_avg = new_cost / new_qty
    return (round(new_avg, 6), round(new_qty, 8), round(new_cost, 2))


def compute_weighted_entry_from_trades(
    trades: list,
    current_coin_balance: float,
    base_coin: str,
    current_price: float = 0.0,
    dust_idr_threshold: float = 1000.0,
) -> dict:
    """
    Rekonstruksi harga beli rata-rata (Weighted Average Cost) posisi terbuka dari Indodax tradeHistory.
    - Hanya menghitung transaksi yang benar-benar tereksekusi (order batal/belum terisi tidak masuk).
    - Menggunakan Moving Weighted Average kronologis sehingga partial sell, multiple buys (DCA),
      dan round-trip historis sebelumnya (termasuk residual fee/dust < Rp 10.000 saat jual >=99%)
      tidak pernah mencemari atau menggelembungkan entry_price posisi aktif.
    """
    base_l = (base_coin or "").strip().lower()
    base_u = base_l.upper()
    cur_bal = max(0.0, float(current_coin_balance or 0.0))
    cur_p = max(0.0, float(current_price or 0.0))

    parsed = []
    for idx, t in enumerate(trades or []):
        if not isinstance(t, dict):
            continue
        side = str(t.get("side") or t.get("type") or "").strip().lower()
        if not side and "isBuyer" in t:
            side = "buy" if bool(t.get("isBuyer")) else "sell"
        if side not in ("buy", "sell"):
            continue
        raw_qty = None
        for qty_key in (base_l, base_u, "qty", "amount", "executedQty", "quantity"):
            cand = t.get(qty_key)
            if cand is not None and str(cand).strip() != "":
                raw_qty = cand
                break
        try:
            qty = float(raw_qty or 0.0)
            price = float(t.get("price") or 0.0)
        except (TypeError, ValueError):
            continue
        if qty <= 0.0 or price <= 0.0:
            continue

        raw_ts = (
            t.get("trade_time")
            or t.get("time")
            or t.get("timestamp")
            or t.get("transactTime")
            or t.get("date")
            or 0
        )
        try:
            ts_num = float(raw_ts or 0.0)
        except (TypeError, ValueError):
            ts_num = 0.0
        trade_time = (ts_num / 1000.0) if ts_num > 1e11 else ts_num

        raw_tid = None
        for tid_key in ("trade_id", "tradeId", "tid", "id"):
            cand = t.get(tid_key)
            if cand is not None and str(cand).strip() != "":
                raw_tid = cand
                break
        if raw_tid is None:
            raw_tid = idx
        try:
            tid_num = int(str(raw_tid))
        except (TypeError, ValueError):
            tid_num = idx

        raw_oid = None
        for oid_key in ("order_id", "orderId", "order"):
            cand = t.get(oid_key)
            if cand is not None and str(cand).strip() != "":
                raw_oid = cand
                break
        order_id = str(raw_oid) if raw_oid is not None else f"t_{tid_num}"
        parsed.append({
            "side": side,
            "qty": qty,
            "price": price,
            "trade_time": trade_time,
            "tid": tid_num,
            "order_id": order_id,
        })

    # Urutkan kronologis terlama -> terbaru secara deterministik
    parsed.sort(key=lambda r: (r["trade_time"], r["tid"]))

    open_qty = 0.0
    open_cost = 0.0
    avg_price = 0.0
    last_buy_time = 0.0
    open_buy_count = 0
    open_buy_orders = set()

    for tr in parsed:
        qty = tr["qty"]
        price = tr["price"]
        if tr["side"] == "buy":
            open_cost += qty * price
            open_qty += qty
            avg_price = (open_cost / open_qty) if open_qty > 0.0 else 0.0
            open_buy_count += 1
            open_buy_orders.add(tr["order_id"])
            if tr["trade_time"] > last_buy_time:
                last_buy_time = tr["trade_time"]
        else:
            if open_qty <= 0.0:
                continue
            prev_qty = open_qty
            sold = min(open_qty, qty)
            open_qty = max(0.0, open_qty - sold)
            ref_p = cur_p if cur_p > 0.0 else price
            rem_val = open_qty * ref_p
            sold_ratio = (sold / prev_qty) if prev_qty > 0.0 else 1.0
            # Reset jika posisi habis, tinggal dust (< Rp 1.000), atau >=99% terjual menyisakan residual fee < Rp 10.000
            if (
                open_qty <= 1e-10
                or (ref_p > 0.0 and rem_val < dust_idr_threshold)
                or (sold_ratio >= 0.99 and ref_p > 0.0 and rem_val < 10000.0)
            ):
                open_qty = 0.0
                open_cost = 0.0
                avg_price = 0.0
                open_buy_count = 0
                open_buy_orders.clear()
            else:
                open_cost = open_qty * avg_price

    if open_qty > 0.0 and avg_price > 0.0:
        eff_bal = cur_bal if cur_bal > 0.0 else open_qty
        return {
            "ok": True,
            "entry_price": round(avg_price, 6),
            "matched_qty": round(open_qty, 8),
            "total_idr_invested": round(eff_bal * avg_price, 2),
            "last_buy_time": float(last_buy_time),
            "buy_trades_count": int(open_buy_count),
            "dca_orders_est": max(0, len(open_buy_orders) - 1),
            "trades_checked": len(parsed),
            "source": "indodax_trade_history",
        }

    return {
        "ok": True,
        "entry_price": 0.0,
        "matched_qty": 0.0,
        "total_idr_invested": 0.0,
        "last_buy_time": 0.0,
        "buy_trades_count": 0,
        "dca_orders_est": 0,
        "trades_checked": len(parsed),
        "source": "indodax_trade_history",
    }


def _parse_rupiah_nominal(raw) -> float:
    """Parse string nominal Rupiah (mis. 'Rp 50,000', 'Rp 40.633', 'Rp 1.250.000,50') menjadi float IDR."""
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if val > 0.0 else 0.0
    if not isinstance(raw, str):
        return 0.0
    s = raw.strip()
    if not s:
        return 0.0
    # Hapus prefiks/sufiks Rupiah
    cleaned = re.sub(r"(?i)\b(?:rp\.?|idr)\b", "", s).strip()
    cleaned = cleaned.lstrip(".").strip()
    # Tolak jika masih mengandung huruf (mis. '0.0014 ETH') atau karakter negatif
    if not cleaned or re.search(r"[a-zA-Z-]", cleaned):
        return 0.0
    # Ambil hanya digit, koma, dan titik
    num_str = re.sub(r"[^0-9.,]", "", cleaned)
    if not num_str or not any(ch.isdigit() for ch in num_str):
        return 0.0

    has_dot = "." in num_str
    has_comma = "," in num_str
    try:
        if has_dot and has_comma:
            if num_str.rfind(".") > num_str.rfind(","):
                # Format EN: 1,250,000.50
                val = float(num_str.replace(",", ""))
            else:
                # Format ID: 1.250.000,50
                val = float(num_str.replace(".", "").replace(",", "."))
        elif has_comma:
            parts = num_str.split(",")
            if len(parts) > 2 or (
                len(parts) == 2
                and len(parts[1]) == 3
                and parts[0].isdigit()
                and parts[1].isdigit()
                and int(parts[0]) > 0
            ):
                val = float(num_str.replace(",", ""))
            else:
                val = float(num_str.replace(",", "."))
        elif has_dot:
            parts = num_str.split(".")
            if len(parts) > 2 or (
                len(parts) == 2
                and len(parts[1]) == 3
                and parts[0].isdigit()
                and parts[1].isdigit()
                and int(parts[0]) > 0
            ):
                val = float(num_str.replace(".", ""))
            else:
                val = float(num_str)
        else:
            val = float(num_str)
    except (TypeError, ValueError):
        return 0.0
    return val if val > 0.0 else 0.0


def compute_weighted_entry_from_db_trades(
    db_trades: list,
    current_price: float = 0.0,
) -> dict:
    """
    Tier 2 Fallback: Rekonstruksi harga beli rata-rata tertimbang (WAC) dari tabel lokal TradeHistory.
    Mengambil semua baris BUY (termasuk 'BUY (DCA ...)') SETELAH SELL terakhir secara kronologis,
    menyaring harga buy yang tidak valid/tercemar, dan menghitung harmonic/cost-weighted average price:
        WAC = sum(weight) / sum(weight / price)
    """
    cur_p = max(0.0, float(current_price or 0.0))
    rows = []
    for idx, row in enumerate(db_trades or []):
        if isinstance(row, dict):
            action = row.get("action")
            price = row.get("price")
            nominal = row.get("nominal")
            ts_raw = row.get("timestamp")
            row_id = row.get("id")
        else:
            action = getattr(row, "action", None)
            price = getattr(row, "price", None)
            nominal = getattr(row, "nominal", None)
            ts_raw = getattr(row, "timestamp", None)
            row_id = getattr(row, "id", None)

        ts_epoch = 0.0
        if isinstance(ts_raw, datetime.datetime):
            if ts_raw.tzinfo is not None:
                ts_epoch = max(0.0, ts_raw.timestamp())
            else:
                # TradeHistory.timestamp disimpan dalam WIB naive (UTC+7)
                ts_epoch = max(0.0, (ts_raw - datetime.datetime(1970, 1, 1)).total_seconds() - (7 * 3600))
        elif ts_raw is not None:
            try:
                ts_num = float(ts_raw)
                ts_epoch = (ts_num / 1000.0) if ts_num > 1e11 else max(0.0, ts_num)
            except (TypeError, ValueError):
                ts_epoch = 0.0

        try:
            id_num = int(row_id) if row_id is not None else idx
        except (TypeError, ValueError):
            id_num = idx

        rows.append({
            "action": str(action or "").strip().upper(),
            "price": price,
            "nominal": nominal,
            "ts": ts_epoch,
            "id": id_num,
            "idx": idx,
        })

    rows.sort(key=lambda r: (r["ts"], r["id"], r["idx"]))

    open_buys = []
    for r in rows:
        act = r["action"]
        if act.startswith("SELL"):
            open_buys.clear()
        elif act.startswith("BUY"):
            open_buys.append(r)

    total_weight = 0.0
    total_qty_equiv = 0.0
    valid_buy_count = 0
    last_buy_time = 0.0

    for b in open_buys:
        try:
            p = float(b["price"] or 0.0)
        except (TypeError, ValueError):
            continue
        if p <= 0.0:
            continue
        if cur_p > 0.0 and not (cur_p * 0.35 <= p <= cur_p * 2.0):
            continue
        w = _parse_rupiah_nominal(b["nominal"])
        if w <= 0.0:
            w = 1.0
        total_weight += w
        total_qty_equiv += (w / p)
        valid_buy_count += 1
        if b["ts"] > last_buy_time:
            last_buy_time = b["ts"]

    if valid_buy_count > 0 and total_weight > 0.0 and total_qty_equiv > 0.0:
        avg_price = total_weight / total_qty_equiv
        return {
            "ok": True,
            "entry_price": round(avg_price, 6),
            "buy_trades_count": int(valid_buy_count),
            "dca_orders_est": max(0, valid_buy_count - 1),
            "last_buy_time": float(last_buy_time),
            "trades_checked": len(rows),
            "source": "local_trade_history",
        }

    return {
        "ok": True,
        "entry_price": 0.0,
        "buy_trades_count": 0,
        "dca_orders_est": 0,
        "last_buy_time": 0.0,
        "trades_checked": len(rows),
        "source": "local_trade_history",
    }


def reconcile_position_entry_price(
    state,
    total_coin_bal: float,
    current_price: float,
    indodax_executor=None,
    force_trade_sync: bool = False,
    has_open_orders: bool = False,
    allow_clear_zero_balance: bool = False,
    anomaly_pct: float = 25.0,
    cache_ttl_sec: float = 60.0,
    local_trades: list = None,
) -> dict:
    """
    Sinkronisasi & self-healing 3-tier otomatis untuk entry_price / total_idr_invested pada BotState
    (tanpa mengubah skema DB):
      - Tier 1: Indodax Trade API v2 (/api/v2/myTrades)
      - Tier 2: Fallback tabel lokal TradeHistory (bekerja meski API key legacy v1 ditolak v2)
      - Tier 3: Failsafe korupsi ekstrem (>2.0x atau <0.35x harga pasar) reset ke harga pasar
    """
    bal = max(0.0, float(total_coin_bal or 0.0))
    cur_p = max(0.0, float(current_price or 0.0))
    est_val = bal * cur_p
    cur_ep = float(getattr(state, "entry_price", 0.0) or 0.0)
    cur_inv = float(getattr(state, "total_idr_invested", 0.0) or 0.0)
    symbol = str(getattr(state, "symbol", "") or "")

    if allow_clear_zero_balance and cur_p > 0.0 and est_val < 1000.0 and cur_ep > 0.0 and not has_open_orders:
        prev_inv = cur_inv
        state.entry_price = 0.0
        state.highest_price_since_buy = 0.0
        state.last_buy_time = 0.0
        state.total_idr_invested = 0.0
        state.dca_completed_orders = 0
        state.signal = "HOLD"
        return {
            "changed": True,
            "healed": True,
            "old_entry_price": cur_ep,
            "new_entry_price": 0.0,
            "prev_total_idr_invested": prev_inv,
            "reason": "cleared_empty_position",
        }

    if bal <= 0.0 or cur_p <= 0.0 or est_val < 10000.0:
        return {"changed": False, "healed": False, "old_entry_price": cur_ep, "new_entry_price": cur_ep, "reason": "no_holding"}

    missing_entry = cur_ep <= 0.0
    ratio_hi = 1.0 + (max(5.0, float(anomaly_pct)) / 100.0)
    ratio_lo = max(0.1, 1.0 - (max(5.0, float(anomaly_pct)) / 100.0))
    anomalous_entry = (cur_ep > 0.0) and (cur_ep > cur_p * ratio_hi or cur_ep < cur_p * ratio_lo)
    expected_inv = bal * cur_ep
    invested_mismatch = (
        cur_ep > 0.0
        and cur_inv > 0.0
        and (abs(cur_inv - expected_inv) / max(1.0, expected_inv) > 0.05)
    )
    needs_trade_sync = bool(force_trade_sync or missing_entry or anomalous_entry or invested_mismatch)

    if not needs_trade_sync:
        if cur_ep > 0.0 and cur_inv <= 0.0:
            state.total_idr_invested = round(expected_inv, 2)
            return {"changed": True, "healed": False, "old_entry_price": cur_ep, "new_entry_price": cur_ep, "reason": "synced_total_invested"}
        return {"changed": False, "healed": False, "old_entry_price": cur_ep, "new_entry_price": cur_ep, "reason": "healthy"}

    def _apply_synced_entry(synced_data: dict, reason_tag: str, source_label: str) -> dict:
        synced_ep = float(synced_data["entry_price"])
        diff_pct = (abs(cur_ep - synced_ep) / synced_ep) if cur_ep > 0.0 else 1.0
        if missing_entry or diff_pct > 0.02 or invested_mismatch:
            old_ep = cur_ep
            state.entry_price = synced_ep
            state.total_idr_invested = round(bal * synced_ep, 2)

            cur_hi = float(getattr(state, "highest_price_since_buy", 0.0) or 0.0)
            if missing_entry or cur_hi <= 0.0 or cur_hi > max(synced_ep, cur_p) * 1.25 or cur_hi < synced_ep:
                state.highest_price_since_buy = max(synced_ep, cur_p)

            synced_ts = float(synced_data.get("last_buy_time") or 0.0)
            if (float(getattr(state, "last_buy_time", 0.0) or 0.0) <= 0.0) and synced_ts > 0.0:
                state.last_buy_time = synced_ts

            if old_ep > synced_ep * 1.15:
                state.dca_completed_orders = int(synced_data.get("dca_orders_est") or 0)

            if old_ep > 0.0 and diff_pct > 0.02:
                logging.warning(
                    f"[SELF-HEAL] [{symbol}] entry_price dikoreksi Rp {old_ep:,.2f} -> Rp {synced_ep:,.2f} "
                    f"(saldo {bal:.8f}, sumber: {source_label})"
                )
            return {
                "changed": True,
                "healed": True,
                "old_entry_price": old_ep,
                "new_entry_price": synced_ep,
                "reason": reason_tag,
            }

        if cur_inv <= 0.0 or invested_mismatch:
            state.total_idr_invested = round(bal * cur_ep, 2)
            return {"changed": True, "healed": False, "old_entry_price": cur_ep, "new_entry_price": cur_ep, "reason": "aligned_total_invested"}
        return {"changed": False, "healed": False, "old_entry_price": cur_ep, "new_entry_price": cur_ep, "reason": "already_consistent"}

    # Tier 1: Indodax Trade API v2 (/api/v2/myTrades)
    can_call_exchange = (
        indodax_executor is not None
        and not (getattr(indodax_executor, "dry_run", True) and not getattr(indodax_executor, "api_key", ""))
        and hasattr(indodax_executor, "sync_average_entry_price")
    )

    if can_call_exchange:
        synced = indodax_executor.sync_average_entry_price(
            symbol,
            bal,
            current_price=cur_p,
            force_refresh=force_trade_sync,
            cache_ttl_sec=cache_ttl_sec,
        )
        if synced.get("ok") and float(synced.get("entry_price") or 0.0) > 0.0:
            return _apply_synced_entry(synced, "synced_from_trade_history", "Indodax v2 myTrades")

    # Tier 2: Local PostgreSQL TradeHistory fallback
    if local_trades:
        db_synced = compute_weighted_entry_from_db_trades(local_trades, current_price=cur_p)
        if db_synced.get("ok") and float(db_synced.get("entry_price") or 0.0) > 0.0:
            return _apply_synced_entry(db_synced, "synced_from_local_trade_history", "local TradeHistory DB")

    # Tier 3: Extreme Corruption Failsafe (>2.0x atau <0.35x harga pasar)
    if cur_ep > 0.0 and (cur_ep > cur_p * 2.0 or cur_ep < cur_p * 0.35):
        old_ep = cur_ep
        state.entry_price = cur_p
        state.total_idr_invested = round(bal * cur_p, 2)
        state.highest_price_since_buy = cur_p
        state.dca_completed_orders = 0
        logging.warning(
            f"[SELF-HEAL][FAILSAFE] [{symbol}] entry_price terkorupsi ekstrem Rp {old_ep:,.2f} vs pasar Rp {cur_p:,.2f} "
            f"({old_ep / cur_p:.2f}x) — di-reset ke harga pasar Rp {cur_p:,.2f} (saldo {bal:.8f})"
        )
        return {
            "changed": True,
            "healed": True,
            "old_entry_price": old_ep,
            "new_entry_price": cur_p,
            "reason": "reset_corrupted_entry_to_market",
        }

    if cur_ep > 0.0 and (cur_inv <= 0.0 or invested_mismatch):
        state.total_idr_invested = round(bal * cur_ep, 2)
        return {"changed": True, "healed": False, "old_entry_price": cur_ep, "new_entry_price": cur_ep, "reason": "aligned_total_invested_fallback"}
    return {"changed": False, "healed": False, "old_entry_price": cur_ep, "new_entry_price": cur_ep, "reason": "trade_history_unavailable"}


def sync_external_manual_sell_history(
    db_session,
    user_id: str,
    state,
    current_price_idr: float,
    total_coin_bal: float,
    has_open_orders: bool = False,
    old_entry_price: float = 0.0,
    prev_invested_idr: float = 0.0,
    indodax_executor=None,
) -> dict:
    """
    Mencatat penjualan manual eksternal di Indodax secara idempoten ke TradeHistory
    saat saldo koin sudah habis (< Rp 1.000) dan tidak ada open order, lalu mereset signal ke HOLD.
    """
    from database import Notification, TradeHistory

    cur_p = max(0.0, float(current_price_idr or 0.0))
    bal = max(0.0, float(total_coin_bal or 0.0))
    if cur_p <= 0.0 or (bal * cur_p) >= 1000.0 or has_open_orders:
        return {"recorded": False, "signal_cleared": False}

    symbol = str(getattr(state, "symbol", "") or "")
    all_trades = (
        db_session.query(TradeHistory)
        .filter_by(user_id=user_id, symbol=symbol)
        .order_by(TradeHistory.timestamp.asc(), TradeHistory.id.asc())
        .all()
    )

    last_action = str(all_trades[-1].action or "").strip().upper() if all_trades else ""
    signal_cleared = False
    if float(getattr(state, "entry_price", 0.0) or 0.0) <= 0.0 and str(getattr(state, "signal", "") or "").upper() == "SELL":
        state.signal = "HOLD"
        signal_cleared = True

    if last_action.startswith("SELL"):
        return {"recorded": False, "signal_cleared": signal_cleared}

    should_record = float(old_entry_price or 0.0) > 0.0 or last_action.startswith("BUY")
    if not should_record:
        return {"recorded": False, "signal_cleared": signal_cleared}

    eff_entry = float(old_entry_price or 0.0)
    if eff_entry <= 0.0 and all_trades:
        db_entry = compute_weighted_entry_from_db_trades(all_trades, current_price=cur_p)
        eff_entry = float(db_entry.get("entry_price") or 0.0)

    exit_price = cur_p
    est_idr = 0.0

    # Coba ambil eksekusi SELL riil terakhir dari Indodax v2 jika tersedia
    can_call_exchange = (
        indodax_executor is not None
        and not (getattr(indodax_executor, "dry_run", True) and not getattr(indodax_executor, "api_key", ""))
        and hasattr(indodax_executor, "get_trade_history")
    )
    if can_call_exchange:
        try:
            hist = indodax_executor.get_trade_history(symbol, count=50, force_refresh=False, cache_ttl_sec=60.0)
            if hist.get("ok"):
                base_l = symbol.split("/")[0].lower() if "/" in symbol else symbol.lower()
                sells = []
                for tr in hist.get("trades") or []:
                    if not isinstance(tr, dict):
                        continue
                    side = str(tr.get("side") or tr.get("type") or "").strip().lower()
                    if side == "sell" or tr.get("isBuyer") is False:
                        sp = float(tr.get("price") or 0.0)
                        sq = float(tr.get("qty") or tr.get(base_l) or tr.get("amount") or 0.0)
                        raw_ts = float(tr.get("time") or tr.get("trade_time") or tr.get("timestamp") or 0.0)
                        ts_val = raw_ts / 1000.0 if raw_ts > 1e11 else raw_ts
                        if sp > 0.0:
                            sells.append((ts_val, sp, sq))
                if sells:
                    sells.sort(key=lambda x: x[0], reverse=True)
                    _, sp_last, sq_last = sells[0]
                    exit_price = sp_last
                    if sq_last > 0.0:
                        est_idr = sq_last * sp_last
        except Exception:
            pass

    if est_idr <= 0.0:
        if prev_invested_idr > 0.0 and eff_entry > 0.0:
            est_idr = prev_invested_idr * (exit_price / eff_entry)
        elif all_trades and eff_entry > 0.0:
            open_buys_sum = 0.0
            for tr in all_trades:
                act = str(tr.action or "").strip().upper()
                if act.startswith("SELL"):
                    open_buys_sum = 0.0
                elif act.startswith("BUY"):
                    open_buys_sum += _parse_rupiah_nominal(tr.nominal)
            if open_buys_sum > 0.0:
                est_idr = open_buys_sum * (exit_price / eff_entry)

    net_pnl_pct = (
        float(
            compute_net_realized_pnl_pct(eff_entry, exit_price, INDODAX_TAKER_FEE_PCT, INDODAX_TAKER_FEE_PCT).get("net_pnl_pct", 0.0)
        )
        if (eff_entry > 0.0 and exit_price > 0.0)
        else None
    )
    nominal_str = f"Manual Indodax (~Rp {est_idr:,.0f})" if est_idr > 0.0 else "Manual Indodax"
    db_session.add(
        TradeHistory(
            user_id=user_id,
            symbol=symbol,
            action="SELL",
            price=round(exit_price, 6),
            nominal=nominal_str,
            pnl_pct=net_pnl_pct,
        )
    )
    pnl_note = f" ({net_pnl_pct:+.2f}% net)" if net_pnl_pct is not None else ""
    db_session.add(
        Notification(
            user_id=user_id,
            message=f"[{symbol}] Penjualan manual Indodax terdeteksi & disinkronkan ke History: {nominal_str}{pnl_note}.",
            type="info",
        )
    )

    state.entry_price = 0.0
    state.highest_price_since_buy = 0.0
    state.last_buy_time = 0.0
    state.total_idr_invested = 0.0
    state.dca_completed_orders = 0
    state.signal = "HOLD"

    try:
        from database import AgentCycleState, get_wib_time
        spec_id = f"exec_{symbol.replace('/', '_').replace('-', '_').upper()}"
        spec_row = db_session.query(AgentCycleState).filter_by(user_id=user_id, agent_id=spec_id).first()
        if spec_row:
            spec_row.state = "monitoring"
            spec_row.action = "HOLD"
            spec_row.headline = f"{symbol} Rp {exit_price:,.0f} | Posisi terjual manual — memantau peluang entry berikutnya."
            spec_row.updated_at = get_wib_time()
    except Exception:
        pass

    return {
        "recorded": True,
        "signal_cleared": True,
        "symbol": symbol,
        "exit_price": round(exit_price, 6),
        "est_idr": round(est_idr, 0),
        "pnl_pct": net_pnl_pct,
    }


def get_all_tickers_idr(cache_ttl_sec: float = 30.0) -> dict:
    """Mengambil seluruh harga ticker pasangan *_idr dari endpoint publik Indodax."""
    now = time.time()
    with _TICKERS_LOCK:
        if _TICKERS_CACHE["prices"] and (now - _TICKERS_CACHE["ts"] < cache_ttl_sec):
            return dict(_TICKERS_CACHE["prices"])

    try:
        resp = requests.get("https://indodax.com/api/tickers", timeout=8)
        resp.raise_for_status()
        payload = resp.json() or {}
        tickers = payload.get("tickers") or {}
        prices = {}
        for pair_key, row in tickers.items():
            if not isinstance(row, dict) or not str(pair_key).endswith("_idr"):
                continue
            coin_sym = str(pair_key)[:-4].upper()
            try:
                last_p = float(row.get("last") or 0.0)
            except (TypeError, ValueError):
                last_p = 0.0
            if last_p > 0:
                prices[coin_sym] = last_p
        if prices:
            with _TICKERS_LOCK:
                _TICKERS_CACHE["ts"] = time.time()
                _TICKERS_CACHE["prices"] = prices
            return dict(prices)
    except Exception as e:
        logging.warning(f"Gagal mengambil public tickers Indodax: {e}")

    with _TICKERS_LOCK:
        return dict(_TICKERS_CACHE["prices"]) if _TICKERS_CACHE["prices"] else {}


def build_persisted_balances_payload(details: dict) -> dict:
    """Menyusun payload JSON saldo yang kompatibel ke BotState.balances beserta free/used/total."""
    if not isinstance(details, dict):
        return {}
    free_src = details.get("free") or {}
    used_src = details.get("used") or {}
    total_src = details.get("total") or {}

    payload = {}
    used_clean = {}
    total_clean = {}

    for sym, val in free_src.items():
        s = str(sym).upper()
        fval = float(val or 0.0)
        if s == "IDR" or fval > 0:
            payload[s] = fval
    if "IDR" not in payload:
        payload["IDR"] = float(details.get("idr_free", 0.0) or 0.0)

    for sym, val in used_src.items():
        s = str(sym).upper()
        fval = float(val or 0.0)
        if s == "IDR" or fval > 0:
            used_clean[s] = fval
    if "IDR" not in used_clean:
        used_clean["IDR"] = float(details.get("idr_used", 0.0) or 0.0)

    for sym, val in total_src.items():
        s = str(sym).upper()
        fval = float(val or 0.0)
        if s == "IDR" or fval > 0:
            total_clean[s] = fval
    if "IDR" not in total_clean:
        total_clean["IDR"] = max(float(details.get("idr_total", 0.0) or 0.0), payload["IDR"] + used_clean["IDR"])

    payload["_used"] = used_clean
    payload["_total"] = total_clean
    payload["_synced_at"] = float(details.get("fetched_at") or time.time())
    return payload

class BinanceHandler:
    def __init__(self):
        # Kita tidak butuh API Key untuk membaca data grafik publik dari Binance
        self.exchange = ccxt.binance({'enableRateLimit': True})
        logging.info("BinanceHandler initialized (Fungsi: Sensor Mata / Pengambil Grafik)")

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 200) -> pd.DataFrame:
        """Mengambil data candlestick historis dari Binance"""
        try:
            ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df = df.assign(timestamp=pd.to_datetime(df['timestamp'], unit='ms'))
            return df
        except Exception as e:
            logging.error(f"Error mengambil data grafik dari Binance untuk {symbol}: {e}")
            return pd.DataFrame()


class IndodaxHandler:
    def __init__(self, api_key: str, secret_key: str, dry_run: bool = True):
        self.api_key = api_key or ""
        self.secret_key = secret_key or ""
        self.exchange = ccxt.indodax({
            'apiKey': api_key,
            'secret': secret_key,
            'enableRateLimit': True,
        })
        self.exchange.nonce = lambda: _next_monotonic_nonce(self.api_key)
        self.dry_run = dry_run
        self.last_order_error = ""
        logging.info(f"IndodaxHandler initialized (Fungsi: Tangan Eksekutor - Dry Run: {dry_run})")

    def fetch_hidden_ohlcv(self, symbol: str = "BTCIDR", tf: str = "15", limit: int = 50) -> pd.DataFrame:
        """Menarik data candlestick dari API rahasia Indodax dengan stealth mode (User-Agent)."""
        try:
            # Hitung timestamp UNIX
            to_ts = int(time.time())
            # tf=15 berarti 1 candle = 15 menit. Total detik = 15 * 60 * limit.
            from_ts = to_ts - (int(tf) * 60 * limit)
            
            url = f"https://indodax.com/tradingview/history_v2?symbol={symbol}&tf={tf}&from={from_ts}&to={to_ts}"
            headers = {
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Accept": "application/json, text/plain, */*",
                "Referer": f"https://indodax.com/trade/{symbol}"
            }
            
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if not data:
                return pd.DataFrame()
                
            df = pd.DataFrame(data)
            # Standarisasi kolom mengikuti format Binance
            df = df.rename(columns={
                'Time': 'timestamp', 
                'Open': 'open', 
                'High': 'high', 
                'Low': 'low', 
                'Close': 'close', 
                'Volume': 'volume'
            })
            
            for col in ['open', 'high', 'low', 'close', 'volume']:
                df[col] = pd.to_numeric(df[col])
                
            df = df.assign(timestamp=pd.to_datetime(df['timestamp'], unit='s') + pd.Timedelta(hours=7))
            return df
        except Exception as e:
            logging.error(f"Gagal menarik grafik dari API Rahasia Indodax: {e}")
            return pd.DataFrame()
    def get_balance_details(self, force_refresh: bool = False, cache_ttl_sec: float = 5.0) -> dict:
        """Mengambil rincian saldo nyata (free, used/hold, total) dari Indodax secara aman & tersinkron."""
        now = time.time()
        if not force_refresh and self.api_key:
            with _KEY_LOCKS_GUARD:
                cached = _BALANCE_CACHE.get(self.api_key)
                if cached and (now - float(cached.get("fetched_at") or 0.0) < cache_ttl_sec):
                    return {
                        **cached,
                        "free": dict(cached.get("free") or {}),
                        "used": dict(cached.get("used") or {}),
                        "total": dict(cached.get("total") or {}),
                    }

        with _indodax_private_lock(self.api_key):
            now = time.time()
            if not force_refresh and self.api_key:
                with _KEY_LOCKS_GUARD:
                    cached = _BALANCE_CACHE.get(self.api_key)
                    if cached and (now - float(cached.get("fetched_at") or 0.0) < cache_ttl_sec):
                        return {
                            **cached,
                            "free": dict(cached.get("free") or {}),
                            "used": dict(cached.get("used") or {}),
                            "total": dict(cached.get("total") or {}),
                        }

            last_err = None
            balance = None
            for attempt in range(2):
                try:
                    balance = self.exchange.fetch_balance()
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    if attempt == 0 and "nonce" in str(e).lower():
                        time.sleep(0.2)
                        continue
                    break

            if last_err is not None or balance is None:
                logging.error(f"Error mengambil saldo akun Indodax: {last_err}")
                if self.dry_run:
                    logging.info("Menggunakan saldo simulasi (Rp 1.000.000) karena akses API gagal.")
                    sim_free = {"IDR": 1000000.0, "BTC": 0.0}
                    return {
                        "ok": True,
                        "free": dict(sim_free),
                        "used": {"IDR": 0.0},
                        "total": dict(sim_free),
                        "idr_free": 1000000.0,
                        "idr_used": 0.0,
                        "idr_total": 1000000.0,
                        "fetched_at": time.time(),
                    }
                return {
                    "ok": False,
                    "free": {},
                    "used": {},
                    "total": {},
                    "idr_free": 0.0,
                    "idr_used": 0.0,
                    "idr_total": 0.0,
                    "fetched_at": 0.0,
                    "error": str(last_err),
                }

            free_raw = balance.get('free') or {}
            used_raw = balance.get('used') or {}
            total_raw = balance.get('total') or {}

            free_map = {}
            for k, v in free_raw.items():
                sk = str(k).upper()
                try:
                    fv = float(v or 0.0)
                except (TypeError, ValueError):
                    fv = 0.0
                if sk == "IDR" or fv > 0:
                    free_map[sk] = fv
            if "IDR" not in free_map:
                free_map["IDR"] = 0.0

            used_map = {}
            for k, v in used_raw.items():
                sk = str(k).upper()
                try:
                    fv = float(v or 0.0)
                except (TypeError, ValueError):
                    fv = 0.0
                if sk == "IDR" or fv > 0:
                    used_map[sk] = fv
            if "IDR" not in used_map:
                used_map["IDR"] = 0.0

            all_keys = {str(k).upper() for k in free_map} | {str(k).upper() for k in used_map} | {str(k).upper() for k in total_raw}
            total_map = {}
            for sk in all_keys:
                try:
                    t_raw = float(total_raw.get(sk) or total_raw.get(sk.lower()) or 0.0)
                except (TypeError, ValueError):
                    t_raw = 0.0
                comb = float(free_map.get(sk, 0.0)) + float(used_map.get(sk, 0.0))
                tv = max(t_raw, comb)
                if sk == "IDR" or tv > 0:
                    total_map[sk] = tv
            if "IDR" not in total_map:
                total_map["IDR"] = float(free_map.get("IDR", 0.0)) + float(used_map.get("IDR", 0.0))

            result = {
                "ok": True,
                "free": free_map,
                "used": used_map,
                "total": total_map,
                "idr_free": float(free_map.get("IDR", 0.0) or 0.0),
                "idr_used": float(used_map.get("IDR", 0.0) or 0.0),
                "idr_total": float(total_map.get("IDR", 0.0) or 0.0),
                "fetched_at": time.time(),
            }
            if self.api_key:
                with _KEY_LOCKS_GUARD:
                    _BALANCE_CACHE[self.api_key] = {
                        **result,
                        "free": dict(free_map),
                        "used": dict(used_map),
                        "total": dict(total_map),
                    }
            return result

    def get_balance(self, force_refresh: bool = False) -> dict:
        """Mengambil informasi saldo bebas (free) Rupiah dan Kripto di akun Indodax."""
        details = self.get_balance_details(force_refresh=force_refresh)
        return dict(details.get("free") or {}) if details.get("ok") else {}
            
    def get_current_price(self, symbol: str) -> float:
        try:
            ticker = self.exchange.fetch_ticker(symbol)
            return ticker['last']
        except Exception as e:
            logging.error(f"Error mengambil harga terkini Indodax untuk {symbol}: {e}")
            return 0.0

    def get_best_bid_ask(self, symbol: str) -> tuple:
        """Mengambil best_bid dan best_ask Indodax untuk penempatan Smart Maker Order."""
        pair_id = (symbol or "").replace("/", "_").lower()
        if pair_id:
            try:
                resp = requests.get(f"https://indodax.com/api/ticker/{pair_id}", timeout=6)
                resp.raise_for_status()
                ticker = (resp.json() or {}).get("ticker") or {}
                best_bid = float(ticker.get("buy") or 0.0)
                best_ask = float(ticker.get("sell") or 0.0)
                if best_bid > 0 or best_ask > 0:
                    return (best_bid, best_ask)
            except Exception:
                pass
        try:
            t = self.exchange.fetch_ticker(symbol)
            return (float(t.get("bid") or 0.0), float(t.get("ask") or 0.0))
        except Exception as e:
            logging.debug(f"Gagal mengambil bid/ask {symbol}: {e}")
            return (0.0, 0.0)

    def place_buy_order(
        self,
        symbol: str,
        amount_idr: float,
        limit_price: float = None,
        prefer_maker: bool = True,
    ) -> dict:
        """Mengeksekusi order Beli Smart Maker Order (best_bid / clamped target AI) untuk hemat fee Indodax."""
        current_price = float(self.get_current_price(symbol) or 0.0)
        best_bid, best_ask = self.get_best_bid_ask(symbol)

        if prefer_maker:
            maker_cap = best_bid if best_bid > 0 else (current_price * 0.9995 if current_price > 0 else 0.0)
            if limit_price is not None and float(limit_price) > 0:
                req_limit = float(limit_price)
                if current_price > 0 and maker_cap > 0:
                    low_floor = min(maker_cap, current_price * 0.97)
                    buy_price = max(low_floor, min(maker_cap, req_limit))
                else:
                    buy_price = req_limit
            else:
                buy_price = maker_cap
            order_mode = "maker"
        else:
            buy_price = (best_ask * 1.001) if best_ask > 0 else (current_price * 1.003 if current_price > 0 else 0.0)
            order_mode = "taker"

        self.last_order_error = ""
        aligned_buy, price_str = format_indodax_price(
            symbol, buy_price, side="buy", urgent=(order_mode != "maker")
        )
        buy_price = aligned_buy
        est_fee_pct = INDODAX_MAKER_FEE_PCT if order_mode == "maker" else INDODAX_TAKER_FEE_PCT
        if self.dry_run:
            logging.info(
                f"[DRY RUN] Eksekusi Beli Smart {order_mode.upper()} {symbol} Rp {amount_idr:,.0f} @ Rp {buy_price:,.0f}"
            )
            sim_recv = round(float(amount_idr or 0.0) / buy_price, 8) if buy_price > 0 else 0.0
            return {
                "status": "dry_run",
                "side": "buy",
                "executed_limit_price": round(buy_price, 6),
                "actual_fill_price": round(buy_price, 6),
                "receive_base": sim_recv,
                "spend_rp": round(float(amount_idr or 0.0), 2),
                "filled_idr": round(float(amount_idr or 0.0), 2),
                "remain_rp": 0.0,
                "order_mode": order_mode,
                "estimated_fee_pct": est_fee_pct,
                "is_fully_filled": True,
                "fee_idr": round(float(amount_idr or 0.0) * (est_fee_pct / 100.0), 2),
            }

        try:
            if buy_price <= 0:
                self.last_order_error = "Harga limit BUY tidak valid (<= 0)."
                return {}

            if not getattr(self.exchange, "markets", None):
                self.exchange.load_markets()
            market = self.exchange.market(symbol)
            market_id = market['id']
            base_coin = market.get('base') or symbol.split('/')[0]
            idr_int_str = str(int(round(float(amount_idr))))

            params = {
                "pair": market_id,
                "type": "buy",
                "price": price_str,
                "idr": idr_int_str,
            }

            logging.info(f"Mengirim Raw POST Trade BUY ({order_mode}) ke Indodax: {params}")

            with _indodax_private_lock(self.api_key):
                if hasattr(self.exchange, 'private_post_trade'):
                    order = self.exchange.private_post_trade(params)
                else:
                    order = self.exchange.privatePostTrade(params)

            if isinstance(order, dict) and str(order.get("success", "1")) == "0":
                raise RuntimeError(str(order.get("error") or order))

            invalidate_balance_cache(self.api_key)
            if isinstance(order, dict):
                meta = extract_indodax_fill_metadata(
                    order,
                    side="buy",
                    base_coin=base_coin,
                    fallback_price=buy_price,
                    amount_idr=amount_idr,
                    order_mode=order_mode,
                )
                order["executed_limit_price"] = round(buy_price, 6)
                order["actual_fill_price"] = meta["actual_fill_price"]
                order["receive_base"] = meta["receive_base"]
                order["spend_rp"] = meta["spend_rp"]
                order["filled_idr"] = meta["filled_idr"]
                order["remain_rp"] = meta["remain_rp"]
                order["order_mode"] = meta["order_mode"]
                order["estimated_fee_pct"] = meta["estimated_fee_pct"]
                order["is_fully_filled"] = meta["is_fully_filled"]
                order["fee_idr"] = meta["fee_idr"]
            logging.info(f"BUY Order Indodax BERHASIL ({order_mode}): {order}")
            return order
        except Exception as e:
            self.last_order_error = str(e)
            logging.error(f"Order Beli Indodax GAGAL: {e}")
            return {}

    def place_sell_order(
        self,
        symbol: str,
        amount_base: float,
        urgent: bool = False,
        prefer_maker: bool = True,
    ) -> dict:
        """Mengeksekusi order Jual Smart Maker (best_ask) atau Urgent Taker SL (best_bid * 0.997)."""
        current_price = float(self.get_current_price(symbol) or 0.0)
        best_bid, best_ask = self.get_best_bid_ask(symbol)

        if urgent or not prefer_maker:
            sell_price = (best_bid * 0.997) if best_bid > 0 else (current_price * 0.995 if current_price > 0 else 0.0)
            order_mode = "taker_urgent" if urgent else "taker"
        else:
            sell_price = best_ask if best_ask > 0 else (current_price * 1.0005 if current_price > 0 else 0.0)
            order_mode = "maker"

        self.last_order_error = ""
        aligned_sell, price_str = format_indodax_price(
            symbol, sell_price, side="sell", urgent=urgent
        )
        sell_price = aligned_sell
        est_fee_pct = INDODAX_MAKER_FEE_PCT if order_mode == "maker" else INDODAX_TAKER_FEE_PCT
        if self.dry_run:
            logging.info(
                f"[DRY RUN] Eksekusi Jual {order_mode.upper()} {amount_base} koin {symbol} @ Rp {sell_price:,.0f}"
            )
            return {
                "status": "dry_run",
                "side": "sell",
                "executed_limit_price": round(sell_price, 6),
                "actual_fill_price": round(sell_price, 6),
                "order_mode": order_mode,
                "estimated_fee_pct": est_fee_pct,
                "is_fully_filled": True,
                "fee_idr": round(float(amount_base or 0.0) * sell_price * (est_fee_pct / 100.0), 2),
            }

        try:
            if sell_price <= 0:
                self.last_order_error = "Harga limit SELL tidak valid (<= 0)."
                return {}

            if not getattr(self.exchange, "markets", None):
                self.exchange.load_markets()
            market = self.exchange.market(symbol)
            market_id = market['id']
            base_coin = market.get('base') or symbol.split('/')[0]
            base = base_coin.lower() # e.g., 'btc'
            amount_str = self.exchange.amount_to_precision(symbol, amount_base)
            
            params = {
                "pair": market_id,
                "type": "sell",
                "price": price_str,
                base: amount_str,
            }
            
            logging.info(f"Mengirim Raw POST Trade SELL ({order_mode}) ke Indodax: {params}")

            with _indodax_private_lock(self.api_key):
                if hasattr(self.exchange, 'private_post_trade'):
                    order = self.exchange.private_post_trade(params)
                else:
                    order = self.exchange.privatePostTrade(params)

            if isinstance(order, dict) and str(order.get("success", "1")) == "0":
                raise RuntimeError(str(order.get("error") or order))

            invalidate_balance_cache(self.api_key)
            if isinstance(order, dict):
                meta = extract_indodax_fill_metadata(
                    order,
                    side="sell",
                    base_coin=base_coin,
                    fallback_price=sell_price,
                    amount_base=amount_base,
                    order_mode=order_mode,
                )
                order["executed_limit_price"] = round(sell_price, 6)
                order["actual_fill_price"] = meta["actual_fill_price"]
                order["order_mode"] = meta["order_mode"]
                order["estimated_fee_pct"] = meta["estimated_fee_pct"]
                order["is_fully_filled"] = meta["is_fully_filled"]
                order["fee_idr"] = meta["fee_idr"]
            logging.info(f"SELL Order Indodax BERHASIL ({order_mode}): {order}")
            return order
        except Exception as e:
            self.last_order_error = str(e)
            logging.error(f"Order Jual Indodax GAGAL: {e}")
            return {}

    def get_trade_history(
        self,
        symbol: str,
        count: int = 500,
        force_refresh: bool = False,
        cache_ttl_sec: float = 60.0,
    ) -> dict:
        """Mengambil riwayat eksekusi trade resmi Indodax Trade API v2 (/api/v2/myTrades) dengan HMAC-SHA256 & cache."""
        norm_sym = (symbol or "").strip().upper()
        if not norm_sym or "/" not in norm_sym:
            return {"ok": False, "trades": [], "fetched_at": 0.0, "error": "Invalid symbol"}
        if self.dry_run and not self.api_key:
            return {"ok": True, "trades": [], "fetched_at": time.time(), "error": ""}
        secret_key = self.secret_key or getattr(self.exchange, "secret", "") or ""
        if not self.api_key or not secret_key:
            return {"ok": False, "trades": [], "fetched_at": 0.0, "error": "Missing API credentials"}

        cache_key = (self.api_key or "", norm_sym)
        now = time.time()
        if not force_refresh and self.api_key:
            with _KEY_LOCKS_GUARD:
                cached = _TRADE_HISTORY_CACHE.get(cache_key)
                if cached and (now - float(cached.get("fetched_at") or 0.0) < cache_ttl_sec):
                    if cached.get("ok", True):
                        return {
                            "ok": True,
                            "trades": [dict(t) for t in (cached.get("trades") or [])],
                            "fetched_at": float(cached.get("fetched_at") or 0.0),
                            "error": "",
                        }
                    return {
                        "ok": False,
                        "trades": [],
                        "fetched_at": float(cached.get("fetched_at") or 0.0),
                        "error": str(cached.get("error") or "cached_error"),
                    }

        with _indodax_private_lock(self.api_key):
            now = time.time()
            if not force_refresh and self.api_key:
                with _KEY_LOCKS_GUARD:
                    cached = _TRADE_HISTORY_CACHE.get(cache_key)
                    if cached and (now - float(cached.get("fetched_at") or 0.0) < cache_ttl_sec):
                        if cached.get("ok", True):
                            return {
                                "ok": True,
                                "trades": [dict(t) for t in (cached.get("trades") or [])],
                                "fetched_at": float(cached.get("fetched_at") or 0.0),
                                "error": "",
                            }
                        return {
                            "ok": False,
                            "trades": [],
                            "fetched_at": float(cached.get("fetched_at") or 0.0),
                            "error": str(cached.get("error") or "cached_error"),
                        }

            v2_symbol = norm_sym.replace("/", "").replace("_", "").lower()
            limit_val = min(1000, max(10, int(count or 500)))
            last_err = None
            payload = None

            for attempt in range(2):
                try:
                    ts_ms = int(time.time() * 1000)
                    query_params = sorted([
                        ("limit", str(limit_val)),
                        ("recvWindow", "5000"),
                        ("symbol", v2_symbol),
                        ("timestamp", str(ts_ms)),
                    ], key=lambda kv: kv[0])
                    query_str = urlencode(query_params)
                    signature = hmac.new(
                        secret_key.encode("utf-8"),
                        query_str.encode("utf-8"),
                        hashlib.sha256,
                    ).hexdigest()
                    headers = {
                        "X-APIKEY": self.api_key,
                        "Sign": signature,
                    }
                    url = f"https://tapi.indodax.com/api/v2/myTrades?{query_str}"
                    resp = requests.get(url, headers=headers, timeout=10)
                    if resp.status_code >= 400:
                        err_detail = f"HTTP {resp.status_code}"
                        try:
                            err_json = resp.json()
                            if isinstance(err_json, dict):
                                err_msg = err_json.get("error") or err_json.get("msg") or err_json.get("message")
                                if err_msg:
                                    err_detail = f"HTTP {resp.status_code}: {err_msg}"
                        except Exception:
                            if getattr(resp, "text", ""):
                                err_detail = f"HTTP {resp.status_code}: {resp.text[:160]}"
                        raise RuntimeError(err_detail)

                    parsed = resp.json()
                    if isinstance(parsed, dict):
                        if str(parsed.get("success", "1")) == "0":
                            raise RuntimeError(str(parsed.get("error") or parsed.get("message") or parsed))
                        if parsed.get("error") and "return" not in parsed and "data" not in parsed and "trades" not in parsed:
                            raise RuntimeError(str(parsed.get("error")))
                    elif not isinstance(parsed, list):
                        raise RuntimeError(f"Unexpected v2 response type: {type(parsed).__name__}")

                    payload = parsed
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    err_l = str(e).lower()
                    if attempt == 0 and any(tok in err_l for tok in ("timestamp", "recvwindow", "nonce")):
                        time.sleep(0.2)
                        continue
                    break

            if last_err is not None or payload is None:
                err_str = str(last_err or "empty_response")
                logging.warning(f"[{norm_sym}] Gagal mengambil Indodax v2 myTrades: {err_str}")
                fetched_at = time.time()
                if self.api_key:
                    with _KEY_LOCKS_GUARD:
                        _TRADE_HISTORY_CACHE[cache_key] = {
                            "ok": False,
                            "trades": [],
                            "fetched_at": fetched_at,
                            "error": err_str,
                        }
                return {"ok": False, "trades": [], "fetched_at": fetched_at, "error": err_str}

            raw_trades = []
            if isinstance(payload, list):
                raw_trades = payload
            elif isinstance(payload, dict):
                if isinstance(payload.get("return"), dict) and "trades" in payload["return"]:
                    raw_trades = payload["return"].get("trades") or []
                elif "data" in payload:
                    data_val = payload.get("data")
                    if isinstance(data_val, dict) and "trades" in data_val:
                        raw_trades = data_val.get("trades") or []
                    else:
                        raw_trades = data_val or []
                elif "trades" in payload:
                    raw_trades = payload.get("trades") or []

            if isinstance(raw_trades, dict):
                trades_list = [v for v in raw_trades.values() if isinstance(v, dict)]
            elif isinstance(raw_trades, list):
                trades_list = [t for t in raw_trades if isinstance(t, dict)]
            else:
                trades_list = []

            fetched_at = time.time()
            if self.api_key:
                with _KEY_LOCKS_GUARD:
                    _TRADE_HISTORY_CACHE[cache_key] = {
                        "ok": True,
                        "trades": [dict(t) for t in trades_list],
                        "fetched_at": fetched_at,
                        "error": "",
                    }
            return {"ok": True, "trades": trades_list, "fetched_at": fetched_at, "error": ""}

    def sync_average_entry_price(
        self,
        symbol: str,
        current_coin_balance: float,
        current_price: float = 0.0,
        force_refresh: bool = False,
        cache_ttl_sec: float = 60.0,
    ) -> dict:
        """Hitung ulang harga beli rata-rata aktual dari Indodax tradeHistory untuk posisi terbuka."""
        norm_sym = (symbol or "").strip().upper()
        base_coin = norm_sym.split("/")[0] if "/" in norm_sym else norm_sym
        hist = self.get_trade_history(
            norm_sym,
            count=500,
            force_refresh=force_refresh,
            cache_ttl_sec=cache_ttl_sec,
        )
        if not hist.get("ok"):
            return {
                "ok": False,
                "entry_price": 0.0,
                "matched_qty": 0.0,
                "total_idr_invested": 0.0,
                "error": hist.get("error", ""),
            }
        return compute_weighted_entry_from_trades(
            hist.get("trades") or [],
            current_coin_balance=current_coin_balance,
            base_coin=base_coin,
            current_price=current_price,
        )

    def has_open_orders(self, symbol: str) -> bool:
        """Mengecek apakah koin ini memiliki order aktif (pending) di pasar."""
        if self.dry_run:
            return False
        try:
            with _indodax_private_lock(self.api_key):
                open_orders = self.exchange.fetch_open_orders(symbol)
            return len(open_orders) > 0
        except Exception as e:
            logging.error(f"Gagal mengecek open orders untuk {symbol}: {e}")
            # Jika gagal mengecek (misal error API/Rate Limit), kembalikan True sebagai tindakan pencegahan (failsafe)
            # agar bot tidak langsung menghapus memori harga beli.
            return True

    def cancel_all_open_orders(self, symbol: str):
        """Membatalkan semua open order (stuck Limit Order) untuk koin tertentu agar IDR/Koin tidak tertahan."""
        if self.dry_run:
            return
        try:
            with _indodax_private_lock(self.api_key):
                open_orders = self.exchange.fetch_open_orders(symbol)
                for order in open_orders:
                    side = (order.get('side') or (order.get('info') or {}).get('type') or 'buy').lower()
                    logging.info(f"Membatalkan order {symbol} ({side}) yang menggantung: ID {order['id']}")
                    self.exchange.cancel_order(order['id'], symbol, {'side': side})
            invalidate_balance_cache(self.api_key)
        except Exception as e:
            logging.error(f"Gagal membatalkan open orders untuk {symbol}: {e}")

    def get_open_orders(
        self,
        symbol: str = None,
        force_refresh: bool = False,
        cache_ttl_sec: float = 10.0,
    ) -> dict:
        """Mengambil daftar Open Limit Orders Indodax (ternormalisasi & cache aman lintas thread)."""
        if self.dry_run and not self.api_key:
            return {"ok": True, "orders": [], "fetched_at": time.time(), "error": ""}

        now = time.time()
        if symbol is None and not force_refresh and self.api_key:
            with _KEY_LOCKS_GUARD:
                cached = _OPEN_ORDERS_CACHE.get(self.api_key)
                if cached and (now - float(cached.get("fetched_at") or 0.0) < cache_ttl_sec):
                    return {
                        "ok": True,
                        "orders": [dict(o) for o in (cached.get("orders") or [])],
                        "fetched_at": float(cached.get("fetched_at") or 0.0),
                        "error": "",
                    }

        with _indodax_private_lock(self.api_key):
            now = time.time()
            if symbol is None and not force_refresh and self.api_key:
                with _KEY_LOCKS_GUARD:
                    cached = _OPEN_ORDERS_CACHE.get(self.api_key)
                    if cached and (now - float(cached.get("fetched_at") or 0.0) < cache_ttl_sec):
                        return {
                            "ok": True,
                            "orders": [dict(o) for o in (cached.get("orders") or [])],
                            "fetched_at": float(cached.get("fetched_at") or 0.0),
                            "error": "",
                        }

            last_err = None
            raw_orders = None
            for attempt in range(2):
                try:
                    raw_orders = self.exchange.fetch_open_orders(symbol)
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    if attempt == 0 and "nonce" in str(e).lower():
                        time.sleep(0.2)
                        continue
                    break

            if last_err is not None or raw_orders is None:
                logging.error(f"Gagal mengambil daftar open orders Indodax: {last_err}")
                return {"ok": False, "orders": [], "fetched_at": 0.0, "error": str(last_err)}

            normalized = []
            cur_ts = time.time()
            for o in raw_orders:
                if not isinstance(o, dict):
                    continue
                info = o.get("info") if isinstance(o.get("info"), dict) else {}
                order_id = str(o.get("id") or info.get("order_id") or "")
                sym = str(o.get("symbol") or symbol or "").upper()
                base_coin = sym.split("/")[0].lower() if "/" in sym else ""
                side = str(o.get("side") or info.get("type") or "buy").upper()
                price = float(o.get("price") or info.get("price") or 0.0)

                if side == "BUY":
                    total_idr = float(info.get("order_idr") or info.get("order_rp") or o.get("cost") or 0.0)
                    remaining_idr = float(info.get("remain_idr") or info.get("remain_rp") or total_idr)
                    amount_base = (total_idr / price) if price > 0 else float(o.get("amount") or 0.0)
                    remaining_base = (remaining_idr / price) if price > 0 else float(o.get("remaining") or amount_base)
                else:
                    amount_base = float(info.get(f"order_{base_coin}") or o.get("amount") or 0.0)
                    remaining_base = float(info.get(f"remain_{base_coin}") or o.get("remaining") or amount_base)
                    total_idr = amount_base * price
                    remaining_idr = remaining_base * price

                raw_ts = info.get("submit_time") or o.get("timestamp") or 0
                try:
                    ts_num = float(raw_ts or 0)
                except (TypeError, ValueError):
                    ts_num = 0.0
                submit_time = int(ts_num / 1000.0) if ts_num > 1e11 else int(ts_num)
                age_minutes = round(max(0.0, (cur_ts - submit_time) / 60.0), 1) if submit_time > 0 else 0.0
                auto_cancel_limit_min = 30 if side == "BUY" else 5

                normalized.append({
                    "order_id": order_id,
                    "symbol": sym,
                    "side": side,
                    "price": round(price, 6),
                    "amount_base": round(amount_base, 8),
                    "remaining_base": round(remaining_base, 8),
                    "total_idr": round(total_idr, 0),
                    "remaining_idr": round(remaining_idr, 0),
                    "submit_time": submit_time,
                    "age_minutes": age_minutes,
                    "auto_cancel_limit_min": auto_cancel_limit_min,
                })

            normalized.sort(key=lambda item: item["submit_time"], reverse=True)
            fetched_at = time.time()
            if symbol is None and self.api_key:
                with _KEY_LOCKS_GUARD:
                    _OPEN_ORDERS_CACHE[self.api_key] = {
                        "orders": [dict(o) for o in normalized],
                        "fetched_at": fetched_at,
                    }
            return {"ok": True, "orders": normalized, "fetched_at": fetched_at, "error": ""}

    def cancel_order_by_id(self, order_id: str, symbol: str, side: str) -> dict:
        """Membatalkan 1 open order spesifik di Indodax secara aman dengan parameter side."""
        clean_side = (side or "buy").lower()
        try:
            with _indodax_private_lock(self.api_key):
                last_err = None
                resp = None
                for attempt in range(2):
                    try:
                        resp = self.exchange.cancel_order(str(order_id), symbol, {"side": clean_side})
                        last_err = None
                        break
                    except Exception as e:
                        last_err = e
                        if attempt == 0 and "nonce" in str(e).lower():
                            time.sleep(0.2)
                            continue
                        break
                if last_err is not None:
                    raise last_err
            invalidate_balance_cache(self.api_key)
            return {
                "ok": True,
                "order_id": str(order_id),
                "symbol": symbol,
                "side": clean_side.upper(),
                "raw": resp,
            }
        except Exception as e:
            logging.error(f"Gagal membatalkan order {symbol} #{order_id} ({clean_side}): {e}")
            return {"ok": False, "error": str(e)}

    def get_orderbook_imbalance(self, symbol: str, depth_pct: float = 2.0) -> dict:
        """
        Membaca buku pesanan (orderbook) untuk mendeteksi tembok jual raksasa (Sell Wall).
        depth_pct: Seberapa jauh ke atas/bawah harga saat ini (dalam persen) yang ingin kita ukur volumenya.
        """
        try:
            orderbook = self.exchange.fetch_order_book(symbol)
            bids = orderbook['bids'] # List of [price, amount] (Yang mau beli)
            asks = orderbook['asks'] # List of [price, amount] (Yang mau jual)
            
            if not bids or not asks:
                return {"bid_vol": 0, "ask_vol": 0, "ratio": 1.0}
                
            current_price = (bids[0][0] + asks[0][0]) / 2.0
            
            upper_limit = current_price * (1 + (depth_pct / 100.0))
            lower_limit = current_price * (1 - (depth_pct / 100.0))
            
            ask_vol = 0.0
            for ask in asks:
                price, amount = ask[0], ask[1]
                if price <= upper_limit:
                    ask_vol += (price * amount) # Hitung dalam Rupiah
                else:
                    break # asks sudah diurutkan dari yang terendah
                    
            bid_vol = 0.0
            for bid in bids:
                price, amount = bid[0], bid[1]
                if price >= lower_limit:
                    bid_vol += (price * amount)
                else:
                    break # bids sudah diurutkan dari yang tertinggi
                    
            ratio = (ask_vol / bid_vol) if bid_vol > 0 else 999.0
            
            return {
                "bid_vol": bid_vol,
                "ask_vol": ask_vol,
                "ratio": ratio
            }
        except Exception as e:
            if "403" in str(e) or "Forbidden" in str(e):
                logging.warning(f"[{symbol}] Cloudflare memblokir akses ke Orderbook Publik. Whale Radar dilewati sementara (Ini AMAN dan tidak memblokir akun Anda).")
            else:
                logging.warning(f"[{symbol}] Gagal mengambil orderbook untuk Whale Radar: {e}. Dilewati sementara.")
            return {"bid_vol": 0, "ask_vol": 0, "ratio": 1.0}
