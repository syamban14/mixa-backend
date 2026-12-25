import os
import time
import json
import logging
import random
import threading
import concurrent.futures
from datetime import datetime
from dotenv import load_dotenv

from exchange_handler import (
    INDODAX_MAKER_FEE_PCT,
    INDODAX_TAKER_FEE_PCT,
    IndodaxHandler,
    build_persisted_balances_payload,
    compute_net_realized_pnl_pct,
    compute_weighted_average_entry,
    get_btc_regime_status,
    is_pair_in_maintenance,
    reconcile_position_entry_price,
    sync_external_manual_sell_history,
)
from strategy import MovingAverageStrategy, RSIBreakoutStrategy, BollingerBandsStrategy, GridTradingStrategy, compute_rsi
from database import init_db, BotState, TradeHistory, AppConfig, Notification, AgentCycleState, OfficeDecisionLog, get_wib_time
from news_scraper import NewsScraper
from screener import fetch_trending_tickers, run_auto_screener_for_user
from notifier import TelegramNotifier
from mixa_ai import MixaAI, load_user_ai_config
from agent_brain import (
    INDODAX_MIN_ORDER_IDR,
    build_db_learning_context,
    compute_coin_capital_bounds,
    coin_specialist_id,
    load_user_autonomy_config,
    check_hard_safety_rails,
    evaluate_news_scout_ai,
    evaluate_coin_committee_ai,
    evaluate_dca_gatekeeper_ai,
    evaluate_quant_researcher_ai,
    record_post_trade_reflection,
    upsert_agent_state,
)

# Konfigurasi Catatan (Logging) agar tercetak di layar dan di file
os.makedirs("logs", exist_ok=True)
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler("logs/bot.log"), logging.StreamHandler()])

# === GLOBAL RESOURCES ===
Session = None
mixa = None
notifier = None
scraper = None
COOLDOWN_HOURS = 2.0
TRAILING_ACTIVATION_PCT = 1.3
DRY_RUN = True
status_mode = "SIMULASI (DRY RUN)"

# === MEMORI SEMENTARA (RAM) (Thread-Safe under GIL) ===
last_buy_times = {}
last_mixa_times = {}
last_signals = {}
last_sell_times = {}
last_ai_eval_times = {}
last_committee_times = {}
last_news_ai_times = {}
user_news_digests = {}
last_rail_notif_times = {}
pending_buy_order_times = {}
pending_buy_meta = {}
pending_sell_order_times = {}
pending_sell_meta = {}
coin_entry_fee_pct = {}
last_buy_skip_log_times = {}
last_user_zero_coin_curate = {}
last_order_err_notif_times = {}
last_maint_notif_times = {}
news_ai_lock = threading.Lock()
latest_news = []


def _record_order_failure_alert(db_session, user_id: str, symbol_indodax: str, mem_key: str, side: str, indodax_executor):
    """Catat kegagalan order Indodax ke Notification & OfficeDecisionLog agar terlihat di UI."""
    err_msg = getattr(indodax_executor, "last_order_error", "") or f"Order {side.upper()} ditolak oleh Indodax"
    key = f"{mem_key}_{side.lower()}"
    if time.time() - last_order_err_notif_times.get(key, 0.0) >= 900:
        db_session.add(
            Notification(
                user_id=user_id,
                message=f"[{symbol_indodax}] Order {side.upper()} Indodax gagal: {err_msg[:200]}",
                type="error",
            )
        )
        db_session.add(
            OfficeDecisionLog(
                user_id=user_id,
                symbol=symbol_indodax,
                role="Execution Trader",
                action_type=f"order_{side.lower()}_failed",
                summary=err_msg[:260],
                status="failed",
            )
        )
        last_order_err_notif_times[key] = time.time()
        db_session.commit()


def _is_coin_in_cooldown(db_session, user_id: str, symbol_indodax: str, mem_key: str) -> bool:
    """Cek cooldown pasca-SELL di RAM maupun TradeHistory DB."""
    cooldown_sec = COOLDOWN_HOURS * 3600
    if (time.time() - last_sell_times.get(mem_key, 0.0)) < cooldown_sec:
        return True
    last_sell_record = (
        db_session.query(TradeHistory)
        .filter_by(user_id=user_id, symbol=symbol_indodax, action="SELL")
        .order_by(TradeHistory.timestamp.desc())
        .first()
    )
    if last_sell_record and last_sell_record.timestamp:
        now_wib = get_wib_time().replace(tzinfo=None)
        last_ts = last_sell_record.timestamp.replace(tzinfo=None)
        db_elapsed = (now_wib - last_ts).total_seconds()
        if 0 <= db_elapsed < cooldown_sec:
            return True
    return False


def _finalize_sell_record(
    db_session,
    user_id: str,
    symbol_indodax: str,
    koin_utama: str,
    state,
    mem_key: str,
    entry_price: float,
    exit_price: float,
    buy_fee_pct: float,
    sell_fee_pct: float,
    amount_to_sell: float,
    strategy_before_sell: str,
    buy_ts: float,
    rsi_val: float,
    news_digest,
    user_ai_config: dict,
    mode_tag: str,
):
    """Catat realisasi SELL (Net-of-Fee PnL), notifikasi Telegram, reset state, dan refleksi AgentMemory."""
    pnl_info = compute_net_realized_pnl_pct(entry_price, exit_price, buy_fee_pct, sell_fee_pct)
    net_pnl = pnl_info["net_pnl_pct"]
    hold_minutes = max(0.0, (time.time() - buy_ts) / 60.0) if buy_ts > 0 else 0.0

    notifier.send_message(
        user_id,
        f"[{user_id}] 🔴 **SINYAL JUAL [{mode_tag}]!**\n"
        f"Target: {symbol_indodax}\n"
        f"Harga Exit: Rp {exit_price:,.0f}\n"
        f"Net-Fee PnL: {net_pnl:+.2f}% (Gross {pnl_info['gross_pnl_pct']:+.2f}%, Fee ~{pnl_info['fee_pct']:.2f}%)",
    )
    last_signals[mem_key] = "SELL"
    state.entry_price, state.highest_price_since_buy, state.last_buy_time, state.total_idr_invested, state.dca_completed_orders = 0.0, 0.0, 0.0, 0.0, 0
    last_sell_times[mem_key] = time.time()
    coin_entry_fee_pct.pop(mem_key, None)
    qty_str = f"{float(amount_to_sell):.8f}".rstrip("0").rstrip(".") if float(amount_to_sell or 0.0) > 0 else str(amount_to_sell)
    db_session.add(
        TradeHistory(
            user_id=user_id,
            symbol=symbol_indodax,
            action="SELL",
            price=exit_price,
            nominal=f"{qty_str} {koin_utama}",
            pnl_pct=net_pnl,
        )
    )
    try:
        record_post_trade_reflection(
            mixa,
            db_session,
            user_id,
            symbol_indodax,
            strategy_before_sell,
            entry_price,
            exit_price,
            net_pnl,
            rsi_val,
            hold_minutes,
            news_digest,
            user_ai_config,
        )
    except Exception as learn_err:
        logging.warning(f"[{user_id}] [{symbol_indodax}] Gagal mencatat refleksi AI: {learn_err}")

def get_memory_key(user_id, symbol):
    """Menghasilkan kunci unik (User + Koin) untuk memori cache."""
    return f"{user_id}_{symbol}"

def process_coin_for_user(user_id, symbol_indodax):
    """Fungsi Pekerja Tunggal yang memproses satu koin untuk satu user (Thread)."""
    # 1. Jeda Acak (Anti-Spam Indodax Rate Limit)
    time.sleep(random.uniform(0.1, 3.0))
    
    db_session = Session()
    try:
        mem_key = get_memory_key(user_id, symbol_indodax)
        
        # Inisialisasi memori jika belum ada
        if mem_key not in last_signals:
            last_signals[mem_key] = "HOLD"
            last_sell_times[mem_key] = 0.0
            last_mixa_times[mem_key] = time.time() - 900
            last_ai_eval_times[mem_key] = 0.0
            
        koin_utama = symbol_indodax.split('/')[0] # 'BTC'
        api_symbol = symbol_indodax.replace('/', '') # 'BTCIDR'
        
        # 2. Ambil State User
        state = db_session.query(BotState).filter_by(user_id=user_id, symbol=symbol_indodax).first()
        if not state or state.is_active != 1:
            return # Koin sudah tidak aktif, abaikan
            
        # 3. Ambil API Key Spesifik milik User
        api_conf = db_session.query(AppConfig).filter_by(user_id=user_id, key="INDODAX_API_KEY").first()
        sec_conf = db_session.query(AppConfig).filter_by(user_id=user_id, key="INDODAX_SECRET_KEY").first()
        
        if not api_conf or not sec_conf or not api_conf.value or not sec_conf.value:
            logging.warning(f"[{user_id}] [{symbol_indodax}] API Key belum diisi. Trading diabaikan.")
            return
            
        indodax_executor = IndodaxHandler(api_key=api_conf.value, secret_key=sec_conf.value, dry_run=DRY_RUN)
        
        coin_tp_pct = state.take_profit_pct
        coin_sl_pct = state.stop_loss_pct
        coin_buy_amount = state.buy_amount

        user_ai_config = load_user_ai_config(db_session, user_id)
        autonomy_cfg = load_user_autonomy_config(db_session, user_id)

        # ==== NEWS SCOUT AI (Global per user tiap 30 menit) ====
        if autonomy_cfg["ai_autonomous_enabled"]:
            with news_ai_lock:
                if time.time() - last_news_ai_times.get(user_id, 0.0) >= 1800:
                    try:
                        user_news_digests[user_id] = evaluate_news_scout_ai(
                            mixa, db_session, user_id, latest_news, user_ai_config
                        )
                        last_news_ai_times[user_id] = time.time()
                    except Exception as e:
                        logging.warning(f"[{user_id}] Gagal update News Scout AI: {e}")
        news_digest = user_news_digests.get(user_id)
        btc_regime = get_btc_regime_status(indodax_executor)
        
        # ==== PHASE 4: AUTOPILOT & QUANT RESEARCHER AI ====
        has_open_position = (state.entry_price or 0.0) > 0
        if getattr(state, 'use_autotune', 0) == 1:
            current_time = time.time()
            last_autotune = getattr(state, 'last_autotune_time', 0.0)
            if current_time - last_autotune > 4 * 3600:
                if has_open_position:
                    logging.info(f"[{user_id}] [{symbol_indodax}] Autopilot ditunda: sedang ada posisi terbuka.")
                    state.last_autotune_time = current_time - (3.5 * 3600)
                    db_session.commit()
                else:
                    logging.info(f"[{user_id}] [{symbol_indodax}] Memulai Evaluasi Autopilot (Tiap 4 Jam)...")
                    df_4h = indodax_executor.fetch_hidden_ohlcv(api_symbol, tf="240", limit=210)
                    if not df_4h.empty and len(df_4h) >= 200:
                        df_4h['tr0'] = abs(df_4h['high'] - df_4h['low'])
                        df_4h['tr1'] = abs(df_4h['high'] - df_4h['close'].shift())
                        df_4h['tr2'] = abs(df_4h['low'] - df_4h['close'].shift())
                        df_4h['tr'] = df_4h[['tr0', 'tr1', 'tr2']].max(axis=1)
                        atr = df_4h['tr'].rolling(window=14).mean().iloc[-1]
                        
                        sma_50 = df_4h['close'].rolling(window=50).mean().iloc[-1]
                        sma_200 = df_4h['close'].rolling(window=200).mean().iloc[-1]
                        price = float(df_4h.iloc[-1]['close'])
                        
                        atr_pct = (atr / price) * 100
                        
                        new_strategy = state.strategy
                        new_dca = getattr(state, 'use_dca', 0)
                        new_tp = state.take_profit_pct
                        new_sl = state.stop_loss_pct
                        new_ts = getattr(state, 'use_trailing_stop', 0)
                        new_ts_pct = float(getattr(state, 'trailing_stop_pct', 1.3) or 1.3)
                        new_droi = getattr(state, 'use_dynamic_roi', 0)
                        new_wr = getattr(state, 'use_whale_radar', 0)
                        new_tb = getattr(state, 'use_trailing_buy', 0)
                        proposed_regime = "SIDEWAYS"
                        note = ""
                        
                        if price < sma_200:
                            proposed_regime = "BEAR"
                            new_strategy, new_dca, new_tp, new_sl, new_ts, new_ts_pct, new_droi, new_wr, new_tb = "RSI Breakout", 0, 2.2, 2.5, 1, 1.2, 0, 1, 0
                            note = "BEAR MARKET: Beralih ke RSI Breakout Intraday (TP 2.2%, SL 2.5%, TS 1.2%)."
                        elif atr_pct < 1.0:
                            proposed_regime = "SIDEWAYS"
                            new_strategy, new_dca, new_tp, new_sl, new_ts, new_ts_pct, new_droi, new_wr, new_tb = "Bollinger Bands", 1, 2.0, 2.0, 1, 1.2, 1, 0, 1
                            note = f"SIDEWAYS: Volatilitas ({atr_pct:.2f}%) rendah. Beralih ke Bollinger Bands (Intraday TP 2.0%, TS 1.2%)."
                        elif price > sma_50:
                            proposed_regime = "BULL"
                            new_strategy, new_dca, new_tp, new_sl, new_ts, new_ts_pct, new_droi, new_wr, new_tb = "MA Crossover", 1, 3.0, 3.0, 1, 1.5, 1, 1, 1
                            note = "BULL MARKET: Beralih ke MA Crossover Intraday (TP 3.0%, SL 3.0%, TS 1.5%)."

                        if note and autonomy_cfg["ai_autonomous_enabled"]:
                            q_res = evaluate_quant_researcher_ai(
                                mixa,
                                db_session,
                                user_id,
                                symbol_indodax,
                                atr_pct,
                                price,
                                float(sma_50),
                                float(sma_200),
                                proposed_regime,
                                new_strategy,
                                new_tp,
                                new_sl,
                                user_ai_config,
                            )
                            new_strategy = q_res["strategy"]
                            new_tp = q_res["tp_pct"]
                            new_sl = q_res["sl_pct"]
                            note = f"{proposed_regime} (Quant AI): {q_res['note']}"
                        
                        if note and (new_strategy != state.strategy or new_tp != state.take_profit_pct):
                            state.strategy = new_strategy
                            state.use_dca = new_dca
                            state.take_profit_pct = new_tp
                            state.stop_loss_pct = new_sl
                            state.use_trailing_stop = new_ts
                            state.trailing_stop_pct = new_ts_pct
                            state.use_dynamic_roi = new_droi
                            state.use_whale_radar = new_wr
                            state.use_trailing_buy = new_tb
                            coin_tp_pct = new_tp
                            coin_sl_pct = new_sl
                            
                            notif = Notification(user_id=user_id, message=f"[{symbol_indodax}] AUTOPILOT: {note}", type="warning" if "BEAR" in note else "success" if "BULL" in note else "info")
                            db_session.add(notif)
                            logging.info(f"[{user_id}] [{symbol_indodax}] {note}")
                            
                        state.last_autotune_time = current_time
                        db_session.commit()
        
        logging.info(f"[{user_id}] [{symbol_indodax}] Mengambil grafik dari API Indodax...")
        df = indodax_executor.fetch_hidden_ohlcv(api_symbol, tf="15", limit=200)
        
        if df.empty:
            logging.warning(f"[{user_id}] [{symbol_indodax}] Gagal menarik grafik.")
            return

        df['RSI_14'] = compute_rsi(df['close'], period=14)
        rsi_val = float(df.iloc[-2]['RSI_14']) if len(df) >= 2 else float(df.iloc[-1]['RSI_14'])
            
        current_price_idr = float(df.iloc[-1]['close'])
        
        # ==== DYNAMIC STRATEGY ROUTING ====
        if state.strategy == "Gemini AI":
            current_time = time.time()
            if current_time - last_ai_eval_times[mem_key] >= 900: # Evaluasi tiap 15 menit
                current_pos = (state.entry_price or 0.0) > 0
                ai_result = mixa.get_ai_trading_signal(
                    df,
                    current_pos,
                    model_name=user_ai_config['model'],
                    news=latest_news,
                    ai_config=user_ai_config,
                )
                signal = ai_result.get('signal', 'HOLD')
                state.mixa_insight = f"[{signal}] {ai_result.get('reason', '')}"
                last_ai_eval_times[mem_key] = current_time
                db_session.commit()
            else:
                signal = "HOLD"
                
            # Fallback jika terjadi force sell oleh sistem lain (contoh: trailing stop nanti)
        else:
            if state.strategy == "RSI Breakout": strategy = RSIBreakoutStrategy(period=14)
            elif state.strategy == "Bollinger Bands": strategy = BollingerBandsStrategy(period=20)
            elif state.strategy == "Grid Trading": strategy = GridTradingStrategy(period=20)
            else: strategy = MovingAverageStrategy(fast_period=10, slow_period=50)
                
            signal = strategy.analyze(df)
        
        # ==== PHASE 1: MACRO TREND FILTER (4H) ====
        macro_4h_bearish = False
        if signal == "BUY" or autonomy_cfg["ai_autonomous_enabled"]:
            try:
                df_4h = indodax_executor.fetch_hidden_ohlcv(api_symbol, tf="240", limit=60)
                if not df_4h.empty and len(df_4h) >= 50:
                    sma_50_4h = df_4h['close'].rolling(window=50).mean().iloc[-1]
                    if current_price_idr < sma_50_4h:
                        macro_4h_bearish = True
                        if signal == "BUY" and getattr(state, 'use_macro_trend', 0) == 1:
                            logging.warning(f"[{user_id}] [{symbol_indodax}] Tren Makro Bearish. Sinyal BUY dibatalkan (Fakeout dicegah)!")
                            signal = "HOLD"
            except Exception as e:
                pass
                
        # ==== PHASE 3: WHALE RADAR (ORDERBOOK) ====
        whale_ratio = 0.0
        if signal == "BUY" and getattr(state, 'use_whale_radar', 0) == 1:
            try:
                imbalance = indodax_executor.get_orderbook_imbalance(symbol_indodax, depth_pct=2.0)
                whale_ratio = float(imbalance.get('ratio', 0.0) or 0.0)
                if whale_ratio >= 3.0:
                    logging.warning(f"[{user_id}] [{symbol_indodax}] WHALE RADAR ALERT! Tembok Jual {whale_ratio:.1f}x. BUY ditahan.")
                    signal = "HOLD"
            except Exception:
                pass
                
        # ==== PHASE 2: TRAILING BUY ====
        if getattr(state, 'use_trailing_buy', 0) == 1 and (state.entry_price or 0.0) == 0.0:
            is_active = getattr(state, 'trailing_buy_active', 0) == 1
            lowest_price = getattr(state, 'trailing_buy_lowest_price', 0.0)
            bounce_pct = getattr(state, 'trailing_buy_pct', 1.0)
            
            if signal == "SELL" and is_active:
                state.trailing_buy_active, state.trailing_buy_lowest_price = 0, 0.0
            elif signal == "BUY" and not is_active:
                state.trailing_buy_active, state.trailing_buy_lowest_price, signal = 1, current_price_idr, "HOLD"
            elif is_active:
                if current_price_idr < lowest_price:
                    state.trailing_buy_lowest_price, signal = current_price_idr, "HOLD"
                else:
                    bounce_threshold = lowest_price * (1 + (bounce_pct / 100.0))
                    if current_price_idr >= bounce_threshold:
                        state.trailing_buy_active, state.trailing_buy_lowest_price, signal = 0, 0.0, "BUY"
                    else:
                        signal = "HOLD"

        # ==== SINKRONISASI SALDO AKTUAL & SELF-HEALING ENTRY PRICE (SEBELUM TP/SL/DCA) ====
        bal_details = indodax_executor.get_balance_details()
        balances_ok = bool(bal_details.get("ok"))
        balances = bal_details.get("free", {}) if balances_ok else {}
        total_balances = bal_details.get("total", {}) if balances_ok else {}
        idr_bal = float(balances.get('IDR', 0.0) or 0.0)
        asset_bal = float(balances.get(koin_utama, 0.0) or 0.0)
        total_asset_bal = float(total_balances.get(koin_utama, asset_bal) or asset_bal)
        estimated_value_idr = asset_bal * current_price_idr
        estimated_total_value_idr = total_asset_bal * current_price_idr

        # Rekonsiliasi pending Maker BUY / DCA order yang terisi atau kedaluwarsa
        if mem_key in pending_buy_order_times and not DRY_RUN:
            bmeta = pending_buy_meta.get(mem_key) or {}
            prev_qty = float(bmeta.get("prev_qty") or 0.0)
            is_dca_pending = bool(bmeta.get("is_dca", False))
            delta_qty = max(0.0, total_asset_bal - prev_qty)
            has_open_buy = indodax_executor.has_open_orders(symbol_indodax)

            if balances_ok and (delta_qty * current_price_idr >= 1000.0) and (not has_open_buy or delta_qty * current_price_idr >= 10000.0):
                local_trades_fill = (
                    db_session.query(TradeHistory)
                    .filter_by(user_id=user_id, symbol=symbol_indodax)
                    .order_by(TradeHistory.timestamp.asc(), TradeHistory.id.asc())
                    .all()
                )
                rec_fill = reconcile_position_entry_price(
                    state,
                    total_asset_bal,
                    current_price_idr,
                    indodax_executor=indodax_executor,
                    force_trade_sync=True,
                    has_open_orders=has_open_buy,
                    allow_clear_zero_balance=False,
                    local_trades=local_trades_fill,
                )
                if rec_fill.get("reason") != "synced_from_trade_history":
                    fallback_lp = float(bmeta.get("limit_price") or current_price_idr)
                    new_avg, new_qty, new_cost = compute_weighted_average_entry(
                        prev_qty,
                        float(state.entry_price or 0.0),
                        delta_qty,
                        fallback_lp,
                    )
                    if new_avg > 0:
                        state.entry_price = new_avg
                        state.total_idr_invested = round((total_asset_bal if total_asset_bal > 0 else new_qty) * new_avg, 2)
                        state.highest_price_since_buy = max(float(state.highest_price_since_buy or 0.0), new_avg, current_price_idr)
                if not has_open_buy:
                    pending_buy_order_times.pop(mem_key, None)
                    pending_buy_meta.pop(mem_key, None)
                    fill_nom_idr = delta_qty * float(state.entry_price or current_price_idr)
                    if is_dca_pending:
                        dca_stage = int(bmeta.get("dca_stage") or ((state.dca_completed_orders or 0) + 1))
                        state.dca_completed_orders = max(int(state.dca_completed_orders or 0), dca_stage)
                        db_session.add(TradeHistory(
                            user_id=user_id,
                            symbol=symbol_indodax,
                            action=f"BUY (DCA {dca_stage})",
                            price=float(bmeta.get("limit_price") or state.entry_price or current_price_idr),
                            nominal=f"Rp {fill_nom_idr:,.0f}",
                        ))
                    else:
                        if float(state.last_buy_time or 0.0) <= 0.0:
                            state.last_buy_time = time.time()
                        db_session.add(TradeHistory(
                            user_id=user_id,
                            symbol=symbol_indodax,
                            action="BUY",
                            price=float(state.entry_price or current_price_idr),
                            nominal=f"Rp {fill_nom_idr:,.0f}",
                        ))
                else:
                    # Sebagian sudah terisi, perbarui baseline prev_qty untuk sisa order
                    bmeta["prev_qty"] = total_asset_bal
                    pending_buy_meta[mem_key] = bmeta
                db_session.commit()
            elif not has_open_buy and balances_ok and (delta_qty * current_price_idr < 1000.0):
                pending_buy_order_times.pop(mem_key, None)
                pending_buy_meta.pop(mem_key, None)
                if (state.entry_price or 0.0) <= 0.0:
                    last_signals[mem_key] = "HOLD"
            elif (time.time() - pending_buy_order_times[mem_key] >= 1800) or (signal == "SELL" and not is_dca_pending):
                indodax_executor.cancel_all_open_orders(symbol_indodax)
                pending_buy_order_times.pop(mem_key, None)
                pending_buy_meta.pop(mem_key, None)
                if (state.entry_price or 0.0) <= 0.0:
                    last_signals[mem_key] = "HOLD"

        # Self-healing entry_price / total_idr_invested (3-tier: Indodax v2 -> local TradeHistory -> extreme failsafe) sebelum risiko & SL dievaluasi
        if not DRY_RUN and balances_ok and mem_key not in pending_sell_order_times:
            has_open_ord_check = (mem_key in pending_buy_order_times) or (
                estimated_total_value_idr < 1000.0
                and (state.entry_price or 0.0) > 0.0
                and indodax_executor.has_open_orders(symbol_indodax)
            )
            cur_ep_check = float(state.entry_price or 0.0)
            cur_inv_check = float(state.total_idr_invested or 0.0)
            expected_inv_check = total_asset_bal * cur_ep_check
            needs_local_trades = (
                total_asset_bal > 0.0
                and current_price_idr > 0.0
                and estimated_total_value_idr >= 10000.0
                and (
                    cur_ep_check <= 0.0
                    or cur_ep_check > current_price_idr * 1.25
                    or cur_ep_check < current_price_idr * 0.75
                    or (cur_inv_check > 0.0 and abs(cur_inv_check - expected_inv_check) / max(1.0, expected_inv_check) > 0.05)
                )
            )
            local_trades = (
                db_session.query(TradeHistory)
                .filter_by(user_id=user_id, symbol=symbol_indodax)
                .order_by(TradeHistory.timestamp.asc(), TradeHistory.id.asc())
                .all()
            ) if needs_local_trades else None
            rec_state = reconcile_position_entry_price(
                state,
                total_asset_bal,
                current_price_idr,
                indodax_executor=indodax_executor,
                force_trade_sync=False,
                has_open_orders=has_open_ord_check,
                allow_clear_zero_balance=True,
                local_trades=local_trades,
            )
            if rec_state.get("changed"):
                if rec_state.get("reason") == "cleared_empty_position":
                    coin_entry_fee_pct.pop(mem_key, None)
                    last_signals[mem_key] = "HOLD"
                db_session.commit()

            # Catat penjualan manual eksternal di Indodax secara idempoten ke TradeHistory
            if balances_ok and estimated_total_value_idr < 1000.0 and not has_open_ord_check:
                man_sync = sync_external_manual_sell_history(
                    db_session,
                    user_id,
                    state,
                    current_price_idr,
                    total_asset_bal,
                    has_open_orders=False,
                    old_entry_price=float(rec_state.get("old_entry_price") or 0.0) if rec_state.get("reason") == "cleared_empty_position" else 0.0,
                    prev_invested_idr=float(rec_state.get("prev_total_idr_invested") or 0.0) if rec_state.get("reason") == "cleared_empty_position" else 0.0,
                    indodax_executor=indodax_executor,
                )
                if man_sync.get("recorded") or man_sync.get("signal_cleared"):
                    last_signals[mem_key] = "HOLD"
                    db_session.commit()

        # Guard maintenance pair Indodax (mis. DOGE sedang maintenance)
        if not DRY_RUN:
            maint = is_pair_in_maintenance(symbol_indodax)
            if maint.get("is_maintenance") or maint.get("is_suspended"):
                status_word = "suspended" if maint.get("is_suspended") else "maintenance"
                logging.info(f"[{user_id}] [{symbol_indodax}] Pair sedang {status_word} di Indodax — sinyal HOLD & eksekusi ditunda.")
                last_signals[mem_key] = "HOLD"
                state.current_price = current_price_idr
                state.signal = "HOLD"
                state.mode = status_mode
                state.mixa_insight = f"[{symbol_indodax}] Pair sedang {status_word} di Indodax — eksekusi BUY/SELL ditunda otomatis hingga normal."
                if balances_ok:
                    state.balances = json.dumps(build_persisted_balances_payload(bal_details))
                df_history = df.tail(50).copy()
                df_history = df_history.assign(timestamp=df_history['timestamp'].astype(str))
                state.chart_data = df_history.to_json(orient='records')
                state.last_update = get_wib_time()
                upsert_agent_state(
                    db_session,
                    user_id=user_id,
                    agent_id=coin_specialist_id(symbol_indodax),
                    symbol=symbol_indodax,
                    role=f"Coin Execution Specialist ({symbol_indodax})",
                    state="alert",
                    action="HOLD",
                    confidence=100,
                    position_size_mult=1.0,
                    headline=f"{symbol_indodax} sedang {status_word} di Indodax — eksekusi ditunda otomatis.",
                    commit=False,
                )
                if time.time() - last_maint_notif_times.get(mem_key, 0.0) >= 1800:
                    db_session.add(Notification(
                        user_id=user_id,
                        message=f"[{symbol_indodax}] Pair sedang {status_word} di Indodax. Sinyal ditahan ke HOLD hingga normal.",
                        type="warning",
                    ))
                    last_maint_notif_times[mem_key] = time.time()
                db_session.commit()
                return

        # Reset stale last_signals == "SELL" jika masih memegang posisi valid & tidak ada pending sell order
        if (
            balances_ok
            and estimated_total_value_idr >= 10000
            and float(state.entry_price or 0.0) > 0.0
            and mem_key not in pending_sell_order_times
            and last_signals.get(mem_key) == "SELL"
        ):
            logging.info(
                f"[{user_id}] [{symbol_indodax}] Reset stale last_signals SELL -> HOLD (posisi aktif masih dipegang: Rp {estimated_total_value_idr:,.0f})."
            )
            last_signals[mem_key] = "HOLD"

        # ==== RISK MANAGEMENT (TP/SL) ====
        entry_price = state.entry_price or 0.0
        is_hard_risk_exit = False
        if entry_price > 0:
            highest_price = state.highest_price_since_buy or 0.0
            if current_price_idr > highest_price:
                state.highest_price_since_buy = current_price_idr
                highest_price = current_price_idr
                
            pnl_pct = ((current_price_idr - entry_price) / entry_price) * 100
            
            # Dynamic ROI
            dynamic_target_pct = coin_tp_pct
            if state.use_dynamic_roi and state.dynamic_roi_config and getattr(state, 'last_buy_time', 0):
                try:
                    roi_rules = json.loads(state.dynamic_roi_config)
                    minutes_held = (time.time() - state.last_buy_time) / 60.0
                    for min_str in sorted(roi_rules.keys(), key=int, reverse=True):
                        if minutes_held >= int(min_str):
                            dynamic_target_pct = float(roi_rules[min_str])
                            break
                    if pnl_pct >= dynamic_target_pct:
                        signal = "SELL"
                        is_hard_risk_exit = True
                except:
                    pass
            
            # DCA / Safety Orders
            if signal != "SELL" and state.use_dca:
                dca_count = state.dca_completed_orders or 0
                max_orders = state.dca_max_orders or 3
                has_pending_dca_or_order = (mem_key in pending_buy_order_times) or (
                    (not DRY_RUN) and indodax_executor.has_open_orders(symbol_indodax)
                )
                if dca_count < max_orders and not has_pending_dca_or_order:
                    step_pct = state.dca_step_pct or 3.0
                    drop_threshold = step_pct * (dca_count + 1)
                    
                    if pnl_pct <= -drop_threshold:
                        volume_scale = state.dca_volume_scale or 1.0
                        dca_amount = coin_buy_amount * (volume_scale ** dca_count)
                        idr_bal_dca = idr_bal if balances_ok else indodax_executor.get_balance().get('IDR', 0)
                        
                        if (idr_bal_dca >= dca_amount and dca_amount >= INDODAX_MIN_ORDER_IDR) or DRY_RUN:
                            dca_approved = True
                            dca_limit_price = None
                            if autonomy_cfg["ai_autonomous_enabled"]:
                                dca_gate = evaluate_dca_gatekeeper_ai(
                                    mixa,
                                    db_session,
                                    user_id,
                                    symbol_indodax,
                                    df,
                                    state,
                                    current_price_idr,
                                    pnl_pct,
                                    rsi_val,
                                    dca_count,
                                    dca_amount,
                                    news_digest,
                                    user_ai_config,
                                    btc_regime=btc_regime,
                                )
                                dca_approved = bool(dca_gate.get("approve", True))
                                dca_limit_price = dca_gate.get("target_dca_price")
                                if not dca_approved:
                                    logging.warning(
                                        f"[{user_id}] [{symbol_indodax}] DCA #{dca_count+1} DIVETO AI: {dca_gate.get('reason')}"
                                    )
                            if dca_approved:
                                prev_total_qty = total_asset_bal
                                order = indodax_executor.place_buy_order(
                                    symbol_indodax, dca_amount, limit_price=dca_limit_price
                                )
                                if order:
                                    dca_exec_p = float(
                                        order.get("actual_fill_price") or order.get("executed_limit_price") or current_price_idr
                                    ) if isinstance(order, dict) else current_price_idr
                                    if dca_exec_p <= 0:
                                        dca_exec_p = current_price_idr

                                    if DRY_RUN:
                                        prev_sim_qty = (
                                            (float(state.total_idr_invested or 0.0) / entry_price)
                                            if (float(state.total_idr_invested or 0.0) > 0 and entry_price > 0)
                                            else 0.0
                                        )
                                        sim_add_qty = dca_amount / dca_exec_p
                                        new_avg_price, _new_qty, new_cost = compute_weighted_average_entry(
                                            prev_sim_qty, entry_price, sim_add_qty, dca_exec_p, added_cost_idr=dca_amount
                                        )
                                        state.entry_price = new_avg_price
                                        state.highest_price_since_buy = max(new_avg_price, current_price_idr)
                                        state.total_idr_invested = new_cost
                                        state.dca_completed_orders = dca_count + 1
                                        entry_price = new_avg_price
                                        pnl_pct = ((current_price_idr - entry_price) / entry_price) * 100
                                        msg = f"[{user_id}] 🛒 **DCA / SAFETY ORDER!**\nTarget: {symbol_indodax}\nTahap: #{dca_count+1}\nNominal: Rp {dca_amount:,.0f}"
                                        notifier.send_message(user_id, msg)
                                        db_session.add(TradeHistory(user_id=user_id, symbol=symbol_indodax, action=f"BUY (DCA {dca_count+1})", price=dca_exec_p, nominal=f"Rp {dca_amount:,.0f}"))
                                        db_session.commit()
                                    else:
                                        is_filled = bool(order.get("is_fully_filled", False)) if isinstance(order, dict) else False
                                        receive_base = float(order.get("receive_base") or 0.0) if isinstance(order, dict) else 0.0
                                        spend_rp = float(order.get("spend_rp") or 0.0) if isinstance(order, dict) else 0.0
                                        if not is_filled:
                                            time.sleep(2)
                                        post_details = indodax_executor.get_balance_details(force_refresh=True)
                                        if post_details.get("ok"):
                                            bal_details = post_details
                                            balances_ok = True
                                            balances = bal_details.get("free", {})
                                            total_balances = bal_details.get("total", {})
                                            idr_bal = float(balances.get('IDR', 0.0) or 0.0)
                                            asset_bal = float(balances.get(koin_utama, 0.0) or 0.0)
                                            total_asset_bal = float(total_balances.get(koin_utama, asset_bal) or asset_bal)
                                            estimated_value_idr = asset_bal * current_price_idr
                                            estimated_total_value_idr = total_asset_bal * current_price_idr

                                        delta_qty = max(0.0, total_asset_bal - prev_total_qty)
                                        actual_added_qty = max(receive_base, delta_qty)
                                        actual_added_val = actual_added_qty * dca_exec_p

                                        if actual_added_val >= 1000.0:
                                            # Hanya perbarui rata-rata dari kuantitas yang BENAR-BENAR terisi!
                                            actual_added_cost = (
                                                spend_rp
                                                if (spend_rp > 0 and receive_base > 0 and delta_qty <= receive_base * 1.05)
                                                else actual_added_val
                                            )
                                            new_avg_price, _new_qty, new_cost = compute_weighted_average_entry(
                                                prev_total_qty,
                                                entry_price,
                                                actual_added_qty,
                                                dca_exec_p,
                                                added_cost_idr=actual_added_cost,
                                            )
                                            state.entry_price = new_avg_price
                                            state.highest_price_since_buy = max(new_avg_price, current_price_idr)
                                            state.total_idr_invested = round(
                                                (total_asset_bal * new_avg_price) if total_asset_bal > 0 else new_cost, 2
                                            )
                                            state.dca_completed_orders = dca_count + 1
                                            entry_price = new_avg_price
                                            pnl_pct = ((current_price_idr - entry_price) / entry_price) * 100
                                            msg = f"[{user_id}] 🛒 **DCA / SAFETY ORDER TERISI!**\nTarget: {symbol_indodax}\nTahap: #{dca_count+1}\nNominal Terisi: Rp {actual_added_cost:,.0f}\nEntry Avg Baru: Rp {new_avg_price:,.0f}"
                                            notifier.send_message(user_id, msg)
                                            db_session.add(TradeHistory(user_id=user_id, symbol=symbol_indodax, action=f"BUY (DCA {dca_count+1})", price=dca_exec_p, nominal=f"Rp {actual_added_cost:,.0f}"))
                                            if not is_filled:
                                                pending_buy_order_times[mem_key] = time.time()
                                                pending_buy_meta[mem_key] = {
                                                    "limit_price": dca_exec_p,
                                                    "amount_idr": dca_amount,
                                                    "prev_qty": total_asset_bal,
                                                    "is_dca": True,
                                                    "dca_stage": dca_count + 1,
                                                }
                                            db_session.commit()
                                        else:
                                            # Order Maker DCA masih resting (belum terisi): JANGAN gelembungkan total_idr_invested / entry_price!
                                            pending_buy_order_times[mem_key] = time.time()
                                            pending_buy_meta[mem_key] = {
                                                "limit_price": dca_exec_p,
                                                "amount_idr": dca_amount,
                                                "prev_qty": prev_total_qty,
                                                "is_dca": True,
                                                "dca_stage": dca_count + 1,
                                            }
                                            notifier.send_message(
                                                user_id,
                                                f"[{user_id}] 🟡 **ORDER DCA MAKER #{dca_count+1} DIPASANG!**\nTarget: {symbol_indodax}\nHarga Limit: Rp {dca_exec_p:,.0f}\nNominal: Rp {dca_amount:,.0f}\nMenunggu terisi (entry price tidak diubah sebelum terisi).",
                                            )
            
            # Trailing Stop Loss (Hanya aktif setelah profit puncak melewati threshold aktivasi)
            if signal != "SELL" and getattr(state, 'use_trailing_stop', 0):
                if highest_price > 0 and entry_price > 0:
                    peak_pnl_pct = ((highest_price - entry_price) / entry_price) * 100
                    if peak_pnl_pct >= TRAILING_ACTIVATION_PCT:
                        eff_ts_pct = float(state.trailing_stop_pct or 2.0)
                        profit_target = max(0.0, float(autonomy_cfg.get("daily_profit_target_pct", 1.5) or 0.0))
                        if autonomy_cfg.get("daily_profit_lock_enabled", True) and profit_target > 0.0:
                            try:
                                daily_realized = float(
                                    build_db_learning_context(db_session, user_id, symbol_indodax)["daily_realized_pnl_pct"]
                                )
                                if daily_realized >= profit_target:
                                    eff_ts_pct = min(eff_ts_pct, 1.0)
                            except Exception:
                                pass
                        if ((highest_price - current_price_idr) / highest_price) * 100 >= eff_ts_pct:
                            signal = "SELL"
                            is_hard_risk_exit = True
            
            # Fixed TP/SL
            if signal != "SELL":
                if pnl_pct <= -coin_sl_pct:
                    signal = "SELL"
                    is_hard_risk_exit = True
                elif not getattr(state, 'use_dynamic_roi', 0) and pnl_pct >= coin_tp_pct:
                    signal = "SELL"
                    is_hard_risk_exit = True
        
        # Cooldown Logic (RAM + Database agar tahan restart container)
        if signal == "BUY":
            if _is_coin_in_cooldown(db_session, user_id, symbol_indodax, mem_key):
                logging.info(f"[{user_id}] [{symbol_indodax}] Sinyal BUY ditahan (masa cooldown aktif).")
                signal = "HOLD"

        # Jangan tampilkan atau teruskan sinyal SELL jika tidak memegang posisi koin
        if signal == "SELL" and not DRY_RUN and balances_ok and estimated_total_value_idr < 10000.0 and float(state.entry_price or 0.0) <= 0.0:
            signal = "HOLD"
            is_hard_risk_exit = False

        # ==== MULTI-AGENT AI COMMITTEE & FUND MANAGER GATEKEEPER (PROAKTIF) ====
        effective_buy_amount = coin_buy_amount
        committee = None
        if autonomy_cfg["ai_autonomous_enabled"]:
            candle_move_pct = 0.0
            if len(df) >= 3 and float(df.iloc[-3]['close'] or 0.0) > 0:
                last_c = float(df.iloc[-2]['close'])
                prev_c = float(df.iloc[-3]['close'])
                candle_move_pct = abs((last_c - prev_c) / prev_c * 100.0)
            cur_unrealized_pnl = ((current_price_idr - entry_price) / entry_price * 100.0) if entry_price > 0 else 0.0
            since_last_comm = time.time() - last_committee_times.get(mem_key, 0.0)
            committee_due = (last_committee_times.get(mem_key, 0.0) == 0.0) or (since_last_comm >= 600)
            event_triggered = (since_last_comm >= 180) and (
                candle_move_pct >= 1.2
                or rsi_val <= 38.0
                or rsi_val >= 68.0
                or (entry_price > 0 and (cur_unrealized_pnl >= 1.5 or cur_unrealized_pnl <= -2.0))
            )
            should_consult_committee = (
                signal == "BUY"
                or (signal == "SELL" and not is_hard_risk_exit)
                or committee_due
                or event_triggered
            )
            if should_consult_committee:
                if (
                    whale_ratio == 0.0
                    and float(state.entry_price or 0.0) > 0.0
                    and getattr(state, 'use_whale_radar', 0) == 1
                ):
                    try:
                        imbalance = indodax_executor.get_orderbook_imbalance(symbol_indodax, depth_pct=2.0)
                        whale_ratio = float(imbalance.get('ratio', 0.0) or 0.0)
                    except Exception:
                        pass
                committee = evaluate_coin_committee_ai(
                    mixa,
                    db_session,
                    user_id,
                    symbol_indodax,
                    df,
                    state,
                    signal,
                    current_price_idr,
                    rsi_val,
                    whale_ratio,
                    news_digest,
                    user_ai_config,
                    autonomy_cfg,
                    btc_regime=btc_regime,
                    macro_4h_bearish=macro_4h_bearish,
                )
                last_committee_times[mem_key] = time.time()
                if committee.get("used_ai"):
                    state.mixa_insight = committee["strategist_headline"]
                    if not is_hard_risk_exit:
                        min_conf_req = int(autonomy_cfg.get("ai_min_confidence", 60))
                        has_open_pos_now = (float(state.entry_price or 0.0) > 0.0)
                        if signal == "BUY":
                            if committee["fund_manager_decision"] == "VETO" or committee["final_signal"] != "BUY":
                                logging.warning(
                                    f"[{user_id}] [{symbol_indodax}] AI FUND MANAGER VETO BUY: {committee['fund_manager_headline']}"
                                )
                                signal = "HOLD"
                            else:
                                mult = float(committee.get("position_size_mult", 1.0) or 1.0)
                                effective_buy_amount = max(INDODAX_MIN_ORDER_IDR, round(coin_buy_amount * max(0.5, min(1.25, mult)), 0))
                        elif signal == "HOLD" and not has_open_pos_now:
                            if (
                                committee["fund_manager_decision"] == "APPROVE"
                                and committee["final_signal"] == "BUY"
                                and committee.get("risk_verdict") != "VETO"
                                and int(committee.get("confidence", 0)) >= min_conf_req
                            ):
                                if not _is_coin_in_cooldown(db_session, user_id, symbol_indodax, mem_key):
                                    signal = "BUY"
                                    mult = float(committee.get("position_size_mult", 1.0) or 1.0)
                                    effective_buy_amount = max(INDODAX_MIN_ORDER_IDR, round(coin_buy_amount * max(0.5, min(1.25, mult)), 0))
                                    logging.info(
                                        f"[{user_id}] [{symbol_indodax}] [AI-INITIATED BUY] Conf {committee['confidence']}%: {committee['fund_manager_headline']}"
                                    )
                        elif signal == "HOLD" and has_open_pos_now:
                            if (
                                committee["fund_manager_decision"] == "APPROVE"
                                and committee["final_signal"] == "SELL"
                                and int(committee.get("confidence", 0)) >= min_conf_req
                            ):
                                signal = "SELL"
                                logging.info(
                                    f"[{user_id}] [{symbol_indodax}] [AI-PROACTIVE SELL] Conf {committee['confidence']}%: {committee['fund_manager_headline']}"
                                )
                        elif signal == "SELL" and committee["fund_manager_decision"] in ("VETO", "HOLD") and committee["final_signal"] == "HOLD":
                            logging.info(
                                f"[{user_id}] [{symbol_indodax}] AI FUND MANAGER tahan SELL diskresioner: {committee['fund_manager_headline']}"
                            )
                            signal = "HOLD"

        # ==== HARD SAFETY RAILS (NON-OVERRIDABLE) ====
        if signal == "BUY":
            max_c_conf = db_session.query(AppConfig).filter_by(user_id=user_id, key="MAX_ACTIVE_COINS").first()
            max_open_pos = int(max_c_conf.value) if max_c_conf and max_c_conf.value else 5
            rails = check_hard_safety_rails(
                db_session, user_id, symbol_indodax, autonomy_cfg, max_open_positions=max_open_pos, btc_regime=btc_regime
            )
            if not rails["allow_buy"]:
                signal = "HOLD"
                logging.warning(f"[{user_id}] [{symbol_indodax}] HARD SAFETY RAIL BLOCK BUY: {rails['reason']}")
                upsert_agent_state(
                    db_session,
                    user_id=user_id,
                    agent_id="risk_officer",
                    symbol=symbol_indodax,
                    role="Risk Officer AI",
                    state="alert",
                    action="VETO",
                    confidence=100,
                    position_size_mult=1.0,
                    headline=rails["reason"],
                    commit=False,
                )
                if time.time() - last_rail_notif_times.get(mem_key, 0.0) >= 1800:
                    db_session.add(
                        Notification(
                            user_id=user_id,
                            message=f"[{symbol_indodax}] PROTEKSI RISIKO: {rails['reason']}",
                            type="warning",
                        )
                    )
                    last_rail_notif_times[mem_key] = time.time()
                db_session.commit()

        logging.info(f"[{user_id}] [{symbol_indodax}] Harga: Rp {current_price_idr:,.0f} | Sinyal: {signal}")

        # Eksekusi Beli / Jual (bal_details sudah ditarik & direkonsiliasi di atas)
        skip_sell_execution = False
        force_taker_sell = False
        if mem_key in pending_sell_order_times:
            has_open_sell = indodax_executor.has_open_orders(symbol_indodax)
            if balances_ok and estimated_total_value_idr < 10000 and not has_open_sell:
                meta = pending_sell_meta.pop(mem_key, {})
                pending_sell_order_times.pop(mem_key, None)
                _finalize_sell_record(
                    db_session=db_session,
                    user_id=user_id,
                    symbol_indodax=symbol_indodax,
                    koin_utama=koin_utama,
                    state=state,
                    mem_key=mem_key,
                    entry_price=float(meta.get("entry_price") or state.entry_price or 0.0),
                    exit_price=float(meta.get("sell_price") or current_price_idr),
                    buy_fee_pct=float(meta.get("buy_fee_pct", INDODAX_MAKER_FEE_PCT)),
                    sell_fee_pct=float(meta.get("sell_fee_pct", INDODAX_MAKER_FEE_PCT)),
                    amount_to_sell=float(meta.get("amount_base") or 0.0),
                    strategy_before_sell=meta.get("strategy") or state.strategy or "MA Crossover",
                    buy_ts=float(meta.get("buy_ts") or state.last_buy_time or 0.0),
                    rsi_val=float(meta.get("rsi_val") or rsi_val),
                    news_digest=news_digest,
                    user_ai_config=user_ai_config,
                    mode_tag="MAKER FILLED",
                )
                post_details = indodax_executor.get_balance_details(force_refresh=True)
                if post_details.get("ok"):
                    bal_details = post_details
                    balances_ok = True
                skip_sell_execution = True
            else:
                elapsed_sell = time.time() - pending_sell_order_times[mem_key]
                cur_ep = float(state.entry_price or 0.0)
                dropped_to_sl = bool(
                    is_hard_risk_exit
                    and cur_ep > 0
                    and ((current_price_idr - cur_ep) / cur_ep * 100.0) <= -coin_sl_pct
                )
                if elapsed_sell >= 300 or dropped_to_sl:
                    logging.warning(
                        f"[{user_id}] [{symbol_indodax}] Maker SELL timeout/SL ({elapsed_sell:.0f}s) — fallback ke Urgent Taker SELL."
                    )
                    indodax_executor.cancel_all_open_orders(symbol_indodax)
                    time.sleep(1)
                    pending_sell_order_times.pop(mem_key, None)
                    pending_sell_meta.pop(mem_key, None)
                    signal = "SELL"
                    is_hard_risk_exit = True
                    force_taker_sell = True
                    last_signals[mem_key] = "HOLD"
                else:
                    skip_sell_execution = True

        if signal == "BUY" and last_signals[mem_key] != "BUY":
            if not DRY_RUN and idr_bal >= INDODAX_MIN_ORDER_IDR:
                _min_idr, max_idr, _ = compute_coin_capital_bounds(idr_bal)
                if effective_buy_amount > max_idr:
                    adjusted_amt = max(INDODAX_MIN_ORDER_IDR, round(max_idr, 0))
                    logging.info(
                        f"[{user_id}] [{symbol_indodax}] [SMALL-BALANCE AUTO-FIT] Menyesuaikan modal Rp {effective_buy_amount:,.0f} -> Rp {adjusted_amt:,.0f} (saldo IDR Rp {idr_bal:,.0f})."
                    )
                    effective_buy_amount = adjusted_amt

            if (idr_bal >= effective_buy_amount and effective_buy_amount >= INDODAX_MIN_ORDER_IDR) or DRY_RUN:
                target_buy_price = float((committee or {}).get("target_buy_price") or 0.0)
                if target_buy_price <= 0:
                    spec_row = db_session.query(AgentCycleState).filter_by(
                        user_id=user_id, agent_id=coin_specialist_id(symbol_indodax)
                    ).first()
                    if spec_row and spec_row.details_json:
                        try:
                            det = json.loads(spec_row.details_json)
                            target_buy_price = float(det.get("target_buy_price") or 0.0)
                        except Exception:
                            target_buy_price = 0.0

                indodax_executor.cancel_all_open_orders(symbol_indodax)
                time.sleep(1)
                prev_total_qty_buy = total_asset_bal
                buy_order = indodax_executor.place_buy_order(
                    symbol_indodax,
                    effective_buy_amount,
                    limit_price=target_buy_price if target_buy_price > 0 else None,
                    prefer_maker=True,
                )
                if buy_order:
                    exec_price = float(
                        buy_order.get("actual_fill_price") or buy_order.get("executed_limit_price") or 0.0
                    ) if isinstance(buy_order, dict) else 0.0
                    if exec_price <= 0:
                        exec_price = current_price_idr
                    buy_mode_label = str(buy_order.get("order_mode") or "maker").upper() if isinstance(buy_order, dict) else "MAKER"
                    coin_entry_fee_pct[mem_key] = float(
                        buy_order.get("estimated_fee_pct") or INDODAX_MAKER_FEE_PCT
                    ) if isinstance(buy_order, dict) else INDODAX_MAKER_FEE_PCT
                    last_signals[mem_key] = "BUY"

                    if DRY_RUN:
                        notifier.send_message(
                            user_id,
                            f"[{user_id}] 🟢 **SINYAL BELI (SMART {buy_mode_label})!**\nTarget: {symbol_indodax}\nHarga Limit/Fill: Rp {exec_price:,.0f}\nNominal: Rp {effective_buy_amount:,.0f}",
                        )
                        state.entry_price = exec_price
                        state.highest_price_since_buy = exec_price
                        state.last_buy_time = time.time()
                        state.total_idr_invested = effective_buy_amount
                        state.dca_completed_orders = 0
                        db_session.add(TradeHistory(user_id=user_id, symbol=symbol_indodax, action="BUY", price=exec_price, nominal=f"Rp {effective_buy_amount:,.0f}"))
                    else:
                        is_filled = bool(buy_order.get("is_fully_filled", False)) if isinstance(buy_order, dict) else False
                        receive_base = float(buy_order.get("receive_base") or 0.0) if isinstance(buy_order, dict) else 0.0
                        spend_rp = float(buy_order.get("spend_rp") or 0.0) if isinstance(buy_order, dict) else 0.0
                        post_details = indodax_executor.get_balance_details(force_refresh=True)
                        post_total_qty = prev_total_qty_buy + receive_base
                        if post_details.get("ok"):
                            bal_details = post_details
                            balances_ok = True
                            post_total_qty = float((post_details.get("total") or {}).get(koin_utama, 0.0) or 0.0)
                        delta_qty_buy = max(0.0, post_total_qty - prev_total_qty_buy)
                        filled_qty_buy = max(receive_base, delta_qty_buy)
                        use_spend_rp = (
                            spend_rp > 0.0
                            and receive_base > 0.0
                            and delta_qty_buy <= receive_base * 1.05
                        )
                        filled_val_idr = spend_rp if use_spend_rp else (filled_qty_buy * exec_price)

                        if filled_val_idr >= 1000.0:
                            new_avg_buy, new_qty_buy, _new_cost_buy = compute_weighted_average_entry(
                                prev_total_qty_buy,
                                float(state.entry_price or 0.0),
                                filled_qty_buy,
                                exec_price,
                                added_cost_idr=filled_val_idr,
                            )
                            state.entry_price = new_avg_buy
                            state.highest_price_since_buy = max(new_avg_buy, current_price_idr)
                            state.last_buy_time = time.time()
                            actual_held = post_total_qty if post_total_qty > 0 else new_qty_buy
                            state.total_idr_invested = round(actual_held * new_avg_buy, 2)
                            state.dca_completed_orders = 0
                            notifier.send_message(
                                user_id,
                                f"[{user_id}] 🟢 **SINYAL BELI TERISI (SMART {buy_mode_label})!**\nTarget: {symbol_indodax}\nHarga Fill: Rp {new_avg_buy:,.0f}\nNominal Terisi: Rp {filled_val_idr:,.0f}",
                            )
                            db_session.add(TradeHistory(user_id=user_id, symbol=symbol_indodax, action="BUY", price=new_avg_buy, nominal=f"Rp {filled_val_idr:,.0f}"))
                            if not is_filled:
                                pending_buy_order_times[mem_key] = time.time()
                                pending_buy_meta[mem_key] = {
                                    "limit_price": exec_price,
                                    "amount_idr": effective_buy_amount,
                                    "prev_qty": post_total_qty,
                                    "is_dca": False,
                                }
                        else:
                            # Order Maker BUY masih resting di orderbook: tunda pencatatan entry_price hingga benar-benar terisi
                            pending_buy_order_times[mem_key] = time.time()
                            pending_buy_meta[mem_key] = {
                                "limit_price": exec_price,
                                "amount_idr": effective_buy_amount,
                                "prev_qty": prev_total_qty_buy,
                                "is_dca": False,
                            }
                            notifier.send_message(
                                user_id,
                                f"[{user_id}] 🟡 **ORDER BELI MAKER DIPASANG!**\nTarget: {symbol_indodax}\nHarga Limit: Rp {exec_price:,.0f}\nNominal: Rp {effective_buy_amount:,.0f}\nAuto-cancel jika belum terisi dalam 30 menit.",
                            )
                elif not DRY_RUN:
                    _record_order_failure_alert(db_session, user_id, symbol_indodax, mem_key, "BUY", indodax_executor)
            else:
                if time.time() - last_buy_skip_log_times.get(mem_key, 0.0) >= 900:
                    logging.info(
                        f"[{user_id}] [{symbol_indodax}] BUY ditunda sementara: saldo IDR Rp {idr_bal:,.0f} < target Rp {effective_buy_amount:,.0f} (min Rp {INDODAX_MIN_ORDER_IDR:,.0f})."
                    )
                    last_buy_skip_log_times[mem_key] = time.time()
                
        elif signal == "SELL" and not skip_sell_execution and (
            last_signals[mem_key] != "SELL"
            or is_hard_risk_exit
            or (balances_ok and estimated_total_value_idr >= 10000 and float(state.entry_price or 0.0) > 0.0)
        ):
            if estimated_total_value_idr >= 10000 or DRY_RUN:
                indodax_executor.cancel_all_open_orders(symbol_indodax)
                time.sleep(1)
                asset_bal = indodax_executor.get_balance(force_refresh=True).get(koin_utama, 0)
                amount_to_sell = 0.001 if DRY_RUN else asset_bal
                entry_before_reset = float(state.entry_price or 0.0)
                cur_pnl_pct = ((current_price_idr - entry_before_reset) / entry_before_reset * 100.0) if entry_before_reset > 0 else 0.0
                is_urgent_sl = bool(force_taker_sell or (is_hard_risk_exit and cur_pnl_pct < 0))

                sell_order = indodax_executor.place_sell_order(
                    symbol_indodax,
                    amount_to_sell,
                    urgent=is_urgent_sl,
                    prefer_maker=not is_urgent_sl,
                )
                if sell_order:
                    strategy_before_sell = state.strategy or "MA Crossover"
                    buy_ts_before_reset = float(state.last_buy_time or 0.0)
                    actual_exit_price = float(
                        sell_order.get("actual_fill_price") or sell_order.get("executed_limit_price") or 0.0
                    ) if isinstance(sell_order, dict) else 0.0
                    if actual_exit_price <= 0:
                        actual_exit_price = current_price_idr
                    default_s_fee = INDODAX_TAKER_FEE_PCT if is_urgent_sl else INDODAX_MAKER_FEE_PCT
                    sell_fee_pct = float(sell_order.get("estimated_fee_pct") or default_s_fee) if isinstance(sell_order, dict) else default_s_fee
                    buy_fee_pct = float(coin_entry_fee_pct.get(mem_key, INDODAX_TAKER_FEE_PCT))
                    order_mode = str(
                        sell_order.get("order_mode") or ("taker_urgent" if is_urgent_sl else "maker")
                    ).upper() if isinstance(sell_order, dict) else ("TAKER_URGENT" if is_urgent_sl else "MAKER")
                    is_filled = bool(sell_order.get("is_fully_filled", True)) if isinstance(sell_order, dict) else True

                    if is_filled or DRY_RUN:
                        _finalize_sell_record(
                            db_session=db_session,
                            user_id=user_id,
                            symbol_indodax=symbol_indodax,
                            koin_utama=koin_utama,
                            state=state,
                            mem_key=mem_key,
                            entry_price=entry_before_reset,
                            exit_price=actual_exit_price,
                            buy_fee_pct=buy_fee_pct,
                            sell_fee_pct=sell_fee_pct,
                            amount_to_sell=amount_to_sell,
                            strategy_before_sell=strategy_before_sell,
                            buy_ts=buy_ts_before_reset,
                            rsi_val=rsi_val,
                            news_digest=news_digest,
                            user_ai_config=user_ai_config,
                            mode_tag=order_mode,
                        )
                        post_details = indodax_executor.get_balance_details(force_refresh=True)
                        if post_details.get("ok"):
                            bal_details = post_details
                            balances_ok = True
                    else:
                        pending_sell_order_times[mem_key] = time.time()
                        pending_sell_meta[mem_key] = {
                            "entry_price": entry_before_reset,
                            "strategy": strategy_before_sell,
                            "buy_ts": buy_ts_before_reset,
                            "sell_price": actual_exit_price,
                            "sell_fee_pct": sell_fee_pct,
                            "buy_fee_pct": buy_fee_pct,
                            "amount_base": amount_to_sell,
                            "rsi_val": rsi_val,
                        }
                        notifier.send_message(
                            user_id,
                            f"[{user_id}] 🟡 **ORDER JUAL MAKER DIPASANG!**\nTarget: {symbol_indodax}\nHarga Limit: Rp {actual_exit_price:,.0f}\nAuto-fallback Taker jika belum terisi dalam 5 menit.",
                        )
                elif not DRY_RUN:
                    _record_order_failure_alert(db_session, user_id, symbol_indodax, mem_key, "SELL", indodax_executor)
            else:
                last_signals[mem_key] = "SELL" # Bungkam spam

        # Mixa AI Analysis (fallback jika Komite belum mengisi di siklus ini)
        current_time = time.time()
        
        if current_time - last_mixa_times[mem_key] >= 900:
            state.mixa_insight = mixa.get_market_insight(
                current_price_idr,
                signal,
                rsi_val,
                model_name=user_ai_config['model'],
                news=latest_news,
                ai_config=user_ai_config,
            )
            last_mixa_times[mem_key] = current_time
            
        if not getattr(state, 'mixa_insight', None):
            state.mixa_insight = "Menunggu inisialisasi AI..."

        # Final guard: jangan simpan sinyal SELL ke DB bila koin tidak lagi dipegang
        if signal == "SELL" and not DRY_RUN and balances_ok and estimated_total_value_idr < 10000.0 and float(state.entry_price or 0.0) <= 0.0:
            signal = "HOLD"

        df_history = df.tail(50).copy()
        df_history = df_history.assign(timestamp=df_history['timestamp'].astype(str))
        
        state.current_price = current_price_idr
        state.signal = signal
        state.mode = status_mode
        if balances_ok:
            state.balances = json.dumps(build_persisted_balances_payload(bal_details))
        state.chart_data = df_history.to_json(orient='records')
        state.last_update = get_wib_time()
        
        db_session.commit()
    
    except Exception as e:
        logging.error(f"Error di thread koin {symbol_indodax} milik {user_id}: {e}")
    finally:
        db_session.close()

def _run_curate_for_users(db_sess, candidate_uids: set, top_volume: list, dummy_executor):
    """Jalankan Rapat Riset AI & Auto-Screener untuk user yang memenuhi syarat akses dan konfigurasi."""
    from database import User, get_wib_time
    now = get_wib_time()
    for user_id in candidate_uids:
        auto_sc_conf = db_sess.query(AppConfig).filter_by(user_id=user_id, key="AUTO_SCREENER_ENABLED").first()
        auto_sc_on = bool(auto_sc_conf and (auto_sc_conf.value or "").strip().lower() in ("true", "1"))
        autonomy_cfg = load_user_autonomy_config(db_sess, user_id)
        ai_curate_on = autonomy_cfg["ai_autonomous_enabled"] and autonomy_cfg["ai_portfolio_manager_enabled"]
        if not (auto_sc_on or ai_curate_on):
            continue

        max_c_conf = db_sess.query(AppConfig).filter_by(user_id=user_id, key="MAX_ACTIVE_COINS").first()
        max_coins = int(max_c_conf.value) if max_c_conf and max_c_conf.value else 5

        has_access = False
        if user_id == "admin@mixa.ai":
            has_access = True
        else:
            user_db = db_sess.query(User).filter_by(email=user_id).first()
            if user_db:
                if user_db.subscription_ends_at and user_db.subscription_ends_at > now:
                    has_access = True
                elif user_db.trial_ends_at and user_db.trial_ends_at > now:
                    has_access = True

        if has_access:
            api_conf = db_sess.query(AppConfig).filter_by(user_id=user_id, key="INDODAX_API_KEY").first()
            sec_conf = db_sess.query(AppConfig).filter_by(user_id=user_id, key="INDODAX_SECRET_KEY").first()
            if api_conf and sec_conf and api_conf.value and sec_conf.value:
                user_executor = IndodaxHandler(api_key=api_conf.value, secret_key=sec_conf.value, dry_run=DRY_RUN)
                run_auto_screener_for_user(
                    user_id,
                    user_executor,
                    db_sess,
                    top_volume,
                    max_coins,
                    mixa=mixa,
                    latest_news=latest_news,
                )


def main():
    global Session, mixa, notifier, scraper, COOLDOWN_HOURS, DRY_RUN, status_mode, latest_news
    
    load_dotenv()
    DRY_RUN = os.getenv('DRY_RUN', 'True').lower() in ('true', '1', 't')
    COOLDOWN_HOURS = float(os.getenv('COOLDOWN_HOURS', 2.0))
    TELEGRAM_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN')
    TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID')

    Session = init_db()
    notifier = TelegramNotifier(token=TELEGRAM_TOKEN, chat_id=TELEGRAM_CHAT_ID)
    mixa = MixaAI()
    scraper = NewsScraper()
    
    status_mode = 'SIMULASI (DRY RUN)' if DRY_RUN else 'RIIL (UANG ASLI)'
    logging.info(f"Bot Multi-Tenant Multi-Thread Dimulai. Mode: {status_mode}")
    notifier.send_message("admin@mixa.ai", f"🚀 **Bot Mesin Multi-Tugas Aktif**\nMode: {status_mode}")

    last_news_time = 0
    last_screener_time = 0
    dummy_executor = IndodaxHandler(api_key="", secret_key="", dry_run=True)
    
    while True:
        try:
            current_time = time.time()
            if current_time - last_news_time > 1800:
                logging.info("Memperbarui berita global...")
                latest_news = scraper.fetch_latest_news(limit=5)
                last_news_time = current_time
                
            if current_time - last_screener_time > 1800:
                logging.info("--- [GLOBAL SCREENER & AI CURATOR] Memulai Evaluasi Portofolio Otomatis (30m) ---")
                top_volume = fetch_trending_tickers(dummy_executor)
                if top_volume:
                    db_sess = Session()
                    try:
                        api_key_rows = db_sess.query(AppConfig).filter_by(key="INDODAX_API_KEY").all()
                        screener_rows = db_sess.query(AppConfig).filter_by(key="AUTO_SCREENER_ENABLED", value="True").all()
                        candidate_uids = {r.user_id for r in api_key_rows if (r.value or "").strip()} | {r.user_id for r in screener_rows}
                        _run_curate_for_users(db_sess, candidate_uids, top_volume, dummy_executor)
                    except Exception as e:
                        logging.error(f"Screener Error: {e}")
                    finally:
                        db_sess.close()
                last_screener_time = current_time
            else:
                # Urgent Check: aktifkan koin segera bila ada user eligible dengan 0 koin aktif (cooldown 10m)
                zero_db = Session()
                try:
                    api_key_rows = zero_db.query(AppConfig).filter_by(key="INDODAX_API_KEY").all()
                    all_uids = {r.user_id for r in api_key_rows if (r.value or "").strip()}
                    urgent_uids = set()
                    for uid in all_uids:
                        if current_time - last_user_zero_coin_curate.get(uid, 0.0) < 600:
                            continue
                        if zero_db.query(BotState).filter_by(user_id=uid, is_active=1).count() == 0:
                            urgent_uids.add(uid)
                    if urgent_uids:
                        logging.info(f"--- [URGENT 0-COIN AI MEETING] Memicu rapat aktivasi segera untuk: {sorted(urgent_uids)} ---")
                        for uid in urgent_uids:
                            last_user_zero_coin_curate[uid] = current_time
                        top_volume_urgent = fetch_trending_tickers(dummy_executor)
                        if top_volume_urgent:
                            _run_curate_for_users(zero_db, urgent_uids, top_volume_urgent, dummy_executor)
                except Exception as urgent_err:
                    logging.error(f"Urgent Zero-Coin Check Error: {urgent_err}")
                finally:
                    zero_db.close()
                
            db_session = Session()
            try:
                from database import User, get_wib_time
                now = get_wib_time()
                # Dapatkan semua koin aktif, lalu saring berdasarkan masa aktif user
                active_states = db_session.query(BotState).filter_by(is_active=1).all()
                tasks = []
                for state in active_states:
                    if state.user_id == "admin@mixa.ai":
                        tasks.append((state.user_id, state.symbol))
                        continue
                        
                    user = db_session.query(User).filter_by(email=state.user_id).first()
                    if user:
                        has_access = False
                        if user.subscription_ends_at and user.subscription_ends_at > now:
                            has_access = True
                        elif user.trial_ends_at and user.trial_ends_at > now:
                            has_access = True
                            
                        if has_access:
                            tasks.append((state.user_id, state.symbol))
                        else:
                            logging.warning(f"[{state.user_id}] Masa aktif habis! Operasi koin {state.symbol} ditangguhkan.")
            finally:
                db_session.close()
                
            if not tasks:
                logging.info("Tidak ada koin aktif dari user manapun. Rehat 10 detik...")
                time.sleep(10)
                continue
                
            logging.info(f"--- Memulai Eksekusi Paralel untuk {len(tasks)} Koin Aktif ---")
            
            # Gunakan ThreadPoolExecutor dengan batas thread maksimum 20
            # (VPS RAM 4GB dan 2 vCPU mampu menangani ini dengan sangat santai, I/O bound)
            with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
                futures = [executor.submit(process_coin_for_user, user_id, symbol) for user_id, symbol in tasks]
                concurrent.futures.wait(futures)

            # Update Ops Engineer Telemetry per user aktif
            try:
                try:
                    import psutil
                    cpu_pct = round(psutil.cpu_percent(interval=None), 1)
                    ram_pct = round(psutil.virtual_memory().percent, 1)
                except Exception:
                    cpu_pct, ram_pct = 0.0, 0.0

                ops_db = Session()
                try:
                    user_counts = {}
                    for uid, _sym in tasks:
                        user_counts[uid] = user_counts.get(uid, 0) + 1
                    for uid, cnt in user_counts.items():
                        upsert_agent_state(
                            ops_db,
                            user_id=uid,
                            agent_id="ops_engineer",
                            symbol="PORTFOLIO",
                            role="Ops Engineer",
                            state="alert" if (cpu_pct > 85 or ram_pct > 85) else "monitoring",
                            action="HEALTHY" if (cpu_pct <= 85 and ram_pct <= 85) else "HIGH_LOAD",
                            confidence=100,
                            position_size_mult=1.0,
                            headline=f"Bot Loop Aktif ({cnt} koin) | CPU {cpu_pct}% | RAM {ram_pct}%",
                            commit=False,
                        )
                    ops_db.commit()
                finally:
                    ops_db.close()
            except Exception as ops_err:
                logging.debug(f"Skip ops telemetry update: {ops_err}")
                
            logging.info("Satu putaran paralel selesai. Menunggu 60 detik...\n")
            time.sleep(60)
            
        except Exception as e:
            logging.error(f"Terjadi kesalahan parah pada Main Loop: {e}")
            time.sleep(60)

if __name__ == "__main__":
    main()
