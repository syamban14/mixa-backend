import json
import logging
from typing import Optional

from database import (
    AgentCycleState,
    AgentMemory,
    AppConfig,
    BotState,
    Notification,
    OfficeDecisionLog,
    TradeHistory,
    get_wib_time,
)
from mixa_ai import _strip_json_wrappers
from strategy import compute_rsi
from exchange_handler import get_all_tickers_idr, get_btc_regime_status
from onchain_radar import (
    get_macro_onchain_snapshot,
    get_coin_onchain_signal,
    format_onchain_for_prompt,
)

INDODAX_MIN_ORDER_IDR = 10500.0

VALID_STRATEGIES = {
    "MA Crossover",
    "RSI Breakout",
    "Bollinger Bands",
    "Grid Trading",
    "Gemini AI",
}


def compute_coin_capital_bounds(idr_balance: float) -> tuple:
    """
    Menghitung batas modal dinamis Adaptif Cerdas per koin (Rp min_buy, Rp max_buy, kapasitas slot):
    - Saldo < Rp 10.500: tidak cukup beli (0 slot).
    - Saldo kecil (Rp 10.500 - Rp 29.999, mis. Rp 14.000): boleh pakai hingga 96% saldo untuk 1 koin.
    - Saldo besar (>= Rp 30.000): AI bebas atur per koin hingga 50% saldo IDR (anti all-in 1 koin).
    """
    bal = float(idr_balance or 0.0)
    if bal <= 0.0:
        return (INDODAX_MIN_ORDER_IDR, 100000.0, 1)
    if bal < INDODAX_MIN_ORDER_IDR:
        return (INDODAX_MIN_ORDER_IDR, INDODAX_MIN_ORDER_IDR, 0)
    slots = max(1, int(bal // INDODAX_MIN_ORDER_IDR))
    if bal < 30000.0:
        max_buy = max(INDODAX_MIN_ORDER_IDR, float(round(bal * 0.96, 0)))
        return (INDODAX_MIN_ORDER_IDR, max_buy, slots)
    max_buy = max(INDODAX_MIN_ORDER_IDR, float(round(bal * 0.50, 0)))
    return (INDODAX_MIN_ORDER_IDR, max_buy, slots)


def coin_specialist_id(symbol: str) -> str:
    """Mengubah simbol koin (mis. BTC/IDR) menjadi ID agen spesialis (exec_BTC_IDR)."""
    clean = (symbol or "UNKNOWN").replace("/", "_").replace("-", "_").upper()
    return f"exec_{clean}"


def load_user_autonomy_config(db_session, user_id: str) -> dict:
    """Membaca konfigurasi otonomi AI & pagar pengaman keras dari AppConfig."""
    configs = db_session.query(AppConfig).filter_by(user_id=user_id).all()
    kv = {c.key: (c.value or "").strip() for c in configs}

    raw_auto = kv.get("AI_AUTONOMOUS_ENABLED", "True").lower()
    ai_autonomous_enabled = raw_auto in ("true", "1", "yes", "t")

    raw_pm = kv.get("AI_PORTFOLIO_MANAGER_ENABLED", "True").lower()
    ai_portfolio_manager_enabled = raw_pm in ("true", "1", "yes", "t")

    try:
        daily_max_loss = float(kv.get("DAILY_MAX_LOSS_PCT", "3.0") or 3.0)
    except (TypeError, ValueError):
        daily_max_loss = 3.0
    daily_max_loss = max(0.5, min(25.0, daily_max_loss))

    raw_profit_target = kv.get("DAILY_PROFIT_TARGET_PCT", "")
    try:
        daily_profit_target = float(raw_profit_target) if raw_profit_target != "" else 1.5
    except (TypeError, ValueError):
        daily_profit_target = 1.5
    daily_profit_target = max(0.0, min(25.0, daily_profit_target))

    raw_profit_lock = kv.get("DAILY_PROFIT_LOCK_ENABLED", "True").lower()
    daily_profit_lock_enabled = raw_profit_lock in ("true", "1", "yes", "t")

    try:
        ai_min_conf = int(float(kv.get("AI_MIN_CONFIDENCE", "60") or 60))
    except (TypeError, ValueError):
        ai_min_conf = 60
    ai_min_conf = max(30, min(95, ai_min_conf))

    return {
        "ai_autonomous_enabled": ai_autonomous_enabled,
        "ai_portfolio_manager_enabled": ai_portfolio_manager_enabled,
        "daily_max_loss_pct": daily_max_loss,
        "daily_profit_target_pct": daily_profit_target,
        "daily_profit_lock_enabled": daily_profit_lock_enabled,
        "ai_min_confidence": ai_min_conf,
    }


def _load_agent_details(db_session, user_id: str, agent_id: str) -> dict:
    """Membaca details_json yang sudah ada agar merge tidak menimpa field penting."""
    row = db_session.query(AgentCycleState).filter_by(user_id=user_id, agent_id=agent_id).first()
    if not row or not row.details_json:
        return {}
    try:
        parsed = json.loads(row.details_json)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _clamp_target_buy_price(raw_price, current_price: float) -> float:
    """Menjaga harga beli target AI dalam rentang aman [-3%, +0.3%] terhadap harga pasar."""
    if current_price <= 0:
        try:
            p = float(raw_price or 0.0)
            return round(p, 4) if p > 0 else 0.0
        except (TypeError, ValueError):
            return 0.0
    try:
        val = float(raw_price or 0.0)
    except (TypeError, ValueError):
        val = 0.0
    if val <= 0:
        val = current_price * 0.998
    return round(max(current_price * 0.97, min(current_price * 1.003, val)), 4)


def upsert_agent_state(
    db_session,
    user_id: str,
    agent_id: str,
    symbol: str,
    role: str,
    state: str,
    action: str,
    confidence: int,
    position_size_mult: float,
    headline: str,
    details: Optional[dict] = None,
    commit: bool = True,
):
    """Menyimpan atau memperbarui status live agen AI di tabel AgentCycleState."""
    row = (
        db_session.query(AgentCycleState)
        .filter_by(user_id=user_id, agent_id=agent_id)
        .first()
    )
    now_wib = get_wib_time()
    details_str = json.dumps(details, ensure_ascii=False) if details is not None else None
    conf_val = max(0, min(100, int(confidence or 0)))
    mult_val = max(0.0, min(2.0, float(position_size_mult or 1.0)))

    if not row:
        row = AgentCycleState(
            user_id=user_id,
            agent_id=agent_id,
            symbol=symbol or "PORTFOLIO",
            role=role or "",
            state=state or "monitoring",
            action=action or "HOLD",
            confidence=conf_val,
            position_size_mult=mult_val,
            headline=(headline or "")[:320],
            details_json=details_str,
            updated_at=now_wib,
        )
        db_session.add(row)
    else:
        row.symbol = symbol or row.symbol
        row.role = role or row.role
        row.state = state or "monitoring"
        row.action = action or "HOLD"
        row.confidence = conf_val
        row.position_size_mult = mult_val
        row.headline = (headline or "")[:320]
        if details_str is not None:
            row.details_json = details_str
        row.updated_at = now_wib

    if commit:
        db_session.commit()


def build_db_learning_context(db_session, user_id: str, symbol: str = "PORTFOLIO") -> dict:
    """
    Mengagregasi histori TradeHistory, AgentMemory, posisi terbuka BotState, dan OfficeDecisionLog
    sebagai konteks pembelajaran mandiri untuk seluruh tim AI.
    """
    today_date = get_wib_time().date()

    recent_sells = (
        db_session.query(TradeHistory)
        .filter(
            TradeHistory.user_id == user_id,
            TradeHistory.action == "SELL",
            TradeHistory.pnl_pct.isnot(None),
        )
        .order_by(TradeHistory.timestamp.desc())
        .limit(100)
        .all()
    )

    daily_realized_pnl_pct = 0.0
    portfolio_wins = 0
    portfolio_total_pnl = 0.0
    coin_sells = []

    for tr in recent_sells:
        pnl = float(tr.pnl_pct or 0.0)
        portfolio_total_pnl += pnl
        if pnl > 0:
            portfolio_wins += 1
        if tr.timestamp and tr.timestamp.date() == today_date:
            daily_realized_pnl_pct += pnl
        if symbol and symbol != "PORTFOLIO" and tr.symbol == symbol:
            coin_sells.append(tr)

    portfolio_trades = len(recent_sells)
    portfolio_win_rate = round((portfolio_wins / portfolio_trades) * 100.0, 1) if portfolio_trades > 0 else 0.0

    coin_trades = len(coin_sells)
    coin_wins = sum(1 for t in coin_sells if (t.pnl_pct or 0.0) > 0)
    coin_win_rate = round((coin_wins / coin_trades) * 100.0, 1) if coin_trades > 0 else 0.0
    coin_avg_pnl = round(sum(float(t.pnl_pct or 0.0) for t in coin_sells) / coin_trades, 2) if coin_trades > 0 else 0.0

    coin_consecutive_losses = 0
    for t in coin_sells:
        if (t.pnl_pct or 0.0) <= 0:
            coin_consecutive_losses += 1
        else:
            break

    open_positions_count = (
        db_session.query(BotState)
        .filter(
            BotState.user_id == user_id,
            BotState.is_active == 1,
            BotState.entry_price.isnot(None),
            BotState.entry_price > 0,
        )
        .count()
    )

    # Memori pelajaran dari tabel AgentMemory (spesifik koin + portofolio)
    coin_mem_rows = []
    if symbol and symbol != "PORTFOLIO":
        coin_mem_rows = (
            db_session.query(AgentMemory)
            .filter_by(user_id=user_id, symbol=symbol)
            .order_by(AgentMemory.timestamp.desc())
            .limit(6)
            .all()
        )

    portfolio_mem_rows = (
        db_session.query(AgentMemory)
        .filter_by(user_id=user_id, symbol="PORTFOLIO")
        .order_by(AgentMemory.timestamp.desc())
        .limit(4)
        .all()
    )

    # Agregasi performa per strategi dari histori refleksi koin/portofolio
    strat_mem_query = (
        db_session.query(AgentMemory)
        .filter(
            AgentMemory.user_id == user_id,
            AgentMemory.memory_type == "trade_reflection",
            AgentMemory.strategy.isnot(None),
            AgentMemory.pnl_pct.isnot(None),
        )
    )
    if symbol and symbol != "PORTFOLIO":
        strat_mem_rows = strat_mem_query.filter(AgentMemory.symbol == symbol).order_by(AgentMemory.timestamp.desc()).limit(30).all()
    else:
        strat_mem_rows = strat_mem_query.order_by(AgentMemory.timestamp.desc()).limit(50).all()

    strategy_stats = {}
    for m in strat_mem_rows:
        st = m.strategy or "Unknown"
        if st not in strategy_stats:
            strategy_stats[st] = {"trades": 0, "wins": 0, "pnl_sum": 0.0}
        strategy_stats[st]["trades"] += 1
        pnl_v = float(m.pnl_pct or 0.0)
        strategy_stats[st]["pnl_sum"] += pnl_v
        if pnl_v > 0:
            strategy_stats[st]["wins"] += 1

    formatted_strategy_stats = {}
    for st, agg in strategy_stats.items():
        cnt = agg["trades"]
        formatted_strategy_stats[st] = {
            "trades": cnt,
            "win_rate": round((agg["wins"] / cnt) * 100.0, 1) if cnt > 0 else 0.0,
            "avg_pnl": round(agg["pnl_sum"] / cnt, 2) if cnt > 0 else 0.0,
        }

    recent_decisions = (
        db_session.query(OfficeDecisionLog)
        .filter_by(user_id=user_id)
        .order_by(OfficeDecisionLog.timestamp.desc())
        .limit(5)
        .all()
    )

    coin_lessons = [f"[{m.outcome}] {m.lesson}" for m in coin_mem_rows]
    portfolio_lessons = [f"[{m.outcome}] {m.lesson}" for m in portfolio_mem_rows]

    strat_summary = (
        ", ".join(
            f"{k}: WR {v['win_rate']}% ({v['trades']}x, avg {v['avg_pnl']:+.2f}%)"
            for k, v in formatted_strategy_stats.items()
        )
        or "Belum ada data per strategi"
    )
    dec_summary = (
        "; ".join(f"{d.symbol} {d.status}: {d.summary[:70]}" for d in recent_decisions[:3])
        or "Belum ada keputusan War Room"
    )

    prompt_lines = [
        f"HISTORI PORTOFOLIO DB: {portfolio_trades} trade selesai | Win Rate {portfolio_win_rate:.1f}% | Daily PnL Hari Ini: {daily_realized_pnl_pct:+.2f}% | Posisi Terbuka: {open_positions_count}",
        f"HISTORI KOIN {symbol}: {coin_trades} trade | Win Rate {coin_win_rate:.1f}% | Avg PnL {coin_avg_pnl:+.2f}% | Loss Beruntun: {coin_consecutive_losses}",
        f"PERFORMA STRATEGI (DB): {strat_summary}",
        "PELAJARAN KOIN TERKINI: " + (" | ".join(coin_lessons[:4]) if coin_lessons else "Belum ada refleksi trade untuk koin ini."),
        "PELAJARAN PORTOFOLIO/BERITA: " + (" | ".join(portfolio_lessons[:3]) if portfolio_lessons else "Belum ada catatan portofolio."),
        f"KEPUTUSAN TERAKHIR: {dec_summary}",
    ]

    return {
        "daily_realized_pnl_pct": round(daily_realized_pnl_pct, 2),
        "open_positions_count": int(open_positions_count),
        "coin_trades": coin_trades,
        "coin_win_rate": coin_win_rate,
        "coin_avg_pnl": coin_avg_pnl,
        "coin_consecutive_losses": coin_consecutive_losses,
        "strategy_stats": formatted_strategy_stats,
        "portfolio_trades": portfolio_trades,
        "portfolio_win_rate": portfolio_win_rate,
        "portfolio_total_pnl": round(portfolio_total_pnl, 2),
        "coin_lessons": coin_lessons,
        "portfolio_lessons": portfolio_lessons,
        "prompt_block": "\n".join(prompt_lines),
    }


def check_hard_safety_rails(
    db_session,
    user_id: str,
    symbol: str,
    autonomy_cfg: dict,
    max_open_positions: int = 5,
    learning_ctx: Optional[dict] = None,
    btc_regime: Optional[dict] = None,
) -> dict:
    """
    Pagar pengaman keras yang TIDAK BISA dilanggar AI Fund Manager:
    1) Daily Max Loss Circuit Breaker
    2) Daily Profit Lock (tahan BUY baru saat target profit harian sudah tercapai)
    3) Batas Maksimal Posisi Terbuka Bersamaan
    4) BTC Regime Filter (tahan entry altcoin baru saat BTC/IDR dump tajam)
    """
    ctx = learning_ctx or build_db_learning_context(db_session, user_id, symbol)
    daily_pnl = float(ctx["daily_realized_pnl_pct"])
    open_cnt = int(ctx["open_positions_count"])
    daily_limit = abs(float(autonomy_cfg.get("daily_max_loss_pct", 3.0)))
    daily_profit_target = max(0.0, float(autonomy_cfg.get("daily_profit_target_pct", 1.5) or 0.0))
    daily_profit_lock_enabled = bool(autonomy_cfg.get("daily_profit_lock_enabled", True))

    circuit_breaker_triggered = daily_pnl <= -daily_limit
    daily_profit_locked = bool(daily_profit_lock_enabled and daily_profit_target > 0.0 and daily_pnl >= daily_profit_target)
    exposure_cap_hit = open_cnt >= max(1, int(max_open_positions or 5))
    btc_regime_blocked = bool(
        isinstance(btc_regime, dict)
        and btc_regime.get("block_altcoin_buy")
        and (symbol or "").upper() not in ("BTC/IDR", "PORTFOLIO")
    )

    reasons = []
    if circuit_breaker_triggered:
        reasons.append(f"Circuit Breaker Aktif: Rugi harian ({daily_pnl:+.2f}%) melewati batas -{daily_limit:.2f}%.")
    if daily_profit_locked:
        reasons.append(
            f"Daily Profit Lock Aktif: Profit harian ({daily_pnl:+.2f}%) mencapai target +{daily_profit_target:.2f}%. "
            f"Entry BUY baru ditahan hingga 00:00 WIB agar profit aman."
        )
    if exposure_cap_hit:
        reasons.append(f"Batas Eksposur Aktif: Sudah ada {open_cnt}/{max_open_positions} posisi terbuka.")
    if btc_regime_blocked:
        reasons.append(
            f"BTC Regime Filter: {btc_regime.get('summary') or 'BTC sedang dump tajam, entry altcoin ditahan.'}"
        )

    return {
        "allow_buy": not (circuit_breaker_triggered or daily_profit_locked or exposure_cap_hit or btc_regime_blocked),
        "reason": " ".join(reasons) if reasons else "Pagar pengaman aman.",
        "daily_realized_pnl_pct": daily_pnl,
        "open_positions_count": open_cnt,
        "circuit_breaker_triggered": circuit_breaker_triggered,
        "daily_profit_locked": daily_profit_locked,
        "daily_profit_target_pct": daily_profit_target,
        "daily_profit_lock_enabled": daily_profit_lock_enabled,
        "exposure_cap_hit": exposure_cap_hit,
        "btc_regime_blocked": btc_regime_blocked,
        "btc_regime": btc_regime,
    }


def evaluate_news_scout_ai(mixa, db_session, user_id: str, news_list: list, ai_config: dict) -> dict:
    """News Scout AI mengevaluasi headline berita kripto terbaru + radar on-chain & memperbarui status di DB."""
    macro_onchain = get_macro_onchain_snapshot()
    fallback = {
        "sentiment": macro_onchain.get("macro_bias", "NEUTRAL"),
        "score": 0,
        "headline": f"Berita tenang. {macro_onchain.get('summary', '')}".strip(),
        "risk_alert": "",
        "macro_onchain": macro_onchain,
    }

    if not news_list:
        upsert_agent_state(
            db_session,
            user_id=user_id,
            agent_id="news_scout",
            symbol="PORTFOLIO",
            role="News & Market Scout",
            state="monitoring",
            action=fallback["sentiment"],
            confidence=60,
            position_size_mult=1.0,
            headline=fallback["headline"],
            details=fallback,
        )
        return fallback

    news_str = "\n".join(f"- {n}" for n in news_list[:6])
    prompt = f"""
Anda adalah News Scout AI di MIXA Quantitative Trading Desk.
Analisis daftar berita kripto terkini dan suhu jaringan on-chain berikut untuk menyimpulkan risiko entry spot Indodax.

RADAR ON-CHAIN MAKRO (Read-Only):
{macro_onchain.get('summary', 'Netral')}

BERITA TERKINI:
{news_str}

BALAS HANYA JSON VALID TANPA MARKDOWN:
{{
  "sentiment": "BULLISH",
  "score": 35,
  "headline": "Ringkasan kondisi berita & on-chain maksimal 1 kalimat tajam dalam Bahasa Indonesia.",
  "risk_alert": "Peringatan risiko jika ada hack/FUD/regulasi keras, atau string kosong."
}}
Aturan:
- sentiment wajib salah satu dari: BULLISH, BEARISH, NEUTRAL.
- score wajib angka bulat -100 sampai 100.
"""
    try:
        raw = mixa._call_llm(
            prompt,
            model_name=ai_config.get("model", "gemini-2.5-flash"),
            ai_config=ai_config,
            timeout=15,
            max_retries=1,
        )
        parsed = json.loads(_strip_json_wrappers(raw))
        sentiment = str(parsed.get("sentiment", "NEUTRAL")).upper()
        if sentiment not in ("BULLISH", "BEARISH", "NEUTRAL"):
            sentiment = "NEUTRAL"
        score = max(-100, min(100, int(parsed.get("score", 0))))
        headline = str(parsed.get("headline") or fallback["headline"]).strip()
        risk_alert = str(parsed.get("risk_alert") or "").strip()

        result = {
            "sentiment": sentiment,
            "score": score,
            "headline": headline,
            "risk_alert": risk_alert,
            "macro_onchain": macro_onchain,
        }

        upsert_agent_state(
            db_session,
            user_id=user_id,
            agent_id="news_scout",
            symbol="PORTFOLIO",
            role="News & Market Scout",
            state="alert" if (sentiment == "BEARISH" and score <= -50) else "monitoring",
            action=sentiment,
            confidence=min(100, max(50, abs(score))),
            position_size_mult=1.0,
            headline=headline,
            details=result,
            commit=False,
        )

        if abs(score) >= 50:
            db_session.add(
                AgentMemory(
                    user_id=user_id,
                    symbol="PORTFOLIO",
                    agent_role="news_scout",
                    memory_type="news_digest",
                    outcome="LOSS" if score < 0 else "WIN",
                    lesson=f"Berita {sentiment} ({score}): {headline}" + (f" | Alert: {risk_alert}" if risk_alert else ""),
                )
            )
        db_session.commit()
        return result
    except Exception as e:
        logging.warning(f"News Scout AI fallback dipakai: {e}")
        upsert_agent_state(
            db_session,
            user_id=user_id,
            agent_id="news_scout",
            symbol="PORTFOLIO",
            role="News & Market Scout",
            state="monitoring",
            action="NEUTRAL",
            confidence=50,
            position_size_mult=1.0,
            headline=f"Memantau {len(news_list)} berita pasar terbaru (mode fallback).",
            details=fallback,
        )
        return fallback


def evaluate_coin_committee_ai(
    mixa,
    db_session,
    user_id: str,
    symbol: str,
    df,
    state,
    candidate_signal: str,
    current_price: float,
    rsi_val: float,
    whale_ratio: float,
    news_digest: Optional[dict],
    ai_config: dict,
    autonomy_cfg: dict,
    btc_regime: Optional[dict] = None,
    macro_4h_bearish: bool = False,
) -> dict:
    """
    Komite Multi-Agent Per-Koin (Coin Specialist + MIXA Strategist + Risk Officer -> AI Fund Manager).
    Membaca histori DB & pelajaran masa lalu sebelum memutuskan APPROVE / VETO dan position sizing.
    """
    base_coin = symbol.split("/")[0]
    spec_id = coin_specialist_id(symbol)
    entry_price = float(getattr(state, "entry_price", 0.0) or 0.0)
    has_pos = entry_price > 0.0
    unrealized_pnl = ((current_price - entry_price) / entry_price * 100.0) if (has_pos and current_price > 0) else 0.0
    highest_price = max(float(getattr(state, "highest_price_since_buy", 0.0) or 0.0), current_price, entry_price) if has_pos else 0.0
    peak_pnl_pct = ((highest_price - entry_price) / entry_price * 100.0) if (has_pos and entry_price > 0) else 0.0
    pullback_from_peak_pct = ((highest_price - current_price) / highest_price * 100.0) if (has_pos and highest_price > 0) else 0.0
    est_net_pnl_pct = (unrealized_pnl - 0.55) if has_pos else 0.0

    learning_ctx = build_db_learning_context(db_session, user_id, symbol)
    min_conf = int(autonomy_cfg.get("ai_min_confidence", 60))
    profit_target = max(0.0, float(autonomy_cfg.get("daily_profit_target_pct", 1.5) or 0.0))
    profit_lock_on = bool(autonomy_cfg.get("daily_profit_lock_enabled", True))
    daily_pnl_now = float(learning_ctx["daily_realized_pnl_pct"])
    profit_locked_now = bool(profit_lock_on and profit_target > 0.0 and daily_pnl_now >= profit_target)

    default_target_buy = _clamp_target_buy_price(current_price * 0.998, current_price)
    fallback = {
        "used_ai": False,
        "specialist_action": candidate_signal,
        "specialist_headline": f"{symbol} @ Rp {current_price:,.0f} | Strategi {state.strategy} -> {candidate_signal}",
        "target_buy_price": default_target_buy,
        "target_buy_reason": "Estimasi support mikro 0.2% di bawah pasar.",
        "strategist_headline": getattr(state, "mixa_insight", None) or f"Memantau {symbol} (RSI {rsi_val:.1f})",
        "risk_verdict": "SAFE",
        "risk_headline": f"Whale ratio {whale_ratio:.2f}x | Daily PnL {learning_ctx['daily_realized_pnl_pct']:+.2f}%",
        "fund_manager_decision": "APPROVE" if candidate_signal in ("BUY", "SELL") else "HOLD",
        "final_signal": candidate_signal,
        "confidence": 65,
        "position_size_mult": 1.0,
        "fund_manager_headline": f"Mengikuti sinyal {candidate_signal} pada {symbol} (mode fallback).",
        "lesson_applied": "",
    }

    recent_closed = df.iloc[-7:-1] if len(df) >= 7 else df.tail(6)
    cols = [c for c in ["timestamp", "open", "high", "low", "close", "volume"] if c in recent_closed.columns]
    chart_str = recent_closed[cols].to_string(index=False) if not recent_closed.empty else "N/A"
    news_info = news_digest or {"sentiment": "NEUTRAL", "score": 0, "headline": "Netral"}
    macro_onchain = (news_info.get("macro_onchain") if isinstance(news_info, dict) else None) or get_macro_onchain_snapshot()
    coin_onchain = get_coin_onchain_signal(symbol)
    onchain_block = format_onchain_for_prompt(symbol, macro_onchain, coin_onchain)
    btc_regime_line = (
        f"\n- BTC Regime Filter: {btc_regime.get('summary')}"
        if isinstance(btc_regime, dict) and btc_regime.get("summary")
        else ""
    )

    # Ringkasan teknikal multi-faktor profesional dari candle close
    closed_df = df.iloc[:-1] if df is not None and len(df) >= 2 else df
    trend_struct = "NETRAL"
    chg_1h_pct = 0.0
    chg_4h_pct = 0.0
    vol_ratio = 1.0
    dist_low20_pct = 0.0
    dist_high20_pct = 0.0
    if closed_df is not None and not closed_df.empty:
        c_ser = closed_df["close"].astype(float)
        last_close = float(c_ser.iloc[-1])
        ema9 = float(c_ser.ewm(span=9, adjust=False).mean().iloc[-1])
        ema21 = float(c_ser.ewm(span=21, adjust=False).mean().iloc[-1])
        sma50 = float(c_ser.rolling(window=min(50, len(c_ser))).mean().iloc[-1])
        if ema9 > ema21 > sma50:
            trend_struct = "BULLISH_ALIGNED (EMA9 > EMA21 > SMA50)"
        elif ema9 < ema21 < sma50:
            trend_struct = "BEARISH_ALIGNED (EMA9 < EMA21 < SMA50)"
        else:
            trend_struct = f"TRANSITION (EMA9 {'>' if ema9 > ema21 else '<'} EMA21)"
        if len(c_ser) >= 5 and float(c_ser.iloc[-5]) > 0:
            chg_1h_pct = ((last_close - float(c_ser.iloc[-5])) / float(c_ser.iloc[-5])) * 100.0
        if len(c_ser) >= 17 and float(c_ser.iloc[-17]) > 0:
            chg_4h_pct = ((last_close - float(c_ser.iloc[-17])) / float(c_ser.iloc[-17])) * 100.0
        if "volume" in closed_df.columns and len(closed_df) >= 3:
            v_ser = closed_df["volume"].astype(float)
            avg_v20 = float(v_ser.tail(20).mean() or 0.0)
            if avg_v20 > 0:
                vol_ratio = float(v_ser.iloc[-1]) / avg_v20
        low20 = float(closed_df["low"].tail(20).min()) if "low" in closed_df.columns else float(c_ser.tail(20).min())
        high20 = float(closed_df["high"].tail(20).max()) if "high" in closed_df.columns else float(c_ser.tail(20).max())
        if low20 > 0:
            dist_low20_pct = ((last_close - low20) / low20) * 100.0
        if last_close > 0:
            dist_high20_pct = ((high20 - last_close) / last_close) * 100.0

    prompt = f"""
Anda adalah Komite Investasi AI Otonom Profesional MIXA yang mengelola koin {symbol}.
Komite terdiri dari: Coin Execution Specialist ({base_coin}), MIXA Strategist, Risk Officer, dan AI Fund Manager (penentu akhir modal & eksekusi).
Berperilakulah seperti desk trading institusional yang PROAKTIF mencari profit bersih (net-of-fee) sekaligus disiplin menjaga risiko, serta WAJIB belajar dari histori database di bawah ini.

KONDISI PASAR {symbol}:
- Harga Saat Ini: Rp {current_price:,.0f}
- RSI-14 (Candle Close): {rsi_val:.2f}
- Struktur Tren 15m: {trend_struct} | Perubahan 1J: {chg_1h_pct:+.2f}% | Perubahan 4J: {chg_4h_pct:+.2f}%
- Volume Surge Ratio: {vol_ratio:.2f}x rata-rata 20 candle (>= 1.5x menandakan konfirmasi momentum/minat beli)
- Jarak Posisi Harga: {dist_low20_pct:+.2f}% di atas Support 20-candle | {dist_high20_pct:+.2f}% menuju Resistance 20-candle
- Status Macro 4H (SMA50 4H): {"BEARISH (harga di bawah SMA50 4H)" if macro_4h_bearish else "BULLISH / NETRAL"}
- Strategi Aktif: {state.strategy} (TP {state.take_profit_pct}% / SL {state.stop_loss_pct}%)
- Sinyal Kandidat Teknikal: {candidate_signal}
- Status Posisi: {f"MEMEGANG ASET (Entry Rp {entry_price:,.0f}, PnL Kotor {unrealized_pnl:+.2f}%, Est. Net PnL {est_net_pnl_pct:+.2f}% setelah fee ~0.55%, Peak PnL {peak_pnl_pct:+.2f}%, Pullback dari Puncak {pullback_from_peak_pct:.2f}%)" if has_pos else "TIDAK MEMEGANG ASET (Siap Entry jika konfluensi kuat)"}
- Rasio Orderbook Jual/Beli (Whale Radar): {whale_ratio:.2f}x (>=3.0 berarti tembok jual berat)
- Sentimen News Scout AI: {news_info.get('sentiment')} (skor {news_info.get('score')}) - {news_info.get('headline')}{btc_regime_line}
- Target Profit Harian: {f"+{profit_target:.2f}%" if profit_target > 0 else "Nonaktif"} | Realisasi Hari Ini: {daily_pnl_now:+.2f}% ({"TARGET TERCAPAI - Daily Profit Lock aktif, fokus amankan profit posisi terbuka" if profit_locked_now else "Belum tercapai - prioritaskan setup intraday bersih net-of-fee"})

{onchain_block}

6 CANDLE CLOSE TERAKHIR:
{chart_str}

{learning_ctx['prompt_block']}

ATURAN KETAT & PROAKTIF:
1. Jika TIDAK MEMEGANG ASET, DILARANG menghasilkan final_signal "SELL".
2. Jika SUDAH MEMEGANG ASET, DILARANG menghasilkan final_signal "BUY".
3. PROAKTIF AI-INITIATED BUY (KALIBRASI PRO BALANCED): Meskipun Sinyal Kandidat Teknikal masih "HOLD", jika TIDAK MEMEGANG ASET dan BTC tidak sedang DUMP, tim BOLEH berinisiatif menyetujui `"fund_manager_decision": "APPROVE"`, `"final_signal": "BUY"`, `confidence >= {min_conf}`, beserta `"target_buy_price"` optimal untuk salah satu setup berprobabilitas positif berikut:
   (a) Momentum Breakout: `EMA9 > EMA21`, volume/momentum sehat atau `BTC PUMP/NORMAL` — jarak tipis ke High 20-candle (`dist_high20_pct` kecil) adalah konfirmasi breakout valid, BUKAN alasan menolak BUY!
   (b) Trend Pullback / Support Rebound: pantulan dekat support 20-candle atau RSI `32-58` saat tekanan jual mereda.
   (c) Contrarian Extreme Fear Bounce: jika Fear & Greed `<= 20` (`CONTRARIAN_OPPORTUNITY`) tetapi harga koin/BTC memantul atau menguat, JANGAN mem-VETO otomatis — setujui `BUY` dengan `position_size_mult` terukur (`0.65-0.85`).
4. PROAKTIF PROFIT-LOCK SELL:
   (a) Profit-Lock saat Untung Bersih (PnL >= +1.8% / Est. Net PnL >= +1.2%): Jika SUDAH MEMEGANG ASET dengan PnL >= +1.8% DAN momentum mulai melemah (mis. pullback dari puncak >= 1.2% atau jarak ke High 20-candle dist_high20_pct >= 1.5%, perubahan 1J negatif chg_1h_pct < 0, EMA9 < EMA21, RSI turun dari area overbought >= 65, BTC BEARISH/DUMP, atau tembok jual whale_ratio >= 2.5x), tim WAJIB PROAKTIF mengunci profit dengan "fund_manager_decision": "APPROVE", "final_signal": "SELL", confidence >= {min_conf} tanpa harus menunggu Fixed TP 4-5% tersentuh.
   (b) Anti-Jual Tipis (Fee Guard): Jika 0% < PnL < +1.2% dan tidak ada ancaman BTC DUMP / FUD berat / whale_ratio >= 3.0x, pilih "HOLD" agar profit tidak tergerus fee Indodax.
   (c) Early Risk Exit: Jika sedang rugi/impas dan muncul bahaya nyata (BTC DUMP, whale_ratio >= 3.0x, berita hack/FUD berat), tim boleh menyetujui "SELL" sebelum SL tersentuh.
5. DISIPLIN VETO BEROBJEK JELAS: Hanya lakukan VETO (`"fund_manager_decision": "VETO"`, `"final_signal": "HOLD"`) jika terdapat bahaya nyata spesifik — mis. `BTC DUMP`, tembok jual `whale_ratio >= 3.0x`, berita hack/FUD spesifik koin, candle merah jatuh bebas tanpa pantulan, atau loss beruntun kronis pada koin ini di histori DB. Jangan me-VETO semata-mata karena indeks sentimen umum `Extreme Fear` saat harga sedang reli!
6. Atur "position_size_mult" antara 0.5 (ketat/berisiko) hingga 1.25 (sangat yakin & histori kuat).
7. Tentukan "target_buy_price" (harga limit order BUY optimal dalam Rupiah, rentang aman -3% s/d +0.3% dari harga saat ini) beserta "target_buy_reason".

BALAS HANYA JSON VALID TANPA MARKDOWN:
{{
  "specialist_action": "BUY",
  "specialist_headline": "Ringkasan teknikal {symbol} max 1 kalimat.",
  "target_buy_price": {default_target_buy:.2f},
  "target_buy_reason": "Alasan level harga limit beli max 1 kalimat.",
  "strategist_headline": "Pandangan tren & struktur harga {symbol} max 2 kalimat.",
  "risk_verdict": "SAFE",
  "risk_headline": "Evaluasi risiko/histori/orderbook {symbol} max 1 kalimat.",
  "fund_manager_decision": "APPROVE",
  "final_signal": "BUY",
  "confidence": 74,
  "position_size_mult": 1.0,
  "fund_manager_headline": "Keputusan modal & alasan Fund Manager max 1 kalimat.",
  "lesson_applied": "Pelajaran DB yang dipakai dalam keputusan ini."
}}
"""

    try:
        raw = mixa._call_llm(
            prompt,
            model_name=ai_config.get("model", "gemini-2.5-flash"),
            ai_config=ai_config,
            timeout=22,
            max_retries=1,
        )
        parsed = json.loads(_strip_json_wrappers(raw))

        spec_act = str(parsed.get("specialist_action", candidate_signal)).upper()
        if spec_act not in ("BUY", "SELL", "HOLD"):
            spec_act = candidate_signal

        risk_verdict = str(parsed.get("risk_verdict", "SAFE")).upper()
        if risk_verdict not in ("SAFE", "CAUTION", "VETO"):
            risk_verdict = "CAUTION"

        fm_dec = str(parsed.get("fund_manager_decision", "HOLD")).upper()
        if fm_dec not in ("APPROVE", "VETO", "HOLD"):
            fm_dec = "HOLD"

        final_sig = str(parsed.get("final_signal", candidate_signal)).upper()
        if final_sig not in ("BUY", "SELL", "HOLD"):
            final_sig = "HOLD"

        conf = max(0, min(100, int(parsed.get("confidence", 65))))
        mult = max(0.5, min(1.25, float(parsed.get("position_size_mult", 1.0))))
        target_buy_price = _clamp_target_buy_price(parsed.get("target_buy_price"), current_price)
        target_buy_reason = str(parsed.get("target_buy_reason") or fallback["target_buy_reason"]).strip()

        # Penegakan aturan posisi & confidence minimum
        if not has_pos and final_sig == "SELL":
            final_sig = "HOLD"
            fm_dec = "HOLD"
        if has_pos and final_sig == "BUY":
            final_sig = "HOLD"
            fm_dec = "HOLD"

        if final_sig == "BUY" and conf < min_conf:
            final_sig = "HOLD"
            fm_dec = "VETO"
            lesson_suffix = f" (Confidence {conf}% < minimum {min_conf}%)"
        elif final_sig == "SELL" and candidate_signal == "HOLD" and conf < min_conf:
            final_sig = "HOLD"
            fm_dec = "HOLD"
            lesson_suffix = f" (Proactive SELL confidence {conf}% < minimum {min_conf}%)"
        else:
            lesson_suffix = ""

        if fm_dec == "VETO":
            final_sig = "HOLD"

        result = {
            "used_ai": True,
            "specialist_action": spec_act,
            "specialist_headline": str(parsed.get("specialist_headline") or fallback["specialist_headline"]).strip(),
            "target_buy_price": target_buy_price,
            "target_buy_reason": target_buy_reason,
            "strategist_headline": str(parsed.get("strategist_headline") or fallback["strategist_headline"]).strip(),
            "risk_verdict": risk_verdict,
            "risk_headline": str(parsed.get("risk_headline") or fallback["risk_headline"]).strip(),
            "fund_manager_decision": fm_dec,
            "final_signal": final_sig,
            "confidence": conf,
            "position_size_mult": round(mult, 2),
            "fund_manager_headline": (str(parsed.get("fund_manager_headline") or fallback["fund_manager_headline"]).strip() + lesson_suffix),
            "lesson_applied": str(parsed.get("lesson_applied") or "").strip(),
        }

        prev_spec_details = _load_agent_details(db_session, user_id, spec_id)
        prev_spec_details.update({
            "strategy": state.strategy,
            "rsi": round(rsi_val, 2),
            "win_rate": learning_ctx["coin_win_rate"],
            "target_buy_price": target_buy_price,
            "target_buy_reason": target_buy_reason,
            "onchain_sentiment": coin_onchain.get("onchain_sentiment", "NEUTRAL"),
            "dex_buy_sell_ratio_1h": coin_onchain.get("dex_buy_sell_ratio_1h", 1.0),
            "dex_volume_24h_usd": coin_onchain.get("dex_volume_24h_usd", 0.0),
            "onchain_summary": coin_onchain.get("summary", ""),
        })

        upsert_agent_state(
            db_session,
            user_id=user_id,
            agent_id=spec_id,
            symbol=symbol,
            role=f"Coin Execution Specialist ({symbol})",
            state="executing" if final_sig in ("BUY", "SELL") else "monitoring",
            action=spec_act,
            confidence=conf,
            position_size_mult=result["position_size_mult"],
            headline=result["specialist_headline"],
            details=prev_spec_details,
            commit=False,
        )
        upsert_agent_state(
            db_session,
            user_id=user_id,
            agent_id="mixa_strategist",
            symbol=symbol,
            role="Chief Market Strategist",
            state="executing" if final_sig in ("BUY", "SELL") else "analyzing",
            action=final_sig,
            confidence=conf,
            position_size_mult=result["position_size_mult"],
            headline=result["strategist_headline"],
            commit=False,
        )
        upsert_agent_state(
            db_session,
            user_id=user_id,
            agent_id="risk_officer",
            symbol=symbol,
            role="Risk Officer AI",
            state="alert" if risk_verdict in ("VETO", "CAUTION") else "monitoring",
            action=risk_verdict,
            confidence=conf,
            position_size_mult=result["position_size_mult"],
            headline=result["risk_headline"],
            commit=False,
        )
        prev_fm_details = _load_agent_details(db_session, user_id, "fund_manager")
        prev_fm_details.update({
            "lesson_applied": result["lesson_applied"],
            "daily_pnl": learning_ctx["daily_realized_pnl_pct"],
        })
        upsert_agent_state(
            db_session,
            user_id=user_id,
            agent_id="fund_manager",
            symbol=symbol,
            role="AI Fund Manager",
            state="executing" if fm_dec == "APPROVE" and final_sig in ("BUY", "SELL") else ("alert" if fm_dec == "VETO" else "briefing"),
            action=f"{fm_dec}:{final_sig}",
            confidence=conf,
            position_size_mult=result["position_size_mult"],
            headline=result["fund_manager_headline"],
            details=prev_fm_details,
            commit=False,
        )

        if candidate_signal in ("BUY", "SELL") and fm_dec in ("APPROVE", "VETO"):
            db_session.add(
                OfficeDecisionLog(
                    user_id=user_id,
                    symbol=symbol,
                    role="AI Fund Manager",
                    action_type=f"ai_gatekeeper_{candidate_signal.lower()}",
                    summary=f"[{fm_dec} | Conf {conf}% | Size x{result['position_size_mult']:.2f}] {result['fund_manager_headline']}",
                    status="auto_approved" if fm_dec == "APPROVE" else "auto_vetoed",
                )
            )
        if fm_dec == "VETO" and candidate_signal == "BUY":
            db_session.add(
                AgentMemory(
                    user_id=user_id,
                    symbol=symbol,
                    agent_role="fund_manager",
                    memory_type="decision_outcome",
                    outcome="VETO",
                    strategy=state.strategy,
                    lesson=f"Veto BUY pada {symbol} (Conf {conf}%): {result['fund_manager_headline']}",
                )
            )

        db_session.commit()
        return result
    except Exception as e:
        logging.warning(f"Committee AI fallback dipakai untuk {symbol}: {e}")
        upsert_agent_state(
            db_session,
            user_id=user_id,
            agent_id="ops_engineer",
            symbol=symbol,
            role="Ops Engineer",
            state="alert",
            action="FALLBACK",
            confidence=50,
            position_size_mult=1.0,
            headline=f"Komite AI fallback aktif pada {symbol}: {str(e)[:120]}",
            commit=False,
        )
        upsert_agent_state(
            db_session,
            user_id=user_id,
            agent_id=spec_id,
            symbol=symbol,
            role=f"Coin Execution Specialist ({symbol})",
            state="executing" if candidate_signal in ("BUY", "SELL") else "monitoring",
            action=candidate_signal,
            confidence=60,
            position_size_mult=1.0,
            headline=fallback["specialist_headline"],
            commit=False,
        )
        db_session.commit()
        return fallback


def evaluate_quant_researcher_ai(
    mixa,
    db_session,
    user_id: str,
    symbol: str,
    atr_pct: float,
    price: float,
    sma_50: float,
    sma_200: float,
    proposed_regime: str,
    proposed_strategy: str,
    proposed_tp: float,
    proposed_sl: float,
    ai_config: dict,
) -> dict:
    """Quant Researcher AI meninjau histori strategi di DB saat siklus Autopilot 4 Jam."""
    learning_ctx = build_db_learning_context(db_session, user_id, symbol)
    fallback = {
        "strategy": proposed_strategy,
        "tp_pct": round(max(2.5, min(15.0, float(proposed_tp or 3.0))), 2),
        "sl_pct": round(max(2.0, min(8.0, float(proposed_sl or 3.0))), 2),
        "note": f"Regime {proposed_regime} (ATR {atr_pct:.2f}%) -> {proposed_strategy} TP {proposed_tp}% / SL {proposed_sl}%.",
    }

    prompt = f"""
Anda adalah Quant Researcher AI di MIXA Quant Lab.
Evaluasi kecocokan strategi dan TP/SL untuk koin {symbol} dalam regime pasar saat ini berdasarkan histori database.

DATA REGIME (4H):
- Harga: Rp {price:,.0f} | SMA50: Rp {sma_50:,.0f} | SMA200: Rp {sma_200:,.0f}
- Volatilitas ATR: {atr_pct:.2f}% | Regime Baseline: {proposed_regime}
- Rekomendasi Rule-Based: Strategi {proposed_strategy}, TP {proposed_tp}%, SL {proposed_sl}%

{learning_ctx['prompt_block']}

ATURAN:
- Pilih strategy dari daftar persis ini: MA Crossover, RSI Breakout, Bollinger Bands, Grid Trading, Gemini AI.
- tp_pct harus >= 1.8 dan <= 6.0 (target intraday realistis 2.0-3.0% agar melampaui biaya fee Indodax).
- sl_pct harus >= 1.8 dan <= 6.0.

BALAS HANYA JSON VALID TANPA MARKDOWN:
{{
  "strategy": "{proposed_strategy}",
  "tp_pct": {proposed_tp},
  "sl_pct": {proposed_sl},
  "note": "Alasan kuantitatif singkat maksimal 1 kalimat."
}}
"""
    try:
        raw = mixa._call_llm(
            prompt,
            model_name=ai_config.get("model", "gemini-2.5-flash"),
            ai_config=ai_config,
            timeout=18,
            max_retries=1,
        )
        parsed = json.loads(_strip_json_wrappers(raw))
        chosen_strat = str(parsed.get("strategy") or proposed_strategy).strip()
        if chosen_strat not in VALID_STRATEGIES:
            chosen_strat = proposed_strategy

        tp_val = round(max(1.8, min(6.0, float(parsed.get("tp_pct", proposed_tp)))), 2)
        sl_val = round(max(1.8, min(6.0, float(parsed.get("sl_pct", proposed_sl)))), 2)
        note_val = str(parsed.get("note") or fallback["note"]).strip()

        upsert_agent_state(
            db_session,
            user_id=user_id,
            agent_id="quant_researcher",
            symbol=symbol,
            role="Quant Researcher AI",
            state="briefing",
            action=chosen_strat,
            confidence=75,
            position_size_mult=1.0,
            headline=f"[{symbol}] {note_val}",
            details={"regime": proposed_regime, "atr_pct": round(atr_pct, 2), "tp": tp_val, "sl": sl_val},
            commit=False,
        )
        db_session.add(
            AgentMemory(
                user_id=user_id,
                symbol=symbol,
                agent_role="quant_researcher",
                memory_type="quant_review",
                outcome="APPROVED",
                strategy=chosen_strat,
                lesson=f"Quant Review {symbol} ({proposed_regime}): pakai {chosen_strat} (TP {tp_val}%/SL {sl_val}%). {note_val}",
            )
        )
        db_session.commit()
        return {"strategy": chosen_strat, "tp_pct": tp_val, "sl_pct": sl_val, "note": note_val}
    except Exception as e:
        logging.warning(f"Quant Researcher AI fallback dipakai untuk {symbol}: {e}")
        upsert_agent_state(
            db_session,
            user_id=user_id,
            agent_id="quant_researcher",
            symbol=symbol,
            role="Quant Researcher AI",
            state="monitoring",
            action=fallback["strategy"],
            confidence=60,
            position_size_mult=1.0,
            headline=fallback["note"],
        )
        return fallback


def record_post_trade_reflection(
    mixa,
    db_session,
    user_id: str,
    symbol: str,
    strategy: str,
    entry_price: float,
    exit_price: float,
    pnl_pct: float,
    rsi_val: float,
    hold_minutes: float,
    news_digest: Optional[dict],
    ai_config: dict,
):
    """Setelah posisi SELL ditutup, AI merangkum pelajaran nyata dan menyimpannya ke AgentMemory DB."""
    outcome = "WIN" if pnl_pct > 0 else "LOSS"
    news_sent = (news_digest or {}).get("sentiment", "NEUTRAL")
    fallback_lesson = (
        f"Trade {symbol} memakai {strategy} ditutup {outcome} ({pnl_pct:+.2f}%) dalam {hold_minutes:.0f} menit "
        f"pada RSI {rsi_val:.1f} & berita {news_sent}."
    )

    prompt = f"""
Anda adalah AI Post-Trade Coach untuk {symbol}.
Sebuah posisi baru saja ditutup. Buat 1-2 kalimat pelajaran praktis dalam Bahasa Indonesia agar keputusan berikutnya lebih akurat.

DATA TRADE SELESAI:
- Koin: {symbol} | Strategi: {strategy}
- Harga Entry: Rp {entry_price:,.0f} -> Exit: Rp {exit_price:,.0f}
- Hasil PnL: {pnl_pct:+.2f}% ({outcome})
- Durasi Hold: {hold_minutes:.0f} menit
- RSI-14 saat Exit: {rsi_val:.1f}
- Sentimen Berita: {news_sent}

BALAS HANYA TEKS SINGKAT 1-2 KALIMAT TANPA MARKDOWN.
"""
    lesson = fallback_lesson
    try:
        raw = mixa._call_llm(
            prompt,
            model_name=ai_config.get("model", "gemini-2.5-flash"),
            ai_config=ai_config,
            timeout=15,
            max_retries=1,
        )
        cleaned = _strip_json_wrappers(raw).replace("**", "").strip()
        if cleaned:
            lesson = cleaned[:360]
    except Exception as e:
        logging.warning(f"Post-trade reflection fallback untuk {symbol}: {e}")

    db_session.add(
        AgentMemory(
            user_id=user_id,
            symbol=symbol,
            agent_role="execution_specialist",
            memory_type="trade_reflection",
            outcome=outcome,
            pnl_pct=round(float(pnl_pct), 2),
            strategy=strategy,
            lesson=lesson,
            context_json=json.dumps({
                "entry_price": round(float(entry_price), 2),
                "exit_price": round(float(exit_price), 2),
                "rsi": round(float(rsi_val), 2),
                "hold_minutes": round(float(hold_minutes), 1),
                "news_sentiment": news_sent,
            }),
        )
    )
    upsert_agent_state(
        db_session,
        user_id=user_id,
        agent_id=coin_specialist_id(symbol),
        symbol=symbol,
        role=f"Coin Execution Specialist ({symbol})",
        state="briefing",
        action=outcome,
        confidence=80 if outcome == "WIN" else 45,
        position_size_mult=1.0,
        headline=f"[{outcome} {pnl_pct:+.2f}%] {lesson}",
        commit=False,
    )
    db_session.commit()
    return lesson


def evaluate_dca_gatekeeper_ai(
    mixa,
    db_session,
    user_id: str,
    symbol: str,
    df,
    state,
    current_price: float,
    pnl_pct: float,
    rsi_val: float,
    dca_count: int,
    dca_amount: float,
    news_digest: Optional[dict],
    ai_config: dict,
    btc_regime: Optional[dict] = None,
) -> dict:
    """Risk Officer AI & AI Fund Manager menilai apakah DCA aman atau menangkap pisau jatuh."""
    default_limit = _clamp_target_buy_price(current_price * 0.998, current_price)
    fallback = {
        "approve": True,
        "target_dca_price": default_limit,
        "reason": "Mode fallback DCA aktif.",
        "used_ai": False,
    }

    learning_ctx = build_db_learning_context(db_session, user_id, symbol)
    recent_closed = df.iloc[-7:-1] if len(df) >= 7 else df.tail(6)
    cols = [c for c in ["timestamp", "open", "high", "low", "close", "volume"] if c in recent_closed.columns]
    chart_str = recent_closed[cols].to_string(index=False) if not recent_closed.empty else "N/A"
    news_info = news_digest or {"sentiment": "NEUTRAL", "score": 0, "headline": "Netral"}
    macro_onchain = (news_info.get("macro_onchain") if isinstance(news_info, dict) else None) or get_macro_onchain_snapshot()
    coin_onchain = get_coin_onchain_signal(symbol)
    onchain_block = format_onchain_for_prompt(symbol, macro_onchain, coin_onchain)
    btc_regime_line = (
        f"\n- BTC Regime Filter: {btc_regime.get('summary')}"
        if isinstance(btc_regime, dict) and btc_regime.get("summary")
        else ""
    )

    prompt = f"""
Anda adalah Risk Officer AI & AI Fund Manager di MIXA Trading Desk.
Koin {symbol} sedang mengalami penurunan {pnl_pct:.2f}% dan memicu kandidat Safety Order DCA #{dca_count + 1} senilai Rp {dca_amount:,.0f}.
Evaluasi apakah DCA ini layak dieksekusi (harga menunjukkan tanda support/stabilisasi) ATAU wajib di-VETO (jatuh bebas / pisau jatuh / FUD berat).

DATA KONDISI {symbol}:
- Harga Saat Ini: Rp {current_price:,.0f}
- RSI-14 (Candle Close): {rsi_val:.2f}
- Sentimen Berita: {news_info.get('sentiment')} ({news_info.get('score')}) - {news_info.get('headline')}{btc_regime_line}

{onchain_block}

6 CANDLE CLOSE TERAKHIR:
{chart_str}

{learning_ctx['prompt_block']}

BALAS HANYA JSON VALID TANPA MARKDOWN:
{{
  "approve": true,
  "target_dca_price": {default_limit:.2f},
  "reason": "Alasan persetujuan atau veto DCA maksimal 1 kalimat."
}}
"""
    try:
        raw = mixa._call_llm(
            prompt,
            model_name=ai_config.get("model", "gemini-2.5-flash"),
            ai_config=ai_config,
            timeout=18,
            max_retries=1,
        )
        parsed = json.loads(_strip_json_wrappers(raw))
        approve = bool(parsed.get("approve", True))
        target_dca_price = _clamp_target_buy_price(parsed.get("target_dca_price"), current_price)
        reason = str(parsed.get("reason") or fallback["reason"]).strip()

        upsert_agent_state(
            db_session,
            user_id=user_id,
            agent_id="risk_officer",
            symbol=symbol,
            role="Risk Officer AI",
            state="executing" if approve else "alert",
            action="DCA_OK" if approve else "DCA_VETO",
            confidence=75 if approve else 85,
            position_size_mult=1.0,
            headline=f"[DCA #{dca_count + 1} {symbol}] {reason}",
            commit=False,
        )
        prev_fm = _load_agent_details(db_session, user_id, "fund_manager")
        upsert_agent_state(
            db_session,
            user_id=user_id,
            agent_id="fund_manager",
            symbol=symbol,
            role="AI Fund Manager",
            state="executing" if approve else "alert",
            action="DCA_APPROVE" if approve else "DCA_VETO",
            confidence=75 if approve else 85,
            position_size_mult=1.0,
            headline=f"[DCA #{dca_count + 1} {symbol}] {reason}",
            details=prev_fm or None,
            commit=False,
        )
        db_session.add(
            OfficeDecisionLog(
                user_id=user_id,
                symbol=symbol,
                role="AI Fund Manager",
                action_type="ai_dca_gatekeeper",
                summary=f"[DCA #{dca_count + 1}] {reason}",
                status="auto_approved" if approve else "auto_vetoed",
            )
        )
        if not approve:
            db_session.add(
                AgentMemory(
                    user_id=user_id,
                    symbol=symbol,
                    agent_role="risk_officer",
                    memory_type="decision_outcome",
                    outcome="VETO",
                    strategy=getattr(state, "strategy", None),
                    lesson=f"Veto DCA #{dca_count + 1} pada {symbol}: {reason}",
                )
            )
        db_session.commit()
        return {
            "approve": approve,
            "target_dca_price": target_dca_price,
            "reason": reason,
            "used_ai": True,
        }
    except Exception as e:
        logging.warning(f"DCA Gatekeeper fallback untuk {symbol}: {e}")
        return fallback


def run_ai_internal_meeting_and_curate(
    mixa,
    db_session,
    user_id: str,
    indodax_executor,
    top_volume: list,
    max_active_coins: int,
    news_list: list,
    ai_config: dict,
    autonomy_cfg: dict,
    btc_regime: Optional[dict] = None,
) -> dict:
    """
    Rapat Internal Riset & Kurasi Portofolio oleh seluruh karakter AI:
    1. Kumpulkan riset pasar Indodax, status saldo/posisi DB, & histori win rate.
    2. Gelar rapat konsensus AI: tentukan koin tambah, ubah konfigurasi, nonaktifkan, atau hapus,
       beserta target harga beli & pengaturan Bot Management otomatis + Usulan War Room.
    3. Eksekusi aman dengan hard guard (dilarang sentuh koin yg pegang posisi / open order).
    """
    balances = indodax_executor.get_balance() or {}
    idr_balance = float(balances.get("IDR", 0.0) or 0.0)
    all_states = db_session.query(BotState).filter_by(user_id=user_id).all()
    existing_map = {s.symbol: s for s in all_states}

    price_lookup = {}
    try:
        for base_sym, live_p in (get_all_tickers_idr() or {}).items():
            if float(live_p or 0.0) > 0:
                price_lookup[f"{base_sym}/IDR"] = float(live_p)
    except Exception:
        pass
    for mk in top_volume or []:
        sym_m = mk.get("symbol")
        if sym_m and mk.get("price"):
            price_lookup[sym_m] = float(mk.get("price") or 0.0)

    protected_symbols = set()
    existing_dossiers = []
    for st in all_states:
        base = st.symbol.split("/")[0]
        asset_bal = float(balances.get(base, 0.0) or 0.0)
        cur_p = float(price_lookup.get(st.symbol) or st.current_price or 0.0)
        if cur_p <= 0:
            cur_p = float(indodax_executor.get_current_price(st.symbol) or 0.0)
        if cur_p > 0:
            price_lookup[st.symbol] = cur_p
            st.current_price = cur_p

        val_idr = asset_bal * cur_p
        has_open_ord = bool(indodax_executor.has_open_orders(st.symbol))
        has_pos = (float(st.entry_price or 0.0) > 0.0) or (val_idr >= 10000.0)
        is_protected = has_pos or has_open_ord
        if is_protected:
            protected_symbols.add(st.symbol)

        c_ctx = build_db_learning_context(db_session, user_id, st.symbol)
        existing_dossiers.append({
            "symbol": st.symbol,
            "is_active": bool(st.is_active == 1),
            "is_protected_holding": is_protected,
            "price": cur_p,
            "strategy": st.strategy,
            "tp_pct": st.take_profit_pct,
            "sl_pct": st.stop_loss_pct,
            "buy_amount": st.buy_amount,
            "win_rate": c_ctx["coin_win_rate"],
            "trades": c_ctx["coin_trades"],
            "loss_streak": c_ctx["coin_consecutive_losses"],
        })

    market_candidates = []
    cand_onchain_map = {}
    rsi_checked = 0
    for mk in (top_volume or [])[:12]:
        sym = mk.get("symbol")
        if not sym:
            continue
        p = float(mk.get("price") or price_lookup.get(sym) or 0.0)
        rsi_est = None
        if rsi_checked < 5:
            try:
                api_sym = sym.replace("/", "")
                df_cand = indodax_executor.fetch_hidden_ohlcv(api_sym, tf="15", limit=35)
                if df_cand is not None and not df_cand.empty:
                    if p <= 0:
                        p = float(df_cand.iloc[-1]["close"])
                    rsi_series = compute_rsi(df_cand["close"], period=14)
                    rsi_est = round(float(rsi_series.iloc[-2] if len(rsi_series) >= 2 else rsi_series.iloc[-1]), 1)
                rsi_checked += 1
            except Exception:
                pass
        if p <= 0:
            p = float(indodax_executor.get_current_price(sym) or 0.0)
        if p > 0:
            price_lookup[sym] = p

        onchain_sig = None
        if len(cand_onchain_map) < 5:
            onchain_sig = get_coin_onchain_signal(sym)
            cand_onchain_map[sym] = onchain_sig

        m_ctx = build_db_learning_context(db_session, user_id, sym)
        cand_row = {
            "symbol": sym,
            "price": p,
            "change_24h": round(float(mk.get("change") or 0.0), 2),
            "change_7d": round(float(mk.get("change_7d") or 0.0), 2),
            "volume_idr": round(float(mk.get("volume") or 0.0), 0),
            "rsi_15m": rsi_est,
            "db_win_rate": m_ctx["coin_win_rate"],
            "db_trades": m_ctx["coin_trades"],
        }
        if onchain_sig:
            cand_row["onchain_sentiment"] = onchain_sig.get("onchain_sentiment", "NEUTRAL")
            cand_row["dex_buy_sell_ratio_1h"] = onchain_sig.get("dex_buy_sell_ratio_1h", 1.0)
            cand_row["dex_volume_24h_usd"] = onchain_sig.get("dex_volume_24h_usd", 0.0)
        market_candidates.append(cand_row)

    news_digest = evaluate_news_scout_ai(mixa, db_session, user_id, news_list or [], ai_config)
    macro_onchain = news_digest.get("macro_onchain") or get_macro_onchain_snapshot()
    if btc_regime is None:
        btc_regime = get_btc_regime_status(indodax_executor)
    portfolio_ctx = build_db_learning_context(db_session, user_id, "PORTFOLIO")
    min_buy_idr, max_buy_idr, affordable_slots = compute_coin_capital_bounds(idr_balance)
    current_active_count = sum(1 for st in all_states if st.is_active == 1)
    target_min_active = min(max(1, int(max_active_coins or 5)), max(0, int(affordable_slots)))
    sample_cand = market_candidates[0] if market_candidates else {"symbol": "BTC/IDR", "price": 850000000.0}
    sample_sym = sample_cand.get("symbol", "BTC/IDR")
    sample_price = round(float(sample_cand.get("price") or 850000000.0) * 0.998, 2)
    sample_amt = round(max(min_buy_idr, min(max_buy_idr, round(idr_balance * 0.45, 0) if idr_balance >= min_buy_idr else min_buy_idr)), 0)

    prompt = f"""
Anda adalah Rapat Komite Riset & Manajemen Portofolio Internal MIXA Trading Office.
Seluruh karakter hadir sebagai profesional desk trading institusional, membawa riset masing-masing dan mengambil keputusan final portofolio Bot Management untuk memaksimalkan profit bersih:
- News Scout AI: membawa sentimen berita ({news_digest.get('sentiment')} skor {news_digest.get('score')}: {news_digest.get('headline')}) + suhu on-chain makro ({macro_onchain.get('summary')}) + BTC Regime ({btc_regime.get('summary', 'Normal')}) & kandidat pasar Indodax.
- Quant Researcher AI: menentukan strategi optimal ("Gemini AI" untuk AI Autonomous proaktif tiap 15m, atau MA Crossover / RSI Breakout / Bollinger Bands / Grid Trading), TP/SL realistis (TP >= 2.5% agar menang fee Indodax), dan hindari menyalakan use_macro_trend=true untuk strategi pantulan (RSI Breakout / Bollinger Bands) agar sinyal pantulan tidak saling membatalkan!
- Risk Officer AI: menilai mana koin yang lesu sementara (NONAKTIFKAN), mana yang buruk/berbahaya (HAPUS permanen), memperhatikan sinyal DEX buy/sell on-chain agar tidak melawan arus whale, mengaktifkan Trailing Stop / Whale Radar / DCA secara tepat, serta melarang penyentuhan koin yang sedang HOLD posisi.
- Per-Coin Execution Specialists: menetapkan target harga beli optimal ("target_buy_price" dalam Rupiah, rentang -3% s/d +0.3% dari harga saat ini).
- AI Fund Manager: pemimpin rapat yang menetapkan kuota maksimal {max_active_coins} koin aktif, alokasi modal UNIK per koin ("buy_amount" & "allocation_reason") sesuai profil likuiditas/risiko/win rate tiap koin, notulen rapat, serta Usulan War Room berbasis AI.

KONDISI ON-CHAIN MAKRO & BTC REGIME (READ-ONLY BLOCKCHAIN, EKSEKUSI TETAP INDODAX):
- {macro_onchain.get('summary', 'Netral')}
- {btc_regime.get('summary', 'Normal')}

KONDISI SALDO & HISTORI PORTOFOLIO DB:
- Saldo IDR Tersedia: Rp {idr_balance:,.0f}
- Jumlah Koin Aktif Saat Ini: {current_active_count} / {max_active_coins} (Minimal target aktif jika saldo cukup: {target_min_active} koin)
- Kapasitas Slot Modal Nyata Saat Ini: {affordable_slots} koin (batas minimum bursa Indodax Rp {min_buy_idr:,.0f}/order)
- Rentang Modal Dinamis Per Koin (Adaptif Cerdas): Rp {min_buy_idr:,.0f} s/d Rp {max_buy_idr:,.0f}
- Maksimal Koin Watchlist Aktif: {max_active_coins}
- {portfolio_ctx['prompt_block']}

KOIN SAAT INI DI BOT MANAGEMENT:
{json.dumps(existing_dossiers, ensure_ascii=False)}

KANDIDAT MARKET INDODAX TERATAS:
{json.dumps(market_candidates, ensure_ascii=False)}

ATURAN WAJIB:
1. Koin dengan "is_protected_holding": true DILARANG dimasukkan ke deactivate_coins atau delete_coins!
2. WAJIB AKTIFKAN PELUANG: Jika jumlah koin aktif saat ini < {target_min_active} dan saldo IDR >= Rp {min_buy_idr:,.0f} (serta BTC tidak sedang DUMP parah), AI Fund Manager WAJIB mengaktifkan minimal 1 hingga {target_min_active} koin terbaik lewat "add_coins" (atau "reconfigure_coins" dengan "activate": true untuk koin nonaktif yang potensial) agar desk trading aktif memantau dan mengeksekusi peluang profit!
3. Klasifikasikan dengan tegas:
   - Koin BAGUS -> add_coins (jika belum ada/masih nonaktif) atau reconfigure_coins (optimalkan parameter Bot Management-nya, sertakan "activate": true).
   - Koin TENGAH-TENGAH / konsolidasi / kurang momentum sementara -> deactivate_coins (nonaktifkan sementara).
   - Koin BURUK / histori rugi kronis / tidak prospektif -> delete_coins (hapus permanen).
4. Alokasi Modal Dinamis Per Koin:
   - Jangan menyamakan modal semua koin secara kaku! Koin kuat/likuid (win rate baik) beri porsi lebih besar; altcoin berisiko beri porsi lebih kecil dalam rentang Rp {min_buy_idr:,.0f} - Rp {max_buy_idr:,.0f}.
   - Jika Kapasitas Slot Modal == 1 (saldo kecil), alokasikan hingga Rp {max_buy_idr:,.0f} untuk koin kandidat terkuat.
5. Setiap koin di add_coins dan reconfigure_coins wajib menyertakan:
   strategy, buy_amount, allocation_reason, take_profit_pct, stop_loss_pct, target_buy_price, target_buy_reason, use_trailing_stop, trailing_stop_pct, use_dca, dca_max_orders, dca_step_pct, use_macro_trend, use_whale_radar, use_trailing_buy, trailing_buy_pct, use_autotune, activate, reason.
   Gunakan profil Intraday Realistis: take_profit_pct 2.0-3.0%, stop_loss_pct 2.0-3.0%, use_trailing_stop true, trailing_stop_pct 1.2-1.5% agar profit lebih cepat terkunci di atas fee Indodax.

BALAS HANYA JSON VALID TANPA MARKDOWN:
{{
  "meeting_minutes": "Ringkasan hasil riset & kesepakatan rapat internal 2-3 kalimat dalam Bahasa Indonesia.",
  "news_brief": "Temuan utama News Scout AI max 1 kalimat.",
  "quant_brief": "Rekomendasi strategi Quant Researcher AI max 1 kalimat.",
  "risk_brief": "Catatan mitigasi Risk Officer AI max 1 kalimat.",
  "add_coins": [
    {{
      "symbol": "{sample_sym}",
      "strategy": "Gemini AI",
      "buy_amount": {sample_amt},
      "allocation_reason": "Likuiditas utama & momentum teknikal sehat.",
      "take_profit_pct": 2.5,
      "stop_loss_pct": 2.5,
      "target_buy_price": {sample_price},
      "target_buy_reason": "Level bid optimal di bawah harga saat ini.",
      "use_trailing_stop": true,
      "trailing_stop_pct": 1.3,
      "use_dca": false,
      "dca_max_orders": 2,
      "dca_step_pct": 3.0,
      "use_macro_trend": false,
      "use_whale_radar": true,
      "use_trailing_buy": false,
      "trailing_buy_pct": 1.0,
      "use_autotune": true,
      "activate": true,
      "reason": "Kandidat terkuat dari riset pasar & on-chain."
    }}
  ],
  "reconfigure_coins": [],
  "deactivate_coins": [],
  "delete_coins": [],
  "war_room_recommendations": [
    {{
      "symbol": "{sample_sym}",
      "role": "Quant Researcher AI",
      "action_type": "apply_ai_config",
      "severity": "medium",
      "title": "Judul singkat usulan AI",
      "summary": "Penjelasan riset mengapa tindakan ini disarankan.",
      "params": {{"strategy": "Gemini AI", "take_profit_pct": 4.5, "stop_loss_pct": 3.0}}
    }}
  ]
}}
"""

    report = {
        "used_ai": False,
        "meeting_minutes": "Rapat internal mode fallback: parameter dan daftar koin dipertahankan aman.",
        "news_brief": news_digest.get("headline", ""),
        "quant_brief": "Menunggu siklus evaluasi Quant Researcher AI.",
        "risk_brief": "Koin dengan saldo atau posisi aktif dilindungi penuh.",
        "added": [],
        "reconfigured": [],
        "deactivated": [],
        "deleted": [],
        "skipped_by_safety": [],
        "war_room_recommendations": [],
    }

    try:
        raw = mixa._call_llm(
            prompt,
            model_name=ai_config.get("model", "gemini-2.5-flash"),
            ai_config=ai_config,
            timeout=45,
            max_retries=2,
        )
        parsed = json.loads(_strip_json_wrappers(raw))
        report["used_ai"] = True
        report["meeting_minutes"] = str(parsed.get("meeting_minutes") or report["meeting_minutes"]).strip()
        report["news_brief"] = str(parsed.get("news_brief") or report["news_brief"]).strip()
        report["quant_brief"] = str(parsed.get("quant_brief") or report["quant_brief"]).strip()
        report["risk_brief"] = str(parsed.get("risk_brief") or report["risk_brief"]).strip()
    except Exception as e:
        err_short = str(e)[:180]
        logging.warning(f"[{user_id}] Rapat Riset AI fallback: {err_short}")
        report["meeting_minutes"] = f"Rapat Riset AI memakai mode aman fallback karena gangguan LLM: {err_short}"
        upsert_agent_state(
            db_session,
            user_id=user_id,
            agent_id="ops_engineer",
            symbol="PORTFOLIO",
            role="Ops Engineer",
            state="alert",
            action="MEETING_FALLBACK",
            confidence=50,
            position_size_mult=1.0,
            headline=f"Rapat Riset AI fallback: {err_short}",
            commit=False,
        )
        db_session.add(
            Notification(
                user_id=user_id,
                message=f"[Rapat Riset AI Fallback] Gagal memanggil LLM ({err_short}).",
                type="warning",
            )
        )
        db_session.commit()
        return report

    def _norm_sym(s: str, allow_portfolio: bool = False) -> str:
        val = (s or "").strip().upper().replace("_", "/")
        if not val:
            return ""
        if val in ("PORTFOLIO", "PORTFOLIO/IDR", "ALL", "-"):
            return "PORTFOLIO" if allow_portfolio else ""
        if "/" not in val:
            val = f"{val}/IDR"
        return val

    def _sanitize_coin_params(item: dict, sym: str) -> dict:
        strat = str(item.get("strategy") or "MA Crossover").strip()
        if strat not in VALID_STRATEGIES:
            strat = "MA Crossover"
        cur_p = float(price_lookup.get(sym) or 0.0)
        if cur_p <= 0:
            cur_p = float(indodax_executor.get_current_price(sym) or 0.0)
        target_p = _clamp_target_buy_price(item.get("target_buy_price"), cur_p)
        raw_amt = float(item.get("buy_amount") or min_buy_idr)
        buy_amt = round(max(min_buy_idr, min(max_buy_idr, raw_amt)), 0)
        alloc_pct = round((buy_amt / idr_balance) * 100.0, 1) if idr_balance > 0 else 0.0
        return {
            "strategy": strat,
            "buy_amount": buy_amt,
            "allocation_pct": alloc_pct,
            "allocation_reason": str(item.get("allocation_reason") or item.get("reason") or "Alokasi modal adaptif sesuai profil risiko koin.").strip(),
            "take_profit_pct": round(max(1.8, min(8.0, float(item.get("take_profit_pct") or 2.5))), 2),
            "stop_loss_pct": round(max(1.8, min(6.0, float(item.get("stop_loss_pct") or 2.5))), 2),
            "use_trailing_stop": 1 if item.get("use_trailing_stop", True) else 0,
            "trailing_stop_pct": round(max(1.0, min(3.5, float(item.get("trailing_stop_pct") or 1.3))), 2),
            "use_dca": 1 if item.get("use_dca", False) else 0,
            "dca_max_orders": max(1, min(5, int(item.get("dca_max_orders") or 3))),
            "dca_step_pct": round(max(2.0, min(8.0, float(item.get("dca_step_pct") or 3.0))), 2),
            "use_macro_trend": 1 if item.get("use_macro_trend", True) else 0,
            "use_whale_radar": 1 if item.get("use_whale_radar", True) else 0,
            "use_trailing_buy": 1 if item.get("use_trailing_buy", False) else 0,
            "trailing_buy_pct": round(max(0.5, min(3.0, float(item.get("trailing_buy_pct") or 1.0))), 2),
            "use_autotune": 1 if item.get("use_autotune", True) else 0,
            "target_buy_price": target_p,
            "target_buy_reason": str(item.get("target_buy_reason") or item.get("reason") or "Rekomendasi hasil riset AI.").strip(),
            "reason": str(item.get("reason") or "Keputusan rapat internal AI.").strip(),
        }

    # 1. DEACTIVATE (Nonaktifkan sementara koin tengah-tengah)
    for item in (parsed.get("deactivate_coins") or []):
        sym = _norm_sym(item.get("symbol") if isinstance(item, dict) else str(item))
        reason = item.get("reason", "Lesu sementara") if isinstance(item, dict) else "Lesu sementara"
        if not sym or sym not in existing_map:
            continue
        if sym in protected_symbols:
            report["skipped_by_safety"].append({"symbol": sym, "action": "deactivate", "reason": "Masih memiliki saldo/posisi atau open order."})
            continue
        st = existing_map[sym]
        if st.is_active == 1:
            st.is_active = 0
            report["deactivated"].append({"symbol": sym, "reason": reason})

    # 2. DELETE (Hapus koin buruk)
    for item in (parsed.get("delete_coins") or []):
        sym = _norm_sym(item.get("symbol") if isinstance(item, dict) else str(item))
        reason = item.get("reason", "Kinerja buruk / tidak prospektif") if isinstance(item, dict) else "Kinerja buruk"
        if not sym or sym not in existing_map:
            continue
        if sym in protected_symbols:
            report["skipped_by_safety"].append({"symbol": sym, "action": "delete", "reason": "Masih memiliki saldo/posisi atau open order."})
            continue
        st = existing_map.pop(sym)
        db_session.delete(st)
        old_spec = db_session.query(AgentCycleState).filter_by(user_id=user_id, agent_id=coin_specialist_id(sym)).first()
        if old_spec:
            db_session.delete(old_spec)
        report["deleted"].append({"symbol": sym, "reason": reason})

    # 3. RECONFIGURE (Atur Bot Management & aktifkan kembali jika disetujui)
    active_count = sum(1 for st in existing_map.values() if st.is_active == 1)
    configured_for_spec = []
    for item in (parsed.get("reconfigure_coins") or []):
        if not isinstance(item, dict):
            continue
        sym = _norm_sym(item.get("symbol"))
        if not sym or sym not in existing_map:
            continue
        st = existing_map[sym]
        params = _sanitize_coin_params(item, sym)
        if sym in protected_symbols:
            # Hanya izinkan pengaktifan proteksi risiko saat sedang pegang posisi
            if params["use_trailing_stop"]:
                st.use_trailing_stop = 1
            if params["use_whale_radar"]:
                st.use_whale_radar = 1
            report["reconfigured"].append({
                "symbol": sym,
                "strategy": st.strategy,
                "target_buy_price": params["target_buy_price"],
                "note": "Sedang pegang posisi: hanya proteksi risiko diperbarui (parameter inti aman).",
            })
        else:
            activated_now = False
            if st.is_active == 0 and item.get("activate", True) and active_count < max_active_coins:
                st.is_active = 1
                st.signal = "HOLD"
                st.entry_price = 0.0
                active_count += 1
                activated_now = True
            st.strategy = params["strategy"]
            st.buy_amount = params["buy_amount"]
            st.take_profit_pct = params["take_profit_pct"]
            st.stop_loss_pct = params["stop_loss_pct"]
            st.use_trailing_stop = params["use_trailing_stop"]
            st.trailing_stop_pct = params["trailing_stop_pct"]
            st.use_dca = params["use_dca"]
            st.dca_max_orders = params["dca_max_orders"]
            st.dca_step_pct = params["dca_step_pct"]
            st.use_macro_trend = params["use_macro_trend"]
            st.use_whale_radar = params["use_whale_radar"]
            st.use_trailing_buy = params["use_trailing_buy"]
            st.trailing_buy_pct = params["trailing_buy_pct"]
            st.use_autotune = params["use_autotune"]
            report["reconfigured"].append({
                "symbol": sym,
                "strategy": params["strategy"],
                "tp_pct": params["take_profit_pct"],
                "sl_pct": params["stop_loss_pct"],
                "buy_amount": params["buy_amount"],
                "target_buy_price": params["target_buy_price"],
                "activated": activated_now,
                "reason": params["reason"],
            })
        configured_for_spec.append((sym, params))

    # 4. ADD (Tambah / aktifkan koin bagus hingga batas kuota)
    for item in (parsed.get("add_coins") or []):
        if not isinstance(item, dict):
            continue
        sym = _norm_sym(item.get("symbol"))
        if not sym:
            continue
        params = _sanitize_coin_params(item, sym)
        st = existing_map.get(sym)
        if st:
            if st.is_active == 1:
                continue
            if active_count >= max_active_coins:
                break
            st.is_active = 1
            st.signal = "HOLD"
            st.entry_price = 0.0
        else:
            if active_count >= max_active_coins:
                break
            st = BotState(user_id=user_id, symbol=sym, is_active=1, signal="HOLD", mode="AUTO")
            db_session.add(st)
            existing_map[sym] = st

        st.strategy = params["strategy"]
        st.buy_amount = params["buy_amount"]
        st.take_profit_pct = params["take_profit_pct"]
        st.stop_loss_pct = params["stop_loss_pct"]
        st.use_trailing_stop = params["use_trailing_stop"]
        st.trailing_stop_pct = params["trailing_stop_pct"]
        st.use_dca = params["use_dca"]
        st.dca_max_orders = params["dca_max_orders"]
        st.dca_step_pct = params["dca_step_pct"]
        st.use_macro_trend = params["use_macro_trend"]
        st.use_whale_radar = params["use_whale_radar"]
        st.use_trailing_buy = params["use_trailing_buy"]
        st.trailing_buy_pct = params["trailing_buy_pct"]
        st.use_autotune = params["use_autotune"]
        active_count += 1

        report["added"].append({
            "symbol": sym,
            "strategy": params["strategy"],
            "buy_amount": params["buy_amount"],
            "target_buy_price": params["target_buy_price"],
            "reason": params["reason"],
        })
        configured_for_spec.append((sym, params))

    # 4B. SAFETY NET: Jika masih 0 koin aktif padahal saldo & kandidat siap, aktifkan kandidat terkuat
    if (
        active_count == 0
        and report["used_ai"]
        and market_candidates
        and idr_balance >= INDODAX_MIN_ORDER_IDR
        and not btc_regime.get("block_altcoin_buy")
    ):
        pick = market_candidates[0]
        sym = pick["symbol"]
        default_amt = round(max(min_buy_idr, min(max_buy_idr, round(idr_balance * 0.45, 0))), 0)
        params = _sanitize_coin_params({
            "symbol": sym,
            "strategy": "Gemini AI",
            "buy_amount": default_amt,
            "allocation_reason": "Auto-aktivasi kandidat terkuat agar desk aktif berdagang.",
            "take_profit_pct": 2.5,
            "stop_loss_pct": 2.5,
            "use_trailing_stop": True,
            "trailing_stop_pct": 1.3,
            "use_dca": False,
            "use_macro_trend": False,
            "use_whale_radar": True,
            "use_trailing_buy": False,
            "use_autotune": True,
            "target_buy_price": float(pick.get("price") or 0.0) * 0.998,
            "target_buy_reason": "Safety net bid 0.2% di bawah pasar.",
            "reason": "Safety net Fund Manager: tidak boleh ada 0 koin aktif saat saldo tersedia.",
        }, sym)
        st = existing_map.get(sym)
        if st:
            st.is_active = 1
            st.signal = "HOLD"
            st.entry_price = 0.0
        else:
            st = BotState(user_id=user_id, symbol=sym, is_active=1, signal="HOLD", mode="AUTO")
            db_session.add(st)
            existing_map[sym] = st
        st.strategy = params["strategy"]
        st.buy_amount = params["buy_amount"]
        st.take_profit_pct = params["take_profit_pct"]
        st.stop_loss_pct = params["stop_loss_pct"]
        st.use_trailing_stop = params["use_trailing_stop"]
        st.trailing_stop_pct = params["trailing_stop_pct"]
        st.use_dca = params["use_dca"]
        st.dca_max_orders = params["dca_max_orders"]
        st.dca_step_pct = params["dca_step_pct"]
        st.use_macro_trend = params["use_macro_trend"]
        st.use_whale_radar = params["use_whale_radar"]
        st.use_trailing_buy = params["use_trailing_buy"]
        st.trailing_buy_pct = params["trailing_buy_pct"]
        st.use_autotune = params["use_autotune"]
        active_count += 1
        report["added"].append({
            "symbol": sym,
            "strategy": params["strategy"],
            "buy_amount": params["buy_amount"],
            "target_buy_price": params["target_buy_price"],
            "reason": params["reason"],
        })
        configured_for_spec.append((sym, params))
        report["meeting_minutes"] += f" [Auto-Safety] {sym} diaktifkan sebagai desk utama."

    # Sinkronkan target harga beli & konfigurasi ke masing-masing Coin Execution Specialist
    for sym, params in configured_for_spec:
        spec_id = coin_specialist_id(sym)
        prev_details = _load_agent_details(db_session, user_id, spec_id)
        onchain_sig = cand_onchain_map.get(sym) or get_coin_onchain_signal(sym, cached_only=True)
        prev_details.update({
            "target_buy_price": params["target_buy_price"],
            "target_buy_reason": params["target_buy_reason"],
            "allocation_pct": params.get("allocation_pct", 0.0),
            "allocation_reason": params.get("allocation_reason", ""),
            "onchain_sentiment": onchain_sig.get("onchain_sentiment", "NEUTRAL"),
            "dex_buy_sell_ratio_1h": onchain_sig.get("dex_buy_sell_ratio_1h", 1.0),
            "dex_volume_24h_usd": onchain_sig.get("dex_volume_24h_usd", 0.0),
            "onchain_summary": onchain_sig.get("summary", ""),
            "auto_configured": True,
            "strategy": params["strategy"],
        })
        upsert_agent_state(
            db_session,
            user_id=user_id,
            agent_id=spec_id,
            symbol=sym,
            role=f"Coin Execution Specialist ({sym})",
            state="briefing",
            action="CURATED",
            confidence=78,
            position_size_mult=1.0,
            headline=f"Target Beli AI Rp {params['target_buy_price']:,.0f} | {params['strategy']} ({params['take_profit_pct']}%/{params['stop_loss_pct']}%)",
            details=prev_details,
            commit=False,
        )

    # Susun War Room AI Recommendations
    ai_recs = []
    for idx, rec in enumerate((parsed.get("war_room_recommendations") or [])[:5]):
        if not isinstance(rec, dict):
            continue
        r_sym = _norm_sym(rec.get("symbol") or "PORTFOLIO", allow_portfolio=True) or "PORTFOLIO"
        r_role = str(rec.get("role") or "AI Fund Manager").strip()
        r_action = str(rec.get("action_type") or "apply_ai_config").strip()
        r_sev = str(rec.get("severity") or "medium").lower()
        if r_sev not in ("high", "medium", "low"):
            r_sev = "medium"
        ai_recs.append({
            "id": f"ai-rec-{idx}-{r_sym}",
            "symbol": r_sym,
            "role": r_role,
            "agent_id": "fund_manager",
            "action_type": r_action,
            "severity": r_sev,
            "title": str(rec.get("title") or f"Usulan AI untuk {r_sym}")[:90],
            "summary": str(rec.get("summary") or report["meeting_minutes"])[:260],
            "params": rec.get("params") if isinstance(rec.get("params"), dict) else {},
        })
    report["war_room_recommendations"] = ai_recs

    meeting_summary = {
        "timestamp": get_wib_time().isoformat(),
        "meeting_minutes": report["meeting_minutes"],
        "news_brief": report["news_brief"],
        "quant_brief": report["quant_brief"],
        "risk_brief": report["risk_brief"],
        "added_count": len(report["added"]),
        "reconfigured_count": len(report["reconfigured"]),
        "deactivated_count": len(report["deactivated"]),
        "deleted_count": len(report["deleted"]),
        "skipped_count": len(report["skipped_by_safety"]),
    }

    fm_details = _load_agent_details(db_session, user_id, "fund_manager")
    fm_details["latest_meeting"] = meeting_summary
    fm_details["war_room_recommendations"] = ai_recs
    fm_details["meeting_idr_free"] = round(float(idr_balance or 0.0), 2)
    fm_details["meeting_held_coins"] = sorted([s.split("/")[0].upper() for s in protected_symbols if s])

    upsert_agent_state(
        db_session,
        user_id=user_id,
        agent_id="fund_manager",
        symbol="PORTFOLIO",
        role="AI Fund Manager",
        state="briefing",
        action="MEETING_DONE",
        confidence=82,
        position_size_mult=1.0,
        headline=report["meeting_minutes"],
        details=fm_details,
        commit=False,
    )
    upsert_agent_state(
        db_session,
        user_id=user_id,
        agent_id="quant_researcher",
        symbol="PORTFOLIO",
        role="Quant Researcher AI",
        state="briefing",
        action="RESEARCH_OK",
        confidence=80,
        position_size_mult=1.0,
        headline=report["quant_brief"],
        commit=False,
    )
    upsert_agent_state(
        db_session,
        user_id=user_id,
        agent_id="risk_officer",
        symbol="PORTFOLIO",
        role="Risk Officer AI",
        state="alert" if report["skipped_by_safety"] else "briefing",
        action="GUARDED",
        confidence=85,
        position_size_mult=1.0,
        headline=report["risk_brief"],
        commit=False,
    )

    db_session.add(
        OfficeDecisionLog(
            user_id=user_id,
            symbol="PORTFOLIO",
            role="AI Fund Manager",
            action_type="ai_internal_meeting",
            summary=(
                f"[Rapat Riset AI: +{len(report['added'])} | ~{len(report['reconfigured'])} | "
                f"Off:{len(report['deactivated'])} | Del:{len(report['deleted'])}] {report['meeting_minutes']}"
            )[:320],
            status="auto_approved",
        )
    )
    db_session.add(
        AgentMemory(
            user_id=user_id,
            symbol="PORTFOLIO",
            agent_role="fund_manager",
            memory_type="decision_outcome",
            outcome="APPROVED",
            lesson=report["meeting_minutes"][:360],
        )
    )
    db_session.add(
        Notification(
            user_id=user_id,
            message=(
                f"[Rapat Riset AI] +{len(report['added'])} tambah, ~{len(report['reconfigured'])} atur, "
                f"{len(report['deactivated'])} nonaktif, {len(report['deleted'])} hapus. {report['meeting_minutes']}"
            ),
            type="info",
        )
    )
    db_session.commit()
    return report
