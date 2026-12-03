import json
import logging
from typing import Optional

from database import (
    AgentCycleState,
    AgentMemory,
    AppConfig,
    BotState,
    OfficeDecisionLog,
    TradeHistory,
    get_wib_time,
)
from mixa_ai import _strip_json_wrappers

VALID_STRATEGIES = {
    "MA Crossover",
    "RSI Breakout",
    "Bollinger Bands",
    "Grid Trading",
    "Gemini AI",
}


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

    try:
        daily_max_loss = float(kv.get("DAILY_MAX_LOSS_PCT", "3.0") or 3.0)
    except (TypeError, ValueError):
        daily_max_loss = 3.0
    daily_max_loss = max(0.5, min(25.0, daily_max_loss))

    try:
        ai_min_conf = int(float(kv.get("AI_MIN_CONFIDENCE", "60") or 60))
    except (TypeError, ValueError):
        ai_min_conf = 60
    ai_min_conf = max(30, min(95, ai_min_conf))

    return {
        "ai_autonomous_enabled": ai_autonomous_enabled,
        "daily_max_loss_pct": daily_max_loss,
        "ai_min_confidence": ai_min_conf,
    }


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
) -> dict:
    """
    Pagar pengaman keras yang TIDAK BISA dilanggar AI Fund Manager:
    1) Daily Max Loss Circuit Breaker
    2) Batas Maksimal Posisi Terbuka Bersamaan
    """
    ctx = learning_ctx or build_db_learning_context(db_session, user_id, symbol)
    daily_pnl = float(ctx["daily_realized_pnl_pct"])
    open_cnt = int(ctx["open_positions_count"])
    daily_limit = abs(float(autonomy_cfg.get("daily_max_loss_pct", 3.0)))

    circuit_breaker_triggered = daily_pnl <= -daily_limit
    exposure_cap_hit = open_cnt >= max(1, int(max_open_positions or 5))

    reasons = []
    if circuit_breaker_triggered:
        reasons.append(f"Circuit Breaker Aktif: Rugi harian ({daily_pnl:+.2f}%) melewati batas -{daily_limit:.2f}%.")
    if exposure_cap_hit:
        reasons.append(f"Batas Eksposur Aktif: Sudah ada {open_cnt}/{max_open_positions} posisi terbuka.")

    return {
        "allow_buy": not (circuit_breaker_triggered or exposure_cap_hit),
        "reason": " ".join(reasons) if reasons else "Pagar pengaman aman.",
        "daily_realized_pnl_pct": daily_pnl,
        "open_positions_count": open_cnt,
        "circuit_breaker_triggered": circuit_breaker_triggered,
        "exposure_cap_hit": exposure_cap_hit,
    }


def evaluate_news_scout_ai(mixa, db_session, user_id: str, news_list: list, ai_config: dict) -> dict:
    """News Scout AI mengevaluasi headline berita kripto terbaru & memperbarui status di DB."""
    fallback = {
        "sentiment": "NEUTRAL",
        "score": 0,
        "headline": "Pasar berita relatif tenang; tidak ada katalis ekstrem yang terdeteksi.",
        "risk_alert": "",
    }

    if not news_list:
        upsert_agent_state(
            db_session,
            user_id=user_id,
            agent_id="news_scout",
            symbol="PORTFOLIO",
            role="News & Market Scout",
            state="monitoring",
            action="NEUTRAL",
            confidence=60,
            position_size_mult=1.0,
            headline=fallback["headline"],
            details=fallback,
        )
        return fallback

    news_str = "\n".join(f"- {n}" for n in news_list[:6])
    prompt = f"""
Anda adalah News Scout AI di MIXA Quantitative Trading Desk.
Analisis daftar berita kripto terkini berikut dan simpulkan dampaknya terhadap risiko entry spot Indodax dalam jangka pendek.

BERITA TERKINI:
{news_str}

BALAS HANYA JSON VALID TANPA MARKDOWN:
{{
  "sentiment": "BULLISH",
  "score": 35,
  "headline": "Ringkasan kondisi berita maksimal 1 kalimat tajam dalam Bahasa Indonesia.",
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

    learning_ctx = build_db_learning_context(db_session, user_id, symbol)
    min_conf = int(autonomy_cfg.get("ai_min_confidence", 60))

    fallback = {
        "used_ai": False,
        "specialist_action": candidate_signal,
        "specialist_headline": f"{symbol} @ Rp {current_price:,.0f} | Strategi {state.strategy} -> {candidate_signal}",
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

    prompt = f"""
Anda adalah Komite Investasi AI Otonom MIXA yang mengelola koin {symbol}.
Komite terdiri dari: Coin Execution Specialist ({base_coin}), MIXA Strategist, Risk Officer, dan AI Fund Manager (penentu akhir modal & eksekusi).
Anda WAJIB belajar dari histori database di bawah ini agar tidak mengulangi kesalahan sebelumnya.

KONDISI PASAR {symbol}:
- Harga Saat Ini: Rp {current_price:,.0f}
- RSI-14 (Candle Close): {rsi_val:.2f}
- Strategi Aktif: {state.strategy} (TP {state.take_profit_pct}% / SL {state.stop_loss_pct}%)
- Sinyal Kandidat Teknikal: {candidate_signal}
- Status Posisi: {"MEMEGANG ASET (Entry Rp " + f"{entry_price:,.0f}" + f", PnL {unrealized_pnl:+.2f}%)" if has_pos else "TIDAK MEMEGANG ASET (Siap Entry jika aman)"}
- Rasio Orderbook Jual/Beli (Whale Radar): {whale_ratio:.2f}x (>=3.0 berarti tembok jual berat)
- Sentimen News Scout AI: {news_info.get('sentiment')} (skor {news_info.get('score')}) - {news_info.get('headline')}

6 CANDLE CLOSE TERAKHIR:
{chart_str}

{learning_ctx['prompt_block']}

ATURAN KETAT:
1. Jika TIDAK MEMEGANG ASET, DILARANG menghasilkan final_signal "SELL".
2. Jika SUDAH MEMEGANG ASET, DILARANG menghasilkan final_signal "BUY".
3. Jika sinyal kandidat adalah "BUY" tetapi histori DB menunjukkan loss beruntun / win rate buruk / tembok jual tinggi / berita bearish berat, AI Fund Manager wajib mem-VETO ("fund_manager_decision": "VETO", "final_signal": "HOLD").
4. Atur "position_size_mult" antara 0.5 (ketat/berisiko) hingga 1.25 (sangat yakin & histori kuat).
5. Nilai minimum keyakinan agar BUY boleh disetujui user ini adalah {min_conf}%.

BALAS HANYA JSON VALID TANPA MARKDOWN:
{{
  "specialist_action": "BUY",
  "specialist_headline": "Ringkasan teknikal {symbol} max 1 kalimat.",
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
        else:
            lesson_suffix = ""

        if fm_dec == "VETO":
            final_sig = "HOLD"

        result = {
            "used_ai": True,
            "specialist_action": spec_act,
            "specialist_headline": str(parsed.get("specialist_headline") or fallback["specialist_headline"]).strip(),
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
            details={"strategy": state.strategy, "rsi": round(rsi_val, 2), "win_rate": learning_ctx["coin_win_rate"]},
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
            details={"lesson_applied": result["lesson_applied"], "daily_pnl": learning_ctx["daily_realized_pnl_pct"]},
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
- tp_pct harus >= 2.5 dan <= 15.0 (harus melampaui biaya fee Indodax).
- sl_pct harus >= 2.0 dan <= 8.0.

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

        tp_val = round(max(2.5, min(15.0, float(parsed.get("tp_pct", proposed_tp)))), 2)
        sl_val = round(max(2.0, min(8.0, float(parsed.get("sl_pct", proposed_sl)))), 2)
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
