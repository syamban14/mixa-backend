import logging
from database import BotState
from exchange_handler import IndodaxHandler
from mixa_ai import load_user_ai_config
from agent_brain import load_user_autonomy_config, run_ai_internal_meeting_and_curate


def fetch_trending_tickers(indodax_executor: IndodaxHandler) -> list:
    """Mengambil top 20 koin IDR yang sedang trending secara global."""
    try:
        tickers = indodax_executor.exchange.fetch_tickers()
    except Exception as e:
        logging.error(f"[SCREENER GLOBAL] Gagal mengambil tickers dari Indodax: {e}")
        return []

    idr_markets = []
    for sym, data in tickers.items():
        if sym.endswith('/IDR'):
            vol = data.get('quoteVolume', 0)
            change = data.get('percentage', 0)
            price = data.get('last', 0)
            if vol is not None and change is not None:
                idr_markets.append({
                    'symbol': sym,
                    'price': float(price or 0.0),
                    'volume': float(vol or 0.0),
                    'change': float(change or 0.0),
                })

    # Sortir berdasarkan Volume IDR terbesar, lalu ambil top 20
    idr_markets.sort(key=lambda x: x['volume'], reverse=True)
    top_volume = idr_markets[:20]

    # Sortir top 20 berdasarkan kenaikan (Trending/Momentum)
    top_volume.sort(key=lambda x: x['change'], reverse=True)
    return top_volume


def run_auto_screener_for_user(
    user_id: str,
    indodax_executor: IndodaxHandler,
    db,
    top_volume: list,
    max_active_coins: int = 5,
    mixa=None,
    latest_news: list = None,
):
    """
    Menjalankan AI Portfolio Curator (jika AI Otonom & Portfolio Manager aktif) atau fallback rule-based:
    1. Riset pasar & rapat internal karakter AI (add / reconfigure / deactivate / delete).
    2. Prune aman: dilarang menyentuh koin dengan posisi terbuka atau open orders.
    """
    logging.info(f"[{user_id}] [SCREENER] Mengevaluasi portofolio koin...")
    try:
        autonomy_cfg = load_user_autonomy_config(db, user_id)
        if mixa is not None and autonomy_cfg.get("ai_autonomous_enabled") and autonomy_cfg.get("ai_portfolio_manager_enabled"):
            ai_cfg = load_user_ai_config(db, user_id)
            return run_ai_internal_meeting_and_curate(
                mixa=mixa,
                db_session=db,
                user_id=user_id,
                indodax_executor=indodax_executor,
                top_volume=top_volume,
                max_active_coins=max_active_coins,
                news_list=latest_news or [],
                ai_config=ai_cfg,
                autonomy_cfg=autonomy_cfg,
            )

        # Fallback Rule-Based Screener (tetap menjaga hard safety guard posisi terbuka)
        active_states = db.query(BotState).filter_by(user_id=user_id, is_active=1).all()
        balances = indodax_executor.get_balance() or {}
        for state in active_states:
            if (state.entry_price or 0.0) > 0.0:
                continue
            symbol = state.symbol
            koin_utama = symbol.split('/')[0]
            asset_bal = float(balances.get(koin_utama, 0.0) or 0.0)
            current_price = float(indodax_executor.get_current_price(symbol) or 0.0)
            estimated_value = asset_bal * current_price

            if estimated_value < 10000:
                if not indodax_executor.has_open_orders(symbol):
                    logging.info(f"[{user_id}] [SCREENER] Menonaktifkan {symbol} karena saldo kosong & tidak ada transaksi.")
                    state.is_active = 0
                    db.commit()

        active_states = db.query(BotState).filter_by(user_id=user_id, is_active=1).all()
        active_count = len(active_states)

        if active_count >= max_active_coins:
            logging.info(f"[{user_id}] [SCREENER] Kuota koin penuh ({active_count}/{max_active_coins}).")
            return None

        slots_available = max_active_coins - active_count
        added_count = 0
        active_symbols = [s.symbol for s in active_states]

        for market in top_volume:
            sym = market['symbol']
            change = market['change']

            if sym not in active_symbols and 0 < change < 20:
                logging.info(f"[{user_id}] [SCREENER] Menambahkan koin potensial: {sym} (+{change}%)")
                existing = db.query(BotState).filter_by(user_id=user_id, symbol=sym).first()
                if existing:
                    existing.is_active = 1
                    existing.signal = "HOLD"
                    existing.entry_price = 0.0
                else:
                    new_state = BotState(
                        user_id=user_id,
                        symbol=sym,
                        is_active=1,
                        signal="HOLD",
                        mode="AUTO",
                        strategy="MA Crossover",
                        buy_amount=20000.0,
                        take_profit_pct=5.0,
                        stop_loss_pct=3.0,
                    )
                    db.add(new_state)

                db.commit()
                added_count += 1
                if added_count >= slots_available:
                    break
        return None
    except Exception as e:
        logging.error(f"[{user_id}] [SCREENER] Error: {e}")
        return None
