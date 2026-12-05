import logging
import requests
from database import BotState
from exchange_handler import IndodaxHandler
from mixa_ai import load_user_ai_config
from agent_brain import load_user_autonomy_config, run_ai_internal_meeting_and_curate

STABLECOIN_BASES = {"USDT", "USDC", "IDRT", "DAI", "BUSD", "TUSD", "FDUSD", "USDP", "USDE"}


def _rank_market_candidates(idr_markets: list) -> list:
    """Ambil top 25 pair paling likuid lalu urutkan berdasarkan momentum sehat + likuiditas."""
    if not idr_markets:
        return []
    idr_markets.sort(key=lambda x: x['volume'], reverse=True)
    top_liquid = idr_markets[:25]
    max_vol = max((m['volume'] for m in top_liquid), default=1.0) or 1.0

    def _opportunity_score(m: dict) -> float:
        chg = float(m.get('change') or 0.0)
        vol_score = (float(m.get('volume') or 0.0) / max_vol) * 15.0
        # Prioritaskan momentum sehat (-5% .. +25%); hindari FOMO pucuk > +40%
        if 0.5 <= chg <= 25.0:
            mom_score = 30.0 + chg
        elif -5.0 <= chg < 0.5:
            mom_score = 20.0 + chg
        elif 25.0 < chg <= 40.0:
            mom_score = 25.0 - (chg - 25.0) * 0.5
        elif chg > 40.0:
            mom_score = 5.0 - (chg - 40.0) * 0.2
        else:
            mom_score = 10.0 + chg
        return mom_score + vol_score

    top_liquid.sort(key=_opportunity_score, reverse=True)
    return top_liquid[:20]


def fetch_trending_tickers(indodax_executor: IndodaxHandler) -> list:
    """Mengambil top 20 koin IDR likuid & potensial menggunakan /api/summaries Indodax."""
    idr_markets = []
    try:
        resp = requests.get("https://indodax.com/api/summaries", timeout=10)
        resp.raise_for_status()
        payload = resp.json() or {}
        tickers = payload.get("tickers") or {}
        prices_24h = payload.get("prices_24h") or {}
        prices_7d = payload.get("prices_7d") or {}

        for pair_key, row in tickers.items():
            if not str(pair_key).endswith("_idr") or not isinstance(row, dict):
                continue
            base = str(pair_key)[:-4].upper()
            if base in STABLECOIN_BASES:
                continue
            sym = f"{base}/IDR"
            compact_key = f"{base.lower()}idr"

            try:
                last = float(row.get("last") or 0.0)
                vol_idr = float(row.get("vol_idr") or 0.0)
                low = float(row.get("low") or 0.0)
            except (TypeError, ValueError):
                continue
            if last <= 0.0 or vol_idr <= 0.0:
                continue

            try:
                p24 = float(prices_24h.get(compact_key) or 0.0)
            except (TypeError, ValueError):
                p24 = 0.0
            if p24 > 0.0:
                change_24h = ((last - p24) / p24) * 100.0
            elif low > 0.0:
                change_24h = ((last - low) / low) * 100.0
            else:
                change_24h = 0.0

            try:
                p7 = float(prices_7d.get(compact_key) or 0.0)
            except (TypeError, ValueError):
                p7 = 0.0
            change_7d = (((last - p7) / p7) * 100.0) if p7 > 0.0 else 0.0

            idr_markets.append({
                'symbol': sym,
                'price': last,
                'volume': vol_idr,
                'change': round(change_24h, 2),
                'change_7d': round(change_7d, 2),
            })

        if idr_markets:
            return _rank_market_candidates(idr_markets)
    except Exception as e:
        logging.warning(f"[SCREENER GLOBAL] Gagal mengambil /api/summaries Indodax ({e}), mencoba fallback CCXT...")

    # Fallback CCXT jika /api/summaries bermasalah (tanpa mewajibkan percentage != None)
    try:
        tickers = indodax_executor.exchange.fetch_tickers()
    except Exception as e:
        logging.error(f"[SCREENER GLOBAL] Gagal mengambil tickers dari Indodax: {e}")
        return []

    for sym, data in (tickers or {}).items():
        if not str(sym).endswith('/IDR') or not isinstance(data, dict):
            continue
        base = sym.split('/')[0].upper()
        if base in STABLECOIN_BASES:
            continue
        try:
            vol = float(data.get('quoteVolume') or 0.0)
            price = float(data.get('last') or 0.0)
            low = float(data.get('low') or 0.0)
        except (TypeError, ValueError):
            continue
        if price <= 0.0 or vol <= 0.0:
            continue
        pct = data.get('percentage')
        if pct is not None:
            change_24h = float(pct or 0.0)
        elif low > 0.0:
            change_24h = ((price - low) / low) * 100.0
        else:
            change_24h = 0.0

        idr_markets.append({
            'symbol': sym,
            'price': price,
            'volume': vol,
            'change': round(change_24h, 2),
            'change_7d': 0.0,
        })

    return _rank_market_candidates(idr_markets)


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
