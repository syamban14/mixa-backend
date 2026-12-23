import time
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import api
import exchange_handler
import main
from database import AgentCycleState, AgentMemory, AppConfig, Base, BotState, TradeHistory


def _make_bearish_df(close_price: float, n: int = 80) -> pd.DataFrame:
    rows = []
    now_ts = int(time.time()) - n * 900
    for i in range(n):
        p = close_price * (1.05 - 0.05 * (i / max(1, n - 1)))
        rows.append({
            "timestamp": pd.to_datetime(now_ts + i * 900, unit="s"),
            "open": p * 1.001,
            "high": p * 1.003,
            "low": p * 0.997,
            "close": p,
            "volume": 100.0,
        })
    return pd.DataFrame(rows)


class FakeExec:
    def __init__(self, coin: str, coin_bal: float, current_price: float, idr_bal: float = 47000.0):
        self.api_key = "k"
        self.secret_key = "s"
        self.dry_run = False
        self.coin = coin
        self.coin_bal = coin_bal
        self.current_price = current_price
        self.idr_bal = idr_bal
        self.sell_calls = []
        self.buy_calls = []

    def fetch_hidden_ohlcv(self, api_symbol, tf="15", limit=100):
        return _make_bearish_df(self.current_price, n=max(80, min(limit, 100)))

    def get_current_price(self, symbol):
        return self.current_price

    def get_balance_details(self, force_refresh=False):
        return {
            "ok": True,
            "free": {"IDR": self.idr_bal, self.coin: self.coin_bal},
            "used": {"IDR": 0.0, self.coin: 0.0},
            "total": {"IDR": self.idr_bal, self.coin: self.coin_bal},
            "idr_free": self.idr_bal,
            "idr_used": 0.0,
            "idr_total": self.idr_bal,
            "fetched_at": time.time(),
        }

    def get_balance(self, force_refresh=False):
        return {"IDR": self.idr_bal, self.coin: self.coin_bal}

    def has_open_orders(self, symbol):
        return False

    def cancel_all_open_orders(self, symbol):
        return None

    def get_orderbook_imbalance(self, symbol, depth_pct=2.0):
        return {"bid_vol": 10_000_000.0, "ask_vol": 10_000_000.0, "ratio": 1.0}

    def get_trade_history(self, symbol, count=50, force_refresh=False, cache_ttl_sec=60.0):
        return {"ok": False, "trades": [], "fetched_at": 0.0, "error": "v1 key"}

    def sync_average_entry_price(self, symbol, current_coin_balance, current_price=0.0, force_refresh=False, cache_ttl_sec=60.0):
        return {"ok": False, "entry_price": 0.0}

    def place_sell_order(self, symbol, amount_base, urgent=False, prefer_maker=True):
        self.sell_calls.append((symbol, amount_base))
        return {"status": "ok"}

    def place_buy_order(self, symbol, amount_idr, limit_price=None, prefer_maker=True):
        self.buy_calls.append((symbol, amount_idr))
        return {"status": "ok"}


class TestManualSellAndMaintenance(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self.uid = "user@test.local"

        self._orig_main_session = main.Session
        self._orig_api_session = api.Session
        self._orig_dry = main.DRY_RUN
        self._orig_mixa = main.mixa
        self._orig_notifier = main.notifier
        self._orig_scraper = main.scraper

        main.Session = self.SessionLocal
        api.Session = self.SessionLocal
        main.DRY_RUN = False
        main.mixa = MagicMock()
        main.mixa.get_market_insight.return_value = "OK"
        main.notifier = MagicMock()
        main.scraper = MagicMock()
        main.scraper.get_latest_news.return_value = []
        main.last_signals.clear()
        main.last_committee_times.clear()
        main.last_mixa_times.clear()
        main.last_maint_notif_times.clear()
        main.pending_buy_order_times.clear()
        main.pending_buy_meta.clear()
        main.pending_sell_order_times.clear()
        main.pending_sell_meta.clear()

        with exchange_handler._PAIRS_META_LOCK:
            exchange_handler._PAIRS_META_CACHE["ts"] = 0.0
            exchange_handler._PAIRS_META_CACHE["meta"] = {}

    def tearDown(self):
        main.Session = self._orig_main_session
        api.Session = self._orig_api_session
        main.DRY_RUN = self._orig_dry
        main.mixa = self._orig_mixa
        main.notifier = self._orig_notifier
        main.scraper = self._orig_scraper
        self.engine.dispose()

    def test_is_pair_in_maintenance_parses_indodax_pairs(self):
        fake_resp = MagicMock()
        fake_resp.raise_for_status.return_value = None
        fake_resp.json.return_value = [
            {
                "id": "dogeidr",
                "ticker_id": "doge_idr",
                "symbol": "DOGEIDR",
                "price_precision": 1,
                "price_round": 0,
                "trade_min_base_currency": 10000,
                "is_maintenance": 1,
                "is_market_suspended": 0,
            },
            {
                "id": "ethidr",
                "ticker_id": "eth_idr",
                "symbol": "ETHIDR",
                "price_precision": 1000,
                "price_round": 8,
                "trade_min_base_currency": 10000,
                "is_maintenance": 0,
                "is_market_suspended": 0,
            },
        ]
        with patch("exchange_handler.requests.get", return_value=fake_resp):
            doge = exchange_handler.is_pair_in_maintenance("DOGE/IDR")
            eth = exchange_handler.is_pair_in_maintenance("ETH/IDR")
        self.assertTrue(doge["is_maintenance"])
        self.assertFalse(doge["is_suspended"])
        self.assertFalse(eth["is_maintenance"])
        self.assertFalse(eth["is_suspended"])

    def test_main_holds_and_skips_orders_when_pair_in_maintenance(self):
        db = self.SessionLocal()
        db.add(AppConfig(user_id=self.uid, key="INDODAX_API_KEY", value="k"))
        db.add(AppConfig(user_id=self.uid, key="INDODAX_SECRET_KEY", value="s"))
        db.add(BotState(
            user_id=self.uid,
            symbol="DOGE/IDR",
            is_active=1,
            signal="SELL",
            mode="RIIL (UANG ASLI)",
            strategy="MA Crossover",
            current_price=912.0,
            entry_price=890.0,
            total_idr_invested=25000.0,
            take_profit_pct=4.0,
            stop_loss_pct=3.0,
            buy_amount=25000.0,
        ))
        db.commit()
        db.close()

        fake_exec = FakeExec("DOGE", coin_bal=30.0, current_price=912.0)
        with patch.object(main, "IndodaxHandler", return_value=fake_exec), \
             patch.object(main, "is_pair_in_maintenance", return_value={"is_maintenance": True, "is_suspended": False}), \
             patch("main.time.sleep"):
            main.process_coin_for_user(self.uid, "DOGE/IDR")

        db = self.SessionLocal()
        doge_state = db.query(BotState).filter_by(user_id=self.uid, symbol="DOGE/IDR").first()
        db.close()
        self.assertEqual(doge_state.signal, "HOLD")
        self.assertIn("maintenance", doge_state.mixa_insight.lower())
        self.assertEqual(len(fake_exec.sell_calls), 0)
        self.assertEqual(len(fake_exec.buy_calls), 0)

    def test_main_records_manual_sell_idempotently_and_clears_signal_to_hold(self):
        db = self.SessionLocal()
        db.add(AppConfig(user_id=self.uid, key="AI_AUTONOMOUS_ENABLED", value="False"))
        db.add(AppConfig(user_id=self.uid, key="INDODAX_API_KEY", value="k"))
        db.add(AppConfig(user_id=self.uid, key="INDODAX_SECRET_KEY", value="s"))
        db.add(BotState(
            user_id=self.uid,
            symbol="ETH/IDR",
            is_active=1,
            signal="SELL",
            mode="RIIL (UANG ASLI)",
            strategy="MA Crossover",
            current_price=28_000_000.0,
            entry_price=27_500_000.0,
            total_idr_invested=39_800.0,
            take_profit_pct=4.0,
            stop_loss_pct=3.0,
            buy_amount=40_000.0,
        ))
        db.add(TradeHistory(
            user_id=self.uid,
            symbol="ETH/IDR",
            action="BUY",
            price=27_500_000.0,
            nominal="Rp 39,800",
        ))
        db.commit()
        db.close()

        fake_exec = FakeExec("ETH", coin_bal=0.0, current_price=28_000_000.0)
        with patch.object(main, "IndodaxHandler", return_value=fake_exec), \
             patch.object(main, "is_pair_in_maintenance", return_value={"is_maintenance": False, "is_suspended": False}), \
             patch("main.time.sleep"):
            main.process_coin_for_user(self.uid, "ETH/IDR")
            # Run second time -> must NOT create duplicate SELL row
            main.process_coin_for_user(self.uid, "ETH/IDR")

        db = self.SessionLocal()
        eth_state = db.query(BotState).filter_by(user_id=self.uid, symbol="ETH/IDR").first()
        sells = db.query(TradeHistory).filter_by(user_id=self.uid, symbol="ETH/IDR", action="SELL").all()
        db.close()

        self.assertEqual(eth_state.entry_price, 0.0)
        self.assertEqual(eth_state.signal, "HOLD")
        self.assertEqual(len(sells), 1)
        self.assertIn("Manual Indodax", sells[0].nominal)
        self.assertIsNotNone(sells[0].pnl_pct)

    def test_api_reconcile_clears_sold_eth_and_records_history(self):
        db = self.SessionLocal()
        db.add(BotState(
            user_id=self.uid,
            symbol="ETH/IDR",
            is_active=1,
            signal="SELL",
            mode="RIIL (UANG ASLI)",
            current_price=28_000_000.0,
            entry_price=27_500_000.0,
            total_idr_invested=39_800.0,
        ))
        db.add(TradeHistory(
            user_id=self.uid,
            symbol="ETH/IDR",
            action="BUY",
            price=27_500_000.0,
            nominal="Rp 39,800",
        ))
        db.commit()
        states = db.query(BotState).filter_by(user_id=self.uid).all()
        live_bal = {
            "source": "indodax_live",
            "balances_payload": {"IDR": 47000.0, "ETH": 0.0, "_total": {"IDR": 47000.0, "ETH": 0.0}},
        }
        healed = api._reconcile_user_states_entry_prices(db, self.uid, states, live_bal, force_trade_sync=True)
        eth_state = db.query(BotState).filter_by(user_id=self.uid, symbol="ETH/IDR").first()
        sells = db.query(TradeHistory).filter_by(user_id=self.uid, symbol="ETH/IDR", action="SELL").all()
        db.close()

        self.assertTrue(len(healed) >= 1)
        self.assertEqual(eth_state.entry_price, 0.0)
        self.assertEqual(eth_state.signal, "HOLD")
        self.assertEqual(len(sells), 1)
        self.assertIn("Manual Indodax", sells[0].nominal)

    def test_manual_history_endpoint_updates_auto_sync_without_duplicate(self):
        db = self.SessionLocal()
        db.add(BotState(
            user_id=self.uid,
            symbol="ETH/IDR",
            is_active=1,
            signal="SELL",
            mode="RIIL (UANG ASLI)",
            strategy="MA Crossover",
            current_price=28_000_000.0,
            entry_price=0.0,
            total_idr_invested=0.0,
        ))
        db.add(TradeHistory(
            user_id=self.uid,
            symbol="ETH/IDR",
            action="BUY",
            price=27_500_000.0,
            nominal="Rp 39,800",
        ))
        db.add(TradeHistory(
            user_id=self.uid,
            symbol="ETH/IDR",
            action="SELL",
            price=28_000_000.0,
            nominal="Manual Indodax (~Rp 40,524)",
            pnl_pct=1.11,
        ))
        db.commit()
        db.close()

        res = api.record_manual_trade_history(
            api.ManualTradeRequest(symbol="ETH/IDR", action="SELL", nominal_idr=40439.0),
            user_id=self.uid,
        )
        self.assertEqual(res["status"], "ok")
        self.assertIn("40,439", res["trade"]["nominal"])

        db = self.SessionLocal()
        sells = db.query(TradeHistory).filter_by(user_id=self.uid, symbol="ETH/IDR", action="SELL").all()
        eth_state = db.query(BotState).filter_by(user_id=self.uid, symbol="ETH/IDR").first()
        db.close()

        self.assertEqual(len(sells), 1)
        self.assertEqual(sells[0].nominal, "Manual Indodax (Rp 40,439)")
        self.assertAlmostEqual(sells[0].pnl_pct, round((40439.0 - 39800.0) / 39800.0 * 100.0, 2), places=2)
        self.assertEqual(eth_state.signal, "HOLD")

    def test_office_snapshot_syncs_stale_specialists_and_fund_manager(self):
        import json
        db = self.SessionLocal()
        db.add(AppConfig(user_id=self.uid, key="INITIAL_BALANCE", value="100618"))
        db.add(BotState(
            user_id=self.uid,
            symbol="DOGE/IDR",
            is_active=1,
            signal="SELL",
            mode="RIIL (UANG ASLI)",
            strategy="RSI Breakout",
            current_price=912.0,
            entry_price=890.0,
            total_idr_invested=25000.0,
        ))
        db.add(BotState(
            user_id=self.uid,
            symbol="ETH/IDR",
            is_active=1,
            signal="HOLD",
            mode="RIIL (UANG ASLI)",
            strategy="MA Crossover",
            current_price=27_800_000.0,
            entry_price=0.0,
            total_idr_invested=0.0,
        ))
        db.add(AgentCycleState(
            user_id=self.uid,
            agent_id="exec_DOGE_IDR",
            symbol="DOGE/IDR",
            role="Coin Execution Specialist (DOGE/IDR)",
            state="executing",
            action="SELL",
            confidence=75,
            position_size_mult=1.0,
            headline="DOGE/IDR @ Rp 912 | Strategi RSI Breakout -> SELL",
        ))
        db.add(AgentCycleState(
            user_id=self.uid,
            agent_id="exec_ETH_IDR",
            symbol="ETH/IDR",
            role="Coin Execution Specialist (ETH/IDR)",
            state="executing",
            action="SELL",
            confidence=75,
            position_size_mult=1.0,
            headline="ETH/IDR @ Rp 27,800,000 | Strategi MA Crossover -> SELL",
        ))
        db.add(AgentCycleState(
            user_id=self.uid,
            agent_id="fund_manager",
            symbol="PORTFOLIO",
            role="AI Fund Manager",
            state="briefing",
            action="MEETING_DONE",
            confidence=82,
            position_size_mult=1.0,
            headline="Saldo IDR 6.574 di bawah minimum order 10.500 mengunci kapasitas slot 0/5.",
            details_json=json.dumps({"war_room_recommendations": []}),
        ))
        db.commit()

        fake_bal = {
            "idr_free": 47013.0,
            "idr_used": 0.0,
            "idr_total": 47013.0,
            "crypto_value_idr": 27360.0,
            "total_asset_idr": 74373.0,
            "source": "indodax_live",
            "synced_at": None,
            "error": "",
            "balances_payload": {
                "IDR": 47013.0,
                "DOGE": 30.0,
                "ETH": 0.0,
                "_total": {"IDR": 47013.0, "DOGE": 30.0, "ETH": 0.0},
            },
        }

        def fake_maint(sym):
            if sym == "DOGE/IDR":
                return {"is_maintenance": True, "is_suspended": False}
            return {"is_maintenance": False, "is_suspended": False}

        with patch.object(api, "_resolve_user_live_balance", return_value=fake_bal), \
             patch.object(api, "_reconcile_user_states_entry_prices", return_value=[]), \
             patch.object(api, "is_pair_in_maintenance", side_effect=fake_maint), \
             patch.object(api, "_fetch_user_open_orders", return_value={"orders": []}), \
             patch.object(api, "get_btc_regime_status", return_value={"regime": "NEUTRAL"}), \
             patch.object(api, "get_macro_onchain_snapshot", return_value={}):
            snap = api._build_office_snapshot(db, self.uid)

        db.close()

        specs = {s["symbol"]: s for s in snap["coin_specialists"]}
        self.assertEqual(specs["DOGE/IDR"]["action"], "HOLD")
        self.assertEqual(specs["DOGE/IDR"]["state"], "alert")
        self.assertIn("maintenance", specs["DOGE/IDR"]["headline"].lower())

        self.assertEqual(specs["ETH/IDR"]["action"], "HOLD")
        self.assertEqual(specs["ETH/IDR"]["state"], "monitoring")
        self.assertNotIn("-> SELL", specs["ETH/IDR"]["headline"])

        fm = next(a for a in snap["agents"] if a["id"] == "fund_manager")
        self.assertEqual(fm["action"], "MONITORING")
        self.assertIn("47,013", fm["headline"])
        self.assertIn("DOGE", fm["headline"])
        self.assertNotIn("6.574", fm["headline"])

    def test_manual_history_endpoint_resets_specialist_cycle_state(self):
        import json
        db = self.SessionLocal()
        db.add(BotState(
            user_id=self.uid,
            symbol="ETH/IDR",
            is_active=1,
            signal="SELL",
            mode="RIIL (UANG ASLI)",
            strategy="MA Crossover",
            current_price=28_000_000.0,
            entry_price=27_500_000.0,
            total_idr_invested=39_800.0,
        ))
        db.add(AgentCycleState(
            user_id=self.uid,
            agent_id="exec_ETH_IDR",
            symbol="ETH/IDR",
            role="Coin Execution Specialist (ETH/IDR)",
            state="executing",
            action="SELL",
            headline="ETH/IDR @ Rp 27,800,000 | Strategi MA Crossover -> SELL",
        ))
        db.add(AgentCycleState(
            user_id=self.uid,
            agent_id="fund_manager",
            symbol="PORTFOLIO",
            role="AI Fund Manager",
            state="briefing",
            action="MEETING_DONE",
            headline="Old meeting",
            details_json=json.dumps({"meeting_idr_free": 6574.0, "meeting_held_coins": ["DOGE", "ETH"]}),
        ))
        db.commit()
        db.close()

        api.record_manual_trade_history(
            api.ManualTradeRequest(symbol="ETH/IDR", action="SELL", nominal_idr=40439.0),
            user_id=self.uid,
        )

        db = self.SessionLocal()
        spec = db.query(AgentCycleState).filter_by(user_id=self.uid, agent_id="exec_ETH_IDR").first()
        fm = db.query(AgentCycleState).filter_by(user_id=self.uid, agent_id="fund_manager").first()
        fm_det = json.loads(fm.details_json)
        db.close()

        self.assertEqual(spec.action, "HOLD")
        self.assertEqual(spec.state, "monitoring")
        self.assertIn("terjual manual", spec.headline.lower())
        self.assertNotIn("meeting_idr_free", fm_det)
        self.assertNotIn("meeting_held_coins", fm_det)


if __name__ == "__main__":
    unittest.main()
