import json
import unittest
from datetime import timedelta
from unittest.mock import MagicMock

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import agent_brain
import api
import main
from database import Base, BotState, TradeHistory, get_wib_time


class TestHistoryPnlIdrAndIntraday(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self._orig_api_session = api.Session
        api.Session = self.SessionLocal
        self.uid = "user@test.local"

    def tearDown(self):
        api.Session = self._orig_api_session
        self.engine.dispose()

    def test_compute_trade_idr_metrics_manual_coin_and_loss(self):
        # Manual IDR format (profit)
        m1 = api._compute_trade_idr_metrics("SELL", 28_000_000.0, "Manual Indodax (Rp 40,439)", 1.61)
        self.assertAlmostEqual(m1["value_idr"], 40439.0, places=2)
        self.assertAlmostEqual(m1["pnl_idr"], 40439.0 - (40439.0 / 1.0161), places=1)
        self.assertGreater(m1["pnl_idr"], 600.0)

        # Coin qty format (profit)
        m2 = api._compute_trade_idr_metrics("SELL", 28_000_000.0, "0.00144794 ETH", 2.5)
        expected_val = 0.00144794 * 28_000_000.0
        self.assertAlmostEqual(m2["value_idr"], expected_val, places=1)
        self.assertAlmostEqual(m2["pnl_idr"], expected_val - (expected_val / 1.025), places=1)

        # Loss case
        m3 = api._compute_trade_idr_metrics("SELL", 900.0, "Rp 20,000", -2.0)
        self.assertLess(m3["pnl_idr"], 0.0)

        # BUY row has no realized pnl_idr
        m4 = api._compute_trade_idr_metrics("BUY (DCA 1)", 27_500_000.0, "Rp 25,000", None)
        self.assertEqual(m4["value_idr"], 25000.0)
        self.assertIsNone(m4["pnl_idr"])

    def test_history_and_summary_endpoints_return_idr_pnl_and_daily_breakdown(self):
        now = get_wib_time()
        yesterday = now - timedelta(days=1)

        db = self.SessionLocal()
        db.add_all([
            TradeHistory(user_id=self.uid, symbol="ETH/IDR", action="SELL", price=28_000_000.0, nominal="Manual Indodax (Rp 40,439)", pnl_pct=1.61, timestamp=now),
            TradeHistory(user_id=self.uid, symbol="DOGE/IDR", action="SELL", price=912.0, nominal="Rp 25,500", pnl_pct=2.0, timestamp=now),
            TradeHistory(user_id=self.uid, symbol="ETH/IDR", action="SELL", price=27_000_000.0, nominal="Rp 19,600", pnl_pct=-2.0, timestamp=yesterday),
            TradeHistory(user_id=self.uid, symbol="ETH/IDR", action="BUY", price=27_500_000.0, nominal="Rp 39,800", pnl_pct=None, timestamp=yesterday),
        ])
        db.commit()
        db.close()

        hist = api.get_trade_history("ETH/IDR", user_id=self.uid)
        self.assertIsInstance(hist, list)
        self.assertEqual(len(hist), 3)
        today_eth_sell = hist[0]
        self.assertIn("pnl_idr", today_eth_sell)
        self.assertIn("value_idr", today_eth_sell)
        self.assertIn("cost_basis_idr", today_eth_sell)
        self.assertAlmostEqual(today_eth_sell["value_idr"], 40439.0, places=2)
        self.assertAlmostEqual(today_eth_sell["pnl_idr"], 40439.0 - (40439.0 / 1.0161), places=1)

        summary = api.get_trade_history_summary(symbol="ETH/IDR", user_id=self.uid)
        self.assertEqual(summary["today_trades"], 2)
        self.assertEqual(summary["today_wins"], 2)
        self.assertEqual(summary["today_losses"], 0)
        self.assertEqual(summary["total_trades"], 3)
        self.assertEqual(summary["total_wins"], 2)
        self.assertEqual(summary["total_losses"], 1)
        self.assertAlmostEqual(summary["win_rate_pct"], 66.7, places=1)
        self.assertGreater(summary["today_pnl_idr"], 1000.0)
        self.assertLess(summary["today_pnl_idr"], 2000.0)
        self.assertAlmostEqual(summary["coin_today_pnl_idr"], 40439.0 - (40439.0 / 1.0161), places=1)
        self.assertEqual(summary["coin_total_trades"], 2)
        self.assertEqual(len(summary["daily_breakdown"]), 2)
        self.assertEqual(summary["daily_breakdown"][0]["date"], now.strftime("%Y-%m-%d"))

    def test_intraday_tp_and_trailing_stop_calibration(self):
        self.assertEqual(main.TRAILING_ACTIVATION_PCT, 1.3)

        db = self.SessionLocal()
        db.add(BotState(user_id=self.uid, symbol="ETH/IDR", is_active=1, signal="HOLD", strategy="MA Crossover", take_profit_pct=2.5, stop_loss_pct=2.5))
        db.commit()

        fake_mixa = MagicMock()
        fake_mixa._call_llm.return_value = json.dumps({
            "strategy": "Bollinger Bands",
            "tp_pct": 2.0,
            "sl_pct": 2.0,
            "note": "Intraday ketat 2.0%.",
        })
        q_res = agent_brain.evaluate_quant_researcher_ai(
            fake_mixa,
            db,
            self.uid,
            "ETH/IDR",
            0.9,
            28_000_000.0,
            27_900_000.0,
            27_500_000.0,
            "SIDEWAYS",
            "Bollinger Bands",
            2.0,
            2.0,
            {"model": "test-model"},
        )
        db.close()

        self.assertEqual(q_res["tp_pct"], 2.0)
        self.assertEqual(q_res["sl_pct"], 2.0)


if __name__ == "__main__":
    unittest.main()
