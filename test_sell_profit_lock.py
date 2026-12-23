import json
import time
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import agent_brain
import main
from database import AppConfig, Base, BotState


def _make_ohlcv_df(close_price: float, n: int = 80) -> pd.DataFrame:
    rows = []
    now_ts = int(time.time()) - n * 900
    for i in range(n):
        p = close_price * (1.0 + (0.0005 if i % 2 == 0 else -0.0005))
        if i == n - 1:
            p = close_price
        rows.append({
            "timestamp": pd.to_datetime(now_ts + i * 900, unit="s"),
            "open": p * 0.999,
            "high": p * 1.004,
            "low": p * 0.996,
            "close": p,
            "volume": 100.0,
        })
    return pd.DataFrame(rows)


class FakeExec:
    def __init__(self, current_price: float, coin_bal: float, whale_ratio: float = 2.8):
        self.api_key = "k"
        self.secret_key = "s"
        self.dry_run = False
        self.current_price = current_price
        self.coin_bal = coin_bal
        self.whale_ratio = whale_ratio
        self.sell_calls = []
        self.orderbook_calls = []

    def fetch_hidden_ohlcv(self, api_symbol, tf="15", limit=100):
        return _make_ohlcv_df(self.current_price, n=max(80, min(limit, 100)))

    def get_current_price(self, symbol):
        return self.current_price

    def get_balance_details(self, force_refresh=False):
        return {
            "ok": True,
            "free": {"IDR": 20000.0, "ETH": self.coin_bal},
            "used": {"IDR": 0.0, "ETH": 0.0},
            "total": {"IDR": 20000.0, "ETH": self.coin_bal},
            "idr_free": 20000.0,
            "idr_used": 0.0,
            "idr_total": 20000.0,
            "fetched_at": time.time(),
        }

    def get_balance(self, force_refresh=False):
        return {"IDR": 20000.0, "ETH": self.coin_bal}

    def has_open_orders(self, symbol):
        return False

    def cancel_all_open_orders(self, symbol):
        return None

    def get_orderbook_imbalance(self, symbol, depth_pct=2.0):
        self.orderbook_calls.append((symbol, depth_pct))
        return {"bid_vol": 10_000_000.0, "ask_vol": 10_000_000.0 * self.whale_ratio, "ratio": self.whale_ratio}

    def sync_average_entry_price(self, symbol, current_coin_balance, current_price=0.0, force_refresh=False, cache_ttl_sec=60.0):
        return {"ok": False, "entry_price": 0.0}

    def place_sell_order(self, symbol, amount_base, urgent=False, prefer_maker=True):
        self.sell_calls.append({
            "symbol": symbol,
            "amount_base": amount_base,
            "urgent": urgent,
            "prefer_maker": prefer_maker,
        })
        return {
            "status": "ok",
            "order_mode": "maker" if (prefer_maker and not urgent) else "taker_urgent",
            "actual_fill_price": self.current_price,
            "executed_limit_price": self.current_price,
            "estimated_fee_pct": 0.21,
            "is_fully_filled": True,
        }


class TestSellAndProfitLock(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self.uid = "user@test.local"
        self.sym = "ETH/IDR"
        self.mem_key = main.get_memory_key(self.uid, self.sym)

        db = self.SessionLocal()
        db.add(AppConfig(user_id=self.uid, key="AI_AUTONOMOUS_ENABLED", value="True"))
        db.add(AppConfig(user_id=self.uid, key="AI_MIN_CONFIDENCE", value="60"))
        db.add(AppConfig(user_id=self.uid, key="INDODAX_API_KEY", value="k"))
        db.add(AppConfig(user_id=self.uid, key="INDODAX_SECRET_KEY", value="s"))
        db.add(
            BotState(
                user_id=self.uid,
                symbol=self.sym,
                is_active=1,
                signal="HOLD",
                mode="RIIL (UANG ASLI)",
                strategy="MA Crossover",
                current_price=28_000_000.0,
                entry_price=27_400_000.0,       # +2.19% gross PnL
                highest_price_since_buy=28_600_000.0,  # peak +4.38%, pullback -2.10%
                total_idr_invested=round(0.002 * 27_400_000.0, 2),
                take_profit_pct=5.0,
                stop_loss_pct=3.0,
                buy_amount=50_000.0,
                use_whale_radar=1,
                use_trailing_stop=0,
                use_dca=0,
                use_autotune=0,
            )
        )
        db.commit()
        db.close()

        # Backup & clear main runtime caches touched by tests
        self._orig_session = main.Session
        self._orig_dry = main.DRY_RUN
        self._orig_mixa = main.mixa
        self._orig_notifier = main.notifier
        self._orig_scraper = main.scraper
        main.Session = self.SessionLocal
        main.DRY_RUN = False
        main.mixa = MagicMock()
        main.mixa.get_market_insight.return_value = "OK"
        main.notifier = MagicMock()
        main.scraper = MagicMock()
        main.scraper.get_latest_news.return_value = []
        main.last_signals.clear()
        main.last_committee_times.clear()
        main.last_mixa_times.clear()
        main.pending_buy_order_times.clear()
        main.pending_buy_meta.clear()
        main.pending_sell_order_times.clear()
        main.pending_sell_meta.clear()

    def tearDown(self):
        main.Session = self._orig_session
        main.DRY_RUN = self._orig_dry
        main.mixa = self._orig_mixa
        main.notifier = self._orig_notifier
        main.scraper = self._orig_scraper
        self.engine.dispose()

    def test_committee_prompt_contains_profit_lock_metrics_and_enforces_min_conf(self):
        captured_prompts = []

        def fake_call_llm(prompt, model_name="", ai_config=None, timeout=20, max_retries=1):
            captured_prompts.append(prompt)
            return json.dumps({
                "specialist_action": "SELL",
                "specialist_headline": "Profit +2.19%, momentum melemah.",
                "target_buy_price": 27_900_000.0,
                "target_buy_reason": "-",
                "strategist_headline": "Pullback dari puncak.",
                "risk_verdict": "CAUTION",
                "risk_headline": "Tembok jual 2.80x.",
                "fund_manager_decision": "APPROVE",
                "final_signal": "SELL",
                "confidence": 55,  # < min_conf 60 -> must be held
                "position_size_mult": 1.0,
                "fund_manager_headline": "Confidence rendah.",
                "lesson_applied": "Fee guard",
            })

        fake_mixa = MagicMock()
        fake_mixa._call_llm.side_effect = fake_call_llm
        db = self.SessionLocal()
        state = db.query(BotState).filter_by(user_id=self.uid, symbol=self.sym).first()
        res_low = agent_brain.evaluate_coin_committee_ai(
            fake_mixa,
            db,
            self.uid,
            self.sym,
            _make_ohlcv_df(28_000_000.0),
            state,
            "HOLD",
            28_000_000.0,
            62.0,
            2.8,
            {"sentiment": "NEUTRAL", "score": 0, "headline": "Netral"},
            {"model": "test-model"},
            {"ai_autonomous_enabled": True, "ai_min_confidence": 60, "daily_max_loss_pct": 3.0},
        )
        db.close()

        self.assertEqual(res_low["final_signal"], "HOLD")
        self.assertEqual(res_low["fund_manager_decision"], "HOLD")
        self.assertIn("Proactive SELL confidence 55% < minimum 60%", res_low["fund_manager_headline"])
        prompt = captured_prompts[0]
        self.assertIn("Est. Net PnL", prompt)
        self.assertIn("Peak PnL", prompt)
        self.assertIn("Pullback dari Puncak", prompt)
        self.assertIn("PROAKTIF PROFIT-LOCK SELL", prompt)
        self.assertIn("PnL >= +1.8%", prompt)
        self.assertIn("2.80x", prompt)

    def test_main_resets_stale_sell_fetches_whale_radar_and_executes_proactive_sell(self):
        fake_exec = FakeExec(current_price=28_000_000.0, coin_bal=0.002, whale_ratio=2.85)
        main.last_signals[self.mem_key] = "SELL"  # Simulate stale SELL lock
        main.last_sell_times[self.mem_key] = 0.0
        main.last_mixa_times[self.mem_key] = time.time()
        main.last_ai_eval_times[self.mem_key] = 0.0

        captured = {}

        def fake_committee(*args, **kwargs):
            # arg index 6 = candidate_signal, index 9 = whale_ratio
            captured["candidate_signal"] = args[6]
            captured["whale_ratio"] = args[9]
            return {
                "used_ai": True,
                "specialist_action": "SELL",
                "strategist_headline": "Kunci profit sekarang.",
                "fund_manager_decision": "APPROVE",
                "final_signal": "SELL",
                "confidence": 75,
                "position_size_mult": 1.0,
                "risk_verdict": "SAFE",
                "fund_manager_headline": "Profit-lock +2.19% saat pullback & tembok jual 2.85x.",
            }

        with patch.object(main, "IndodaxHandler", return_value=fake_exec), \
             patch.object(main, "evaluate_coin_committee_ai", side_effect=fake_committee), \
             patch.object(main, "get_btc_regime_status", return_value={"regime": "NEUTRAL", "allow_buy": True, "summary": "NEUTRAL"}), \
             patch.object(main, "record_post_trade_reflection"), \
             patch("main.time.sleep"):
            main.process_coin_for_user(self.uid, self.sym)

        self.assertEqual(len(fake_exec.orderbook_calls), 1)
        self.assertAlmostEqual(captured["whale_ratio"], 2.85, places=2)
        self.assertEqual(len(fake_exec.sell_calls), 1)
        self.assertEqual(fake_exec.sell_calls[0]["symbol"], self.sym)
        self.assertAlmostEqual(fake_exec.sell_calls[0]["amount_base"], 0.002, places=6)

    def test_main_blocks_sell_below_min_order_idr_without_crashing(self):
        fake_exec = FakeExec(current_price=28_000_000.0, coin_bal=0.0001, whale_ratio=2.85)  # Rp 2,800 < Rp 10,000
        with patch.object(main, "IndodaxHandler", return_value=fake_exec), \
             patch.object(main, "evaluate_coin_committee_ai", return_value={
                 "used_ai": True,
                 "strategist_headline": "Coba SELL.",
                 "fund_manager_decision": "APPROVE",
                 "final_signal": "SELL",
                 "confidence": 80,
                 "position_size_mult": 1.0,
                 "risk_verdict": "SAFE",
                 "fund_manager_headline": "Profit-lock.",
             }), \
             patch.object(main, "get_btc_regime_status", return_value={"regime": "NEUTRAL", "allow_buy": True, "summary": "NEUTRAL"}), \
             patch("main.time.sleep"):
            main.process_coin_for_user(self.uid, self.sym)
        self.assertEqual(len(fake_exec.sell_calls), 0)
        self.assertEqual(main.last_signals[self.mem_key], "SELL")


if __name__ == "__main__":
    unittest.main()
