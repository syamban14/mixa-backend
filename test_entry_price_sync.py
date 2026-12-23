import json
import os
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import api
import main
from database import AppConfig, Base, BotState, TradeHistory
from exchange_handler import (
    IndodaxHandler,
    build_persisted_balances_payload,
    compute_net_realized_pnl_pct,
    compute_weighted_average_entry,
    compute_weighted_entry_from_trades,
    extract_indodax_fill_metadata,
    reconcile_position_entry_price,
)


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
            "high": p * 1.002,
            "low": p * 0.998,
            "close": p,
            "volume": 100.0,
        })
    return pd.DataFrame(rows)


class FakeState:
    def __init__(self, **kwargs):
        defaults = dict(
            user_id="user@test.local",
            symbol="ETH/IDR",
            current_price=28063000.0,
            signal="HOLD",
            mode="RIIL (UANG ASLI)",
            balances="{}",
            entry_price=0.0,
            total_idr_invested=0.0,
            highest_price_since_buy=0.0,
            last_buy_time=0.0,
            dca_completed_orders=0,
        )
        defaults.update(kwargs)
        for k, v in defaults.items():
            setattr(self, k, v)


class TestEntryPriceSyncAndSelfHeal(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)

    def tearDown(self):
        self.engine.dispose()

    def test_reproduce_eth_screenshot_bug_and_self_heal(self):
        """
        Reproduksi persis angka screenshot user:
        - ETH market = Rp 28.063.000, saldo = 0.00144794 ETH (~Rp 40.633,54)
        - Bug lama: total_idr_invested menggelembung ke Rp 140.681,23 (mis. 2x DCA maker unfilled +Rp 50rb)
          -> entry_price = 140,681.23 / 0.00144794 = Rp 97.159.569,722
          -> P&L = -Rp 100.047,69 (-71.12%)
        - Self-heal: tradeHistory Indodax mengoreksi entry_price, total_idr_invested,
          highest_price_since_buy, dan dca_completed_orders.
        """
        eth_bal = 0.00144794
        market_p = 28063000.0
        corrupted_entry = 97159569.722
        corrupted_invested = round(eth_bal * corrupted_entry, 2)  # 140681.23

        # Verifikasi matematika persis screenshot
        pnl_idr_before = eth_bal * (market_p - corrupted_entry)
        pnl_pct_before = ((market_p - corrupted_entry) / corrupted_entry) * 100.0
        self.assertAlmostEqual(corrupted_invested, 140681.23, delta=0.5)
        self.assertAlmostEqual(pnl_idr_before, -100047.69, delta=0.5)
        self.assertAlmostEqual(pnl_pct_before, -71.12, delta=0.02)

        state = FakeState(
            symbol="ETH/IDR",
            current_price=market_p,
            entry_price=corrupted_entry,
            total_idr_invested=corrupted_invested,
            highest_price_since_buy=corrupted_entry,
            dca_completed_orders=2,
            last_buy_time=0.0,
        )

        # Fake Indodax executor yang mengembalikan tradeHistory nyata (1x BUY terisi @ Rp 28.096.000)
        fake_exec = MagicMock()
        fake_exec.dry_run = False
        fake_exec.api_key = "real-key"
        fake_exec.sync_average_entry_price.return_value = compute_weighted_entry_from_trades(
            trades=[
                {
                    "trade_id": "9001",
                    "order_id": "5001",
                    "type": "buy",
                    "eth": "0.00144794",
                    "price": "28096000",
                    "fee": "90",
                    "trade_time": "1760000000",
                }
            ],
            current_coin_balance=eth_bal,
            base_coin="ETH",
            current_price=market_p,
        )

        res = reconcile_position_entry_price(
            state,
            total_coin_bal=eth_bal,
            current_price=market_p,
            indodax_executor=fake_exec,
        )

        self.assertTrue(res["changed"])
        self.assertTrue(res["healed"])
        self.assertAlmostEqual(state.entry_price, 28096000.0, places=2)
        self.assertAlmostEqual(state.total_idr_invested, round(eth_bal * 28096000.0, 2), places=2)
        self.assertAlmostEqual(state.highest_price_since_buy, 28096000.0, places=2)
        self.assertEqual(state.dca_completed_orders, 0)
        self.assertEqual(state.last_buy_time, 1760000000.0)

        pnl_pct_after = ((market_p - state.entry_price) / state.entry_price) * 100.0
        self.assertAlmostEqual(pnl_pct_after, -0.12, delta=0.02)

    def test_weighted_average_invariant_and_unfilled_zero_added(self):
        """DCA tidak boleh mengubah/menggelembungkan entry_price jika added_qty == 0, dan jika terisi harus strictly di antara [min, max]."""
        prev_qty = 0.00144794
        prev_ep = 29500000.0

        # Kasus 1: Unfilled maker DCA (added_qty = 0)
        avg0, qty0, cost0 = compute_weighted_average_entry(prev_qty, prev_ep, 0.0, 28000000.0, added_cost_idr=50000.0)
        self.assertAlmostEqual(avg0, prev_ep, places=4)
        self.assertAlmostEqual(qty0, prev_qty, places=8)
        self.assertAlmostEqual(cost0, round(prev_qty * prev_ep, 2), places=2)

        # Kasus 2: Partial fill DCA (Rp 15.000 terisi dari order Rp 50.000 @ Rp 27.000.000)
        partial_qty = 15000.0 / 27000000.0
        avg1, qty1, cost1 = compute_weighted_average_entry(prev_qty, prev_ep, partial_qty, 27000000.0, added_cost_idr=15000.0)
        self.assertGreaterEqual(avg1, 27000000.0)
        self.assertLessEqual(avg1, prev_ep)
        expected_avg1 = (prev_qty * prev_ep + 15000.0) / (prev_qty + partial_qty)
        self.assertAlmostEqual(avg1, expected_avg1, places=2)
        self.assertAlmostEqual(qty1, prev_qty + partial_qty, places=8)
        self.assertAlmostEqual(cost1, round(prev_qty * prev_ep + 15000.0, 2), places=2)

    def test_trade_history_edge_cases_partial_sell_dca_dust_fees(self):
        """Uji multi-buy DCA, partial sell, prior closed round-trip dengan fee dust, dan chunk multi-fill."""
        # 1. Prior round-trip: Buy 0.01 ETH @ 40jt (fee 0.35% dipotong di ETH -> terima 0.009965), Sell 0.009965 @ 41jt
        #    Sisa fee dust 0.000035 ETH (~Rp 1.435 < Rp 10.000, rasio jual 99.65% >= 99%) -> WAJIB reset!
        # 2. Posisi aktif baru:
        #    - Order #2001 (terisi dalam 2 chunk): 0.0006 @ 29.000.000 + 0.0004 @ 29.000.000 = 0.001 @ 29.000.000
        #    - Order #2002 (DCA #1): 0.001 @ 27.000.000 -> WAC = 28.000.000 (qty = 0.002)
        #    - Partial sell #2003: jual 0.00055206 @ 28.500.000 -> sisa 0.00144794 ETH, WAC TETAP 28.000.000!
        trades_desc = [
            {"trade_id": "105", "order_id": "2003", "type": "sell", "eth": "0.00055206", "price": "28500000", "trade_time": "1760005000"},
            {"trade_id": "104", "order_id": "2002", "type": "buy", "eth": "0.00100000", "price": "27000000", "trade_time": "1760004000"},
            {"trade_id": "103", "order_id": "2001", "type": "buy", "eth": "0.00040000", "price": "29000000", "trade_time": "1760003000"},
            {"trade_id": "102", "order_id": "2001", "type": "buy", "eth": "0.00060000", "price": "29000000", "trade_time": "1760003000"},
            {"trade_id": "101", "order_id": "1002", "type": "sell", "eth": "0.00996500", "price": "41000000", "trade_time": "1760002000"},
            {"trade_id": "100", "order_id": "1001", "type": "buy", "eth": "0.01000000", "price": "40000000", "trade_time": "1760001000"},
        ]

        res = compute_weighted_entry_from_trades(
            trades=trades_desc,
            current_coin_balance=0.00144794,
            base_coin="ETH",
            current_price=28063000.0,
        )
        self.assertTrue(res["ok"])
        self.assertAlmostEqual(res["entry_price"], 28000000.0, places=2)
        self.assertAlmostEqual(res["matched_qty"], 0.00144794, places=8)
        self.assertAlmostEqual(res["total_idr_invested"], round(0.00144794 * 28000000.0, 2), places=2)
        self.assertEqual(res["dca_orders_est"], 1)  # 2 distinct buy order_ids (#2001 & #2002) -> 1 DCA
        self.assertEqual(res["last_buy_time"], 1760004000.0)

    def test_extract_indodax_fill_metadata_buy_states(self):
        """Uji metadata fill untuk order resting (0 fill), partial fill, dan anomalously tiny receive_base."""
        # Resting maker order (unfilled)
        resting = {
            "success": 1,
            "return": {"receive_eth": 0, "spend_rp": 0, "remain_rp": 50000, "fee": 0, "order_id": 123},
        }
        m_rest = extract_indodax_fill_metadata(resting, "buy", "ETH", fallback_price=28000000.0, amount_idr=50000.0)
        self.assertFalse(m_rest["is_fully_filled"])
        self.assertEqual(m_rest["receive_base"], 0.0)
        self.assertEqual(m_rest["spend_rp"], 0.0)
        self.assertEqual(m_rest["actual_fill_price"], 28000000.0)

        # Partial fill
        partial = {
            "success": 1,
            "return": {"receive_eth": "0.0005", "spend_rp": "14000", "remain_rp": "36000", "fee": "30", "order_id": 124},
        }
        m_part = extract_indodax_fill_metadata(partial, "buy", "ETH", fallback_price=28050000.0, amount_idr=50000.0)
        self.assertFalse(m_part["is_fully_filled"])
        self.assertAlmostEqual(m_part["receive_base"], 0.0005, places=8)
        self.assertAlmostEqual(m_part["spend_rp"], 14000.0, places=2)
        self.assertAlmostEqual(m_part["actual_fill_price"], 28000000.0, places=2)

        # Corrupted tiny dust receive_base guard -> falls back to fallback_price
        weird = {
            "success": 1,
            "return": {"receive_eth": "0.000001", "spend_rp": "50000", "remain_rp": "0", "order_id": 125},
        }
        m_weird = extract_indodax_fill_metadata(weird, "buy", "ETH", fallback_price=28000000.0, amount_idr=50000.0)
        self.assertEqual(m_weird["actual_fill_price"], 28000000.0)

    def test_main_unfilled_dca_does_not_inflate_and_later_fill_reconciles(self):
        """
        End-to-end test pada main.process_coin_for_user (Mode RIIL):
        1. Siklus 1: Posisi ETH @ Rp 29.500.000, harga turun ke Rp 28.063.000 (-4.87% <= -3% DCA).
           Maker DCA dipasang tapi BELUM TERISI -> entry_price & total_idr_invested TIDAK boleh naik!
        2. Siklus 2: Maker DCA terisi penuh -> saldo naik + tradeHistory mengembalikan 2 buy ->
           entry_price terkalkulasi akurat di antara 28jt & 29.5jt!
        """
        db = self.SessionLocal()
        user_id = "trader@test.local"
        symbol = "ETH/IDR"
        init_eth = 0.00144794
        init_ep = 29500000.0

        db.add_all([
            AppConfig(user_id=user_id, key="INDODAX_API_KEY", value="test-key"),
            AppConfig(user_id=user_id, key="INDODAX_SECRET_KEY", value="test-sec"),
            AppConfig(user_id=user_id, key="AI_AUTONOMOUS_ENABLED", value="False"),
            BotState(
                user_id=user_id,
                symbol=symbol,
                is_active=1,
                strategy="MA Crossover",
                buy_amount=30000.0,
                take_profit_pct=10.0,
                stop_loss_pct=15.0,
                entry_price=init_ep,
                highest_price_since_buy=init_ep,
                total_idr_invested=round(init_eth * init_ep, 2),
                last_buy_time=time.time() - 3600,
                use_dca=1,
                dca_max_orders=3,
                dca_step_pct=3.0,
                dca_volume_scale=1.0,
                dca_completed_orders=0,
            ),
        ])
        db.commit()
        db.close()

        # State mock untuk siklus 1 (resting DCA, 0 filled) -> siklus 2 (DCA terisi!)
        cycle_state = {"bal_eth": init_eth, "has_open": False, "trades": []}

        class MockIndodax:
            def __init__(self, api_key, secret_key, dry_run=True):
                self.api_key = api_key
                self.dry_run = dry_run
                self.last_order_error = ""

            def fetch_hidden_ohlcv(self, sym, tf="15", limit=200):
                return _make_ohlcv_df(28063000.0, n=80)

            def get_balance_details(self, force_refresh=False, cache_ttl_sec=5.0):
                return {
                    "ok": True,
                    "free": {"IDR": 60000.0, "ETH": cycle_state["bal_eth"]},
                    "used": {"IDR": 0.0, "ETH": 0.0},
                    "total": {"IDR": 60000.0, "ETH": cycle_state["bal_eth"]},
                    "idr_free": 60000.0,
                    "idr_used": 0.0,
                    "idr_total": 60000.0,
                    "fetched_at": time.time(),
                }

            def get_balance(self, force_refresh=False):
                return self.get_balance_details()["free"]

            def has_open_orders(self, sym):
                return cycle_state["has_open"]

            def place_buy_order(self, sym, amount_idr, limit_price=None, prefer_maker=True):
                cycle_state["has_open"] = True
                return {
                    "success": 1,
                    "executed_limit_price": 28000000.0,
                    "actual_fill_price": 28000000.0,
                    "receive_base": 0.0,
                    "spend_rp": 0.0,
                    "filled_idr": 0.0,
                    "remain_rp": amount_idr,
                    "is_fully_filled": False,
                    "order_mode": "maker",
                    "estimated_fee_pct": 0.22,
                }

            def sync_average_entry_price(self, sym, current_coin_balance, current_price=0.0, force_refresh=False, cache_ttl_sec=60.0):
                return compute_weighted_entry_from_trades(
                    cycle_state["trades"],
                    current_coin_balance=current_coin_balance,
                    base_coin="ETH",
                    current_price=current_price,
                )

        mem_key = main.get_memory_key(user_id, symbol)
        for d in (main.last_signals, main.last_sell_times, main.last_mixa_times, main.last_ai_eval_times, main.pending_buy_order_times, main.pending_buy_meta, main.pending_sell_order_times, main.pending_sell_meta):
            d.pop(mem_key, None)

        mock_mixa = MagicMock()
        mock_mixa.get_market_insight.return_value = "OK"
        mock_notifier = MagicMock()

        with patch.object(main, "Session", self.SessionLocal), \
             patch.object(main, "DRY_RUN", False), \
             patch.object(main, "mixa", mock_mixa), \
             patch.object(main, "notifier", mock_notifier), \
             patch.object(main, "IndodaxHandler", MockIndodax), \
             patch.object(main, "get_btc_regime_status", return_value={"regime": "NORMAL", "block_altcoin_buy": False}), \
             patch("main.time.sleep", return_value=None):
            # Siklus 1: DCA maker dipasang (belum terisi)
            main.process_coin_for_user(user_id, symbol)

            db1 = self.SessionLocal()
            st1 = db1.query(BotState).filter_by(user_id=user_id, symbol=symbol).first()
            self.assertAlmostEqual(st1.entry_price, init_ep, places=2)
            self.assertAlmostEqual(st1.total_idr_invested, round(init_eth * init_ep, 2), places=2)
            self.assertEqual(st1.dca_completed_orders, 0)
            self.assertIn(mem_key, main.pending_buy_order_times)
            db1.close()

            # Siklus 2: Maker DCA terisi penuh (+0.00107143 ETH @ Rp 28.000.000 = Rp 30.000)
            dca_qty = round(30000.0 / 28000000.0, 8)
            cycle_state["bal_eth"] = round(init_eth + dca_qty, 8)
            cycle_state["has_open"] = False
            cycle_state["trades"] = [
                {"trade_id": "2", "order_id": "o2", "type": "buy", "eth": str(dca_qty), "price": "28000000", "trade_time": "1760002000"},
                {"trade_id": "1", "order_id": "o1", "type": "buy", "eth": str(init_eth), "price": "29500000", "trade_time": "1760001000"},
            ]

            main.process_coin_for_user(user_id, symbol)

            db2 = self.SessionLocal()
            st2 = db2.query(BotState).filter_by(user_id=user_id, symbol=symbol).first()
            expected_avg = (init_eth * init_ep + dca_qty * 28000000.0) / (init_eth + dca_qty)
            self.assertAlmostEqual(st2.entry_price, expected_avg, delta=5.0)
            self.assertGreater(st2.entry_price, 28000000.0)
            self.assertLess(st2.entry_price, init_ep)
            self.assertEqual(st2.dca_completed_orders, 1)
            self.assertNotIn(mem_key, main.pending_buy_order_times)
            db2.close()

    def test_main_heals_corrupted_97m_before_stoploss_fires(self):
        """
        Verifikasi kritis: jika production DB punya entry_price = 97.159.569,722 sementara SL = 5%,
        main.process_coin_for_user WAJIB self-heal DULU sebelum cek Stop Loss sehingga tidak panic-SELL ETH user!
        """
        db = self.SessionLocal()
        user_id = "prod@test.local"
        symbol = "ETH/IDR"
        eth_bal = 0.00144794
        market_p = 28063000.0

        db.add_all([
            AppConfig(user_id=user_id, key="INDODAX_API_KEY", value="prod-key"),
            AppConfig(user_id=user_id, key="INDODAX_SECRET_KEY", value="prod-sec"),
            AppConfig(user_id=user_id, key="AI_AUTONOMOUS_ENABLED", value="False"),
            BotState(
                user_id=user_id,
                symbol=symbol,
                is_active=1,
                strategy="MA Crossover",
                buy_amount=30000.0,
                take_profit_pct=5.0,
                stop_loss_pct=5.0,
                entry_price=97159569.722,
                highest_price_since_buy=97159569.722,
                total_idr_invested=140681.23,
                last_buy_time=time.time() - 3600,
                use_trailing_stop=1,
                trailing_stop_pct=2.0,
                dca_completed_orders=2,
            ),
        ])
        db.commit()
        db.close()

        sell_called = {"count": 0}

        class MockProdIndodax:
            def __init__(self, api_key, secret_key, dry_run=True):
                self.api_key = api_key
                self.dry_run = dry_run
                self.last_order_error = ""

            def fetch_hidden_ohlcv(self, sym, tf="15", limit=200):
                return _make_ohlcv_df(market_p, n=80)

            def get_balance_details(self, force_refresh=False, cache_ttl_sec=5.0):
                return {
                    "ok": True,
                    "free": {"IDR": 6574.0, "ETH": eth_bal},
                    "used": {"IDR": 0.0, "ETH": 0.0},
                    "total": {"IDR": 6574.0, "ETH": eth_bal},
                    "idr_free": 6574.0,
                    "idr_used": 0.0,
                    "idr_total": 6574.0,
                    "fetched_at": time.time(),
                }

            def get_balance(self, force_refresh=False):
                return self.get_balance_details()["free"]

            def has_open_orders(self, sym):
                return False

            def place_sell_order(self, *args, **kwargs):
                sell_called["count"] += 1
                return {}

            def sync_average_entry_price(self, sym, current_coin_balance, current_price=0.0, force_refresh=False, cache_ttl_sec=60.0):
                return compute_weighted_entry_from_trades(
                    [{"trade_id": "1", "order_id": "1", "type": "buy", "eth": str(eth_bal), "price": "28096000", "trade_time": "1760001000"}],
                    current_coin_balance=current_coin_balance,
                    base_coin="ETH",
                    current_price=current_price,
                )

        mem_key = main.get_memory_key(user_id, symbol)
        for d in (main.last_signals, main.last_sell_times, main.last_mixa_times, main.last_ai_eval_times, main.pending_buy_order_times, main.pending_buy_meta, main.pending_sell_order_times, main.pending_sell_meta):
            d.pop(mem_key, None)

        mock_mixa = MagicMock()
        mock_mixa.get_market_insight.return_value = "OK"
        mock_notifier = MagicMock()

        with patch.object(main, "Session", self.SessionLocal), \
             patch.object(main, "DRY_RUN", False), \
             patch.object(main, "mixa", mock_mixa), \
             patch.object(main, "notifier", mock_notifier), \
             patch.object(main, "IndodaxHandler", MockProdIndodax), \
             patch.object(main, "get_btc_regime_status", return_value={"regime": "NORMAL", "block_altcoin_buy": False}), \
             patch("main.time.sleep", return_value=None):
            main.process_coin_for_user(user_id, symbol)

        self.assertEqual(sell_called["count"], 0, "Bot tidak boleh panic-SELL sebelum self-healing entry_price!")
        db_check = self.SessionLocal()
        st = db_check.query(BotState).filter_by(user_id=user_id, symbol=symbol).first()
        self.assertAlmostEqual(st.entry_price, 28096000.0, places=2)
        self.assertAlmostEqual(st.highest_price_since_buy, 28096000.0, places=2)
        self.assertEqual(st.signal, "HOLD")
        db_check.close()

    def test_api_status_self_heal_and_manual_config_preservation(self):
        """
        Uji api._reconcile_user_states_entry_prices & api.update_bot_config:
        1. Corrupted 97jt sembuh otomatis saat /api/status / _reconcile_user_states_entry_prices berjalan.
        2. Update manual entry_price yang wajar via /api/bot-config memperbarui highest_price_since_buy &
           total_idr_invested (menggunakan saldo _total), menolak negatif, dan tidak ditimpa ulang oleh
           reconcile pasif (zero API call).
        """
        db = self.SessionLocal()
        user_id = "api@test.local"
        eth_bal = 0.00144794
        market_p = 28063000.0
        bal_payload = build_persisted_balances_payload({
            "free": {"IDR": 6574.0, "ETH": 0.00044794},
            "used": {"IDR": 0.0, "ETH": 0.00100000},  # Sebagian ETH terkunci di open order -> total = 0.00144794
            "total": {"IDR": 6574.0, "ETH": eth_bal},
            "idr_free": 6574.0,
            "idr_used": 0.0,
            "idr_total": 6574.0,
            "fetched_at": time.time(),
        })

        st = BotState(
            user_id=user_id,
            symbol="ETH/IDR",
            is_active=1,
            current_price=market_p,
            balances=json.dumps(bal_payload),
            entry_price=97159569.722,
            highest_price_since_buy=97159569.722,
            total_idr_invested=140681.23,
            dca_completed_orders=2,
        )
        db.add_all([
            AppConfig(user_id=user_id, key="INDODAX_API_KEY", value="api-k"),
            AppConfig(user_id=user_id, key="INDODAX_SECRET_KEY", value="api-s"),
            st,
        ])
        db.commit()

        trade_sync_calls = {"count": 0}

        class MockApiIndodax:
            def __init__(self, api_key, secret_key, dry_run=False):
                self.api_key = api_key
                self.dry_run = dry_run

            def sync_average_entry_price(self, sym, current_coin_balance, current_price=0.0, force_refresh=False, cache_ttl_sec=60.0):
                trade_sync_calls["count"] += 1
                return compute_weighted_entry_from_trades(
                    [{"trade_id": "1", "order_id": "1", "type": "buy", "eth": str(eth_bal), "price": "28100000", "trade_time": "1760001000"}],
                    current_coin_balance=current_coin_balance,
                    base_coin="ETH",
                    current_price=current_price,
                )

        with patch.object(api, "IndodaxHandler", MockApiIndodax):
            healed = api._reconcile_user_states_entry_prices(
                db, user_id, [st], {"balances_payload": bal_payload}, force_trade_sync=False
            )
            self.assertEqual(len(healed), 1)
            self.assertEqual(trade_sync_calls["count"], 1)
            self.assertAlmostEqual(st.entry_price, 28100000.0, places=2)
            self.assertAlmostEqual(st.total_idr_invested, round(eth_bal * 28100000.0, 2), places=2)
            self.assertAlmostEqual(st.highest_price_since_buy, 28100000.0, places=2)

            # Panggilan kedua pada posisi sehat -> ZERO panggilan tradeHistory tambahan!
            healed2 = api._reconcile_user_states_entry_prices(
                db, user_id, [st], {"balances_payload": bal_payload}, force_trade_sync=False
            )
            self.assertEqual(healed2, [])
            self.assertEqual(trade_sync_calls["count"], 1)

        db.close()

        # Uji manual update via update_bot_config (termasuk validasi negatif & reset high watermark)
        with patch.object(api, "Session", self.SessionLocal):
            with self.assertRaises(HTTPException) as ctx:
                api.update_bot_config("ETH/IDR", api.BotConfigUpdate(entry_price=-100.0), user_id=user_id)
            self.assertEqual(ctx.exception.status_code, 400)

            # Set manual entry_price = 30.000.000 (dalam batas wajar ±25% pasar)
            api.update_bot_config("ETH/IDR", api.BotConfigUpdate(entry_price=30000000.0), user_id=user_id)
            db_v = self.SessionLocal()
            st_v = db_v.query(BotState).filter_by(user_id=user_id, symbol="ETH/IDR").first()
            self.assertAlmostEqual(st_v.entry_price, 30000000.0, places=2)
            self.assertAlmostEqual(st_v.total_idr_invested, round(eth_bal * 30000000.0, 2), places=2)
            self.assertAlmostEqual(st_v.highest_price_since_buy, 30000000.0, places=2)

            # Reconcile pasif tidak menimpa manual entry_price yang wajar dan tidak panggil API
            with patch.object(api, "IndodaxHandler", MockApiIndodax):
                healed3 = api._reconcile_user_states_entry_prices(
                    db_v, user_id, [st_v], {"balances_payload": bal_payload}, force_trade_sync=False
                )
                self.assertEqual(healed3, [])
                self.assertAlmostEqual(st_v.entry_price, 30000000.0, places=2)
                self.assertEqual(trade_sync_calls["count"], 1)
            db_v.close()

            # Reset ke 0 membersihkan seluruh field posisi
            api.update_bot_config("ETH/IDR", api.BotConfigUpdate(entry_price=0.0), user_id=user_id)
            db_z = self.SessionLocal()
            st_z = db_z.query(BotState).filter_by(user_id=user_id, symbol="ETH/IDR").first()
            self.assertEqual(st_z.entry_price, 0.0)
            self.assertEqual(st_z.total_idr_invested, 0.0)
            self.assertEqual(st_z.highest_price_since_buy, 0.0)
            self.assertEqual(st_z.last_buy_time, 0.0)
            self.assertEqual(st_z.dca_completed_orders, 0)
            db_z.close()

    def test_reconcile_safe_when_trade_history_fails_or_empty(self):
        """Jika Indodax tradeHistory error atau kosong (koin deposit eksternal), entry_price tidak dihapus ke 0."""
        eth_bal = 0.00144794
        state = FakeState(
            symbol="ETH/IDR",
            current_price=28063000.0,
            entry_price=35000000.0,
            total_idr_invested=140000.0,  # tidak sinkron dengan saldo * entry
        )
        fake_exec = MagicMock()
        fake_exec.dry_run = False
        fake_exec.api_key = "k"
        fake_exec.sync_average_entry_price.return_value = {"ok": False, "entry_price": 0.0, "error": "timeout"}

        res = reconcile_position_entry_price(state, eth_bal, 28063000.0, indodax_executor=fake_exec)
        self.assertTrue(res["changed"])
        self.assertFalse(res["healed"])
        self.assertEqual(state.entry_price, 35000000.0)
        self.assertAlmostEqual(state.total_idr_invested, round(eth_bal * 35000000.0, 2), places=2)

    def test_main_resting_and_partial_initial_buy_never_inflates_and_timeout_cancels(self):
        """
        Uji Initial Maker BUY:
        1. Resting (0 fill): entry_price tetap 0.0 & total_idr_invested tetap 0.0; timeout >=30m membatalkan order.
        2. Partial fill (Rp 15rb dari Rp 50rb): entry_price & total_idr_invested hanya memakai porsi terisi (~28jt / Rp 15rb),
           BUKAN 50rb / 0.00053571 = 93,3jt!
        """
        db = self.SessionLocal()
        user_id = "buytest@test.local"
        symbol = "ETH/IDR"
        db.add_all([
            AppConfig(user_id=user_id, key="INDODAX_API_KEY", value="k-buy"),
            AppConfig(user_id=user_id, key="INDODAX_SECRET_KEY", value="s-buy"),
            AppConfig(user_id=user_id, key="AI_AUTONOMOUS_ENABLED", value="False"),
            BotState(
                user_id=user_id,
                symbol=symbol,
                is_active=1,
                strategy="MA Crossover",
                buy_amount=50000.0,
                take_profit_pct=5.0,
                stop_loss_pct=5.0,
                entry_price=0.0,
                total_idr_invested=0.0,
            ),
        ])
        db.commit()
        db.close()

        scenario = {"mode": "resting", "eth_bal": 0.0, "has_open": False, "cancel_calls": 0}

        class MockBuyIndodax:
            def __init__(self, api_key, secret_key, dry_run=True):
                self.api_key = api_key
                self.dry_run = dry_run
                self.last_order_error = ""

            def fetch_hidden_ohlcv(self, sym, tf="15", limit=200):
                return _make_ohlcv_df(28000000.0, n=80)

            def get_balance_details(self, force_refresh=False, cache_ttl_sec=5.0):
                return {
                    "ok": True,
                    "free": {"IDR": 120000.0, "ETH": scenario["eth_bal"]},
                    "used": {"IDR": 0.0, "ETH": 0.0},
                    "total": {"IDR": 120000.0, "ETH": scenario["eth_bal"]},
                    "idr_free": 120000.0,
                    "idr_used": 0.0,
                    "idr_total": 120000.0,
                    "fetched_at": time.time(),
                }

            def get_balance(self, force_refresh=False):
                return self.get_balance_details()["free"]

            def has_open_orders(self, sym):
                return scenario["has_open"]

            def cancel_all_open_orders(self, sym):
                scenario["cancel_calls"] += 1
                scenario["has_open"] = False

            def place_buy_order(self, sym, amount_idr, limit_price=None, prefer_maker=True):
                if scenario["mode"] == "resting":
                    scenario["has_open"] = True
                    return {
                        "success": 1,
                        "executed_limit_price": 28000000.0,
                        "actual_fill_price": 28000000.0,
                        "receive_base": 0.0,
                        "spend_rp": 0.0,
                        "filled_idr": 0.0,
                        "remain_rp": amount_idr,
                        "is_fully_filled": False,
                        "order_mode": "maker",
                        "estimated_fee_pct": 0.22,
                    }
                # Partial fill: Rp 15.000 terisi dari Rp 50.000 @ Rp 28.000.000
                filled_eth = round(15000.0 / 28000000.0, 8)
                scenario["eth_bal"] = filled_eth
                scenario["has_open"] = True
                return {
                    "success": 1,
                    "executed_limit_price": 28000000.0,
                    "actual_fill_price": 28000000.0,
                    "receive_base": filled_eth,
                    "spend_rp": 15000.0,
                    "filled_idr": 15000.0,
                    "remain_rp": 35000.0,
                    "is_fully_filled": False,
                    "order_mode": "maker",
                    "estimated_fee_pct": 0.22,
                }

            def sync_average_entry_price(self, *args, **kwargs):
                return {"ok": True, "entry_price": 0.0, "matched_qty": 0.0, "total_idr_invested": 0.0}

        mem_key = main.get_memory_key(user_id, symbol)
        for d in (main.last_signals, main.last_sell_times, main.last_mixa_times, main.last_ai_eval_times, main.pending_buy_order_times, main.pending_buy_meta, main.pending_sell_order_times, main.pending_sell_meta):
            d.pop(mem_key, None)

        mock_mixa = MagicMock()
        mock_mixa.get_market_insight.return_value = "OK"
        mock_notifier = MagicMock()

        with patch.object(main, "Session", self.SessionLocal), \
             patch.object(main, "DRY_RUN", False), \
             patch.object(main, "mixa", mock_mixa), \
             patch.object(main, "notifier", mock_notifier), \
             patch.object(main, "IndodaxHandler", MockBuyIndodax), \
             patch.object(main, "get_btc_regime_status", return_value={"regime": "NORMAL", "block_altcoin_buy": False}), \
             patch.object(main.MovingAverageStrategy, "analyze", return_value="BUY"), \
             patch("main.time.sleep", return_value=None):
            # 1. Resting maker BUY -> entry_price & total_idr_invested tetap 0
            main.process_coin_for_user(user_id, symbol)
            db1 = self.SessionLocal()
            st1 = db1.query(BotState).filter_by(user_id=user_id, symbol=symbol).first()
            self.assertEqual(st1.entry_price, 0.0)
            self.assertEqual(st1.total_idr_invested, 0.0)
            self.assertIn(mem_key, main.pending_buy_order_times)
            db1.close()

            # Simulasikan timeout > 30 menit -> order resting dibatalkan bersih!
            main.pending_buy_order_times[mem_key] = time.time() - 1900
            prev_cancels = scenario["cancel_calls"]
            with patch.object(main.MovingAverageStrategy, "analyze", return_value="HOLD"):
                main.process_coin_for_user(user_id, symbol)
            self.assertGreater(scenario["cancel_calls"], prev_cancels)
            self.assertNotIn(mem_key, main.pending_buy_order_times)
            self.assertEqual(main.last_signals[mem_key], "HOLD")

            # 2. Partial fill BUY -> entry_price ~28jt & total_idr_invested ~15rb (BUKAN 93jt / 50rb!)
            scenario["mode"] = "partial"
            main.process_coin_for_user(user_id, symbol)
            db2 = self.SessionLocal()
            st2 = db2.query(BotState).filter_by(user_id=user_id, symbol=symbol).first()
            self.assertAlmostEqual(st2.entry_price, 28000000.0, delta=500.0)
            self.assertAlmostEqual(st2.total_idr_invested, 15000.0, delta=50.0)
            self.assertIn(mem_key, main.pending_buy_order_times)
            db2.close()

    def test_indodax_handler_get_trade_history_cache_and_nonce_retry(self):
        """Uji IndodaxHandler.get_trade_history & sync_average_entry_price (nonce retry + cache + invalidation)."""
        handler = IndodaxHandler(api_key="cache-test-key", secret_key="cache-test-sec", dry_run=False)
        calls = {"n": 0}

        def fake_tradehistory(params):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("Invalid nonce")
            return {
                "success": 1,
                "return": {
                    "trades": [
                        {"trade_id": "10", "order_id": "o1", "type": "buy", "eth": "0.00144794", "price": "28050000", "trade_time": "1760000100"}
                    ]
                },
            }

        handler.exchange.private_post_tradehistory = fake_tradehistory
        with patch("exchange_handler.time.sleep", return_value=None):
            res1 = handler.sync_average_entry_price("ETH/IDR", 0.00144794, current_price=28063000.0)
            self.assertTrue(res1["ok"])
            self.assertAlmostEqual(res1["entry_price"], 28050000.0, places=2)
            self.assertEqual(calls["n"], 2)  # 1 nonce fail + 1 retry success

            # Panggilan kedua dalam TTL memakai cache (calls tetap 2)
            res2 = handler.sync_average_entry_price("ETH/IDR", 0.00144794, current_price=28063000.0)
            self.assertAlmostEqual(res2["entry_price"], 28050000.0, places=2)
            self.assertEqual(calls["n"], 2)

    def test_main_initial_buy_fast_extra_fill_does_not_understate_entry_price(self):
        """
        Jika order BUY awalnya terisi sebagian (spend_rp=40.000, receive_base=40.000/28jt),
        lalu sisa order terisi sebelum get_balance_details(force_refresh=True) kembali (delta=50.000/28jt),
        entry_price WAJIB tetap ~28.000.000 (BUKAN 40.000 / (50.000/28jt) = 22.400.000!).
        """
        db = self.SessionLocal()
        user_id = "fastfill@test.local"
        symbol = "ETH/IDR"
        db.add_all([
            AppConfig(user_id=user_id, key="INDODAX_API_KEY", value="k-ff"),
            AppConfig(user_id=user_id, key="INDODAX_SECRET_KEY", value="s-ff"),
            AppConfig(user_id=user_id, key="AI_AUTONOMOUS_ENABLED", value="False"),
            BotState(
                user_id=user_id,
                symbol=symbol,
                is_active=1,
                strategy="MA Crossover",
                buy_amount=50000.0,
                take_profit_pct=5.0,
                stop_loss_pct=5.0,
                entry_price=0.0,
                total_idr_invested=0.0,
            ),
        ])
        db.commit()
        db.close()

        state_box = {"eth_bal": 0.0}

        class MockFastFillIndodax:
            def __init__(self, api_key, secret_key, dry_run=True):
                self.api_key = api_key
                self.dry_run = dry_run
                self.last_order_error = ""

            def fetch_hidden_ohlcv(self, sym, tf="15", limit=200):
                return _make_ohlcv_df(28000000.0, n=80)

            def get_balance_details(self, force_refresh=False, cache_ttl_sec=5.0):
                return {
                    "ok": True,
                    "free": {"IDR": 120000.0, "ETH": state_box["eth_bal"]},
                    "used": {"IDR": 0.0, "ETH": 0.0},
                    "total": {"IDR": 120000.0, "ETH": state_box["eth_bal"]},
                    "idr_free": 120000.0,
                    "idr_used": 0.0,
                    "idr_total": 120000.0,
                    "fetched_at": time.time(),
                }

            def get_balance(self, force_refresh=False):
                return self.get_balance_details()["free"]

            def has_open_orders(self, sym):
                return False

            def cancel_all_open_orders(self, sym):
                pass

            def place_buy_order(self, sym, amount_idr, limit_price=None, prefer_maker=True):
                # Response awal hanya mencatat fill Rp 40.000, namun saat saldo ditarik ulang sudah penuh Rp 50.000
                recv_initial = round(40000.0 / 28000000.0, 8)
                state_box["eth_bal"] = round(50000.0 / 28000000.0, 8)
                return {
                    "success": 1,
                    "executed_limit_price": 28000000.0,
                    "actual_fill_price": 28000000.0,
                    "receive_base": recv_initial,
                    "spend_rp": 40000.0,
                    "filled_idr": 40000.0,
                    "remain_rp": 10000.0,
                    "is_fully_filled": False,
                    "order_mode": "maker",
                    "estimated_fee_pct": 0.22,
                }

            def sync_average_entry_price(self, *args, **kwargs):
                return {"ok": True, "entry_price": 0.0, "matched_qty": 0.0, "total_idr_invested": 0.0}

        mem_key = main.get_memory_key(user_id, symbol)
        for d in (main.last_signals, main.last_sell_times, main.last_mixa_times, main.last_ai_eval_times, main.pending_buy_order_times, main.pending_buy_meta, main.pending_sell_order_times, main.pending_sell_meta):
            d.pop(mem_key, None)

        mock_mixa = MagicMock()
        mock_mixa.get_market_insight.return_value = "OK"
        mock_notifier = MagicMock()

        with patch.object(main, "Session", self.SessionLocal), \
             patch.object(main, "DRY_RUN", False), \
             patch.object(main, "mixa", mock_mixa), \
             patch.object(main, "notifier", mock_notifier), \
             patch.object(main, "IndodaxHandler", MockFastFillIndodax), \
             patch.object(main, "get_btc_regime_status", return_value={"regime": "NORMAL", "block_altcoin_buy": False}), \
             patch.object(main.MovingAverageStrategy, "analyze", return_value="BUY"), \
             patch("main.time.sleep", return_value=None):
            main.process_coin_for_user(user_id, symbol)

        db_v = self.SessionLocal()
        st = db_v.query(BotState).filter_by(user_id=user_id, symbol=symbol).first()
        self.assertAlmostEqual(st.entry_price, 28000000.0, delta=100.0)
        self.assertAlmostEqual(st.total_idr_invested, 50000.0, delta=50.0)
        db_v.close()

    def test_main_dry_run_preserves_simulated_entry_price_even_with_api_key(self):
        """Mode DRY_RUN tidak boleh menimpa entry_price/total_idr_invested simulasi dengan tradeHistory dompet riil."""
        db = self.SessionLocal()
        user_id = "dryrun@test.local"
        symbol = "ETH/IDR"
        db.add_all([
            AppConfig(user_id=user_id, key="INDODAX_API_KEY", value="real-key-in-dryrun"),
            AppConfig(user_id=user_id, key="INDODAX_SECRET_KEY", value="real-sec-in-dryrun"),
            AppConfig(user_id=user_id, key="AI_AUTONOMOUS_ENABLED", value="False"),
            BotState(
                user_id=user_id,
                symbol=symbol,
                is_active=1,
                strategy="MA Crossover",
                buy_amount=50000.0,
                take_profit_pct=20.0,
                stop_loss_pct=50.0,
                entry_price=40000000.0,  # Sengaja >1.25x harga pasar agar anomali terpicu jika DRY_RUN tidak dijaga
                highest_price_since_buy=40000000.0,
                total_idr_invested=50000.0,
                last_buy_time=time.time() - 3600,
            ),
        ])
        db.commit()
        db.close()

        sync_calls = {"n": 0}

        class MockDryRunWithRealWallet:
            def __init__(self, api_key, secret_key, dry_run=True):
                self.api_key = api_key
                self.dry_run = dry_run
                self.last_order_error = ""

            def fetch_hidden_ohlcv(self, sym, tf="15", limit=200):
                return _make_ohlcv_df(28063000.0, n=80)

            def get_balance_details(self, force_refresh=False, cache_ttl_sec=5.0):
                return {
                    "ok": True,
                    "free": {"IDR": 1000000.0, "ETH": 0.00144794},
                    "used": {"IDR": 0.0, "ETH": 0.0},
                    "total": {"IDR": 1000000.0, "ETH": 0.00144794},
                    "idr_free": 1000000.0,
                    "idr_used": 0.0,
                    "idr_total": 1000000.0,
                    "fetched_at": time.time(),
                }

            def get_balance(self, force_refresh=False):
                return self.get_balance_details()["free"]

            def has_open_orders(self, sym):
                return False

            def sync_average_entry_price(self, *args, **kwargs):
                sync_calls["n"] += 1
                return {"ok": True, "entry_price": 28000000.0, "matched_qty": 0.00144794, "total_idr_invested": 40542.32}

        mem_key = main.get_memory_key(user_id, symbol)
        for d in (main.last_signals, main.last_sell_times, main.last_mixa_times, main.last_ai_eval_times, main.pending_buy_order_times, main.pending_buy_meta, main.pending_sell_order_times, main.pending_sell_meta):
            d.pop(mem_key, None)

        mock_mixa = MagicMock()
        mock_mixa.get_market_insight.return_value = "OK"
        mock_notifier = MagicMock()

        with patch.object(main, "Session", self.SessionLocal), \
             patch.object(main, "DRY_RUN", True), \
             patch.object(main, "mixa", mock_mixa), \
             patch.object(main, "notifier", mock_notifier), \
             patch.object(main, "IndodaxHandler", MockDryRunWithRealWallet), \
             patch.object(main, "get_btc_regime_status", return_value={"regime": "NORMAL", "block_altcoin_buy": False}), \
             patch("main.time.sleep", return_value=None):
            main.process_coin_for_user(user_id, symbol)

        self.assertEqual(sync_calls["n"], 0, "DRY_RUN tidak boleh memanggil sync_average_entry_price dompet riil!")
        db_v = self.SessionLocal()
        st = db_v.query(BotState).filter_by(user_id=user_id, symbol=symbol).first()
        self.assertAlmostEqual(st.entry_price, 40000000.0, places=2)
        self.assertAlmostEqual(st.total_idr_invested, 50000.0, places=2)
        db_v.close()


if __name__ == "__main__":
    unittest.main()
