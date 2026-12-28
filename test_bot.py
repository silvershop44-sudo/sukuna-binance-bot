#!/usr/bin/env python3
"""Unit tests — all network access is mocked. No keys, no real account."""

import json
import os
import tempfile
import unittest
import urllib.error
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import bot
from bot import (
    Bot,
    BinanceClient,
    Config,
    RateLimitError,
    State,
    SymbolFilters,
    buy_quantity,
    decide,
    floor_to_step,
    sell_quantity,
    sign,
)

FILTERS = SymbolFilters(
    step_size=Decimal("0.00001"),
    min_qty=Decimal("0.00001"),
    tick_size=Decimal("0.01"),
    min_notional=Decimal("5"),
)


def make_cfg(tmpdir, **overrides):
    base = dict(
        dry_run=True,
        entry_price=Decimal("47000"),
        target_price=Decimal("49000"),
        stop_price=Decimal("46200"),
        max_usdt=Decimal("5"),
        state_file=Path(tmpdir) / "state.json",
    )
    base.update(overrides)
    cfg = Config(**base)
    cfg.validate()
    return cfg


class FakeClient:
    """Mock Binance client: scripted prices, records orders, no network."""

    def __init__(self, prices):
        self.prices = list(prices)
        self.orders = []
        self.order_status = "FILLED"

    def get_price(self, symbol=bot.SYMBOL):
        return self.prices.pop(0) if len(self.prices) > 1 else self.prices[0]

    def get_filters(self, symbol=bot.SYMBOL):
        return FILTERS

    buy_status = "FILLED"

    def place_market_buy_quote(self, quote_usdt):
        self.orders.append(("BUY_MARKET_QUOTE", quote_usdt))
        return {"orderId": 111, "status": self.buy_status,
                "executedQty": "0.00010", "cummulativeQuoteQty": "4.99"}

    def place_market_sell(self, quantity):
        self.orders.append(("SELL_MARKET", quantity))
        return {"orderId": 222, "status": "FILLED"}

    btc_balance = Decimal("0")

    def get_btc_balance(self):
        return self.btc_balance

    def get_order(self, order_id):
        return {
            "orderId": order_id,
            "status": self.order_status,
            "executedQty": "0.00010",
            "cummulativeQuoteQty": "4.70",
        }


class TestSigning(unittest.TestCase):
    def test_known_vector(self):
        # Well-known HMAC-SHA256 test vector.
        self.assertEqual(
            sign("key", "The quick brown fox jumps over the lazy dog"),
            "f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8",
        )


class TestQuantityMath(unittest.TestCase):
    def test_floor_to_step(self):
        self.assertEqual(floor_to_step(Decimal("0.000109"), Decimal("0.00001")),
                         Decimal("0.00010"))
        self.assertEqual(floor_to_step(Decimal("47000.019"), Decimal("0.01")),
                         Decimal("47000.01"))

    def test_limit_buy_quantity_at_5_usdt_fails_min_notional(self):
        # Real constraint found by these tests: flooring 5/47000 to
        # stepSize gives 0.00010 BTC = 4.70 USDT < minNotional 5.
        # That is why the bot buys with quoteOrderQty instead.
        with self.assertRaises(ValueError):
            buy_quantity(Decimal("5"), Decimal("47000"), FILTERS)

    def test_buy_quantity_below_min_notional_rejected(self):
        with self.assertRaises(ValueError):
            buy_quantity(Decimal("4"), Decimal("47000"), FILTERS)

    def test_sell_quantity_floors_dust(self):
        self.assertEqual(sell_quantity(Decimal("0.000109"), FILTERS),
                         Decimal("0.00010"))

    def test_filters_from_exchange_info(self):
        info = {"symbols": [{
            "symbol": "BTCUSDT",
            "filters": [
                {"filterType": "LOT_SIZE", "stepSize": "0.00001000",
                 "minQty": "0.00001000"},
                {"filterType": "PRICE_FILTER", "tickSize": "0.01000000"},
                {"filterType": "NOTIONAL", "minNotional": "5.00000000"},
            ],
        }]}
        f = SymbolFilters.from_exchange_info(info)
        self.assertEqual(f.step_size, Decimal("0.00001000"))
        self.assertEqual(f.min_notional, Decimal("5.00000000"))


class TestConfigSafety(unittest.TestCase):
    def test_max_usdt_hard_cap(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                make_cfg(td, max_usdt=Decimal("50"))

    def test_price_order_validated(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                make_cfg(td, stop_price=Decimal("49000"))

    def test_live_requires_keys(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                make_cfg(td, dry_run=False)

    def test_dry_run_is_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(Config.from_env().dry_run)


class TestDecisionLogic(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = make_cfg(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_idle_waits_above_entry(self):
        self.assertEqual(decide(State("idle"), Decimal("48000"), self.cfg), "WAIT")

    def test_idle_buys_at_or_below_entry(self):
        self.assertEqual(decide(State("idle"), Decimal("47000"), self.cfg), "BUY")
        self.assertEqual(decide(State("idle"), Decimal("46000"), self.cfg), "BUY")

    def test_holding_target_and_stop(self):
        s = State("holding")
        self.assertEqual(decide(s, Decimal("49000"), self.cfg), "SELL_TARGET")
        self.assertEqual(decide(s, Decimal("46200"), self.cfg), "SELL_STOP")
        self.assertEqual(decide(s, Decimal("48000"), self.cfg), "WAIT")

    def test_done_and_kill_switch(self):
        self.assertEqual(decide(State("done"), Decimal("40000"), self.cfg), "DONE")
        killed = make_cfg(self.tmp.name, kill_switch=True)
        self.assertEqual(decide(State("idle"), Decimal("40000"), killed), "KILLED")


class TestBotFlowDryRun(unittest.TestCase):
    def test_full_dry_run_trade_places_no_real_orders(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(td, dry_run=True)
            client = FakeClient([Decimal("48000"), Decimal("46000"),
                                 Decimal("49500")])
            b = Bot(cfg, client, filters=FILTERS)
            with patch.dict(os.environ, {"KILL_SWITCH": "false"}):
                self.assertEqual(b.step(), "WAIT")
                self.assertEqual(b.step(), "BUY_DRY_RUN")
                self.assertEqual(b.state.phase, "holding")
                self.assertEqual(b.step(), "SELL_TARGET_DRY_RUN")
            self.assertEqual(client.orders, [])  # nothing real was sent
            self.assertEqual(b.state.phase, "done")
            saved = json.loads(Path(cfg.state_file).read_text())
            self.assertEqual(saved["close_reason"], "dry_run_target")

    def test_dry_run_stop_loss(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(td, dry_run=True)
            client = FakeClient([Decimal("47000"), Decimal("46000")])
            b = Bot(cfg, client, filters=FILTERS)
            with patch.dict(os.environ, {"KILL_SWITCH": "false"}):
                self.assertEqual(b.step(), "BUY_DRY_RUN")
                self.assertEqual(b.step(), "SELL_STOP_DRY_RUN")
            self.assertEqual(client.orders, [])


class TestBotFlowLiveMocked(unittest.TestCase):
    def test_live_buy_fill_then_sell(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(td, dry_run=False, api_key="k", api_secret="s")
            client = FakeClient([Decimal("46000"), Decimal("49500")])
            b = Bot(cfg, client, filters=FILTERS)
            with patch.dict(os.environ, {"KILL_SWITCH": "false"}):
                self.assertEqual(b.step(), "BUY_FILLED")
                self.assertEqual(b.state.phase, "holding")
                self.assertEqual(b.step(), "SELL_TARGET")
            self.assertEqual([o[0] for o in client.orders],
                             ["BUY_MARKET_QUOTE", "SELL_MARKET"])
            # Buy respected the 5 USDT cap exactly.
            self.assertEqual(client.orders[0][1], Decimal("5"))
            self.assertEqual(b.state.phase, "done")

    def test_canceled_buy_stops_without_retry(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(td, dry_run=False, api_key="k", api_secret="s")
            client = FakeClient([Decimal("46000")])
            client.buy_status = "NEW"
            client.order_status = "CANCELED"
            b = Bot(cfg, client, filters=FILTERS)
            with patch.dict(os.environ, {"KILL_SWITCH": "false"}):
                self.assertEqual(b.step(), "BUY_PLACED")
                self.assertEqual(b.step(), "BUY_ENDED")
                self.assertEqual(b.step(), "DONE")
            self.assertEqual(len(client.orders), 1)  # no retry order

    def test_kill_switch_blocks_everything(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(td, dry_run=False, api_key="k", api_secret="s")
            client = FakeClient([Decimal("40000")])
            b = Bot(cfg, client, filters=FILTERS)
            with patch.dict(os.environ, {"KILL_SWITCH": "true"}):
                self.assertEqual(b.step(), "KILLED")
            self.assertEqual(client.orders, [])


class TestReconcile(unittest.TestCase):
    def test_existing_btc_resumes_holding(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(td, dry_run=False, api_key="k", api_secret="s")
            client = FakeClient([Decimal("48500")])
            client.btc_balance = Decimal("0.00010")
            b = Bot(cfg, client, filters=FILTERS)
            b.reconcile()
            self.assertEqual(b.state.phase, "holding")
            self.assertEqual(b.state.quantity, "0.00010")

    def test_dry_run_never_reconciles(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(td, dry_run=True)
            client = FakeClient([Decimal("48500")])
            client.btc_balance = Decimal("0.00010")
            b = Bot(cfg, client, filters=FILTERS)
            b.reconcile()
            self.assertEqual(b.state.phase, "idle")



class TestModeSwitchGuard(unittest.TestCase):
    """Dry-run state must never leak into live trading (or vice versa)."""

    def _write_state(self, cfg, data):
        Path(cfg.state_file).write_text(json.dumps(data), encoding="utf-8")

    def test_dry_run_holding_state_reset_on_live_start(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(td, dry_run=False, api_key="k", api_secret="s")
            self._write_state(cfg, {
                "phase": "holding", "quantity": "0.00010",
                "entry_fill_price": "47000", "dry_run": True,
            })
            client = FakeClient([Decimal("48000")])
            with self.assertLogs("sukuna-bot", level="WARNING"):
                b = Bot(cfg, client, filters=FILTERS)
            self.assertEqual(b.state.phase, "idle")
            self.assertIsNone(b.state.quantity)
            self.assertEqual(client.orders, [])
            saved = json.loads(Path(cfg.state_file).read_text())
            self.assertEqual(saved["phase"], "idle")
            self.assertIs(saved["dry_run"], False)

    def test_legacy_state_without_dry_run_reset_on_live_start(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(td, dry_run=False, api_key="k", api_secret="s")
            # Old state file format: no dry_run field at all.
            self._write_state(cfg, {
                "phase": "holding", "quantity": "0.00010",
                "entry_fill_price": "47000",
            })
            client = FakeClient([Decimal("48000")])
            with self.assertLogs("sukuna-bot", level="WARNING"):
                b = Bot(cfg, client, filters=FILTERS)
            self.assertEqual(b.state.phase, "idle")
            self.assertIsNone(b.state.quantity)
            self.assertEqual(client.orders, [])
            saved = json.loads(Path(cfg.state_file).read_text())
            self.assertEqual(saved["phase"], "idle")
            self.assertIs(saved["dry_run"], False)

class FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode()

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestClientTransport(unittest.TestCase):
    def test_signed_request_shape(self):
        captured = {}

        def opener(request, timeout=None):
            captured["url"] = request.full_url
            captured["headers"] = dict(request.header_items())
            captured["data"] = request.data.decode() if request.data else ""
            return FakeResponse({"orderId": 1})

        client = BinanceClient("KEY", "SECRET", opener=opener)
        client.place_market_buy_quote(Decimal("5"))
        self.assertIn("signature=", captured["data"])
        self.assertIn("symbol=BTCUSDT", captured["data"])
        self.assertEqual(captured["headers"].get("X-mbx-apikey"), "KEY")
        self.assertNotIn("SECRET", captured["data"])

    def test_rate_limit_raises_stop(self):
        def opener(request, timeout=None):
            raise urllib.error.HTTPError(request.full_url, 429, "Too Many",
                                         hdrs=None, fp=None)

        client = BinanceClient(opener=opener)
        with self.assertRaises(RateLimitError):
            client.get_price()


if __name__ == "__main__":
    unittest.main(verbosity=2)
