#!/usr/bin/env python3
"""
بوت تداول بينانس بسيط وشفاف — Spot فقط، BTC/USDT فقط.
Simple, transparent Binance Spot bot — BTC/USDT only.

الأمان / Safety:
- Spot only. No futures, no leverage, no withdrawals (the bot never calls
  any withdrawal endpoint; also disable withdrawals on the API key itself).
- Hard cap: at most 5 USDT per trade, enforced in code.
- DRY_RUN=true by default: no real orders are ever placed unless the
  operator explicitly sets DRY_RUN=false in the environment.
- Keys come only from BINANCE_API_KEY / BINANCE_API_SECRET environment
  variables. They are never written to code, state, or logs.
- One trade only: after the trade closes the bot stops. No automatic
  re-entry; a human must reset the state file and restart it.
- HTTP 429 (rate limit) = full stop, no aggressive retries.

Standard library only. HMAC-SHA256 signing is done manually.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from decimal import ROUND_DOWN, Decimal, InvalidOperation
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# --------------------------------------------------------------------------
# Constants — hard safety limits (not configurable upwards)
# --------------------------------------------------------------------------
SYMBOL = "BTCUSDT"                 # the only symbol this bot will ever trade
HARD_MAX_USDT = Decimal("5")       # absolute ceiling per trade
BINANCE_BASE = "https://api.binance.com"

log = logging.getLogger("sukuna-bot")


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_decimal(name: str, default: str) -> Decimal:
    raw = os.environ.get(name, default)
    try:
        return Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError(f"{name} is not a valid number: {raw!r}") from exc


@dataclass(frozen=True)
class Config:
    api_key: str = ""
    api_secret: str = ""
    dry_run: bool = True
    kill_switch: bool = False
    entry_price: Decimal = Decimal("47000")
    target_price: Decimal = Decimal("49000")
    stop_price: Decimal = Decimal("46200")
    max_usdt: Decimal = HARD_MAX_USDT
    poll_seconds: int = 30
    state_file: Path = Path("state.json")
    port: int = 8080

    def validate(self) -> None:
        if self.max_usdt <= 0 or self.max_usdt > HARD_MAX_USDT:
            raise ValueError(
                f"MAX_USDT must be > 0 and <= {HARD_MAX_USDT} (hard cap). "
                f"Got {self.max_usdt}."
            )
        if not (self.stop_price < self.entry_price < self.target_price):
            raise ValueError(
                "Prices must satisfy STOP_PRICE < ENTRY_PRICE < TARGET_PRICE. "
                f"Got stop={self.stop_price} entry={self.entry_price} "
                f"target={self.target_price}."
            )
        if self.poll_seconds < 10:
            raise ValueError("POLL_SECONDS must be at least 10 (rate-limit safety).")
        if not self.dry_run and (not self.api_key or not self.api_secret):
            raise ValueError(
                "DRY_RUN=false requires BINANCE_API_KEY and BINANCE_API_SECRET "
                "environment variables."
            )

    @classmethod
    def from_env(cls) -> "Config":
        cfg = cls(
            api_key=os.environ.get("BINANCE_API_KEY", ""),
            api_secret=os.environ.get("BINANCE_API_SECRET", ""),
            dry_run=_env_bool("DRY_RUN", True),
            kill_switch=_env_bool("KILL_SWITCH", False),
            entry_price=_env_decimal("ENTRY_PRICE", "47000"),
            target_price=_env_decimal("TARGET_PRICE", "49000"),
            stop_price=_env_decimal("STOP_PRICE", "46200"),
            max_usdt=_env_decimal("MAX_USDT", "5"),
            poll_seconds=int(os.environ.get("POLL_SECONDS", "30")),
            state_file=Path(os.environ.get("STATE_FILE", "state.json")),
            port=int(os.environ.get("PORT", "8080")),
        )
        cfg.validate()
        return cfg


# --------------------------------------------------------------------------
# State (local JSON file; never contains secrets)
# --------------------------------------------------------------------------
PHASES = ("idle", "buy_pending", "holding", "done")


@dataclass
class State:
    phase: str = "idle"            # idle -> buy_pending -> holding -> done
    buy_order_id: int | None = None
    sell_order_id: int | None = None
    entry_fill_price: str | None = None
    quantity: str | None = None    # BTC quantity held
    close_reason: str | None = None
    # Mode that created this state. None = legacy state file written
    # before this field existed (untrusted when switching to live).
    dry_run: bool | None = None
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "phase": self.phase,
            "buy_order_id": self.buy_order_id,
            "sell_order_id": self.sell_order_id,
            "entry_fill_price": self.entry_fill_price,
            "quantity": self.quantity,
            "close_reason": self.close_reason,
            "dry_run": self.dry_run,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "State":
        phase = data.get("phase", "idle")
        if phase not in PHASES:
            raise ValueError(f"Unknown phase in state file: {phase!r}")
        dry_run = data.get("dry_run")
        if dry_run is not None and not isinstance(dry_run, bool):
            raise ValueError(f"Invalid dry_run in state file: {dry_run!r}")
        return cls(
            phase=phase,
            buy_order_id=data.get("buy_order_id"),
            sell_order_id=data.get("sell_order_id"),
            entry_fill_price=data.get("entry_fill_price"),
            quantity=data.get("quantity"),
            close_reason=data.get("close_reason"),
            dry_run=dry_run,
            updated_at=float(data.get("updated_at", time.time())),
        )


def load_state(path: Path) -> State:
    if not path.exists():
        return State()
    data = json.loads(path.read_text(encoding="utf-8"))
    return State.from_dict(data)


def save_state(path: Path, state: State) -> None:
    state.updated_at = time.time()
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state.to_dict(), ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(path)  # atomic on POSIX


# --------------------------------------------------------------------------
# Pure helpers (unit-tested, no network)
# --------------------------------------------------------------------------
def sign(secret: str, query_string: str) -> str:
    """HMAC-SHA256 hex signature, as Binance requires."""
    return hmac.new(secret.encode("utf-8"),
                    query_string.encode("utf-8"),
                    hashlib.sha256).hexdigest()


def floor_to_step(value: Decimal, step: Decimal) -> Decimal:
    """Round value DOWN to a multiple of step (Binance LOT_SIZE/PRICE_FILTER)."""
    if step <= 0:
        return value
    units = (value / step).to_integral_value(rounding=ROUND_DOWN)
    return units * step


def format_decimal(value: Decimal) -> str:
    """Plain decimal string without scientific notation or trailing zeros."""
    text = format(value.normalize(), "f")
    return text


@dataclass(frozen=True)
class SymbolFilters:
    step_size: Decimal
    min_qty: Decimal
    tick_size: Decimal
    min_notional: Decimal

    @classmethod
    def from_exchange_info(cls, info: dict, symbol: str = SYMBOL) -> "SymbolFilters":
        for entry in info.get("symbols", []):
            if entry.get("symbol") != symbol:
                continue
            filters = {f["filterType"]: f for f in entry.get("filters", [])}
            lot = filters.get("LOT_SIZE", {})
            price = filters.get("PRICE_FILTER", {})
            notional = filters.get("NOTIONAL") or filters.get("MIN_NOTIONAL") or {}
            return cls(
                step_size=Decimal(lot.get("stepSize", "0.00001")),
                min_qty=Decimal(lot.get("minQty", "0.00001")),
                tick_size=Decimal(price.get("tickSize", "0.01")),
                min_notional=Decimal(notional.get("minNotional", "5")),
            )
        raise ValueError(f"Symbol {symbol} not found in exchangeInfo")


def buy_quantity(max_usdt: Decimal, limit_price: Decimal,
                 filters: SymbolFilters) -> Decimal:
    """BTC quantity for a limit buy, floored to stepSize, checks minNotional."""
    if limit_price <= 0:
        raise ValueError("limit_price must be positive")
    qty = floor_to_step(max_usdt / limit_price, filters.step_size)
    if qty < filters.min_qty:
        raise ValueError(f"Quantity {qty} below minQty {filters.min_qty}")
    if qty * limit_price < filters.min_notional:
        raise ValueError(
            f"Order value {qty * limit_price} USDT below "
            f"minNotional {filters.min_notional} USDT"
        )
    return qty


def sell_quantity(held: Decimal, filters: SymbolFilters) -> Decimal:
    qty = floor_to_step(held, filters.step_size)
    if qty < filters.min_qty:
        raise ValueError(f"Held quantity {held} too small to sell (dust)")
    return qty


def decide(state: State, price: Decimal, cfg: Config) -> str:
    """
    Pure decision logic. Returns one of:
    KILLED, WAIT, BUY, CHECK_BUY, SELL_TARGET, SELL_STOP, DONE
    """
    if cfg.kill_switch:
        return "KILLED"
    if state.phase == "done":
        return "DONE"
    if state.phase == "idle":
        return "BUY" if price <= cfg.entry_price else "WAIT"
    if state.phase == "buy_pending":
        return "CHECK_BUY"
    if state.phase == "holding":
        if price >= cfg.target_price:
            return "SELL_TARGET"
        if price <= cfg.stop_price:
            return "SELL_STOP"
        return "WAIT"
    raise ValueError(f"Unknown phase {state.phase!r}")


# --------------------------------------------------------------------------
# Binance REST client (stdlib urllib; transport injectable for tests)
# --------------------------------------------------------------------------
class BinanceError(Exception):
    pass


class RateLimitError(BinanceError):
    """HTTP 429 — the bot must stop completely."""


class BinanceClient:
    def __init__(self, api_key: str = "", api_secret: str = "",
                 base_url: str = BINANCE_BASE, opener=None, timeout: int = 10):
        self._api_key = api_key
        self._api_secret = api_secret
        self._base = base_url.rstrip("/")
        self._opener = opener or urllib.request.urlopen
        self._timeout = timeout

    # -- low level ---------------------------------------------------------
    def _request(self, method: str, path: str, params: dict,
                 signed: bool) -> dict:
        params = dict(params)
        headers = {}
        if signed:
            if not self._api_key or not self._api_secret:
                raise BinanceError("Signed request without API keys configured")
            params["timestamp"] = int(time.time() * 1000)
            params["recvWindow"] = 5000
            query = urllib.parse.urlencode(params)
            params["signature"] = sign(self._api_secret, query)
            headers["X-MBX-APIKEY"] = self._api_key
        query = urllib.parse.urlencode(params)
        url = f"{self._base}{path}"
        data = None
        if method == "GET":
            if query:
                url = f"{url}?{query}"
        else:
            data = query.encode("utf-8")
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        request = urllib.request.Request(url, data=data, headers=headers,
                                         method=method)
        try:
            with self._opener(request, timeout=self._timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            # Never log the URL/query: it contains the signature.
            if exc.code in (429, 418):
                raise RateLimitError(
                    f"Binance rate limit (HTTP {exc.code}). Stopping."
                ) from exc
            detail = ""
            try:
                detail = exc.read().decode("utf-8")[:300]
            except Exception:
                pass
            raise BinanceError(f"Binance HTTP {exc.code} on {path}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise BinanceError(f"Network error on {path}: {exc.reason}") from exc
        return json.loads(body) if body else {}

    # -- public ------------------------------------------------------------
    def get_price(self, symbol: str = SYMBOL) -> Decimal:
        data = self._request("GET", "/api/v3/ticker/price",
                             {"symbol": symbol}, signed=False)
        return Decimal(data["price"])

    def get_filters(self, symbol: str = SYMBOL) -> SymbolFilters:
        info = self._request("GET", "/api/v3/exchangeInfo",
                             {"symbol": symbol}, signed=False)
        return SymbolFilters.from_exchange_info(info, symbol)

    # -- signed (Spot only) --------------------------------------------------
    def place_market_buy_quote(self, quote_usdt: Decimal) -> dict:
        """
        Market buy spending exactly quote_usdt.

        Why not a LIMIT buy? With a 5 USDT budget at ~47000 and
        stepSize=0.00001, flooring the quantity gives 0.00010 BTC =
        4.81 USDT, below minNotional=5, so Binance would reject it.
        quoteOrderQty spends exactly the capped amount instead.
        The entry condition (price <= ENTRY_PRICE) is checked by the
        bot immediately before sending; small slippage is possible.
        """
        return self._request("POST", "/api/v3/order", {
            "symbol": SYMBOL,
            "side": "BUY",
            "type": "MARKET",
            "quoteOrderQty": format_decimal(quote_usdt),
        }, signed=True)

    def place_market_sell(self, quantity: Decimal) -> dict:
        return self._request("POST", "/api/v3/order", {
            "symbol": SYMBOL,
            "side": "SELL",
            "type": "MARKET",
            "quantity": format_decimal(quantity),
        }, signed=True)

    def get_btc_balance(self) -> Decimal:
        data = self._request("GET", "/api/v3/account", {}, signed=True)
        for balance in data.get("balances", []):
            if balance.get("asset") == "BTC":
                return (Decimal(balance.get("free", "0"))
                        + Decimal(balance.get("locked", "0")))
        return Decimal("0")

    def get_order(self, order_id: int) -> dict:
        return self._request("GET", "/api/v3/order", {
            "symbol": SYMBOL,
            "orderId": order_id,
        }, signed=True)


# --------------------------------------------------------------------------
# Bot core — one iteration is a pure-ish step, easy to mock in tests
# --------------------------------------------------------------------------
class Bot:
    def __init__(self, cfg: Config, client: BinanceClient,
                 filters: SymbolFilters | None = None):
        self.cfg = cfg
        self.client = client
        self._filters = filters
        state_existed = cfg.state_file.exists()
        self.state = load_state(cfg.state_file)
        self._guard_mode_switch(state_existed)

    def _guard_mode_switch(self, state_existed: bool = True) -> None:
        """Never carry a position/state across dry-run <-> live.

        A dry-run "holding" state is imaginary: if the operator flips
        DRY_RUN=false and that state survived, the bot could try to
        sell BTC it does not own. So on any mode mismatch — including
        a legacy state file with no recorded mode when starting live —
        reset to a clean idle state for the current mode. Legacy state
        in dry-run is kept (normal dry-run operation is not broken)
        and stamped with the current mode for future switches.
        """
        recorded = self.state.dry_run
        if not state_existed:
            # Fresh start, no state file: just stamp the current mode.
            self.state.dry_run = self.cfg.dry_run
            self._save()
            return
        if recorded is None and self.cfg.dry_run:
            self.state.dry_run = True
            self._save()
            return
        if recorded is not None and recorded == self.cfg.dry_run:
            return
        if recorded is None:
            log.warning(
                "تحذير أمان: ملف الحالة قديم ولا يسجّل وضع التشغيل "
                "(تجريبي/حقيقي)، والتشغيل الحالي حقيقي — أصفّر الحالة "
                "إلى idle نظيفة بدل الوثوق بحالة مجهولة الوضع.")
        else:
            log.warning(
                "تحذير أمان: تبدّل وضع التشغيل (الحالة سُجّلت بوضع "
                "DRY_RUN=%s والحالي DRY_RUN=%s) — أصفّر الحالة إلى idle "
                "نظيفة بدل الاستمرار بحالة الوضع الآخر.",
                recorded, self.cfg.dry_run)
        self.state = State(phase="idle", dry_run=self.cfg.dry_run)
        self._save()

    @property
    def filters(self) -> SymbolFilters:
        if self._filters is None:
            self._filters = self.client.get_filters()
        return self._filters

    def reconcile(self) -> None:
        """
        Live mode only: Render's free filesystem is ephemeral, so the
        state file can vanish on restart. If the account already holds
        BTC while our state says idle, assume it is this bot's position
        (the account is dedicated to this $5 experiment) and resume
        managing target/stop instead of forgetting the position.
        """
        if self.cfg.dry_run or self.state.phase != "idle":
            return
        balance = self.client.get_btc_balance()
        if balance >= self.filters.min_qty:
            log.warning("وجدت رصيد BTC=%s والحالة idle — أستأنف إدارة الصفقة "
                        "(هدف/وقف) بدل نسيانها.", balance)
            self.state.phase = "holding"
            self.state.quantity = str(balance)
            self._save()

    def _save(self) -> None:
        self.state.dry_run = self.cfg.dry_run
        save_state(self.cfg.state_file, self.state)

    def step(self) -> str:
        """Run one monitoring iteration. Returns the action taken."""
        # Kill switch is re-read from the environment every iteration so
        # flipping KILL_SWITCH=true (which restarts Render) or a fresh
        # process always honours it.
        kill = _env_bool("KILL_SWITCH", self.cfg.kill_switch)
        cfg = Config(**{**self.cfg.__dict__, "kill_switch": kill})

        if self.state.phase == "done":
            return "DONE"
        if kill:
            log.warning("KILL_SWITCH مفعّل — البوت متوقف ولن ينفذ أي أمر.")
            return "KILLED"

        price = self.client.get_price()
        action = decide(self.state, price, cfg)
        log.info("السعر الآن %s | الحالة %s | القرار %s",
                 price, self.state.phase, action)

        if action == "WAIT":
            return action
        if action == "BUY":
            return self._buy(price)
        if action == "CHECK_BUY":
            return self._check_buy()
        if action in ("SELL_TARGET", "SELL_STOP"):
            return self._sell(price, action)
        return action

    # -- actions -------------------------------------------------------------
    def _buy(self, price: Decimal) -> str:
        # minNotional guard: the full capped amount must be a legal order.
        if self.cfg.max_usdt < self.filters.min_notional:
            raise ValueError(
                f"MAX_USDT {self.cfg.max_usdt} below minNotional "
                f"{self.filters.min_notional}; Binance would reject the order"
            )
        if self.cfg.dry_run:
            qty = floor_to_step(self.cfg.max_usdt / price,
                                self.filters.step_size)
            log.info("[تجريبي] شراء وهمي: %s BTC بسعر %s (حد %s USDT)",
                     qty, price, self.cfg.max_usdt)
            self.state.phase = "holding"
            self.state.entry_fill_price = str(price)
            self.state.quantity = str(qty)
            self._save()
            return "BUY_DRY_RUN"
        order = self.client.place_market_buy_quote(self.cfg.max_usdt)
        log.info("أمر شراء سوقي أُرسل: orderId=%s quote=%s USDT status=%s",
                 order.get("orderId"), self.cfg.max_usdt, order.get("status"))
        self.state.buy_order_id = int(order["orderId"])
        if order.get("status") == "FILLED":
            executed = Decimal(order.get("executedQty", "0"))
            quote = Decimal(order.get("cummulativeQuoteQty", "0"))
            avg = (quote / executed) if executed > 0 else price
            self.state.phase = "holding"
            self.state.quantity = str(executed)
            self.state.entry_fill_price = str(avg)
            self._save()
            log.info("تم الشراء: %s BTC بمتوسط %s", executed, avg)
            return "BUY_FILLED"
        self.state.phase = "buy_pending"
        self._save()
        return "BUY_PLACED"

    def _check_buy(self) -> str:
        order = self.client.get_order(self.state.buy_order_id)
        status = order.get("status")
        log.info("حالة أمر الشراء %s: %s", self.state.buy_order_id, status)
        if status == "FILLED":
            executed = Decimal(order.get("executedQty", "0"))
            quote = Decimal(order.get("cummulativeQuoteQty", "0"))
            avg = (quote / executed) if executed > 0 else self.cfg.entry_price
            self.state.phase = "holding"
            self.state.quantity = str(executed)
            self.state.entry_fill_price = str(avg)
            self._save()
            log.info("تم الشراء: %s BTC بمتوسط %s", executed, avg)
            return "BUY_FILLED"
        if status in ("CANCELED", "EXPIRED", "REJECTED"):
            # No automatic retry: stop and let a human decide.
            self.state.phase = "done"
            self.state.close_reason = f"buy_order_{status.lower()}"
            self._save()
            log.warning("أمر الشراء انتهى بـ %s — البوت يتوقف بدون إعادة محاولة.",
                        status)
            return "BUY_ENDED"
        return "BUY_PENDING"  # NEW / PARTIALLY_FILLED: keep waiting

    def _sell(self, price: Decimal, action: str) -> str:
        held = Decimal(self.state.quantity or "0")
        qty = sell_quantity(held, self.filters)
        reason = "target" if action == "SELL_TARGET" else "stop"
        if self.cfg.dry_run:
            log.info("[تجريبي] بيع وهمي (%s): %s BTC بسعر %s",
                     reason, qty, price)
            self.state.phase = "done"
            self.state.close_reason = f"dry_run_{reason}"
            self._save()
            return f"SELL_{reason.upper()}_DRY_RUN"
        order = self.client.place_market_sell(qty)
        log.info("أمر بيع سوقي أُرسل (%s): orderId=%s qty=%s",
                 reason, order.get("orderId"), qty)
        self.state.phase = "done"
        self.state.sell_order_id = int(order["orderId"])
        self.state.close_reason = reason
        self._save()
        return f"SELL_{reason.upper()}"


# --------------------------------------------------------------------------
# Health endpoint (for Render Web Service) — no secrets, no trading data
# --------------------------------------------------------------------------
def start_health_server(bot: Bot, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 (stdlib name)
            if self.path.rstrip("/") in ("", "/health"):
                body = json.dumps({
                    "status": "ok",
                    "phase": bot.state.phase,
                    "dry_run": bot.cfg.dry_run,
                    "symbol": SYMBOL,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *args):  # keep logs clean
            pass

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    log.info("خادم الصحة يعمل على المنفذ %s (/health)", port)
    return server


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    cfg = Config.from_env()
    mode = "تجريبي DRY_RUN (بدون أوامر حقيقية)" if cfg.dry_run else "حقيقي LIVE"
    log.info("بدء البوت | %s | الوضع: %s | دخول<=%s هدف=%s وقف=%s حد=%s USDT",
             SYMBOL, mode, cfg.entry_price, cfg.target_price,
             cfg.stop_price, cfg.max_usdt)
    if cfg.kill_switch:
        log.warning("KILL_SWITCH مفعّل عند البدء — لن يتم أي تداول.")

    client = BinanceClient(cfg.api_key, cfg.api_secret)
    bot = Bot(cfg, client)
    try:
        bot.reconcile()
    except BinanceError as exc:
        log.error("فشل التحقق من الرصيد عند البدء: %s — إيقاف للأمان.", exc)
        return 1
    start_health_server(bot, cfg.port)

    if bot.state.phase == "done":
        log.info("الصفقة مغلقة سابقًا (%s). البوت لن يدخل من جديد تلقائيًا؛ "
                 "احذف ملف الحالة يدويًا وأعد التشغيل لبدء صفقة جديدة.",
                 bot.state.close_reason)

    while True:
        try:
            action = bot.step()
        except RateLimitError as exc:
            log.error("%s توقف كامل احترامًا لحدود بينانس.", exc)
            return 2
        except BinanceError as exc:
            # One error = wait a full poll cycle; never hammer the API.
            log.error("خطأ من بينانس/الشبكة: %s — انتظار قبل المحاولة التالية.", exc)
            action = "ERROR"
        except Exception:  # noqa: BLE001 - log and stop rather than trade blind
            log.exception("خطأ غير متوقع — إيقاف البوت للأمان.")
            return 1

        if action == "DONE":
            log.info("انتهت الصفقة (%s). البوت يتوقف ولا يعيد الدخول تلقائيًا.",
                     bot.state.close_reason)
            # Keep the health endpoint alive so Render sees a healthy
            # service, but never trade again in this process.
            while True:
                time.sleep(3600)
        time.sleep(cfg.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
