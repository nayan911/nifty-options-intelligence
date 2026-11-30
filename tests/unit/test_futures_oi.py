"""Futures OI: polled from FYERS market depth (the data-socket SDK strips OI from ticks) and
attached to futures ticks so futures candles carry OI for the futures buildup analysis."""

from datetime import datetime, timedelta

import pytz

from nifty_engine.core.interfaces import Tick
from nifty_engine.data.fyers.rest_client import FyersRestClient
from nifty_engine.data.storage.duckdb_store import DuckDBStore

IST = pytz.timezone("Asia/Kolkata")
FUT = "NSE:NIFTY26DECFUT"


class _FakeFyers:
    def __init__(self, response):
        self.response, self.calls = response, []

    def depth(self, data):
        self.calls.append(data)
        return self.response


def _client(response):
    rc = FyersRestClient(auth_provider=object())
    rc._fyers_client = _FakeFyers(response)
    return rc


def test_get_futures_oi_parses_depth_response():
    rc = _client({"s": "ok", "d": {FUT: {"ltp": 26159.3, "oi": 12526345, "pdoi": 12294900, "ltt": 1796033399}}})
    assert rc.get_futures_oi(FUT) == {"oi": 12526345, "pdoi": 12294900, "ltp": 26159.3, "ltt": 1796033399}
    assert rc._fyers_client.calls == [{"symbol": FUT, "ohlcv_flag": "1"}]


def test_get_futures_oi_none_on_error_or_missing_oi():
    assert _client({"s": "error", "message": "x"}).get_futures_oi(FUT) is None
    assert _client({"s": "ok", "d": {FUT: {"ltp": 1.0}}}).get_futures_oi(FUT) is None


def test_polled_oi_is_attached_to_futures_ticks_until_stale(monkeypatch):
    import run_market_data
    from run_market_data import MarketDataEngine

    store = DuckDBStore(db_path=":memory:")
    runner = MarketDataEngine(store=store)
    runner.technical_engine.primary_futures = FUT
    t0 = IST.localize(datetime(2026, 12, 1, 10, 0, 0))
    clock = {"now": t0}
    monkeypatch.setattr(run_market_data, "now_ist", lambda: clock["now"])
    monkeypatch.setattr(runner.rest_client, "get_futures_oi",
                        lambda s: {"oi": 12_500_000, "pdoi": 12_300_000, "ltp": 26150.0, "ltt": None} if s == FUT else None)

    runner._poll_futures_oi_if_due(is_open=False)          # market closed: no poll
    assert runner.latest_futures_oi == {}
    runner._poll_futures_oi_if_due(is_open=True)
    assert runner.latest_futures_oi[FUT]["oi"] == 12_500_000

    tick = Tick(symbol=FUT, ltp=26150.0, volume=10, local_timestamp=t0)
    assert runner._with_futures_oi(tick).oi == 12_500_000
    other = Tick(symbol="NSE:NIFTY50-INDEX", ltp=25900.0, volume=0, local_timestamp=t0)
    assert runner._with_futures_oi(other).oi is None          # only symbols with a polled OI
    clock["now"] = t0 + timedelta(minutes=4)                   # older than 3 polls -> not attached
    assert runner._with_futures_oi(tick).oi is None
    store.close()


def test_pipeline_paper_entries_stop_at_1430():
    from datetime import time

    from run_market_data import MarketDataEngine

    store = DuckDBStore(db_path=":memory:")
    runner = MarketDataEngine(store=store)
    assert runner.paper_engine.no_new_entries_time == time(14, 30)
    store.close()
