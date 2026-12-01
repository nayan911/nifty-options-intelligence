"""Recording-only option chains (SENSEX, BANKNIFTY, the expiring NIFTY chain on expiry day):
saved to option_chain_snapshots for research, never passed to the analysis engines."""

from datetime import date, datetime

import pytz

from nifty_engine.core.interfaces import OptionChainSnapshot, OptionChainStrike
from nifty_engine.data.storage.duckdb_store import DuckDBStore

IST = pytz.timezone("Asia/Kolkata")
NEAR = (date(2026, 12, 1), 1764583200)
NEXT = (date(2026, 12, 8), 1765188000)


def _chain(underlying, expiry):
    return OptionChainSnapshot(
        underlying=underlying, spot_price=100.0, api_timestamp=datetime.now(IST), expiry=expiry,
        strikes=[OptionChainStrike(strike=100.0, call={"oi": 10}, put={"oi": 20})],
        total_call_oi=10, total_put_oi=20, pcr=2.0, window_call_oi=10, window_put_oi=20,
        is_synchronized_snapshot=True)


def _runner(monkeypatch, now):
    import run_market_data
    from run_market_data import MarketDataEngine

    store = DuckDBStore(db_path=":memory:")
    runner = MarketDataEngine(store=store)
    monkeypatch.setattr(run_market_data, "now_ist", lambda: now)
    calls = []

    async def fake_chain(symbol, strikecount, expiry_epoch=None):
        calls.append((symbol, expiry_epoch))
        und = {"BSE:SENSEX-INDEX": "SENSEX", "NSE:NIFTYBANK-INDEX": "BANKNIFTY"}.get(symbol, "NIFTY")
        exp = datetime.fromtimestamp(expiry_epoch, tz=IST).date() if expiry_epoch else date(2026, 12, 3)
        return _chain(und, exp)

    monkeypatch.setattr(runner.rest_client, "get_option_chain", fake_chain)
    engine_calls = []
    monkeypatch.setattr(runner.technical_engine, "on_option_chain", lambda *a, **k: engine_calls.append(a))
    return runner, store, calls, engine_calls


def test_extra_chains_recorded_not_analysed(monkeypatch):
    runner, store, calls, engine_calls = _runner(monkeypatch, IST.localize(datetime(2026, 11, 30, 10, 0)))
    runner.chain_expiries = [NEAR, NEXT]                    # not NIFTY expiry day
    runner._poll_recording_chains_if_due(is_open=False)     # closed: nothing
    assert calls == []
    runner._poll_recording_chains_if_due(is_open=True)
    assert calls == [("BSE:SENSEX-INDEX", None), ("NSE:NIFTYBANK-INDEX", None)]
    runner._poll_recording_chains_if_due(is_open=True)      # within 60s: no repeat
    assert len(calls) == 2
    rows = store._conn.execute("SELECT underlying FROM option_chain_snapshots ORDER BY 1").fetchall()
    assert rows == [("BANKNIFTY",), ("SENSEX",)]
    assert engine_calls == [] and runner.latest_option_chain_pcr is None
    store.close()


def test_expiring_nifty_chain_recorded_after_switch(monkeypatch):
    before = IST.localize(datetime(2026, 12, 1, 11, 0))
    runner, store, calls, _ = _runner(monkeypatch, before)
    runner.chain_expiries = [NEAR, NEXT]
    assert [j[0] for j in runner._record_chain_jobs(before)] == ["BSE:SENSEX-INDEX", "NSE:NIFTYBANK-INDEX"]
    after = IST.localize(datetime(2026, 12, 1, 12, 0))      # inside the 4h switch window
    jobs = runner._record_chain_jobs(after)
    assert jobs[-1] == ("NIFTY expiring 2026-12-01", "NSE:NIFTY50-INDEX", NEAR[1])
    store.close()
