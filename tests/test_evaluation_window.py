"""Regression for label exits and portfolio liquidation at a requested cutoff."""
import json
import statistics
from pathlib import Path

import pandas as pd
import pytest

from alpha_workflow.run import run


def test_requested_window_purges_crossing_returns_and_ends_ledger(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs/reuse.json").read_text())
    for key in ("data", "calendar", "registry"):
        config[key] = str(root / config[key])
    config.update(formulas=["af36"], horizons=[1, 5], delays=[1], cost_bps=[0])
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    out = tmp_path / "results"
    run(config_path, out, query="af36", start="2020-02-03", end="2020-04-03")
    target = pd.read_csv(out / "target_h1.csv", index_col=0, parse_dates=True)
    assert target.loc[:"2020-02-02"].isna().all().all()
    assert target.loc["2020-04-02":].isna().all().all()
    assert target.loc["2020-04-01"].notna().any()
    profiles = pd.read_csv(out / "horizon_and_lag.csv").set_index("horizon")
    assert profiles.loc[1, "valid_dates"] - profiles.loc[5, "valid_dates"] == 4
    ledger = pd.read_csv(out / "af36_cost0_borrow0_ledger.csv")
    assert ledger.iloc[0]["signal_date"] == "2020-02-03"
    assert ledger.iloc[0]["date"] == "2020-02-04"
    dates = target.loc["2020-02-03":"2020-04-03"].index
    assert list(pd.to_datetime(ledger["date"])) == list(dates[1:])
    summary = pd.read_csv(out / "portfolio_summary.csv").iloc[0]
    assert summary["mean_daily_return"] == pytest.approx(statistics.mean(ledger["return"]))
    assert summary["annualized_volatility"] == pytest.approx(statistics.stdev(ledger["return"]) * 252**0.5)
    assert ledger.iloc[-1]["date"] == "2020-04-03"
    assert ledger.iloc[-1]["gross_exposure"] == 0
    assert json.loads((out/"RUN_COMPLETE.json").read_text())["status"] == "PASS"
