import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts import sample


def test_sample_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    script = [sys.executable, "-B", str(sample.ROOT / "scripts/sample.py"), "af36"]
    def run(start, end):
        return json.loads(subprocess.check_output([*script, start, end], cwd=tmp_path))
    weekend = run("2020-02-01", "2020-02-02")
    assert weekend["matching_sessions"] == 0 and weekend["verification"] == "SKIPPED"
    first = run("2020-02-03", "2020-06-15")
    assert first["mean_rank_ic"] == pytest.approx(0.01137835337650324, abs=1e-12)
    assert first["valid_dates"] == 94
    assert first["score_panel"]["finite_cells"] == 2664
    assert first["verification"] == first["status"] == "PASS"
    repeat = run("2020-02-03", "2020-06-15")
    assert repeat["output"] != first["output"]
    assert repeat["mean_rank_ic"] == first["mean_rank_ic"]
    empty = run("2020-01-02", "2020-01-07")
    assert empty["output"] != first["output"]
    assert empty["status"] == "NO_MATCHES" and empty["valid_dates"] == 0
    assert empty["mean_rank_ic"] is None
    folder = Path(first["output"])
    with (folder / "af36_signal.csv").open("a") as stream:
        stream.write("tampered\n")
    with pytest.raises(ValueError, match="Output changed"):
        sample.execute("verify", str(folder))


def test_missing_fixture(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sample, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["sample.py", "af36", "2020-02-03", "2020-06-15"])
    shutil.copytree(Path(__file__).resolve().parents[1] / "configs", tmp_path / "configs")
    assert sample.main() == 2
    error = json.loads(capsys.readouterr().err)
    assert "Restore" in error["error"] and error["verification"] == "SKIPPED"


def test_repeated_id_survives_across_dates(tmp_path):
    from alpha_workflow.data import load_panel
    path = sample.ROOT / "examples/reuse_synthetic.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    # Place the second S00 observation on physical line 5, preserving its date.
    rows[3], rows[24] = rows[24], rows[3]
    assert rows[0]["id"] == rows[3]["id"]
    dest = tmp_path / "sample.csv"
    with dest.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    panel = load_panel(dest, sample.ROOT / "examples/reuse_sessions.csv", "synthetic")
    for row in (rows[0], rows[3]):
        assert panel.raw["open"].loc[row["date"], row["id"]] == pytest.approx(float(row["open"]))
