"""Run the bundled synthetic panel and surface independently checked values."""
import argparse
import csv
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def execute(*args):
    proc = subprocess.run([sys.executable, "-B", "-m", "alpha_workflow.run", *args],
                          cwd=ROOT, capture_output=True, text=True)
    if proc.returncode:
        raise ValueError(f"{args[0]} failed: {proc.stderr.strip()[-800:]}")
    return proc.stdout


def result(out, key, verification):
    marker = read(out / "RUN_COMPLETE.json")
    if marker["status"] != "PASS" or verification != read(out / "independent_check.json"):
        raise ValueError("Incomplete or inconsistent verification")
    for key_name, name in [("verification", "independent_check.json"), ("report", "REPORT.md"),
                           ("manifest", "manifest.json")]:
        if hashlib.sha256((out / name).read_bytes()).hexdigest() != marker[key_name + "_sha256"]:
            raise ValueError(f"Completion record mismatch for {name}")
    check = next(c for c in verification["checks"] if c["formula"] == key)
    if (verification["status"] != "PASS" or not check["formula_pass"]
            or not check["daily_rank_ic_pass"]):
        raise ValueError("Independent calculation failed")
    with (out / "summary.csv").open() as stream:
        row = next(r for r in csv.DictReader(stream) if r["formula"] == key)
    with (out / f"{key}_ic.csv").open() as stream:
        ic = [float(r["rank_ic"]) for r in csv.DictReader(stream) if r["rank_ic"]]
    if len(ic) != int(row["valid_ic_dates"]):
        raise ValueError("Date count mismatch")
    mean = math.fsum(ic) / len(ic) if ic else None
    if len(ic) == 1 and not row["mean_rank_ic"]:
        row["mean_rank_ic"] = mean  # No bootstrap interval for a single observation.
    if ic and (not math.isfinite(mean) or not check["finite_cells"] or
               not math.isclose(mean, float(row["mean_rank_ic"]), abs_tol=1e-12)):
        raise ValueError("Mean rank IC or score count inconsistent")
    return dict(status="PASS" if ic else "NO_MATCHES", formula=key, synthetic=True,
                output=str(out), valid_dates=len(ic), mean_rank_ic=mean,
                verification=verification["status"], method=verification["method"],
                score_panel=check, report="REPORT.md", evidence="independent_check.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("formula", "start", "end"):
        parser.add_argument(field)
    a = parser.parse_args()
    base = Path.home() / "workswarm-alpha-runs"
    out = None
    stage = "preflight"
    try:
        cfg = read(ROOT / "configs/reuse.json")
        for field in ("data", "calendar", "registry"):
            if not (ROOT / cfg[field]).is_file():
                raise ValueError(f"Missing {cfg[field]}. Restore the complete Skill folder.")
        if a.formula not in read(ROOT / cfg["registry"]):
            raise ValueError("Choose a supported key from configs/registry.json")
        start, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
        if start > end:
            raise ValueError("Start must be on or before end")
        with (ROOT / cfg["calendar"]).open() as stream:
            dates = [date.fromisoformat(r["date"]) for r in csv.DictReader(stream)]
        if not any(start <= d <= end for d in dates):
            print(json.dumps(dict(status="NO_MATCHES", matching_sessions=0, valid_dates=0,
                                  mean_rank_ic=None, run="SKIPPED", verification="SKIPPED",
                                  coverage=[str(dates[0]), str(dates[-1])])))
            return 0
        base.mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=a.formula + "-", dir=base))
        stage = "run"
        execute("run", "--config", "configs/reuse.json", "--query", a.formula,
                "--start", a.start, "--end", a.end, "--out", str(out))
        stage = "verify"
        verification = json.loads(execute("verify", str(out)))
        report = result(out, a.formula, verification)
        report.update(start=a.start, end=a.end, run_exit=0, verify_exit=0)
        print(json.dumps(report, allow_nan=False))
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        print(json.dumps(dict(status="FAILED", stage=stage, error=str(exc) or "Missing result",
                              verification="FAILED" if stage == "verify" else "SKIPPED",
                              output=str(out) if out else None)), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
