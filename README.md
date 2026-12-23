# WorkSwarm Alpha Research

**Tsz Him Siu · Skill 1.0.0 · MIT**
[Download the Skill ZIP](https://raw.githubusercontent.com/Jackyjs2006/workswarm-alpha-research/main/dist/workswarm-alpha-research.zip) · [Source](https://github.com/Jackyjs2006/workswarm-alpha-research) · [WorkSwarm](https://github.com/openJiuwen-ai/jiuwenswarm)

Give this independent community Skill a published stock-ranking formula and dates. It returns a report, daily rankings, simulated trades and a separate arithmetic check. Students can try AlphaForge #36 on 24 fictional stocks without buying data. A correct calculation on invented prices cannot establish an edge in real markets.

## Try it in WorkSwarm

1. Download the ZIP and unzip it. In Terminal, change into the folder containing `SKILL.md`. On macOS with Python 3.12, run this setup once. It creates a dedicated environment outside the Skill. Use a fresh environment if this location is already in use.

   ```sh
   python3.12 -m venv "$HOME/.local/share/workswarm-alpha-research/venv"
   "$HOME/.local/share/workswarm-alpha-research/venv/bin/python" -m pip install -r requirements.txt
   ```

2. Open WorkSwarm with a working chat model and local shell access. In **Skills → My Skills → Create → Upload Skill**, select the original ZIP and click **Import**. Check that **workswarm-alpha-research** is enabled under **My Skills**. The Skill is free. Your model provider may charge for chat. Only use the fictional sample for this demo.
3. Open **New task** and paste this question. No attachment is needed.

> Using the sample data, test AlphaForge #36 from February 3 to June 15, 2020. How did you check the results?

**Expected answer based on the Python calculation** (wording varies)

> The mean one-session rank IC was about +0.0114 across 94 valid dates. Each day I compared the stock order predicted by the formula with the order of subsequent returns. The average agreement was close to zero. A separate calculation checked 2,664 finite scores across the full synthetic panel and recalculated the daily correlations using the saved returns. These checks confirm arithmetic on fictional prices. Real-world predictive value remains unknown.

Each run creates a new folder under `~/workswarm-alpha-runs/`. Open `REPORT.md` for results and `independent_check.json` for evidence. The sample has 120 sessions. A ten-session covariance first exists on day ten, leaving 111 scores per stock. Only dates with both entry and exit in range count toward the 94 correlations.

**Offline alternative** after setup, from the extracted folder

```sh
"$HOME/.local/share/workswarm-alpha-research/venv/bin/python" -B scripts/sample.py af36 2020-02-03 2020-06-15
```

The command runs the analysis and then invokes `verify` separately. Read the final JSON for the output path. If a file is missing, extract the whole ZIP again. A valid window with no usable scores returns `NO_MATCHES` and zero dates. A failed calculation or skipped check provides no verified result. The independent checker shares the input adapter and formula definition with the engine. Keep private data local and review your model provider’s policies before sharing output.

## Direct command-line quickstart

Use Python 3.12. From the repository root, install the pinned numerical dependencies. The analysis and checks run offline after installation.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m alpha_workflow.run run --config configs/reuse.json --query af36 --start 2020-02-03 --end 2020-06-15 --out runs/af36
.venv/bin/python -m alpha_workflow.run verify runs/af36
```

The synthetic AlphaForge #36 example produces **94 valid one-session IC dates** and **mean rank IC of approximately +0.011378**. IC is the daily Spearman correlation between the score and forward stock returns. The independent scalar checker agrees on 2,664 finite AlphaForge score cells over the supplied panel and on the daily rank IC series over the evaluation window. The reported covariance for fictional security S23 on 2020-06-17 is approximately −111956.9902701504. That date is part of the supplied input and is used to check the score calculation. Return labels still end at the requested cutoff.

| Output under `runs/af36/` | What to read |
|---|---|
| `REPORT.md` and `summary.csv` | Formula sources, native and matched IC and limits |
| `horizon_and_lag.csv`, `comparisons.csv`, `portfolio_summary.csv` | Horizon and lag results, paired IC comparisons and simulated trading-cost cases |
| `independent_check.json` | Formula-cell and daily IC checks with numerical tolerances |
| `manifest.json`, `RUN_COMPLETE.json` | Resolved input and settings, source hashes and completion status |

Each analysis needs an unused output directory. If a command fails, read the error before creating another run.

## Switch formulas or bring a panel

Use the same panel to query Alpha101 #12 in a separate folder.

```sh
.venv/bin/python -m alpha_workflow.run run --config configs/reuse.json --query a12 --start 2020-02-03 --end 2020-06-15 --out runs/a12
.venv/bin/python -m alpha_workflow.run verify runs/a12
```

The [formula registry](configs/registry.json) records published expressions and the project’s normalization. A custom expression can use the supported grammar with a source attribution. To bring a compatible panel, copy the config and point its `data` and `calendar` paths to your CSVs. The panel requires `date,id,open,high,low,close,volume,eligible,split,dividend`. The calendar requires an ordered `date` column. Choose dates within its coverage and supply trailing observations for formula warm-up. See the [data and timing contract](docs/INPUT_CONTRACT.md) for units, missing observations and corporate actions.

Scores computed at close t first enter at the next open. A one-session label exits at open t+2. Longer horizons change the forecast target. The portfolio ledger begins at the first open after the first in-window signal session and liquidates by the end date. Earlier sessions supply formula warm-up only. Portfolio return, volatility and Sharpe summaries use the in-window ledger rows.

## Run through WorkSwarm

Use an extracted folder the WorkSwarm host can read and write. Open a fresh chat and give it the repository path, Python 3.12 environment, the exact `run` and `verify` commands above, and an unused output folder. Ask it to execute both with its shell tool, report the actual exit codes, and show `summary.csv`, `RUN_COMPLETE.json` and one expected versus computed value in `independent_check.json`.

The [recorded fresh WorkSwarm run](docs/workswarm-af36-execution.json) was executed in WorkSwarm 0.2.6 at the [course submission version](https://github.com/Jackyjs2006/workswarm-alpha-research/tree/course-submission). Its code and input hashes identify that version. It was a self-reproduction by the same researcher.

## Checks and scope

```sh
.venv/bin/python scripts/check_known_answers.py
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

The bundled panel reproduces the synthetic formula, timing, IC and cost examples. The separate 2010–2025 historical Alpha101 #12 results, matched historical horizon comparison, calendar-era tests and historical fee ledger require the private vendor-data archive and study-specific analysis. The public fixtures establish repeatable computations on known inputs. The historical study is retrospective and uses a survivor-oriented sample with no untouched holdout.

The original code and generated examples are available under the [MIT license](LICENSE). See [attribution and source scope](ATTRIBUTION.md).
