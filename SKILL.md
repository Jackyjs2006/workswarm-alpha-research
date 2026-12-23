---
name: workswarm-alpha-research
description: "Test AlphaForge #36 (af36) or Alpha101 stock signals on bundled synthetic sample data over requested dates. Run and independently verify scores, explain rank IC and report evidence in the first answer."
metadata:
  version: "1.0.0"
  author: "Tsz Him Siu"
license: MIT
---

# WorkSwarm Alpha Research

Use the installed folder containing this file. A sample-data request authorizes a new local result directory only. Never modify existing runs, install software, send data or use private inputs without permission. No web search is needed.

1. Resolve AlphaForge #36 to af36 and Alpha101 #N to aN. Check configs/registry.json for support. Use the requested inclusive dates in ISO format. Ask for missing formula or dates. This shortcut uses only the bundled synthetic sample. For other data consult docs/INPUT_CONTRACT.md and get approval first.
2. In a shell, from this Skill's directory run the following with the resolved arguments. The launcher creates a unique output folder and executes both the run and separate verify commands. Wait for completion before replying.

```sh
"$HOME/.local/share/workswarm-alpha-research/venv/bin/python" -B scripts/sample.py FORMULA START END
```

3. Read the returned JSON. Use only the current invocation. On failure report the error and skipped checks, never an earlier result. For missing dependencies point to the README setup. For NO_MATCHES report zero valid dates and suggest a longer in-range window.
4. Lead the **first substantive reply** with verification status and the result together. Give the dates, signed mean one-session rank IC to four decimals, valid date count, full-panel finite score count, one reference/computed pair and daily IC agreement. Never substitute README numbers or promise a later check. Explain that rank IC compares how stocks ranked by score with how they ranked by subsequent return each day. Describe the separate scalar recomputation of scores over the whole panel and daily rank correlations using saved returns. Give the exact output directory, REPORT.md and independent_check.json. State that fictional synthetic data test arithmetic and cannot establish real-market predictive value. Do not infer profit or investment advice.

For af36, the independent score is ten-session sample covariance of close and volume. Explain the observed strength and direction. IC compares rankings from the next open to the following open and is neither percentage return nor accuracy. Distinguish full-panel examples outside the window from in-window returns. Predictive evidence needs unseen market observations and trading claims also need costs. Never substitute the sample for a requested historical study.
