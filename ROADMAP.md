# Maintenance roadmap

| Priority | Open problem | Acceptance check |
|---|---|---|
| P0 | A bootstrap block as long as the usable series has only one possible start. Its interval can appear spuriously precise. | Preserve the point estimate and observation count, flag insufficient resampling support, and omit unsupported intervals and p-values for means and era contrasts. |
| P0 | Some configuration errors surface only after an output directory has been populated. | Reject invalid block sizes, resample counts and cost grids with a field-specific message before writing research artifacts. |
| P1 | Users have to inspect the registry or run an analysis to discover input requirements for an expression. | A preflight command reports fields, supported operators and required history for a registered or custom expression. Test unsupported expressions offline. |

Resolved portfolio timing and accounting issues are recorded in [the changelog](CHANGELOG.md). New work starts with reproducing a specific failure on the current default branch.
