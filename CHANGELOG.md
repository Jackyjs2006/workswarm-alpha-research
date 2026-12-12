# Changelog

## After the course submission

- Portfolio daily return, annualized volatility and scaled Sharpe now use only ledger dates in the requested window. Earlier releases counted zero-return warm-up rows. The first in-window score can trade at the following open.
- The ledger tracks every nonzero holding and records every nonzero share change. This preserves exposures and missing-exit checks for instruments with large prices and small fractional positions.
- A cost scenario is blocked if its rates are nonfinite or NAV becomes nonfinite or nonpositive, including after the final liquidation fee.

The historical WorkSwarm execution record belongs to the course-submission tag.
