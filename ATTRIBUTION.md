# Attribution and license scope

The MIT license covers the original project code, documentation and distributed synthetic fixtures. The implementation and documentation received substantial assistance from OpenAI Codex. WorkSwarm orchestrated the recorded execution and verification. Deterministic Python code produced the results.

- Alpha101 expressions were transcribed and normalized from Zura Kakushadze’s [101 Formulaic Alphas](https://arxiv.org/abs/1601.00991), Appendix A. The registry records the mathematical definitions and the project’s operator conventions.
- AlphaForge factor #36 is from Hao Shi et al., [AlphaForge, version 5](https://arxiv.org/html/2406.18394v5), Table 2. This example uses the ten-session sample covariance of close and volume in its published direction as a standalone score. The paper’s dynamic combination is outside this example.
- The included panel takes the first 120 business-day observations for each of 24 fictional securities from the original seeded generator. [Generator metadata](examples/GENERATOR.json) records the design. These are generated values, rather than exchange observations.

The archive contains original implementation and short references to mathematical definitions. Paper files, external implementations and vendor datasets remain outside it. The MIT license does not change the terms of referenced publications or Python dependencies.
