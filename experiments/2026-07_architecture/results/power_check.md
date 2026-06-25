# Power check — iteration-2 architecture ladder

Generated 2026-06-25T09:36:27Z · source `factorial_contrasts.csv`, `factorial_cellmeans.csv` (iteration-1, pin 20260621T120557Z) · stdlib only.

Comparison runs on the frozen dev split, seed-paired, so the limiting noise is training stochasticity, not the finite-dev draw.

- Paired SE (variety D-A, op precision\@r0.80): **0.00763**
- Resolvable gap, bare significance (paired 95% CI excludes 0): **0.0212** (2.1 pts)
- Resolvable gap, 80% power: **0.0284** (2.8 pts)
- Promotion margin (beat anchor by more than this): **0.0212**
- Anchor (cell D) op precision\@r0.80: **0.8316** [0.8149, 0.8483] (across-seed)

Read: the ladder resolves ~2-3 precision-point gaps against a >=7-point climb to the 0.90 bar — adequately powered. Candidates within ~2 pts of each other are ties at five seeds; escalate the shortlist to more seeds or pick on a secondary axis. The across-seed absolute CI above governs reporting the headline, not ranking models.
