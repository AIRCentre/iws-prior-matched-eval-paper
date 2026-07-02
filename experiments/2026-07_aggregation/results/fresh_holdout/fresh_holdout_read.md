# Fresh-holdout read — out-of-time cell (2), gem (seed 23)

Generated 2026-07-02T09:03:53Z. Deploy bytes `9183ed397611131654e724ae44a3ee3148939e1bf3af74e9b0914a558142b0af`. Fresh = latest verdict after the
split-lock pin `20260621T120557Z`, not in the frozen split. Same bytes and the same
dev-fixed threshold (0.935449) as the lockbox read — a temporal-robustness check,
not cell (3).

- Full fresh set: n 11843 (679 pos / 11164 neg)
- AUC 0.9872  AP 0.8905
- Operational prior pi=0.05 (projected): precision 0.8095, recall 0.81, F1 0.8098
- At realised prior: precision 0.8308, recall 0.81
- New-site subset: n 736 (20 pos / 716 neg); op@pi=0.05 precision 0.7198, recall 0.75 — quote only if the positive count powers it

Compare against the lockbox cell (2) at the same operating point (results/lockbox/lockbox_read).
