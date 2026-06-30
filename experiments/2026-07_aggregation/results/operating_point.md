# Operational operating point - gem (seed 23) (iws-13 step 6)

Generated 2026-06-30T21:00:44Z * `scripts/operating_point.jl` * frozen dev split `20260621T120557Z` * lockbox scores `results/lockbox/scores_lockbox.csv` (the single read, D49) * deploy bytes `9183ed397611`. The operational operating point is chosen on DEV from the recall-floor band against the FN core (D35/D48) and PROJECTED onto the frozen lockbox scores - no second read, no model, no consent (D50). Distinct from the recall-0.80 ranking pin: this is the deployment dial.

## Decision

**Ship at the recall-0.80 dev-fixed threshold 0.935449** (seed 23, `deploy_pin.json` `confidence_min`, cross-checked against the `fn_core.json` dev band).

Cell (2), operational-prior on the lockbox at the chosen point: **precision 0.9271, recall 0.8269, F1 0.8741** (fp 100 / tn 29103, FP-rate 0.34%; lockbox n 30740, AUC 0.9934, AP 0.9443).

The band below 0.80 would operate below the project's stated recall floor (a GOALS/D45 floor revision, not a step-6 call - D45 rejected lowering the floor to flatter precision); 0.85 trades precision down for recall the floor does not require, against precision-first. 0.80 is the recall-maximal point consistent with the floor guard, its forgone recall dominantly stochastic (below). The FP relief a load-pressed validator wants is already a per-session lever (validator-queue `confidence_min`, iws-2/D45(2)), so no default cut is needed.

## The band: dev forgone split vs lockbox projection (dev-fixed thresholds)

| dev recall | dev-fixed thr | dev forgone | systematic (core) | stochastic | lockbox precision | lockbox recall | lockbox F1 | lockbox fp | FP-rate |
|---|---|---|---|---|---|---|---|---|---|
| 0.70 | 0.990642 | 259 | 34 | 225 | 0.9645 | 0.7430 | 0.8394 | 42 | 0.14% |
| 0.75 | 0.971914 | 209 | 34 | 175 | 0.9406 | 0.7931 | 0.8606 | 77 | 0.26% |
| 0.80 **(ship)** | 0.935449 | 173 | 34 | 139 | 0.9271 | 0.8269 | 0.8741 | 100 | 0.34% |
| 0.85 | 0.802453 | 128 | 34 | 94 | 0.8952 | 0.8666 | 0.8807 | 156 | 0.53% |

Dev recall targets do not map to identical lockbox recalls (the threshold is dev-fixed, the lockbox a separate draw at the same prior) - the threshold-fixed-on-dev, projected-onto-the-lockbox discipline, not a recalibration.

## Caveats

- FN direction: the dev forgone split is on the verified-unanimous pool, so 'dominantly stochastic/recoverable' under-states the operational systematic-miss rate (load-bearing; D48); argues against tightening below the floor.
- FP direction: lockbox negatives are the verified pool (validator-burden population), not a live-stream sample (critique #9); the projected precision is cell (2), the honest pre-deploy predictor, not the operational number (cell 3, post-deployment).
