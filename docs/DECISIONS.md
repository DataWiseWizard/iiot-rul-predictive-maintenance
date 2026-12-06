# Decisions

## D1. uv over venv+pip
uv writes a lockfile and pins the Python version, so a clean machine
reproduces the exact environment. Cost: contributors need uv installed.

## D2. NASA score as the primary metric
It encodes the early/late cost asymmetry. Cost: it is exponential, so a few
badly late engines dominate it, which is noisy with ~100 test engines. We
mitigate with bootstrap CIs and report secondary metrics.

## D3. Python 3.12 pinned
LightGBM, SHAP, MLflow and Evidently wheel support on 3.14 is unverified.

## D4. NASA score constants: open discrepancy
Paper text says late predictions are penalised more. Printed eq. 11 pairs
a1=10 with d<0 (early) and a2=13 with d>=0 (late), which says the opposite.
Working assumption: late divisor 10, early divisor 13, matching the text.
To be settled by Figure 9 and a unit test before Stage 4.

### D4 resolution
Figure 9 of the PHM08 paper shows late errors (+50) scoring higher than
early (-50). Convention used: d = pred - true; d<0: exp(-d/13)-1;
d>=0: exp(d/10)-1. Printed eq. 11 appears to have the constants swapped.
To be locked by a unit test in Stage 4.

## D5. Pandas over Polars
(sentence from Rudraksha goes here)

## D6. Evaluation convention (FD001)
One prediction per test engine, at its last observed cycle, scored against
RUL_FD001.txt. Evidence: last cycle + RUL has the same distribution as
train lifetimes (mean 206.5 vs 206.3). Paper implies it; not stated outright.

## D7. Capped RUL label (cap = 125) and scoring convention
Train on rul = min(last_cycle - cycle, 125). Primary scoring: predictions vs
min(true RUL, 125) (option B, matches brief rule c). Secondary, always
reported: predictions vs raw true RUL (option A). 11 of 100 FD001 test
engines have true RUL > 125. Cap fixed before any baseline, never tuned on
test. Rejected: linear label (early-life targets are not learnable from
sensors that still look healthy). Cost: model can never output > 125.

## D8. Feature contract
Built from train only (scripts/build_contract.py -> configs/feature_contract.yaml).
Constant columns (nunique==1) dropped; near-constant kept until ablated.
cycle is optional, decided by ablation in Stage 3. Null: reject. Out of range:
flag. Units unverified. Rejected: imputing nulls in v1 (stuck-sensor risk).

## D9. Age baseline replaces literal persistence
Persistence (repeat the last RUL) cannot be built at serving time: no earlier
RUL values exist. Replacement: pred = clip(mean_train_lifetime - cycle, 0, 125),
mean lifetime from the training fold only. Changed before any model was run.

## D10. Validation design
I chose random cut points over scoring only the last row because the last row is always RUL 0 and cuts cover the range the test covers, at the cost of a noisier score that depends on a sampling choice, which I reduce with repeated seeds.

## D11. Rolling-mean ablation (Ridge, validation design D10)
Window 10, trailing per-engine means of all contract candidates, computed on full engines before splitting. NASA score (mean over seeds 0–4): raw 1116.27 (std 228.47), rolling 1212.04 (std 342.63). Per-seed differences (rolling − raw): −26.42, +277.92, −39.94, +207.98, +59.33. Late fraction unchanged (0.56); mean late error 19.56 vs 19.41. Decision: Ridge baseline stays on raw features. Rolling features remain a candidate for LightGBM, evaluated under C1 and C2 with the same validation design. Only window 10 was run; any other window must be logged here before it is compared.

## D12. LightGBM comparison (validation design D10, capped truth)
Parameters fixed in training/gbm.py (LGBM_PARAMS): 300 trees, learning rate 0.05, 31 leaves, min child samples 20, subsample 0.8, colsample 0.8, seed 0. Variants: lgbm_raw (contract features) and lgbm_rolling (contract features plus trailing window-10 means, as in D11). Only these two variants are run. Point threshold for C1: 0.9 × Ridge raw mean NASA (1116.27) = 1004.64. C1 also requires a paired-bootstrap 95% CI of the difference, which needs per-engine predictions and will be added before the verdict is recorded. Any tuning later is limited to validation, and every tried setting is logged here.

## D12 result. (validation, capped truth, seeds 0–4)
C1 not met. Point estimates: ridge_raw NASA 1116.27, lgbm_raw 1882.57, lgbm_rolling 2030.63; threshold 1004.64. C2 point estimates met for both LightGBM variants (late fraction 0.51 and 0.47 vs 0.56; mean late error 17.45 and 18.39 vs 19.56); bootstrap CI not yet computed, so C2 is open. Lower MAE and RMSE for lgbm_raw, but higher NASA; primary metric is NASA (D2), so Ridge stays the bar.

## D12 result with paired engine bootstrap (2000 draws, seed 0, 95% CI)
Candidate minus ridge_raw. NASA: lgbm_raw +766.3 [+20.5, +1779.6]; lgbm_rolling +914.4 [+53.2, +2321.3]. C1 not met: point estimate above threshold and CI positive. Late fraction: lgbm_raw −0.052 [−0.086, −0.016]; lgbm_rolling −0.096 [−0.144, −0.048]. Mean late error: lgbm_raw −2.114 [−3.874, −0.419]; lgbm_rolling −1.175 [−3.174, +0.859]. C2 status pending the written rule and the per-variant question. Bootstrap covers engine sampling only; seed std for lgbm_raw NASA is 977.

## C2 verdict (validation, capped truth, paired engine bootstrap, 95% CI) 
The C2 rule was written after the D12 LightGBM run and is not a pre-registration. Reference values from docs/BASELINES.md (recorded before LightGBM): Ridge late fraction 0.56, mean late error 19.6. Verdict per variant: lgbm_raw met (late fraction 0.51, CI of difference [−0.086, −0.016]; mean late error 17.45, CI [−3.874, −0.419]). lgbm_rolling met on point estimates (late fraction 0.47, CI [−0.144, −0.048]; mean late error 18.39, CI [−3.174, +0.859], not distinguishable from no change). C1 remains not met, so the overall LightGBM result is a fail on the primary criterion.

## Diagnostic (seed 0, not pre-registered) 
LightGBM’s NASA total is more concentrated than Ridge’s: the top 10 cuts give 83% vs 56%. The gap is late-biased (late share 0.85 vs 0.77). Units 28 and 84 make up 124 of LightGBM’s extra NASA on seed 0, but seed 0 alone is better for LightGBM (−95.7), so the mean gap comes from other seeds. Cross-seed check pending.

## D14: Success criteria revision, shortlist and nested config selection (FD001)

**Date:** 2026-11-27
**Status:** Pre-registered and run. Outcome: no model passed all gates.
**Replaces:** C1 (beat Ridge by 10% on NASA) and C2 (late fraction and mean late error no worse than Ridge). Both are withdrawn. C2 was originally written after the D12 run and was recorded as post-hoc.
**Supersedes:** D13 (LightGBM regularization grid), which was never run. Its idea is folded into the LightGBM grid below.

### Why
Pass/fail defined relative to Ridge made the verdict depend on one baseline, and it would be meaningless once Ridge became the candidate. Criteria are now absolute thresholds, and passing models are then ranked.

### Primary metric
Mean asymmetric linear cost per cut, with error d = pred - true and d > 0 late:
cost = c_late * d if d > 0, else c_early * |d|, with c_late / c_early = 3 and c_early = 1.
Sensitivity is reported at ratios 2 and 5. NASA per engine (D4 definition, unchanged) is reported alongside in every table.

**Post-hoc declaration:** the switch from NASA to linear cost was made after the D12 results, in which LightGBM's NASA was significantly worse than Ridge's. Under linear cost, rough estimates backed out of the reported D12 summary statistics were about 40 per cut for Ridge and about 33 for LightGBM raw (estimates, not runs). The metric change is therefore recorded as post-hoc.

### Gates (validation, FD001, capped truth, seeds 0-4)
- Cost gate: mean cost per cut <= 30. Meaning: no worse than being 10 cycles late on every cut.
- Tail gate: share of cuts with late error > 20 cycles <= 0.05.
- Stability gate: seed std of mean cost <= 3.0. (Made reported-only by D15.)
- Reproducibility gate (C3): `make check` passes on a fresh clone, locally and in CI. Not yet verified.

Ceilings are hand-written policy values in `configs/d14_gates.json` (sha256 ea86dd2bde66415093dcce9e0ed7ec97c070de41f0f468e3f7b96e36a3b8ba7d). They are not derived from any model run. They were written with rough knowledge of the cost estimates above.

### Shortlist and grids (fixed before the run)
Config selection is nested: each tuned model chooses its config using only the training engines of each outer fold (inner 3-fold GroupKFold, inner cut seeds 100-102, selection by mean cost at ratio 3), then refits on the full training fold. Selection is cached per outer fold.
- ridge: alpha 1.0, untuned, continuity row for D12
- ridge_tuned: alpha in {1, 10, 100}
- elastic_net_tuned: (alpha, l1_ratio) in {(0.01, 0.5), (0.1, 0.5), (0.1, 0.9)}
- extra_trees_tuned: 300 trees, (min_samples_leaf, max_features) in {(5, 1.0), (20, 1.0), (20, 0.5)}
- lgbm_quantile_tuned: quantile alpha 0.35, (num_leaves, min_child_samples) in {(31, 20), (15, 100), (7, 400)}, other parameters as D12
- blend_tuned: 0.5 * ridge_tuned + 0.5 * extra_trees_tuned
Windowed models (MLP, 1D CNN, GRU) were deferred: they need a data-contract note.

### Ranking and rules
Among models passing all gates: lowest mean cost at ratio 3. Models whose paired-bootstrap 95% CI against the best passer includes 0 are tied; ties are broken by tail share, then seed std. If no model passes, the result is reported as is and the gates are not relaxed. The test set is used once.

### Result (validation, mean over seeds 0-4)
| model | mean cost | seed std | tail share | NASA / engine | passes |
|---|---|---|---|---|---|
| lgbm_quantile_tuned | 29.71 | 4.54 | 0.136 | 15.29 | no (tail, stability) |
| extra_trees_tuned | 33.37 | 5.13 | 0.188 | 15.83 | no |
| blend_tuned | 35.95 | 4.63 | 0.202 | 11.11 | no |
| ridge_tuned | 40.21 | 4.87 | 0.258 | 11.16 | no |
| ridge | 40.21 | 4.87 | 0.258 | 11.16 | no |
| elastic_net_tuned | 40.22 | 4.88 | 0.258 | 11.16 | no |

**Outcome: no model passed all gates. Winner: none.**
- Only lgbm_quantile_tuned passed the cost gate, by 0.29, which is small against a seed std of 4.54. No paired test was run on this margin.
- Every model failed the tail gate and the stability gate.
- The ridge row reproduces the D12 Ridge NASA (11.1627 per engine, 1116.27 over 100 engines), which checks the new pipeline against the old.
- ridge, ridge_tuned and elastic_net_tuned are practically the same model (cost 40.21 to 40.22): tuning did not move the linear family.
- Cost and NASA rank the models differently. Tree models rank best on cost and tail share; the linear models and the blend rank best on NASA.

### Diagnostic (not pre-registered)
NASA split into early and late parts, from saved out-of-fold predictions:
| model | early share of NASA | mean early err | p95 early err | mean late err | p95 late err |
|---|---|---|---|---|---|
| blend_tuned | 0.176 | 14.25 | 37.54 | 17.86 | 44.30 |
| elastic_net_tuned | 0.222 | 17.82 | 41.27 | 18.39 | 42.68 |
| extra_trees_tuned | 0.114 | 12.77 | 35.20 | 17.31 | 49.15 |
| lgbm_quantile_tuned | 0.249 | 14.36 | 43.99 | 16.91 | 48.76 |
| ridge | 0.222 | 17.82 | 41.28 | 18.38 | 42.68 |
| ridge_tuned | 0.222 | 17.83 | 41.28 | 18.38 | 42.68 |
- Withdrawn: the hypothesis that tree models lose on NASA because of larger early errors. Early errors are 11% to 25% of NASA for every model.
- Unverified hypothesis: tree models reduce moderate late errors but produce more extreme ones (p95 late error about 49 vs 43 for Ridge), which the exponential NASA term punishes. Only one quantile was examined.
- The tail gate (L = 20) counts moderate and extreme late errors equally and cannot see this. It is not changed here.

### Caveats
- The 5 seeds reuse the same 100 engines, so seeds are not independent samples.
- The stability measure is shared-cut noise (see D15).
- Tuned configs per fold are saved in `reports/gates/chosen_configs.json` and have not been reviewed.

### Reproduce
`uv run python scripts/run_shortlist.py` (refuses to run unless the config, `shortlist.py` and `tuning.py` are committed and clean). Outputs in `reports/gates/`.

---

## D15: Stability gate made reported-only; windowed models next; fallback rule

**Date:** 2026-11-27
**Status:** Approved. Post-hoc revision of D14, declared as such.

### Changes
1. The stability gate is removed as a pass/fail condition. The seed std of mean cost is still computed and reported.
2. The cost gate (<= 30) and the tail gate (<= 0.05 share of cuts late by more than 20 cycles) are unchanged.
3. The deferred windowed models (MLP, 1D CNN, GRU) will be run under the unchanged cost and tail gates. Their window data contract and grids will be pre-registered in D16 and committed before the run.
4. Fallback: if no model passes after the windowed run, the model with the lowest mean cost at ratio 3 (ties as in D14) is carried forward as "best available, gates not met". The README states this plainly. The test set is used once, on that model only.

### Reason for 1
Within a seed, every model is scored on the same random cuts, so the across-seed std mostly measures how hard that seed's cuts are. The D14 results show it: all models had a seed std between 4.5 and 5.1. The gate could not discriminate between models, and the 3.0 ceiling was below the protocol's noise floor. This was a design error in D14.

### Why this is not outcome-driven
No model passed D14, and none passes after this change, because the tail gate still fails every model. The revision does not change the pass set.

### Not pursued
Lowering the LightGBM quantile alpha to reduce tail share would amount to tuning toward the gate on the same validation data. If wanted, it needs its own pre-registered decision.

### Post-hoc items now on record
C2 (written after D12), the switch of primary metric to linear cost (D14), and this revision (D15).
D16: Windowed model contract and grids (FD001)
Date: 2026-12-06
Status: Pre-registered; run pending.

Applies under D15. Cost gate (mean cost <= 30) and tail gate (share of cuts with late error > 20 <= 0.05) are unchanged. The stability gate remains reported-only. The official test set is not touched.

Why windowed models
D14 tabular models failed the tail gate. Diagnostics on the saved D14 OOF predictions showed that late-tail errors are concentrated in the mid-life region, especially true capped RUL roughly 20 to 100. Tabular snapshot models can miss early degradation slope. Windowed models can use recent temporal context.

Window length
W = 30 trailing cycles.
Diagnostic basis: only 5.2% of D14 validation cuts had cycle < 30, and 13.6% had cycle < 60. A 30-cycle window captures short-to-medium degradation trend without making padding dominant.
No other window sizes are run under D16. Any other window requires a new decision.

Input contract
For each cut at cycle t, the input is the last min(W, t) rows of that engine, ordered old to new, padded on the left to W.

Features per time step:
1. The 17 contract features, transformed by a StandardScaler fitted only on the training rows used for that training stage.
2. normalized_age = cycle / age_denom.
3. padding_mask = 1 for real time steps, 0 for padded time steps.

Input tensor shape: (batch, W, C), where C = 17 + 2 = 19.
For CNN the tensor is transposed to (batch, C, W).
For GRU, padded time steps are ignored using sequence lengths. The mask channel is retained for tensor consistency.

Age denominator
For any training stage using a training frame T, age_denom is the maximum cycle in the rows used to fit the scaler.
- Inner config selection: scaler and age_denom are fitted on the inner training fit subset.
- Final outer-fold refit: scaler and age_denom are fitted on the full outer training fold.
- Final official test, if reached: scaler and age_denom are fitted on all training engines.
No validation or test statistics are used for scaling or age normalization.

Padding
Missing history is left-padded with zeros in the scaled feature space. normalized_age is zero for padded steps. padding_mask is zero for padded steps.
This is acceptable because only a small fraction of cuts require padding at W = 30, and the mask/lengths prevent models from treating padded steps as real history.

Target
Train and score on capped RUL: rul = min(raw RUL, 125).
The target is not scaled.
Predictions are clipped to [0, 125] before scoring.

Loss
Fixed pinball loss with tau = 0.35 for all windowed models.
This is a quantile-style loss chosen for continuity with lgbm_quantile_tuned and to reduce late overprediction. It is not tuned in D16.

Optimizer and training
- AdamW
- learning rate 1e-3
- weight decay 1e-4
- batch size 128
- max epochs 30
- early stopping patience 6
- deterministic torch seed 0 for each training stage
- CUDA/CPU chosen automatically

Early stopping
For each training stage, training engines are split deterministically into 80% fit engines and 20% stop engines using seed 999.
The stop engines are not used for gradient updates. One random cut per stop engine is generated with seed 999, and mean asymmetric linear cost at ratio 3 is used for early stopping.
For final outer-fold models, the best epoch count from the holdout stage is used, then the model is refit on the full outer training fold for that many epochs.

Nested config selection
Config selection is nested inside each outer fold.
For each outer training fold:
- inner 3-fold GroupKFold by engine on the outer training engines
- inner cut seeds 100, 101, 102
- each candidate config is trained on the inner training side and evaluated on the inner validation cuts
- selected config = lowest mean asymmetric linear cost at ratio 3
Then the chosen config is refit on the full outer training fold and used to predict the outer validation cuts for seeds 0-4.

Model grids
mlp_window_tuned:
- hidden (64), dropout 0.2
- hidden (128), dropout 0.3
- hidden (64, 32), dropout 0.3

cnn_window_tuned:
- channels 16, kernel 3, dropout 0.2
- channels 32, kernel 3, dropout 0.3
- channels 32, kernel 5, dropout 0.3

gru_window_tuned:
- hidden 32, layers 1, dropout 0.2
- hidden 64, layers 1, dropout 0.3
- hidden 64, layers 2, dropout 0.3

Output artifacts
- reports/windowed/oof_windowed.parquet
- reports/windowed/gate_table_windowed.csv
- reports/windowed/chosen_configs_windowed.json
- reports/windowed/combined_with_d14.csv, if the D14 OOF file exists

Rules
- No other window lengths, losses, target transforms, or feature sets are run under D16.
- The official test set remains unused.
- If no D16 model passes, D15 fallback applies. The fallback model is the lowest mean-cost model among the combined D14 + D16 OOF candidates, with ties handled as in D14.

## D16 result: windowed models (FD001 validation)
Date: 2026-12-06
Status: Run completed. Official test set not touched at that point.

The D16 pre-registered window contract was run: W = 30, 17 contract features plus normalized_age and padding mask, capped RUL target unscaled, pinball tau = 0.35, nested config selection, unchanged cost and tail gates.

Result (validation, mean over seeds 0-4)
| model | mean cost | seed std | tail share | NASA / engine | passes |
|---|---:|---:|---:|---:|---|
| mlp_window_tuned | 18.8218 | 2.0176 | 0.028 | 10.9460 | yes |
| cnn_window_tuned | 32.3986 | 4.6969 | 0.058 | 83.7879 | no |
| gru_window_tuned | 32.9098 | 3.1459 | 0.046 | 111.4417 | no |

Combined D14 + D16 outcome
Only mlp_window_tuned passed the active gates (cost <= 30, tail share <= 0.05).
Winner: mlp_window_tuned. D15 fallback was not triggered.

Notes
- The stability gate remains reported-only. MLP seed std 2.0176 was not used for pass/fail.
- CNN failed cost and tail. GRU passed tail but failed cost.
- CNN and GRU had much higher NASA per engine than MLP, indicating extreme late-error sensitivity despite more moderate tail shares.
- The five validation seeds reuse the same 100 engines, so seed std is shared-cut noise, not independent engine sampling.
- These are random-cut validation results and are not directly comparable to published official-test FD001 numbers.


## D17: Final refit and the one official FD001 test evaluation
Date: 2026-12-06
Status: Pre-registered. Run pending. Committed before the test set is read.

Carried-forward model
mlp_window_tuned, the D16 winner and the only model passing the active validation gates. No other model family is refit or tested. CNN, GRU and all D14 tabular models are not evaluated on the test set.

Why a new decision is needed
D16 produced fold-specific configs, not one deployable model. The official test needs a single model fitted on all 100 training engines. The refit rule must be fixed before the test set is read.

Final config selection
- Data: all 100 training engines of train_FD001.
- Inner 3-fold GroupKFold by engine.
- Inner cut seeds 100, 101, 102.
- Grid: the D16 MLP grid only, unchanged: hidden (64) dropout 0.2; hidden (128) dropout 0.3; hidden (64, 32) dropout 0.3.
- Selection metric: lowest mean asymmetric linear cost at ratio 3.
- Implementation: the same select_config_for_fold used in D16.

Final epoch selection
- D16 early-stopping protocol, unchanged: deterministic 80% fit / 20% stop engine split with seed 999, max epochs 30, patience 6, stop metric mean cost at ratio 3 on one random cut per stop engine (cut seed 999).
- The best epoch count from that holdout is then used to refit on all 100 training engines.
- Torch seed 0 for both stages, as in D16.

Scaling and age
StandardScaler and age_denom are fitted on all 100 training engines only, at the final refit. No test statistics are used at any point.

Unchanged window contract
W = 30 trailing cycles, 17 contract features scaled, normalized_age, padding mask, left zero padding, target capped RUL unscaled, pinball tau = 0.35, predictions clipped to [0, 125].

Test protocol
- One prediction per test engine at its last observed cycle (D6).
- Truth from data/raw/RUL_FD001.txt. Row order is taken to correspond to unit id order 1..100, per the dataset readme. The loader asserts that unit ids are exactly 1..N and that the row count matches.
- Primary truth: min(true RUL, 125) (D7 option B).
- Secondary truth, always reported: raw true RUL (D7 option A).
- Sanity check printed, not used for any decision: mean of (last observed cycle + true RUL) against the mean training lifetime.

Reported test metrics
Mean asymmetric linear cost at ratio 3; tail share at L = 20; NASA per engine (D4 convention, late divisor 10, early divisor 13); MAE; RMSE; late fraction; mean late error.
Confidence intervals: engine bootstrap, 2000 draws, seed 0, 95% percentile CI, resampling test engines with replacement. Reported for both primary and secondary truth.

Descriptive gate comparison only
The validation ceilings (cost <= 30, tail <= 0.05) are printed next to the test numbers for readability. They are validation policy values. They are not applied to the test set as a pass/fail selection, and no action is taken on them.

One-use rule
The test set is read once. scripts/run_final_test.py refuses to run if reports/final_test/test_predictions.parquet already exists, and refuses to run if any guarded file is uncommitted. There is no --allow-dirty override for this script.
After the test numbers are seen: no tuning, no config change, no gate relaxation, no second test run, no model swap. If the test result is worse than validation, it is reported as is.

Known limitation, stated up front
The final config is selected on all 100 training engines, so it may differ from the per-fold configs that produced the D16 validation estimate. The test evaluates the same procedure, not an identical fitted object. This is expected and is not a defect, but the two numbers are not a like-for-like replication.

Artifacts
- reports/final_test/final_config.json
- reports/final_test/test_predictions.parquet
- reports/final_test/test_metrics.csv

Not part of D17
Error analysis, SHAP with physical-direction checks, and the uncertainty band are Stage 4 work that follows this run and do not alter the model. C3 (make check on a fresh clone, locally and in CI) remains unverified and is tracked separately.

## D17 result: the one official FD001 test evaluation
Date: 2026-12-06
Status: Run completed. Test set spent. Lock artifact reports/final_test/test_predictions.parquet exists.

Run identity
git commit 794a5c063c7909026387719a6de5bda5feda1fb5; gates sha256 ea86dd2bde66415093dcce9e0ed7ec97c070de41f0f468e3f7b96e36a3b8ba7d; contract sha256 4a10f6035dc5437deb0f122eaf136d1029ea70b331d9a4562135f2f20068432c; torch 2.11.0+cu128, CUDA available.

Final model
mlp_window_tuned, config hidden (64, 32) dropout 0.3, selected on all 100 training engines by inner 3-fold GroupKFold, inner cut seeds 100-102, mean cost at ratio 3 (inner cost 21.3328; the other two configs scored 23.3828 and 22.0453). Epoch count from the 80/20 holdout: 3. Refit on all 100 training engines for 3 epochs. age_denom 362.0.

Test result (100 engines, one cut at last observed cycle, engine bootstrap 2000 draws seed 0, 95% percentile CI)
Primary truth min(true RUL, 125):
| metric | point | CI low | CI high |
|---|---:|---:|---:|
| cost ratio 3 | 17.4156 | 14.2292 | 20.8282 |
| tail share L=20 | 0.030 | 0.000 | 0.070 |
| NASA per engine | 3.9265 | 2.5589 | 5.5555 |
| MAE | 13.2570 | 11.2355 | 15.4356 |
| RMSE | 17.2012 | 14.4594 | 19.8650 |
| late fraction | 0.200 | 0.130 | 0.280 |
| mean late error | 10.3966 | 6.7124 | 14.3608 |

Secondary truth raw true RUL: cost 18.4856, MAE 14.3270, RMSE 19.0933, NASA per engine 5.0606. Tail share, late fraction and mean late error are unchanged from primary.

Consistency checks (all passed)
1. D6 alignment: train mean lifetime 206.31 vs test last cycle + true RUL mean 206.48.
2. Cost rebuilt from late fraction and mean late error equals the reported cost to six decimals.
3. Raw minus capped offset is exactly 1.070000 for both cost and MAE, and exactly 0 for tail share, late fraction and mean late error, as required by clipping predictions at 125.

Findings and caveats, to be carried into the README
- Cost CI upper bound 20.8282 is entirely below the 30 validation ceiling.
- Tail share passes on the point estimate only. Its CI upper bound 0.070 exceeds the 0.05 ceiling. Only 3 of 100 test engines produce the tail metric, so the estimate is fragile.
- The model is conservative by construction: 80% of test predictions are early. Mean early absolute error 13.972 (derived from MAE, late fraction and mean late error, not a separate run). 64.2% of total cost comes from early predictions and 35.8% from late ones. This follows from pinball tau 0.35, the 3:1 late penalty and early stopping at epoch 3.
- Test numbers are not comparable to the random-cut validation numbers, and capped-truth numbers are not comparable to published FD001 results. Any literature comparison must use raw truth and a cited, convention-matched source.

Rules honoured
No tuning, config change, gate relaxation, model swap or second evaluation after the test numbers were seen. The descriptive comparison to the validation ceilings triggered no action.

Known gap
The fitted weights and scaler were not saved by scripts/run_final_test.py. Serving requires a deterministic refit and an explicit reproduction check. This is handled by a separate pre-registered decision, not by re-running the evaluation.
