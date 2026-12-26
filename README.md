# E000091 — Extrapolation outside the training range: Wav-KAN, log-domain network and MLP on closed-form formulas

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000091 |
| Techniques | wavelet KAN, log-domain product units, MLP, extrapolation split, independent tuning draws, equivalence testing (TOST) |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered thresholds and a counting rule (at least 5 of 6) fixed before the first tuning run, applied unchanged: the claim that a structure matching the formula extrapolates is not supported, and the result is not borderline (1 of 6, with the Wav-KAN 3.8 to 10.5 times worse than the MLP at Holm p < 0.0001); Clean separation of interpolation and extrapolation with selection blind to the extrapolation region: all three arms interpolate to nRMSE 0.002 to 0.015 but differ by a factor up to 46 outside the training range, so interpolation quality does not predict extrapolation; The expectation written before the run was graded openly: right on the Wav-KAN (worse than the MLP on all three additive formulas), wrong on the log-domain network (worse than the MLP on mul1, inconclusive on mul2); 270 final runs, none diverged, 10 seeds each on a new sample / − Nine noise-free formulas on a positive domain written by the author who wrote the hypothesis, extrapolation tested only in the upper 30% of every input range; other regions, noise or negative inputs could change the order; Three small architectures (about 4 480 parameters), full-batch training and a tuning that selects on interpolation validation error only, so a configuration chosen to extrapolate could differ; the log-domain and Wav-KAN arms have more tuned structure than the MLP; Ratios of large errors are sensitive to single seeds (ranges such as 0.05 to 0.42 for the log-domain network on mul1); medians and ranges are reported, and the log-domain network results have wide intervals on 2 of the 3 multiplicative formulas |
| Potential benefits | Warns against choosing a structured network (wavelet or product-unit) for use outside the training range because it interpolates best, and shows that a local-basis network can fail worse than predicting the mean there |
| Processing time | 01:53:50 |
| Conclusion | H1 is not supported: only 1 of the 6 pre-registered comparisons meets its threshold (rule: at least 5 of 6 for supported). The log-domain network against the MLP on the multiplicative formulas gives extrapolation nRMSE ratios 3.82 on mul1 (95% CI [2.22, 6.59], Holm p = 0.0002, the MLP is better), 1.61 on mul2 (CI [0.81, 3.20], Holm p = 0.16, inconclusive) and 0.473 on mul3 (CI [0.30, 0.74], Holm p = 0.0058, the log-domain network is better and below the 0.5 threshold); the Wav-KAN against the MLP on the three additive formulas gives 3.80, 10.5 and 8.87 (Holm p < 0.0001 each, the MLP is better, thresholds of 1.0 not met). The expectation written before the run was half right: the Wav-KAN extrapolates far worse than the MLP, as expected (median extrapolation nRMSE 2.86, 3.81 and 2.86 on the additive formulas, worse than predicting the mean, against 0.32 to 0.80 for the MLP), but the log-domain network did not extrapolate well on multiplicative formulas (median 0.139, 0.398 and 0.101; the MLP 0.044, 0.197, 0.209) although its interpolation error is lowest or close to lowest. Exploratory (uncorrected): the log-domain network has a lower extrapolation error than the MLP on add1 (ratio 0.40), add2 (0.69), mix1 (0.54), and a higher one on add3 (7.43); against the Wav-KAN it is 0.03 to 0.84 times as large on all nine formulas. 0 of 270 final runs diverged. Caveat: nine noise-free positive-domain formulas written by the author, extrapolation to the upper 30% of each range only, three small architectures. |
| Concluded on | 2026-12-25 |
| Fields that may benefit | scientific machine learning, symbolic regression |
| Relevance at conclusion | 2.68 |
| Relevance at last commit | 2.68 |
| DOI (Zenodo) | [10.5281/zenodo.25644042](https://doi.org/10.5281/zenodo.25644042) (all versions); v1.0.0: [10.5281/zenodo.25644043](https://doi.org/10.5281/zenodo.25644043) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000091](https://huggingface.co/datasets/Vigomba/experimentsAI-E000091) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-25 · ERS at conclusion: 2.68 · ERS at last commit: 2.68 · Total processing time: 01:53:50 (sum of all run durations in `logs/runs.jsonl`, smoke tests included; about 1 h 55 min wall) · New experiment (queue of 2026-12-25) · Plan pre-registered by commit `e09edb5` (pushed to `origin/exp/E000091` before the first tuning run).

## 1. Intention and hypothesis

E000027-r2 showed that formula structure predicts which network interpolates best: a wavelet KAN on additive formulas, a log-domain (product-unit) network on multiplicative ones. Interpolation is where a flexible MLP does well. The claim behind product units and arithmetic units is that a structure that matches the formula also **extrapolates** [1, 2], and a dense network does not. This experiment keeps the nine noise-free formulas, the three arms and the full protocol of E000027-r2 and changes only the evaluation region: training and validation inputs lie in the lower 70% of every input range, and the extrapolation test set has every input in the upper 30%, a region never seen in training.

- **Arms (3, as in E000027-r2):** `mlp` (2 hidden layers of 64, SiLU; baseline), `wav` (Wav-KAN of matched parameter count), `logmul` (64 log-domain units, then Dense+SiLU). Same code and parameter counts.
- **Primary metric:** extrapolation nRMSE (RMSE over the standard deviation of the training target); the interpolation test nRMSE (a fresh draw from the training region) is also recorded. Each final seed uses a newly generated sample (data seed 100 + seed).
- **Confirmatory family (6 comparisons, one Holm; two-sided Welch on log nRMSE, TOST margin ±10% on the ratio):** `logmul` / `mlp` on the three multiplicative formulas (mul1, mul2, mul3) and `wav` / `mlp` on the three additive formulas (add1, add2, add3).
- **Rule:** Holm-significant and |ln ratio| ≥ ln 1.10 → difference (the lower error wins); TOST significant → equivalent; otherwise inconclusive.
- **H1 (thresholds fixed now):** the structured network is better by at least the stated factor: `logmul` / `mlp` ≤ 0.5 on each multiplicative formula, `wav` / `mlp` ≤ 1.0 on each additive formula (a difference in favour of the structured network). The number of the six comparisons that meet their threshold is reported (descriptive); the overall claim is "supported" if at least 5 of 6 do, "partly supported" if 3 or 4, "not supported" otherwise (rule fixed now). **H0:** ratios equivalent within ±10% or in favour of the MLP.
- **Exploratory (no correction):** the three mixed formulas, `wav` / `logmul` and the remaining pairs, interpolation nRMSE, and the ratio extrapolation / interpolation error per arm.
- **Divergence is an outcome:** a run with a non-finite validation, test or extrapolation error is "diverged" and scored 10.0, counted per arm and task.
- **Expectation written before the run:** `logmul` extrapolates a product exactly in the exponent form, so ratios well below 0.5 on mul1-mul3; the Wav-KAN uses localized wavelets, which return to zero outside their support, so I expect it to extrapolate **worse** than the MLP on the additive formulas (ratio above 1), i.e. the additive threshold is likely not met. Stated as an expectation, not a result.
- **Literature (two real searches, 2026-12-25; the second, on KAN extrapolation, was run after the results):** NALU [1] and NAU/NMU [2] show that dense networks extrapolate poorly on arithmetic and structured units extrapolate; KAN [3] reports accuracy and interpretability. I found no benchmark comparing a KAN with a product-unit network on out-of-range closed-form formulas.

## 2. Methodology

### 2.1 Data
Nine formulas of E000027-r2 (`src/data.py`), inputs in [0.5, 2.0] scaled to [-1, 1] by the full range. Train 5 000 and validation 1 000 samples and the interpolation test 5 000 samples in the lower 70% of each range (scaled values below 0.4); the extrapolation test 5 000 samples with all inputs in the upper 30%. Targets standardized with training statistics. Tuning uses one dataset (data seed 777); final seeds 0-9 use data seed 100 + seed.

### 2.2 Models, training, tuning
As E000027-r2: full-batch AdamW, 1 500 steps, cosine schedule, fp32; 12 random-search trials per (task, arm) with **independent** draws (sampler seed 20261291), each with 3 tuning seeds, scored by the mean **interpolation validation** nRMSE (selection never sees the extrapolation region); lr log-U[1e-3, 3e-2], weight decay log-U[1e-6, 1e-2], init multiplier log-U[0.1, 3]. Final: seeds 0-9, best configuration per (task, arm). The arms have 4 478-4 487 parameters. The Wav-KAN and the log-domain network have more tuned structure than the MLP (stated).

### 2.3 Statistics
Per formula and pair: Welch two-sided on log extrapolation nRMSE, geometric ratio with 95% CI, Cohen's d on the logs, Holm over the 6 confirmatory comparisons, TOST margin ±ln 1.10.

### 2.4 Reproduce
```bash
cd experiments/E000091-extrapolation-formulas
uv sync --frozen && bash scripts/reproduce.sh
```
No download.

### 2.5 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan. 0 of 270 final runs and 0 of 324 tuning trials diverged.

### 3.1 Extrapolation and interpolation error (median over 10 seeds [min, max]; interpolation nRMSE in brackets)

| Task | structure | mlp | wav | logmul |
|---|---|---|---|---|
| add1 | additive | 0.803 [0.56, 0.97] (0.00514) | 2.86 [2.5, 3.2] (0.00212) | 0.265 [0.15, 0.63] (0.00465) |
| add2 | additive | 0.35 [0.28, 0.54] (0.00359) | 3.81 [3.3, 4.2] (0.00198) | 0.24 [0.19, 0.33] (0.00901) |
| add3 | additive | 0.317 [0.16, 0.58] (0.0123) | 2.86 [2.4, 3.7] (0.00489) | 2.34 [1.6, 3.9] (0.0102) |
| mul1 | multiplicative | 0.0444 [0.018, 0.06] (0.0105) | 1.83 [0.85, 2.8] (0.00831) | 0.139 [0.05, 0.42] (0.00484) |
| mul2 | multiplicative | 0.197 [0.073, 0.36] (0.00526) | 2.56 [1.9, 3.3] (0.00621) | 0.398 [0.057, 0.75] (0.00309) |
| mul3 | multiplicative | 0.209 [0.11, 0.46] (0.0146) | 2.08 [1.3, 3.7] (0.0138) | 0.101 [0.05, 0.31] (0.0047) |
| mix1 | mixed | 0.243 [0.19, 0.25] (0.00253) | 4.49 [4.1, 5.2] (0.00389) | 0.107 [0.073, 0.35] (0.00246) |
| mix2 | mixed | 0.292 [0.17, 0.35] (0.00299) | 5.19 [4.1, 5.7] (0.00357) | 0.234 [0.061, 0.5] (0.00454) |
| mix3 | mixed | 0.0368 [0.015, 0.084] (0.00701) | 0.924 [0.67, 1.5] (0.012) | 0.055 [0.023, 0.15] (0.00458) |

### 3.2 Confirmatory comparisons (structured / MLP; ratio below 1 = the structured network extrapolates better)

Confirmatory extrapolation nRMSE ratio structured / mlp (geometric; < 1 = structured better; Holm over 6; TOST margin ±10%)

| Formula | pair | ratio (95% CI) | Cohen's d | p (Holm) | p (TOST) | verdict | pre-registered threshold (ratio <=) met |
|---|---|---|---|---|---|---|---|
| mul1 (multiplicative) | logmul_vs_mlp | 3.82 [2.22, 6.59] | +2.33 | 0.0002 | 0.9999 | mlp better | 0.5: no |
| mul2 (multiplicative) | logmul_vs_mlp | 1.61 [0.813, 3.2] | +0.67 | 0.1569 | 0.8744 | inconclusive | 0.5: no |
| mul3 (multiplicative) | logmul_vs_mlp | 0.473 [0.301, 0.743] | -1.57 | 0.0058 | 0.9963 | structured better | 0.5: yes |
| add1 (additive) | wav_vs_mlp | 3.8 [3.26, 4.44] | +8.45 | 0.0000 | 1.0000 | mlp better | 1.0: no |
| add2 (additive) | wav_vs_mlp | 10.5 [8.98, 12.3] | +14.82 | 0.0000 | 1.0000 | mlp better | 1.0: no |
| add3 (additive) | wav_vs_mlp | 8.87 [6.53, 12.1] | +6.97 | 0.0000 | 1.0000 | mlp better | 1.0: no |

**Reading by the pre-registered rule:** 1 of the 6 comparisons meets its threshold (mul3, 0.473 against 0.5). The claim is **not supported** (at least 5 of 6 were needed). Against the expectation written before the run: the Wav-KAN extrapolates far worse than the MLP on all three additive formulas (as expected); the log-domain network was expected to be well below 0.5 on mul1 to mul3 and is worse than the MLP on mul1, inconclusive on mul2, and better only on mul3.

### 3.3 Exploratory comparisons (uncorrected)

Exploratory extrapolation nRMSE ratio, all other arm / formula pairs

| Formula | pair | ratio (95% CI) | Cohen's d | p (raw) |
|---|---|---|---|---|
| add1 (additive) | logmul_vs_mlp | 0.396 [0.278, 0.563] | -2.55 | 0.0001 |
| add1 (additive) | logmul_vs_wav | 0.104 [0.0743, 0.146] | -6.71 | 0.0000 |
| add2 (additive) | logmul_vs_mlp | 0.693 [0.576, 0.834] | -1.87 | 0.0006 |
| add2 (additive) | logmul_vs_wav | 0.066 [0.0578, 0.0753] | -20.08 | 0.0000 |
| add3 (additive) | logmul_vs_mlp | 7.43 [5.26, 10.5] | +5.51 | 0.0000 |
| add3 (additive) | logmul_vs_wav | 0.837 [0.665, 1.05] | -0.74 | 0.1200 |
| mul1 (multiplicative) | wav_vs_mlp | 46.1 [31.4, 67.6] | +9.47 | 0.0000 |
| mul1 (multiplicative) | logmul_vs_wav | 0.083 [0.0501, 0.137] | -4.76 | 0.0000 |
| mul2 (multiplicative) | wav_vs_mlp | 14.4 [10.1, 20.7] | +7.29 | 0.0000 |
| mul2 (multiplicative) | logmul_vs_wav | 0.112 [0.059, 0.212] | -3.43 | 0.0000 |
| mul3 (multiplicative) | wav_vs_mlp | 9.88 [7.25, 13.5] | +7.02 | 0.0000 |
| mul3 (multiplicative) | logmul_vs_wav | 0.0479 [0.0315, 0.0729] | -7.00 | 0.0000 |
| mix1 (mixed) | logmul_vs_mlp | 0.541 [0.374, 0.782] | -1.67 | 0.0041 |
| mix1 (mixed) | wav_vs_mlp | 19.7 [18.1, 21.6] | +31.79 | 0.0000 |
| mix1 (mixed) | logmul_vs_wav | 0.0274 [0.019, 0.0396] | -9.85 | 0.0000 |
| mix2 (mixed) | logmul_vs_mlp | 0.739 [0.45, 1.21] | -0.60 | 0.2073 |
| mix2 (mixed) | wav_vs_mlp | 19.1 [15.7, 23.2] | +14.74 | 0.0000 |
| mix2 (mixed) | logmul_vs_wav | 0.0386 [0.0239, 0.0625] | -6.80 | 0.0000 |
| mix3 (mixed) | logmul_vs_mlp | 1.55 [0.87, 2.74] | +0.71 | 0.1283 |
| mix3 (mixed) | wav_vs_mlp | 25.5 [15.7, 41.5] | +6.54 | 0.0000 |
| mix3 (mixed) | logmul_vs_wav | 0.0606 [0.04, 0.0918] | -6.57 | 0.0000 |


#### Exploratory and unexpected findings
- All three arms interpolate well (median nRMSE 0.002 to 0.015) and extrapolate with errors from 0.037 (MLP on mix3) to 5.19 (Wav-KAN on mix2): interpolation error does not rank the arms by extrapolation error (the Wav-KAN has the lowest interpolation error on add1, add2 and mix... and the highest extrapolation error on all nine formulas).
- Wav-KAN median extrapolation error is above 1 (worse than predicting the training mean) on 8 of 9 formulas (0.92 on mix3).
- The log-domain network is better than the MLP on 4 of 9 formulas by the uncorrected test (add1, add2, mul3, mix1) and worse on 2 (add3, mul1); on add3 (a sum of univariate functions where the log-domain input transform is badly matched) its error is 7.4 times the MLP's.
- The spread of the log-domain network's extrapolation errors is large (mul1 0.05 to 0.42, mul2 0.057 to 0.75): single seeds can move the ratios.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary the initialization and the data: a new sample of the formula and a new random train/validation/interpolation-test split for every seed; the extrapolation region is the same fixed 30% slice of each range for every seed, so intervals do not cover other choices of that slice.
- **Tuning.** 12 trials per (task, arm), independent draws, 3 tuning seeds, scored on interpolation validation error; selection is blind to extrapolation, so a configuration that interpolates best may extrapolate worse; this is the realistic situation and is stated. Winners at a range edge are reported.
- **Formula design.** The formulas were written by the author who wrote the hypothesis, positive-domain and noise-free, which favours the log-domain network; extrapolation is shown for one slice (the upper 30%), not for lower extrapolation or larger distances.
- **Metric scale.** nRMSE uses the training-target standard deviation; extrapolation error can exceed 1, and ratios of large errors are sensitive to single seeds (reported with medians and ranges).
- **Multiple comparisons.** Holm over the 6 confirmatory comparisons; everything else exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Scope.** Nine synthetic formulas, three small architectures, full-batch training, no noise, no real data.
- **Results-time caveats.** The second literature search was run after the results (it did not change the analysis); the log-domain network results have wide intervals on mul2; the formulas are noise-free and positive, so the tuned structured networks may behave differently with noise.

### 3.5 Findings registered
- **F-161 (negative):** the structured-extrapolation claim is not supported (1 of 6); log-domain / MLP ratios 3.82, 1.61, 0.473 on mul1 to mul3.
- **F-162 (negative):** the Wav-KAN extrapolates 3.80, 10.5 and 8.87 times worse than the MLP on the additive formulas (Holm p < 0.0001), with error above predicting the mean.
- **F-163 (positive):** exploratory: the log-domain network beats the MLP on add1, add2 and mix1 and the Wav-KAN on all nine; interpolation error does not predict extrapolation error.

## 4. Paper draft

**Abstract.** Structured networks (product units, arithmetic units) are said to extrapolate where dense networks do not, and wavelet KANs are used for physics-style regression. We trained an MLP, a Wav-KAN and a log-domain (product-unit) network of about 4 480 parameters on nine closed-form formulas with inputs in the lower 70% of each range and tested extrapolation on inputs in the upper 30% (10 seeds, newly generated samples, 12 independent tuning trials of 3 tuning seeds per arm and formula, selection by interpolation error only). The pre-registered claim that the structured network beats the MLP by a stated factor held in only 1 of 6 comparisons. The Wav-KAN extrapolated 3.8 to 10.5 times worse than the MLP on the additive formulas (Holm p < 0.0001), with error above that of predicting the mean, and the log-domain network was worse on mul1 (ratio 3.82), inconclusive on mul2 and better only on mul3 (0.47). Interpolation error did not predict extrapolation error. Scope is nine noise-free formulas and three small models.

**Discussion.** The structured networks that win in interpolation on the formulas of E000027-r2 do not carry that advantage outside the training range here: the Wav-KAN, whose wavelets are localized, extrapolates worst on every formula, and the log-domain network, which can represent a product exactly, is better than the MLP on only one of three multiplicative formulas. A product unit that matches a formula does not extrapolate unless training finds the exact exponents, and tuning that selects on interpolation error cannot tell which configuration will. The finding is limited to nine noise-free formulas, three small models and one extrapolation region.

**Conclusion.** Matching a network's structure to a formula did not make it extrapolate: 1 of 6 pre-registered comparisons met its threshold, the Wav-KAN was 3.8 to 10.5 times worse than the MLP on additive formulas, and interpolation error did not predict extrapolation error.

## 5. Relevance score

Both dates: 2026-12-25. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; the searches found structured-unit extrapolation and mixed KAN reports but no three-way benchmark on out-of-range closed-form formulas, with the models and formulas of E000027-r2, scored 2.5; E: anchor 5 is |d| >= 1.2, p < 0.001, 10 seeds, 2+ datasets; the Wav-KAN against MLP effects (d +8.5 to +14.8, Holm p < 0.0001) over 3 formulas with 10 seeds meet it, but the log-domain comparisons are mixed and all data are synthetic, scored 4.0; A: "gain only in a narrow toy setting" = 1 and "10% gain on a standard benchmark" = 3, a practical warning with no model gain, scored 1.5; C: "active topic" = 3 and "niche" = 1, scored 2.5). Hand computation: 0.25·2.5 + 0.25·4.0 + 0.15·3.0 + 0.10·1.25 + 0.15·1.5 + 0.10·2.5 = 0.625 + 1.000 + 0.450 + 0.125 + 0.225 + 0.250 = 2.675. ERS = **2.68** (rounded half-up; N 2.5, E 4.0, R 3.0, T 1.25, A 1.5, C 2.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.5 | The two 2026-12-25 searches (snippet-level) found NALU and NAU/NMU on extrapolating arithmetic with structured units, KAN papers with mixed reports on extrapolation (a spline KAN worse than an MLP outside its grid in one small project, better in an energy-modelling paper) and a rational ANOVA preprint on spline bases outside their support, and no benchmark of a wavelet KAN against a product-unit network and an MLP on out-of-range closed-form formulas: known models on a new evaluation region of the formulas of E000027-r2. |
| E evidence | 4.0 | 10 seeds per cell, each on a new sample, 9 formulas, 12 independent tuning trials of 3 seeds per arm; the Wav-KAN against MLP ratios are 3.80, 10.5 and 8.87 (Cohen's d +8.5 to +14.8, Holm p < 0.0001) and the log-domain network is worse on mul1 (3.82, Holm p = 0.0002), but all formulas are synthetic and noise-free, written by the author, and the log-domain results have wide intervals on 2 of 3 formulas. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first tuning run (commit e09edb5); one-command script; no download (synthetic data); 01:53:50 of summed run time (about 1 h 55 min wall); no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory comparison of three small network types on nine synthetic formulas; no application. |
| A applicability | 1.5 | Practical gain: a usable warning for scientific regression, since a wavelet KAN that interpolates to 0.002 to 0.005 nRMSE can be 3.8 to 10.5 times worse than a plain MLP outside the training range and worse than predicting the mean, and the log-domain network is not safe either; no model improvement. |
| C timeliness | 2.5 | Extrapolation of scientific and symbolic regression models, and the KAN versus MLP debate, are active topics (many 2026 papers in the searches), though not central. |

Search queries: "extrapolation outside training range neural arithmetic logic units product units Kolmogorov-Arnold networks closed-form formulas comparison MLP"; "KAN B-spline wavelet basis extrapolation outside training range fails localized basis functions compared to MLP".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-25: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000041 | 2.5 | 2.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |
| E000042 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 3.5 | 2.20 |
| E000052 | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |
| E000057 | 2.0 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.60 |
| E000061 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.25 |
| **E000091 (this)** | 2.5 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.68 |

- WARN: R: sentence identical to E000041: "no clean-clone run and no third-party reproduction...."  [+2 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Trask et al. (2018), Neural Arithmetic Logic Units (NALU).
2. Madsen and Johansen (2020), Neural Arithmetic Units (NAU/NMU).
3. Liu et al. (2024), KAN: Kolmogorov-Arnold Networks.
4. Rational ANOVA Networks (arXiv:2602.04006), found in the 2026-12-25 search.
5. E000027-r2 (this repository), parent.
