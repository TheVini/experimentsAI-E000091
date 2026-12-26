Extrapolation nRMSE (median over 10 seeds [min, max]); interpolation nRMSE in brackets; diverged runs in parentheses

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

Confirmatory: extrapolation nRMSE ratio structured / mlp (geometric; < 1 = structured better; Holm over 6; TOST margin ±10%)

| Formula | pair | ratio (95% CI) | Cohen's d | p (Holm) | p (TOST) | verdict | pre-registered threshold (ratio <=) met |
|---|---|---|---|---|---|---|---|
| mul1 (multiplicative) | logmul_vs_mlp | 3.82 [2.22, 6.59] | +2.33 | 0.0002 | 0.9999 | mlp better | 0.5: no |
| mul2 (multiplicative) | logmul_vs_mlp | 1.61 [0.813, 3.2] | +0.67 | 0.1569 | 0.8744 | inconclusive | 0.5: no |
| mul3 (multiplicative) | logmul_vs_mlp | 0.473 [0.301, 0.743] | -1.57 | 0.0058 | 0.9963 | structured better | 0.5: yes |
| add1 (additive) | wav_vs_mlp | 3.8 [3.26, 4.44] | +8.45 | 0.0000 | 1.0000 | mlp better | 1.0: no |
| add2 (additive) | wav_vs_mlp | 10.5 [8.98, 12.3] | +14.82 | 0.0000 | 1.0000 | mlp better | 1.0: no |
| add3 (additive) | wav_vs_mlp | 8.87 [6.53, 12.1] | +6.97 | 0.0000 | 1.0000 | mlp better | 1.0: no |

Exploratory (uncorrected): extrapolation nRMSE ratio, all other arm / formula pairs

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
