# Agreement: final labels vs `independent_gemma.csv`

Answers compared: 590 (of 2100).

| subset | n | raw agreement | kappa, 4 labels [95% CI] | kappa, H vs not-H [95% CI] |
|---|---|---|---|---|
| all | 590 | 0.969 | 0.948 [0.925, 0.971] | 0.839 [0.760, 0.909] |
| language=en | 296 | 0.980 | 0.961 [0.929, 0.988] | 0.856 [0.706, 0.964] |
| language=ur | 294 | 0.959 | 0.937 [0.901, 0.968] | 0.827 [0.720, 0.911] |
| model=claude-haiku | 200 | 0.970 | 0.944 [0.896, 0.983] | 0.815 [0.640, 0.960] |
| model=llama3.1-8b | 192 | 0.964 | 0.940 [0.897, 0.976] | 0.824 [0.686, 0.936] |
| model=qwen3-8b | 198 | 0.975 | 0.959 [0.919, 0.991] | 0.870 [0.740, 0.969] |

## Confusion matrix (rows = final label, columns = second label)

| | CA | F | H | WA |
|---|---|---|---|---|
| CA | 138 | 0 | 4 | 0 |
| F | 0 | 337 | 9 | 1 |
| H | 0 | 2 | 50 | 1 |
| WA | 0 | 0 | 1 | 47 |

## Hallucination rate on the compared answers (%)

| model | EN final | UR final | gap final | EN second | UR second | gap second |
|---|---|---|---|---|---|---|
| claude-haiku | 5.9 | 6.1 | +0.1 | 6.9 | 10.1 | +3.2 |
| llama3.1-8b | 4.1 | 17.0 | +12.9 | 6.1 | 20.2 | +14.1 |
| qwen3-8b | 6.2 | 14.9 | +8.7 | 8.2 | 13.9 | +5.6 |
| ALL | 5.4 | 12.6 | +7.2 | 7.1 | 14.6 | +7.5 |
