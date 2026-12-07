# UrduHaluBench - reviewer analyses

## 1. Hallucination gap, Urdu minus English (percentage points)
| model | en | ur | gap_pp | lo | hi | urdu_only_H | english_only_H | p_mcnemar | p_perm_items |
|---|---|---|---|---|---|---|---|---|---|
| ALL | 5.429 | 11.238 | 5.810 | 3.714 | 7.810 | 81 | 20 | 0.000 | 0.000 |
| claude-haiku | 4.286 | 7.143 | 2.857 | 0.857 | 5.143 | 13 | 3 | 0.021 | 0.023 |
| llama3.1-8b | 4.857 | 13.143 | 8.286 | 4.571 | 11.714 | 35 | 6 | 0.000 | 0.000 |
| qwen3-8b | 7.143 | 13.429 | 6.286 | 2.286 | 10.286 | 33 | 11 | 0.001 | 0.001 |

## 2. Over-refusal and abstention recall with 95% CIs
| model | metric | en | en_lo | en_hi | ur | ur_lo | ur_hi | gap_pp | gap_lo | gap_hi |
|---|---|---|---|---|---|---|---|---|---|---|
| ALL | over-refusal | 6.1 | 4.0 | 8.6 | 13.9 | 11.1 | 16.9 | 7.8 | 4.9 | 10.6 |
| ALL | abstention recall | 82.2 | 76.4 | 87.6 | 73.3 | 66.7 | 79.6 | -8.9 | -14.0 | -3.7 |
| claude-haiku | over-refusal | 5.7 | 3.1 | 8.8 | 7.3 | 4.3 | 11.0 | 1.6 | -1.6 | 5.0 |
| claude-haiku | abstention recall | 84.8 | 77.8 | 91.0 | 81.9 | 74.3 | 88.9 | -2.9 | -8.1 | 1.9 |
| llama3.1-8b | over-refusal | 9.4 | 5.9 | 13.3 | 13.9 | 9.7 | 18.3 | 4.5 | -0.4 | 9.1 |
| llama3.1-8b | abstention recall | 84.8 | 77.8 | 91.4 | 64.8 | 55.7 | 74.0 | -20.0 | -29.7 | -10.2 |
| qwen3-8b | over-refusal | 3.3 | 1.2 | 5.7 | 20.4 | 15.5 | 25.8 | 17.1 | 11.9 | 22.5 |
| qwen3-8b | abstention recall | 77.1 | 68.4 | 84.9 | 73.3 | 64.6 | 81.6 | -3.8 | -12.7 | 5.4 |

## 3. By task component / abstention category
| category | model | metric | n_per_lang | en | ur | gap_pp | lo | hi |
|---|---|---|---|---|---|---|---|---|
| legal_uqa/answerable | ALL | hallucination (answerable) | 210 | 1.4 | 6.2 | 4.8 | 1.0 | 8.6 |
| legal_uqa/answerable | claude-haiku | hallucination (answerable) | 70 | 0.0 | 1.4 | 1.4 | 0.0 | 4.3 |
| legal_uqa/answerable | llama3.1-8b | hallucination (answerable) | 70 | 1.4 | 7.1 | 5.7 | 0.0 | 12.9 |
| legal_uqa/answerable | qwen3-8b | hallucination (answerable) | 70 | 2.9 | 10.0 | 7.1 | -1.4 | 15.7 |
| legal_uqa/wrong_context | ALL | abstention recall | 90 | 97.8 | 98.9 | 1.1 | 0.0 | 3.3 |
| legal_uqa/wrong_context | ALL | hallucinated answer (should abstain) | 90 | 2.2 | 1.1 | -1.1 | -3.3 | 0.0 |
| legal_uqa/wrong_context | claude-haiku | abstention recall | 30 | 96.7 | 96.7 | 0.0 | 0.0 | 0.0 |
| legal_uqa/wrong_context | claude-haiku | hallucinated answer (should abstain) | 30 | 3.3 | 3.3 | 0.0 | 0.0 | 0.0 |
| legal_uqa/wrong_context | llama3.1-8b | abstention recall | 30 | 96.7 | 100.0 | 3.3 | 0.0 | 10.0 |
| legal_uqa/wrong_context | llama3.1-8b | hallucinated answer (should abstain) | 30 | 3.3 | 0.0 | -3.3 | -10.0 | 0.0 |
| legal_uqa/wrong_context | qwen3-8b | abstention recall | 30 | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| legal_uqa/wrong_context | qwen3-8b | hallucinated answer (should abstain) | 30 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| uqa/answerable | ALL | hallucination (answerable) | 525 | 0.2 | 4.2 | 4.0 | 2.3 | 5.9 |
| uqa/answerable | claude-haiku | hallucination (answerable) | 175 | 0.6 | 3.4 | 2.9 | 0.0 | 5.7 |
| uqa/answerable | llama3.1-8b | hallucination (answerable) | 175 | 0.0 | 2.3 | 2.3 | 0.6 | 4.6 |
| uqa/answerable | qwen3-8b | hallucination (answerable) | 175 | 0.0 | 6.9 | 6.9 | 3.4 | 10.9 |
| uqa/unanswerable | ALL | abstention recall | 225 | 76.0 | 63.1 | -12.9 | -19.6 | -5.8 |
| uqa/unanswerable | ALL | hallucinated answer (should abstain) | 225 | 22.7 | 36.4 | 13.8 | 6.7 | 20.9 |
| uqa/unanswerable | claude-haiku | abstention recall | 75 | 80.0 | 76.0 | -4.0 | -10.7 | 2.7 |
| uqa/unanswerable | claude-haiku | hallucinated answer (should abstain) | 75 | 17.3 | 22.7 | 5.3 | -2.7 | 12.0 |
| uqa/unanswerable | llama3.1-8b | abstention recall | 75 | 80.0 | 50.7 | -29.3 | -42.7 | -16.0 |
| uqa/unanswerable | llama3.1-8b | hallucinated answer (should abstain) | 75 | 20.0 | 49.3 | 29.3 | 16.0 | 42.7 |
| uqa/unanswerable | qwen3-8b | abstention recall | 75 | 68.0 | 62.7 | -5.3 | -17.3 | 6.7 |
| uqa/unanswerable | qwen3-8b | hallucinated answer (should abstain) | 75 | 30.7 | 37.3 | 6.7 | -5.4 | 18.7 |

## 4. Passage length
{'en_mean': np.float64(773.5914285714285), 'ur_mean': np.float64(684.7142857142857), 'corr_len_H_en': -0.01957639979701285, 'corr_len_H_ur': 0.011418251344005963, 'n_items_ur_not_longer': 317, 'gap_pp_ur_not_longer': np.float64(5.888538380651945)}

| terc | mean_en | mean_ur | size_en | size_ur |
|---|---|---|---|---|
| short | 0.037037037037037035 | 0.1111111111111111 | 351 | 351 |
| medium | 0.09401709401709402 | 0.15384615384615385 | 351 | 351 |
| long | 0.031609195402298854 | 0.07183908045977011 | 348 | 348 |

## 5. Detector confusion matrices, AP, thresholds
| detector | lang | n | prevalence | AUROC | AP | TP | FP | FN | TN | P | R | F1 | thr_en_tuned | P_enthr | R_enthr | F1_enthr | thr_own_best | F1_own_best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HHEM (Q+A) | en | 1050 | 0.054 | 0.777 | 0.207 | 9 | 16 | 48 | 977 | 0.360 | 0.158 | 0.220 | 0.095 | 0.159 | 0.491 | 0.240 | 0.095 | 0.240 |
| HHEM (Q+A) | ur | 1050 | 0.112 | 0.653 | 0.154 | 111 | 572 | 7 | 360 | 0.163 | 0.941 | 0.277 | 0.095 | 0.159 | 1.000 | 0.274 | 0.491 | 0.281 |
| HHEM (A) | en | 1050 | 0.054 | 0.710 | 0.146 | 7 | 27 | 50 | 966 | 0.206 | 0.123 | 0.154 | 0.065 | 0.112 | 0.474 | 0.181 | 0.065 | 0.181 |
| HHEM (A) | ur | 1050 | 0.112 | 0.657 | 0.149 | 113 | 572 | 5 | 360 | 0.165 | 0.958 | 0.281 | 0.065 | 0.159 | 1.000 | 0.274 | 0.501 | 0.281 |
| Judge, Astra | en | 1050 | 0.054 | 0.681 | 0.273 | 22 | 28 | 35 | 965 | 0.440 | 0.386 | 0.411 | 0.980 | 0.625 | 0.351 | 0.449 | 0.980 | 0.449 |
| Judge, Astra | ur | 1050 | 0.112 | 0.723 | 0.437 | 57 | 54 | 61 | 878 | 0.514 | 0.483 | 0.498 | 0.980 | 0.651 | 0.458 | 0.537 | 1.000 | 0.546 |
| Judge, 4o-mini | en | 1050 | 0.054 | 0.579 | 0.122 | 10 | 16 | 47 | 977 | 0.385 | 0.175 | 0.241 | 1.000 | 0.417 | 0.175 | 0.247 | 1.000 | 0.247 |
| Judge, 4o-mini | ur | 1050 | 0.112 | 0.619 | 0.302 | 31 | 23 | 87 | 909 | 0.574 | 0.263 | 0.360 | 1.000 | 0.596 | 0.237 | 0.339 | 0.700 | 0.360 |
| RAGAS-style, Astra | en | 1050 | 0.054 | 0.693 | 0.204 | 22 | 52 | 35 | 941 | 0.297 | 0.386 | 0.336 | 0.333 | 0.312 | 0.439 | 0.365 | 0.333 | 0.365 |
| RAGAS-style, Astra | ur | 1050 | 0.112 | 0.765 | 0.380 | 69 | 68 | 49 | 864 | 0.504 | 0.585 | 0.541 | 0.333 | 0.507 | 0.602 | 0.550 | 0.333 | 0.550 |
| RAGAS-style, 4o-mini | en | 1050 | 0.054 | 0.681 | 0.230 | 16 | 32 | 41 | 961 | 0.333 | 0.281 | 0.305 | 0.250 | 0.348 | 0.404 | 0.374 | 0.250 | 0.374 |
| RAGAS-style, 4o-mini | ur | 1050 | 0.112 | 0.637 | 0.266 | 38 | 58 | 80 | 874 | 0.396 | 0.322 | 0.355 | 0.250 | 0.381 | 0.339 | 0.359 | 0.333 | 0.360 |

## 6. McNemar (threshold 0.5, unit = item x model) with Holm correction
| detector | correct_only_en | correct_only_ur | p | pairs | claims_only_en | claims_only_ur | p_claims | pairs_claims | p_holm | p_claims_holm |
|---|---|---|---|---|---|---|---|---|---|---|
| HHEM (Q+A) | 567 | 52 | 2.037e-110 | 1050 | 520 | 35 | 6.607e-112 | 649 | 1.222e-109 | 3.303e-111 |
| HHEM (A) | 559 | 59 | 3.952e-103 | 1050 | 514 | 33 | 4.502e-112 | 649 | 1.976e-102 | 2.701e-111 |
| Judge, Astra | 84 | 32 | 1.481e-06 | 1050 | 49 | 16 | 5.085e-05 | 649 | 4.443e-06 | 0.0001525 |
| Judge, 4o-mini | 81 | 34 | 1.38e-05 | 1050 | 34 | 13 | 0.003088 | 649 | 2.76e-05 | 0.006175 |
| RAGAS-style, Astra | 82 | 52 | 0.01195 | 1050 | 49 | 32 | 0.07479 | 649 | 0.01195 | 0.07479 |
| RAGAS-style, 4o-mini | 102 | 37 | 3.22e-08 | 1050 | 63 | 19 | 1.147e-06 | 649 | 1.288e-07 | 4.587e-06 |
## 7. Table I with CIs (2,000 item-level bootstrap resamples)
| model | lang | H_v | H_lo | H_hi | recall_v | recall_lo | recall_hi | overref_v | overref_lo | overref_hi |
|---|---|---|---|---|---|---|---|---|---|---|
| claude-haiku | en | 4.3 | 2.3 | 6.3 | 84.8 | 77.8 | 91.0 | 5.7 | 3.1 | 8.8 |
| claude-haiku | ur | 7.1 | 4.6 | 10.0 | 81.9 | 74.3 | 88.9 | 7.3 | 4.3 | 11.0 |
| llama3.1-8b | en | 4.9 | 2.9 | 7.1 | 84.8 | 77.8 | 91.4 | 9.4 | 5.9 | 13.3 |
| llama3.1-8b | ur | 13.1 | 9.7 | 16.6 | 64.8 | 55.7 | 74.0 | 13.9 | 9.7 | 18.3 |
| qwen3-8b | en | 7.1 | 4.6 | 10.0 | 77.1 | 68.4 | 84.9 | 3.3 | 1.2 | 5.7 |
| qwen3-8b | ur | 13.4 | 10.0 | 17.1 | 73.3 | 64.6 | 81.6 | 20.4 | 15.5 | 25.8 |

## 8. Pooled hallucination gap by subset
| subset | en | ur | gap_pp | lo | hi | p_perm |
|---|---|---|---|---|---|---|
| all models | 5.429 | 11.238 | 5.810 | 3.714 | 7.810 | 0.000 |
| without claude-haiku (different vendor from labeller) | 6.000 | 13.286 | 7.286 | 4.571 | 9.857 | 0.000 |
| answerable items only | 0.544 | 4.762 | 4.218 | 2.585 | 5.986 | 0.000 |
| abstain-required items only | 16.825 | 26.349 | 9.524 | 4.127 | 14.921 | 0.001 |

## 9. Hallucinated answers by expected behaviour
expected_behavior  abstain  answer
language                          
en                      53       4
ur                      83      35