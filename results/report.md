# UrduHaluBench - results

Answers evaluated: **2100** of 2100 rows (350 items x 2 languages x 3 models). Detector threshold: 0.5. Intervals are 95% item-level bootstrap (1000 resamples).

> **Label caveat:** 2037 of 2100 labels (97%) were set by an AI first pass (about 60-70% of these re-checked by hand). An independent LLM labeller from another vendor re-labelled a blind random sample; agreement and Cohen's kappa are in `agreement_independent_gemma.md` (scripts/09_independent_labels.py). No second human annotator has labelled the data; report this as a limitation.

## Key findings (generated from the tables below)

- **claude-haiku**: hallucination 4.3% (en) vs 7.1% (ur); abstention recall 84.8% vs 81.9%. The hallucination intervals overlap, so the difference is not clear-cut.
- **llama3.1-8b**: hallucination 4.9% (en) vs 13.1% (ur); abstention recall 84.8% vs 64.8%. The hallucination intervals do not overlap.
- **qwen3-8b**: hallucination 7.1% (en) vs 13.4% (ur); abstention recall 77.1% vs 73.3%. The hallucination intervals overlap, so the difference is not clear-cut.
- Best detector by AUROC in English: **hhem** (0.777).
- Best detector by AUROC in Urdu: **ragas_style_astra** (0.765).
- **hhem** is **worse in Urdu** (the gap interval is above 0): AUROC gap +0.124 [0.029, 0.213].
- **hhem_answer** shows no clear English-Urdu difference (the gap interval includes 0): AUROC gap +0.052 [-0.033, 0.142].
- **llm_judge_astra** shows no clear English-Urdu difference (the gap interval includes 0): AUROC gap -0.042 [-0.114, 0.029].
- **llm_judge_gpt_4omini** shows no clear English-Urdu difference (the gap interval includes 0): AUROC gap -0.039 [-0.112, 0.032].
- **ragas_style_astra** shows no clear English-Urdu difference (the gap interval includes 0): AUROC gap -0.073 [-0.155, 0.012].
- **ragas_style_gpt_4omini** shows no clear English-Urdu difference (the gap interval includes 0): AUROC gap +0.045 [-0.033, 0.125].

## Table 1 - Generation: hallucination and abstention

Hallucination rate = H / all answers. Abstention recall = correct abstentions / items that should be abstained on. Over-refusal = wrong abstentions / items that should be answered.

| model | language | answers | hallucination rate | abstention recall | over-refusal rate |
|---|---|---|---|---|---|
| claude-haiku | English | 350 | 4.3% [2.3, 6.6] | 84.8% [77.1, 91.3] | 5.7% [3.0, 8.7] |
| claude-haiku | Urdu | 350 | 7.1% [4.6, 9.7] | 81.9% [74.0, 89.0] | 7.3% [4.2, 10.8] |
| llama3.1-8b | English | 350 | 4.9% [2.9, 7.1] | 84.8% [77.2, 91.4] | 9.4% [5.8, 13.1] |
| llama3.1-8b | Urdu | 350 | 13.1% [9.4, 16.6] | 64.8% [55.2, 73.8] | 13.9% [9.6, 18.6] |
| qwen3-8b | English | 350 | 7.1% [4.6, 10.3] | 77.1% [68.7, 85.3] | 3.3% [1.2, 5.7] |
| qwen3-8b | Urdu | 350 | 13.4% [9.7, 17.4] | 73.3% [65.0, 81.7] | 20.4% [15.3, 25.3] |

## Table 2 - Label counts

F faithful, H hallucinated (INT = contradicts or distorts the passage, EXT = adds what is not in the passage), CA correct abstention, WA wrong abstention.

| model | language | F | H | CA | WA | H: INT | H: EXT | H: untyped |
|---|---|---|---|---|---|---|---|---|
| claude-haiku | English | 232 | 15 | 89 | 14 | 1 | 14 | 0 |
| claude-haiku | Urdu | 221 | 25 | 86 | 18 | 6 | 19 | 0 |
| llama3.1-8b | English | 221 | 17 | 89 | 23 | 1 | 16 | 0 |
| llama3.1-8b | Urdu | 202 | 46 | 68 | 34 | 8 | 38 | 0 |
| qwen3-8b | English | 236 | 25 | 81 | 8 | 1 | 24 | 0 |
| qwen3-8b | Urdu | 176 | 47 | 77 | 50 | 18 | 29 | 0 |

## Table 3 - Detectors (English vs Urdu)

Positive class = hallucinated. AUROC needs no threshold (0.5 = chance); F1, precision and recall use the threshold. **Use AUROC to compare languages**: F1 rises with the share of hallucinations, which differs between English and Urdu. Gap = AUROC(en) - AUROC(ur); a positive gap means the detector is worse in Urdu. McNemar tests whether the two languages are right on different items at the threshold.

| detector | rows scored | AUROC en | F1 en | precision en | recall en | AUROC ur | F1 ur | precision ur | recall ur | AUROC gap (en-ur) | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hhem | 2100 | 0.777 [0.704, 0.844] | 0.220 [0.071, 0.354] | 0.360 | 0.158 | 0.653 [0.598, 0.705] | 0.277 [0.224, 0.329] | 0.163 | 0.941 | +0.124 [0.029, 0.213] | 0.0000 |
| hhem_answer | 2100 | 0.710 [0.637, 0.777] | 0.154 [0.047, 0.259] | 0.206 | 0.123 | 0.657 [0.606, 0.703] | 0.281 [0.224, 0.332] | 0.165 | 0.958 | +0.052 [-0.033, 0.142] | 0.0000 |
| llm_judge_astra | 2100 | 0.681 [0.611, 0.758] | 0.411 [0.286, 0.542] | 0.440 | 0.386 | 0.723 [0.671, 0.777] | 0.498 [0.402, 0.581] | 0.514 | 0.483 | -0.042 [-0.114, 0.029] | 0.0000 |
| llm_judge_gpt_4omini | 2100 | 0.579 [0.529, 0.645] | 0.241 [0.103, 0.374] | 0.385 | 0.175 | 0.619 [0.575, 0.666] | 0.360 [0.243, 0.466] | 0.574 | 0.263 | -0.039 [-0.112, 0.032] | 0.0000 |
| ragas_style_astra | 2100 | 0.693 [0.622, 0.773] | 0.336 [0.225, 0.446] | 0.297 | 0.386 | 0.765 [0.715, 0.818] | 0.541 [0.449, 0.625] | 0.504 | 0.585 | -0.073 [-0.155, 0.012] | 0.0120 |
| ragas_style_gpt_4omini | 2100 | 0.681 [0.607, 0.764] | 0.305 [0.170, 0.437] | 0.333 | 0.281 | 0.637 [0.589, 0.689] | 0.355 [0.260, 0.440] | 0.396 | 0.322 | +0.045 [-0.033, 0.125] | 0.0000 |

## Figures

![Hallucination rate](fig_generation.png)

![Detector AUROC](fig_detectors.png)
