# Reproducing the paper

Run every command from the repository root. Put API keys in `.env` (copy `example.env`). Versions: `docs/environment.md`. Prompts: `docs/prompts.md`.

## 1. Benchmark
```
python scripts/01_prepare_data.py
python scripts/02_sample_benchmark.py                 # seed 42 -> data/benchmark/benchmark_v1.csv (the paper's benchmark)
```
The translation check of the UQA items is documented in `docs/translation_check_v1.md`.

## 2. Answers (12 November 2026)
```
python scripts/03_generate.py --backend anthropic --model claude-haiku-5-5 --name claude-haiku
# on Colab, T4 GPU (notebooks/run_open_models.ipynb):
python scripts/03_generate.py --backend hf --model Qwen/Qwen3-8B --name qwen3-8b
python scripts/03_generate.py --backend hf --model meta-llama/Llama-3.1-8B-Instruct --name llama3.1-8b
```
Settings (in `scripts/03_generate.py`): max 128 new tokens; open models 4-bit NF4, greedy, Qwen thinking off; Claude Haiku at its default sampling (it rejected a fixed temperature).

## 3. Labels
`data/annotations/annotations.csv` (final labels; guideline `docs/annotation_guideline.md`). Sheet built with `python scripts/04_annotation_sheets.py build`, checked with `... check`.

## 4. Detectors (4 December 2026)
```
# Colab, GPU (notebooks/run_hhem_colab.ipynb)
python scripts/06_run_detectors.py --detector hhem
python scripts/06_run_detectors.py --detector hhem --hhem-input answer --name hhem_answer
# local, OpenAI key
python scripts/06_run_detectors.py --detector llm_judge   --provider openai --model gpt-6.2-astra --name llm_judge_astra
python scripts/06_run_detectors.py --detector ragas_style --provider openai --model gpt-6.2-astra --name ragas_style_astra
python scripts/06_run_detectors.py --detector llm_judge   --provider openai --model gpt-4o-mini   --name llm_judge_gpt_4omini
python scripts/06_run_detectors.py --detector ragas_style --provider openai --model gpt-4o-mini   --name ragas_style_gpt_4omini
```
Threshold 0.5; answers equal to the fixed abstention sentence get score 0 (`--abstain-rule exact`, default).

## 5. Tables and figures
```
python scripts/05_evaluate.py
python scripts/07_results_report.py        # results/report.md, table1-3, AUROC with CIs
python scripts/08_reviewer_analyses.py     # paired gaps, abstention by condition, confusion matrices, McNemar + Holm
```

## 6. Independent second labels and Cohen's kappa
```
python scripts/09_independent_labels.py sample --frac 0.5       # blind random half -> data/annotations/agreement_sample.csv
python scripts/09_independent_labels.py label --model gemma-4-31b-it --name gemma --sleep 4   # Gemini API, 9-10 Dec 2026
python scripts/09_independent_labels.py agree --second data/annotations/independent_gemma.csv
```
The paper reports the 590 answers labelled by the submission deadline (`results/agreement_independent_gemma.md`). A human second annotator can fill `data/annotations/second_annotator_sheet.csv` (200 blind answers) and run `agree` on it.
