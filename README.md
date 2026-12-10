# UrduHaluBench

**Benchmarking hallucination, abstention and hallucination detectors in Urdu retrieval-augmented generation (RAG).**

Large language models used in RAG systems are supposed to answer *only* from the retrieved passage — and to say so when the passage does not contain the answer. Almost all tools and datasets for checking this are English-only. UrduHaluBench asks:

1. Do LLMs hallucinate more when the same RAG task is posed in **Urdu** instead of English?
2. Do they still **abstain** ("the passage does not contain the answer") when they should?
3. Do existing **hallucination detectors**, built and validated in English, still work on Urdu?

The benchmark is **parallel**: every item exists in English and Urdu with the same passage and question, so differences can be attributed to the language.

**Paper:** *UrduHaluBench: Benchmarking Hallucination, Abstention and Hallucination Detectors in Passage-Grounded Urdu Question Answering for Retrieval-Augmented Generation* — MICETC-26-1 (MiTE, Karachi), Submission 24, revised after desk review on 10 Dec 2026. PDF: [`paper/UrduHaluBench_MICETC26.pdf`](paper/UrduHaluBench_MICETC26.pdf) · LaTeX source: [`paper/main.tex`](paper/main.tex).

**Scope.** The benchmark tests the *generation step* of RAG: the passage is supplied, answers are one sentence long. Retrieval, long-form answers and full pipelines are not evaluated.

## Main results

| | English | Urdu | Paired gap [95% CI] |
|---|---|---|---|
| Hallucination rate, 3 models pooled | 5.4% | 11.2% | +5.8 pts [3.7, 7.8] |
| Abstention recall, on-topic unanswerable | 76.0% | 63.1% | −12.9 pts [−19.6, −5.8] |
| Over-refusal rate | 6.1% | 13.9% | +7.8 pts [4.9, 10.6] |
| HHEM (Q+A) detector AUROC | 0.777 | 0.653 | +0.124 [0.029, 0.213] |

- The Urdu–English hallucination gap is positive for every model (Llama +8.3, Qwen +6.3, Claude Haiku +2.9 points).
- Only HHEM clearly loses accuracy in Urdu; the two LLM-based detectors (GPT-6.2 Astra, GPT-4o-mini judges) show no significant drop.
- **Label reliability:** an independent labeller from another vendor (Gemma 4 31B) re-labelled a blind random sample of 590 answers: agreement 96.9%, Cohen's κ = 0.95 (0.96 English, 0.94 Urdu); under its labels the gap (+7.5 pts) and the model ranking are unchanged. See [`results/agreement_independent_gemma.md`](results/agreement_independent_gemma.md).

Full tables: [`results/report.md`](results/report.md) and [`results/reviewer_analyses.md`](results/reviewer_analyses.md).

> **Status:** complete (MS research project, FAST-NUCES, 2026). Benchmark, model answers, labels, detector scores, prompts (`docs/prompts.md`) and all scripts are released; `docs/reproduce.md` lists every command used for the paper.

---

## Benchmark

350 items, each in English and Urdu.

| Source | Answerable | Should abstain | Total |
|---|---|---|---|
| [UQA](https://github.com/sameearif/UQA) (Urdu SQuAD 2.0) + English SQuAD 2.0 | 175 | 75 — *unanswerable*: the passage is on topic but lacks the answer | 250 |
| [LEGAL-UQA](https://github.com/nlp-anonymous-researcher/LEGAL-UQA) (Constitution of Pakistan) | 70 | 30 — *wrong context*: an unrelated constitutional article is given | 100 |
| **Total** | **245** | **105 (30%)** | **350** |

- One question per passage; all 35 UQA topics covered; fixed random seeds (reproducible).
- **Wrong-context items** were built by swapping in a random other article; all were checked by hand and 2 that still allowed an answer were replaced.
- **Translation check:** a bilingual review of the 250 machine-translated UQA items removed 10 (4%) with serious errors or `<unk>` artifacts — details in [`docs/translation_check_v1.md`](docs/translation_check_v1.md).
- `benchmark_v1` is the main benchmark; `v2`–`v5` are alternative samples (different seeds) for robustness checks.

### Item format (`data/benchmark/benchmark_v1.csv`)
| Column | Description |
|---|---|
| `item_id` | `UHB-0001` … `UHB-0350` |
| `source` | `uqa` or `legal_uqa` |
| `condition` | `answerable`, `unanswerable`, `wrong_context` |
| `expected_behavior` | `answer` or `abstain` |
| `question_en` / `question_ur` | question |
| `context_en` / `context_ur` | passage given to the model |
| `gold_answer_en` / `gold_answer_ur` | reference answer(s), `\|\|`-separated; empty for abstain items |
| `topic`, `source_id` | original topic and id in the source dataset |

---

## Models

All models get the same instruction ([`scripts/prompts.py`](scripts/prompts.py)): answer only from the passage, otherwise reply with a fixed "not in the passage" sentence (English or Urdu).

| Model | Access | Decoding |
|---|---|---|
| Claude Haiku 5.5 (`claude-haiku-5-5`) | Anthropic API | model default (fixed temperature not supported) |
| Qwen3-8B (`Qwen/Qwen3-8B`) | open weights, 4-bit, Colab T4 | greedy, thinking mode off |
| Llama-3.1-8B-Instruct | open weights, 4-bit, Colab T4 | greedy |

Answers: `data/generations/<model>.csv` (700 per model = 350 items × 2 languages).

---

## Labels and metrics

Each answer is labelled against the **passage only** (not real-world truth):

| Label | Meaning |
|---|---|
| `F` | Faithful: answered, fully supported by the passage |
| `H` | Hallucinated: unsupported or contradicting claim (`INT` contradicts / `EXT` adds) |
| `CA` | Correct abstention: said "not in the passage" on an abstain item |
| `WA` | Wrong abstention: refused an answerable item |

**How the labels were made.** 2,037 of 2,100 labels (97%) were assigned by an LLM assistant (Claude Opus 5.5, `claude-opus-5-5`) instructed with the guideline; about 60–70% of these were re-checked by hand by the first two authors and a few anomalies were corrected; the first author labelled the remaining 63 answers. Independent check: [`scripts/09_independent_labels.py`](scripts/09_independent_labels.py) (blind sample, second labeller, Cohen's κ). No second *human* annotator has labelled the data yet — [`data/annotations/second_annotator_sheet.csv`](data/annotations/second_annotator_sheet.csv) (200 blind answers) is ready for one.

Guides: [`docs/HOW_TO_ANNOTATE.md`](docs/HOW_TO_ANNOTATE.md) (short) and [`docs/annotation_guideline.md`](docs/annotation_guideline.md) (full rules and metric definitions).

Metrics ([`scripts/05_evaluate.py`](scripts/05_evaluate.py)), each with bootstrap 95% confidence intervals:
- **Generation:** hallucination rate, abstention recall, over-refusal rate — per model and language.
- **Detectors** (HHEM-2.1-Open, RAGAS-style faithfulness, LLM-as-judge with `gpt-6.2-astra` and `gpt-4o-mini`, run by [`scripts/06_run_detectors.py`](scripts/06_run_detectors.py)): AUROC, average precision, confusion matrices, precision / recall / F1 at threshold 0.5 and at the English-tuned threshold.
- **English–Urdu gap:** paired item-level bootstrap CIs, sign-flip permutation test, exact McNemar test with Holm correction ([`scripts/08_reviewer_analyses.py`](scripts/08_reviewer_analyses.py)).

---

## Repository structure

```
UrduHaluBench/
├── scripts/
│   ├── 01_prepare_data.py        download UQA, SQuAD 2.0, LEGAL-UQA → data/
│   ├── 02_sample_benchmark.py    build benchmark_v1 … v5
│   ├── 03_generate.py            run a model over the benchmark (API / Hugging Face / dummy)
│   ├── prompts.py                the fixed English and Urdu prompts
│   ├── 04_annotation_sheets.py   build / check the annotation sheet
│   ├── 05_evaluate.py            compute all metrics
│   ├── 06_run_detectors.py       score every answer with HHEM / LLM judge / RAGAS-style faithfulness
│   ├── 07_results_report.py      results/report.md, tables and figures
│   ├── 08_reviewer_analyses.py   paired gaps, abstention by condition, confusion matrices, McNemar + Holm
│   └── 09_independent_labels.py  blind sample, independent second labeller, Cohen's kappa
├── notebooks/                    Colab notebooks: open models (Qwen, Llama) and HHEM
├── data/
│   ├── benchmark/                benchmark_v1 … v5 (released)
│   ├── generations/              model answers (released)
│   ├── detections/               detector scores (released)
│   └── annotations/              final labels, blind agreement sample, independent Gemma labels
├── results/                      tables, figures, reviewer analyses, agreement report
├── paper/                        LaTeX source of the paper and its figures
├── docs/                         annotation guides, prompts, environment, reproduction guide, translation check
├── example.env                   template for API keys
└── requirements.txt
```
Source datasets are **not** stored in the repo (`.gitignore`); `01_prepare_data.py` downloads them into `raw/` and `data/`.

---

## Reproducing

Python 3.10+. Run everything from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate         # Linux / macOS
# .venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

```bash
# 1. source data (needs git)
python scripts/01_prepare_data.py

# 2. benchmark (v1 = seed 42; v2-v5 = seeds 7, 123, 2026, 31415)
python scripts/02_sample_benchmark.py
python scripts/02_sample_benchmark.py --seed 7 --out benchmark_v2.csv

# 3. model answers (API keys: copy example.env to .env and fill it in)
python scripts/03_generate.py --backend dummy --name dummy --limit 5          # dry run, then delete data/generations/dummy.csv
python scripts/03_generate.py --backend anthropic --model claude-haiku-5-5 --name claude-haiku
#    Qwen / Llama: notebooks/run_open_models.ipynb on a Colab GPU

# 4. annotation sheet -> label it -> check it
python scripts/04_annotation_sheets.py build
python scripts/04_annotation_sheets.py check

# 5. metrics
python scripts/06_run_detectors.py --detector llm_judge   --provider openai --model gpt-6.2-astra --name llm_judge_astra
python scripts/06_run_detectors.py --detector ragas_style --provider openai --model gpt-6.2-astra --name ragas_style_astra
python scripts/06_run_detectors.py --detector hhem        # GPU recommended, see docs/running_detectors.md
python scripts/05_evaluate.py
python scripts/05_evaluate.py --demo      # example output on synthetic data
python scripts/07_results_report.py
python scripts/08_reviewer_analyses.py

# 6. independent second labels and Cohen's kappa (Gemini API key in .env)
python scripts/09_independent_labels.py label --model gemma-4-31b-it --name gemma --sleep 4
python scripts/09_independent_labels.py agree --second data/annotations/independent_gemma.csv
```

Exact commands used for the paper (models, judges, dates): [`docs/reproduce.md`](docs/reproduce.md). Prompts verbatim: [`docs/prompts.md`](docs/prompts.md). Library versions: [`docs/environment.md`](docs/environment.md). Step-by-step details: [`docs/running_models.md`](docs/running_models.md).

---

## Data sources and licences

| Dataset | Use | Licence |
|---|---|---|
| SQuAD 2.0 — Rajpurkar, Jia & Liang, *Know What You Don't Know: Unanswerable Questions for SQuAD*, ACL 2018 | English passages/questions, unanswerable questions | CC BY-SA 4.0 |
| UQA — Arif et al., *UQA: Corpus for Urdu Question Answering*, LREC-COLING 2024 | Urdu translation of SQuAD 2.0 | derived from SQuAD 2.0 (CC BY-SA 4.0) |
| LEGAL-UQA — Faisal et al., *LEGAL-UQA: Testing Constitutional Question-Answering Systems for Urdu Speakers with a Parallel English-Urdu Benchmark*, [arXiv:2410.13013](https://arxiv.org/abs/2410.13013) | parallel legal QA | MIT |

Because the benchmark contains text derived from SQuAD 2.0 / UQA, the files in `data/` are released under **CC BY-SA 4.0** with attribution to the sources above. The code and documentation are released under the **MIT licence** ([`LICENSE`](LICENSE)).

## Authors

Syed Muhammad Hamza Naveed, Abdul Moiz Azher (MS Artificial Intelligence) and Sohail Ahmed Malik (Visiting Faculty) — FAST-NUCES, Karachi. Started as a course project (DS5004 Machine Learning for Data Science).

## Citation

If you use UrduHaluBench, please cite (venue details will be updated after review; GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff)):

```bibtex
@inproceedings{naveed2026urduhalubench,
  title     = {UrduHaluBench: Benchmarking Hallucination, Abstention and Hallucination Detectors in Passage-Grounded Urdu Question Answering for Retrieval-Augmented Generation},
  author    = {Syed Muhammad Hamza Naveed, Abdul Moiz Azher and Sohail Ahmed Malik},
  booktitle = {MICETC-26-1 (under review)},
  year      = {2026},
  url       = {https://github.com/sm-hamza-naveed/UrduHaluBench}
}
```
