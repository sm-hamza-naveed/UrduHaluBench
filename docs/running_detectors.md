# Running the hallucination detectors (step 6)

Each detector scores every answer in `data/annotations/annotations.csv` from 0 (supported) to 1 (hallucinated)
and saves `data/detections/<name>.csv`. `scripts/05_evaluate.py` joins the scores to your labels by `row_id`.
Detectors do **not** read your labels, so you can run them before or after labelling.

| Detector | Needs | Cost / time |
|---|---|---|
| `llm_judge` | `ANTHROPIC_API_KEY` (or OpenAI) in `.env` | ~2,100 calls, a few dollars with Sonnet |
| `ragas_style` | same | ~2 calls per answer, about twice the judge |
| `hhem` | `pip install transformers torch`; GPU recommended | free; ~10 min on a Colab T4 |

## Order
1. Dry run (no model, no internet): `python scripts/06_run_detectors.py --detector dummy --limit 20`
   Delete or ignore `data/detections/dummy.csv` afterwards (it is git-ignored and skipped by the evaluation).
2. Try 30 rows of a real detector first: `... --detector llm_judge --limit 30`, read `detail` in the output file.
3. Full run: same command without `--limit`. Interrupted or failed rows are redone by running it again.

## Choices to report in the paper
- **Abstention rule.** Answers that are exactly "The passage does not contain the answer." (or the Urdu sentence)
  make no factual claim and get score 0 without calling the detector (`--abstain-rule exact`, default).
  `--abstain-rule none` sends them to the detector too (HHEM will then flag most of them as hallucinated).
- **Judge model.** Do not judge with the model that wrote the answers (Claude Haiku here). Use a different one
  (`claude-sonnet-5-5`, `gpt-4o-mini`) and name it in the paper. The paper used `gpt-6.2-astra` and `gpt-4o-mini`
  (OpenAI); exact commands in `docs/reproduce.md`. The prompts are in the script and identical for English and Urdu.
- **HHEM input.** Default `--hhem-input qa` sends "Question: ... Answer: ..." as the hypothesis, because a bare answer such
  as "1169" carries no meaning. `--hhem-input answer --name hhem_answer` gives the answer-only variant; report both if you like.
- **RAGAS-style.** This is RAGAS's faithfulness method (split the answer into claims, check each against the passage)
  written directly, not the `ragas` library, whose API changes between versions. Say "RAGAS-style" in the paper.
- **Threshold.** P/R/F1 use 0.5 (`05_evaluate.py --threshold`); AUROC needs no threshold.

## HHEM on Colab
In a Colab GPU notebook: `!pip install -q transformers torch pandas`, clone the repo, then
`!python scripts/06_run_detectors.py --detector hhem`. Download `data/detections/hhem.csv` and put it in the same
folder in your repo. HHEM is trained on English, so its Urdu scores are the interesting result.
