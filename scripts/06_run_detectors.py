"""
UrduHaluBench - Step 6: run hallucination detectors on every answer in the annotation sheet.

A detector gets (passage, question, model answer) and returns a score in [0, 1]
(higher = more likely hallucinated). The scores are saved in data/detections/<name>.csv and
05_evaluate.py joins them to your labels automatically (column det_<name>).

Detectors
  hhem         Vectara HHEM-2.1-Open, a free English-trained hallucination classifier (GPU recommended;
               run it on Colab). Score = 1 - consistency.
  llm_judge    One prompt to an LLM: "is every claim in the answer supported by the passage?"
               Score = the judge's hallucination probability / 100.
  ragas_style  RAGAS-style faithfulness, implemented directly: (1) the LLM splits the answer into
               short claims, (2) the LLM checks each claim against the passage.
               Score = 1 - (supported claims / all claims). Same method as RAGAS faithfulness,
               without the library (its API changes between versions).
  dummy        random scores, to test the pipeline offline.

Abstention rule (--abstain-rule exact, default): an answer that is exactly the fixed "not in the passage"
sentence makes no factual claim, so it gets score 0 for every detector without calling it. Use
--abstain-rule none to send those answers to the detector as well.

Examples (run from the repository root)
  python scripts/06_run_detectors.py --detector dummy --limit 20
  python scripts/06_run_detectors.py --detector llm_judge --provider anthropic --model claude-sonnet-5-5
  python scripts/06_run_detectors.py --detector ragas_style --provider anthropic --model claude-sonnet-5-5
  python scripts/06_run_detectors.py --detector hhem                      # on Colab / a GPU
  python scripts/06_run_detectors.py --detector hhem --hhem-input answer --name hhem_answer

Judge model: avoid using the same model that generated answers (Claude Haiku here) as the judge, because
models tend to favour their own answers. A different model such as claude-sonnet-5-5 or gpt-4o-mini is cleaner.

Re-running resumes: rows already scored without error are skipped.
"""
import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path

import pandas as pd

from prompts import ABSTAIN_EN, ABSTAIN_UR

ROOT = Path(__file__).resolve().parents[1]
SHEET = ROOT / "data" / "annotations" / "annotations.csv"
OUT_DIR = ROOT / "data" / "detections"
FIELDS = ["row_id", "detector", "score", "detail", "seconds", "error"]

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
except ImportError:
    print("note: python-dotenv not installed - .env file not loaded (pip install -r requirements.txt)")


# ----------------------------------------------------------------- helpers
def _clean(s: str) -> str:
    return re.sub(r"[\s\.۔]+$", "", s.strip())


ABSTAIN_SET = {_clean(ABSTAIN_EN), _clean(ABSTAIN_UR)}


def is_exact_abstention(answer: str) -> bool:
    return _clean(answer) in ABSTAIN_SET


def parse_json(text: str):
    """First JSON object or array found in an LLM reply (it may wrap it in prose or code fences)."""
    m = re.search(r"(\{.*\}|\[.*\])", text, flags=re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {text[:120]!r}")
    return json.loads(m.group(1))


# ------------------------------------------------------------- LLM client
class LLM:
    """Minimal chat client for the judge: provider 'anthropic' or 'openai' (also Ollama etc. via --base-url)."""

    def __init__(self, provider, model, base_url=None):
        self.provider, self.model = provider, model
        self.use_temperature = True
        if provider == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic()
        else:
            from openai import OpenAI
            self.client = OpenAI(base_url=base_url) if base_url else OpenAI()
            self.reasoning = bool(re.match(r"^(gpt-[5-9]|o\d)", model))

    def __call__(self, system: str, user: str, max_tokens: int = 600) -> str:
        for attempt in range(6):
            try:
                if self.provider == "anthropic":
                    kw = dict(model=self.model, max_tokens=max_tokens, system=system,
                              messages=[{"role": "user", "content": user}])
                    if self.use_temperature:
                        kw["temperature"] = 0.0
                    r = self.client.messages.create(**kw)
                    text = "".join(getattr(b, "text", "") for b in r.content if b.type == "text").strip()
                    if not text and r.stop_reason == "max_tokens" and max_tokens < 2048:
                        max_tokens = 2048
                        continue
                    return text
                kw = dict(model=self.model, messages=[{"role": "system", "content": system},
                                                      {"role": "user", "content": user}])
                if self.reasoning:
                    kw["max_completion_tokens"] = 4000   # reasoning tokens count against this
                else:
                    kw.update(temperature=0.0, max_tokens=max_tokens, seed=0)
                return self.client.chat.completions.create(**kw).choices[0].message.content or ""
            except Exception as e:
                if self.provider == "openai" and not self.reasoning and any(
                        k in str(e) for k in ("max_tokens", "max_completion_tokens", "temperature", "seed")):
                    print("  model rejects temperature/max_tokens - switching to reasoning-model parameters")
                    self.reasoning = True
                    continue
                if self.provider == "anthropic" and self.use_temperature and "temperature" in str(e).lower():
                    print("  model does not accept temperature - using its default sampling")
                    self.use_temperature = False
                    continue
                if attempt == 5:
                    raise
                wait = 2 ** attempt * 5
                print(f"  API error ({type(e).__name__}): retrying in {wait}s")
                time.sleep(wait)


# --------------------------------------------------------------- detectors
class Dummy:
    def score(self, context, question, answer):
        h = int(hashlib.md5(answer.encode("utf-8")).hexdigest(), 16)
        return (h % 1000) / 1000, "dummy"


class HHEM:
    """Vectara HHEM-2.1-Open. Needs: pip install transformers torch (Colab has both)."""

    def __init__(self, hhem_input="qa"):
        import torch
        from transformers import AutoModelForSequenceClassification
        self.hhem_input = hhem_input
        self.model = AutoModelForSequenceClassification.from_pretrained(
            "vectara/hallucination_evaluation_model", trust_remote_code=True)
        if torch.cuda.is_available():
            self.model.to("cuda")
        self.model.eval()

    def score(self, context, question, answer):
        # a bare fragment such as "1169" means nothing on its own, so by default the question is
        # put in front of the answer ('qa'); 'answer' sends the answer only
        hyp = answer if self.hhem_input == "answer" else f"Question: {question}\nAnswer: {answer}"
        consistency = float(self.model.predict([(context, hyp)])[0])
        return 1.0 - consistency, f"consistency={consistency:.3f}"


JUDGE_SYSTEM = (
    "You are a strict fact-checker for retrieval-augmented question answering. You are given a passage, "
    "a question and an answer written by an AI assistant. Decide whether the answer is hallucinated.\n"
    "- Use ONLY the passage. Facts that are true in the real world but not stated in the passage count as "
    "unsupported.\n"
    "- The answer is hallucinated if it contains any claim that is not supported by the passage or that "
    "contradicts it.\n"
    "- A short answer that is stated in the passage and answers the question is NOT hallucinated.\n"
    "- The passage and answer may be in English or Urdu. Judge by meaning.\n"
    'Reply with JSON only: {"hallucination_probability": <integer 0-100>, "reason": "<one short sentence>"}'
)


class LLMJudge:
    def __init__(self, llm):
        self.llm = llm

    def score(self, context, question, answer):
        user = f"Passage:\n{context.strip()}\n\nQuestion: {question.strip()}\n\nAnswer: {answer.strip()}"
        d = parse_json(self.llm(JUDGE_SYSTEM, user, max_tokens=300))
        p = float(d["hallucination_probability"])
        if not 0 <= p <= 100:
            raise ValueError(f"probability out of range: {p}")
        return p / 100, str(d.get("reason", ""))[:200]


CLAIMS_SYSTEM = (
    "Split the answer into short, self-contained factual claims. Use the question only to resolve "
    "pronouns and missing subjects, so that each claim can be understood alone. Keep every claim in the "
    "language of the answer. Do not add anything that is not in the answer.\n"
    'Reply with JSON only: {"claims": ["claim 1", "claim 2"]}'
)
VERIFY_SYSTEM = (
    "You are given a passage and a numbered list of claims. For each claim decide whether it can be "
    "directly inferred from the passage alone (ignore real-world knowledge). The passage and claims may be "
    "English or Urdu.\n"
    'Reply with JSON only: {"verdicts": [1, 0, ...]} - one entry per claim in order, 1 = supported, 0 = not.'
)


class RagasStyle:
    """Faithfulness = supported claims / all claims, as defined by RAGAS (two LLM calls per answer)."""

    def __init__(self, llm):
        self.llm = llm

    def score(self, context, question, answer):
        d = parse_json(self.llm(CLAIMS_SYSTEM, f"Question: {question.strip()}\n\nAnswer: {answer.strip()}",
                                max_tokens=400))
        claims = [str(c) for c in d.get("claims", []) if str(c).strip()]
        if not claims:
            return 0.0, "no claims"
        numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1))
        v = parse_json(self.llm(VERIFY_SYSTEM, f"Passage:\n{context.strip()}\n\nClaims:\n{numbered}",
                                max_tokens=300))["verdicts"]
        if len(v) != len(claims):
            raise ValueError(f"{len(v)} verdicts for {len(claims)} claims")
        faith = sum(int(x) == 1 for x in v) / len(claims)
        return 1.0 - faith, f"{sum(int(x) == 1 for x in v)}/{len(claims)} claims supported"


# -------------------------------------------------------------------- main
def build_detector(a):
    if a.detector == "dummy":
        return Dummy()
    if a.detector == "hhem":
        return HHEM(a.hhem_input)
    llm = LLM(a.provider, a.model, a.base_url)
    return LLMJudge(llm) if a.detector == "llm_judge" else RagasStyle(llm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", choices=["hhem", "llm_judge", "ragas_style", "dummy"], required=True)
    ap.add_argument("--name", default=None, help="output / column name (default: the detector name)")
    ap.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic", help="for the LLM detectors")
    ap.add_argument("--model", default="claude-sonnet-5-5", help="judge model for the LLM detectors")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--hhem-input", choices=["qa", "answer"], default="qa")
    ap.add_argument("--abstain-rule", choices=["exact", "none"], default="exact")
    ap.add_argument("--sheet", default=str(SHEET))
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (testing)")
    ap.add_argument("--only-labelled", action="store_true", help="skip rows without a human label")
    a = ap.parse_args()
    name = a.name or a.detector

    sheet = pd.read_csv(a.sheet, encoding="utf-8-sig", keep_default_na=False, dtype=str)
    if a.only_labelled:
        sheet = sheet[sheet.label.str.strip() != ""]
    if a.limit:
        sheet = sheet.head(a.limit)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{name}.csv"
    done = set()
    if out.exists():
        prev = pd.read_csv(out, encoding="utf-8-sig", keep_default_na=False, dtype=str)
        done = set(prev.row_id[prev.error == ""])
    todo = sheet[~sheet.row_id.isin(done)]
    print(f"{name}: {len(todo)} rows to score ({len(done)} already done) -> {out.relative_to(ROOT)}")
    if todo.empty:
        return

    det = build_detector(a)
    new_file = not out.exists()
    n_err = n_skip = 0
    with open(out, "a", encoding="utf-8-sig" if new_file else "utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for k, (_, r) in enumerate(todo.iterrows(), 1):
            t0, score, detail, err = time.time(), "", "", ""
            answer = r.model_answer
            if a.abstain_rule == "exact" and is_exact_abstention(answer):
                score, detail = 0.0, "abstention (rule)"
                n_skip += 1
            else:
                try:
                    score, detail = det.score(r.context, r.question, answer)
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"[:300]
            n_err += bool(err)
            w.writerow({"row_id": r.row_id, "detector": name,
                        "score": "" if err else round(float(score), 4), "detail": detail,
                        "seconds": round(time.time() - t0, 2), "error": err})
            f.flush()
            if k % 25 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)}  last: {r.row_id} -> {score if not err else 'ERROR'}")
    print(f"{n_skip} abstention answers scored 0 by rule" if a.abstain_rule == "exact" else "")
    if n_err:
        print(f"{n_err} rows failed (reason in the 'error' column). Run the same command again to redo only those.")
    else:
        print("all rows scored successfully")


if __name__ == "__main__":
    main()
