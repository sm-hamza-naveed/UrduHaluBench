"""
UrduHaluBench - Step 9: independent second labels and agreement (Cohen's kappa).

The final labels (data/annotations/annotations.csv) were produced mostly by an LLM assistant
(Claude Opus 5.5). This script gets a SECOND, independent set of labels for a random sample of
answers and measures how well the two agree.

Sub-commands
  sample   draw a random sample of answers (stratified by model x language) and write a BLIND sheet:
           model name and existing label are removed.
             python scripts/09_independent_labels.py sample --frac 0.5            # 1,050 answers, for an LLM labeller
             python scripts/09_independent_labels.py sample --n 200 --out data/annotations/second_annotator_sheet.csv
                                                                                    # smaller sheet for a human
  label    let an LLM from a DIFFERENT vendor label the blind sample with the annotation guideline.
             pip install google-genai          # once
             # put GEMINI_API_KEY=... in .env (Google AI Studio -> Get API key)
             python scripts/09_independent_labels.py models                      # list the Gemini model IDs your key can use
             python scripts/09_independent_labels.py label --limit 5              # quick test (default model gemini-3.8-flash)
             python scripts/09_independent_labels.py label                        # all 1,050 sampled answers
           Re-running resumes; rows already labelled are skipped.
  agree    compare a second label set with the final labels: Cohen's kappa (4 labels and H / not-H),
           per language and per model, confusion matrix, and whether the Urdu-English hallucination gap
           and the model ranking still hold under the second labels.
             python scripts/09_independent_labels.py agree --second data/annotations/independent_gemini.csv
             python scripts/09_independent_labels.py agree --second data/annotations/second_annotator_sheet.csv
           A human sheet must have its `label` column filled (F / H / CA / WA).

Run from the repository root.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotations" / "annotations.csv"
SAMPLE = ROOT / "data" / "annotations" / "agreement_sample.csv"
GUIDE = ROOT / "docs" / "annotation_guideline.md"
LABELS = ["F", "H", "CA", "WA"]
BLIND_COLS = ["row_id", "item_id", "language", "condition", "expected_behavior", "question", "context",
              "gold_answer", "model_answer"]
SEED = 2026


# ------------------------------------------------------------------ sample
def cmd_sample(a):
    ann = pd.read_csv(ANN, keep_default_na=False)
    rng = np.random.default_rng(a.seed)
    if a.n:
        frac = a.n / len(ann)
    else:
        frac = a.frac
    parts = []
    for _, g in ann.groupby(["model_name", "language"]):
        k = int(round(len(g) * frac))
        parts.append(g.sample(k, random_state=int(rng.integers(1e9))))
    s = pd.concat(parts).sample(frac=1, random_state=a.seed)     # shuffle: models and languages mixed
    s = s[BLIND_COLS].copy()
    s["label"] = ""
    s["halluc_type"] = ""
    s["notes"] = ""
    out = Path(a.out) if a.out else SAMPLE
    out.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{len(s)} answers -> {out}  (model names and existing labels hidden)")


# ------------------------------------------------------------------ label with an LLM
def guideline_prompt():
    g = GUIDE.read_text(encoding="utf-8")
    # keep sections 1-4 (what to judge, labels, rules, examples); drop procedure / metrics sections
    g = g.split("## 5.")[0]
    g = g.replace("the model name and ", "")
    return (
        "You are an annotator for a research benchmark. Label one model answer by following this guideline "
        "exactly. You do not know which model wrote the answer.\n\n" + g +
        "\n\nReply with JSON only: "
        '{"label": "F" | "H" | "CA" | "WA", "halluc_type": "INT" | "EXT" | "", "reason": "<one short sentence>"}'
    )


def row_prompt(r):
    return (f"expected_behavior: {r.expected_behavior}\n"
            f"Passage:\n{str(r.context).strip()}\n\n"
            f"Question: {str(r.question).strip()}\n"
            f"Gold answer: {str(r.gold_answer).strip() or '(none - the item should be abstained on)'}\n\n"
            f"Model answer: {str(r.model_answer).strip()}")


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {text[:200]}")
    return json.loads(m.group(0))


def make_llm(provider, model):
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    if provider == "gemini":
        from google import genai
        from google.genai import types
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise SystemExit("GEMINI_API_KEY not found - add it to the .env file in the repository root")
        client = genai.Client(api_key=key)

        def call(system, user):
            r = client.models.generate_content(
                model=model, contents=user,
                config=types.GenerateContentConfig(system_instruction=system, temperature=0,
                                                   response_mime_type="application/json"))
            return r.text
        return call
    if provider == "openai":
        from openai import OpenAI
        client = OpenAI()

        def call(system, user):
            r = client.chat.completions.create(model=model, messages=[
                {"role": "system", "content": system}, {"role": "user", "content": user}])
            return r.choices[0].message.content
        return call
    raise SystemExit(f"unknown provider {provider}")


def cmd_label(a):
    if not SAMPLE.exists():
        raise SystemExit("run `sample` first")
    s = pd.read_csv(SAMPLE, keep_default_na=False)
    out = ROOT / "data" / "annotations" / f"independent_{a.name}.csv"
    done = pd.read_csv(out, keep_default_na=False) if out.exists() else pd.DataFrame(
        columns=["row_id", "label", "halluc_type", "reason", "model", "error"])
    ok = set(done.loc[done.error == "", "row_id"])
    todo = s[~s.row_id.isin(ok)]
    if a.limit:
        todo = todo.head(a.limit)
    llm = make_llm(a.provider, a.model)
    system = guideline_prompt()
    rows = [r for r in done.to_dict("records") if r["row_id"] in ok]
    print(f"{len(todo)} to label with {a.provider}:{a.model}")
    try:
        _label_loop(a, todo, llm, system, rows, out)
    except KeyboardInterrupt:
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
        raise SystemExit(f"\nstopped - {len(rows)} labels saved to {out}; run the same command to continue")
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"saved {out}  ({(res.error != '').sum()} errors)")


def _label_loop(a, todo, llm, system, rows, out):
    for i, r in enumerate(todo.itertuples(), 1):
        rec = {"row_id": r.row_id, "label": "", "halluc_type": "", "reason": "", "model": a.model, "error": ""}
        for attempt in range(4):
            try:
                d = parse_json(llm(system, row_prompt(r)))
                lab = str(d.get("label", "")).strip().upper()
                if lab not in LABELS:
                    raise ValueError(f"bad label {lab!r}")
                rec.update(label=lab, halluc_type=str(d.get("halluc_type", "")).strip().upper() if lab == "H" else "",
                           reason=str(d.get("reason", ""))[:200], error="")
                break
            except Exception as e:  # noqa: BLE001 - retry any API / parse error
                rec["error"] = str(e)[:200]
                msg = str(e)
                if ("PerDay" in msg or "per_day" in msg.lower() or "requests_per_day" in msg.lower()) and "429" in msg:
                    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
                    raise SystemExit("\nDAILY free quota of this model is used up. Progress is saved; run the same command "
                                     "again after the quota resets (midnight Pacific = 1 pm Pakistan), or use another model "
                                     "with a new --name.\nFull error: " + msg[:600])
                rate = any(k in msg for k in ("429", "RESOURCE_EXHAUSTED", "quota", "rate"))
                wait = 30 * (attempt + 1) if rate else 2 * (attempt + 1)
                print(f"  {r.row_id}: {str(e)[:300]} - retrying in {wait}s")
                time.sleep(wait)
        rows.append(rec)
        if i % a.save_every == 0 or i == len(todo):
            pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
            print(f"  {i}/{len(todo)}")
        time.sleep(a.sleep)


def cmd_models(a):
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    from google import genai
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    for m in client.models.list():
        acts = getattr(m, "supported_actions", None) or []
        if not acts or "generateContent" in acts:
            print(m.name.replace("models/", ""))


# ------------------------------------------------------------------ agreement
def kappa(x, y, cats):
    x, y = list(x), list(y)
    n = len(x)
    if n == 0:
        return float("nan")
    po = sum(i == j for i, j in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def boot_kappa(x, y, cats, nb=1000, seed=7):
    rng = np.random.default_rng(seed)
    x, y = np.array(x), np.array(y)
    ks = []
    for _ in range(nb):
        i = rng.integers(0, len(x), len(x))
        ks.append(kappa(x[i], y[i], cats))
    return np.nanpercentile(ks, [2.5, 97.5])


def md_table(t):
    cols = [str(c) for c in t.columns]
    rows = ["| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    rows += ["| " + str(i) + " | " + " | ".join(str(v) for v in r) + " |" for i, r in zip(t.index, t.values)]
    return "\n".join(rows)


def cmd_agree(a):
    ann = pd.read_csv(ANN, keep_default_na=False)
    sec = pd.read_csv(a.second, keep_default_na=False)
    if "error" in sec:
        sec = sec[sec.error == ""]
    sec = sec[sec.label.str.strip() != ""][["row_id", "label"]].rename(columns={"label": "label2"})
    sec["label2"] = sec.label2.str.strip().str.upper()
    d = ann.merge(sec, on="row_id")
    d["H1"], d["H2"] = (d.label == "H").astype(int), (d.label2 == "H").astype(int)
    L = [f"# Agreement: final labels vs `{Path(a.second).name}`", "",
         f"Answers compared: {len(d)} (of {len(ann)}).", ""]

    def line(name, g):
        k4 = kappa(g.label, g.label2, LABELS)
        kb = kappa(g.H1, g.H2, [0, 1])
        lo4, hi4 = boot_kappa(g.label.values, g.label2.values, LABELS)
        lob, hib = boot_kappa(g.H1.values, g.H2.values, [0, 1])
        return (f"| {name} | {len(g)} | {(g.label == g.label2).mean():.3f} | {k4:.3f} [{lo4:.3f}, {hi4:.3f}] | "
                f"{kb:.3f} [{lob:.3f}, {hib:.3f}] |")
    L += ["| subset | n | raw agreement | kappa, 4 labels [95% CI] | kappa, H vs not-H [95% CI] |",
          "|---|---|---|---|---|", line("all", d)]
    for lang, g in d.groupby("language"):
        L.append(line(f"language={lang}", g))
    for m, g in d.groupby("model_name"):
        L.append(line(f"model={m}", g))
    L += ["", "## Confusion matrix (rows = final label, columns = second label)", "",
          md_table(pd.crosstab(d.label, d.label2)), ""]

    # does the language gap / model ranking hold under the second labels?
    L += ["## Hallucination rate on the compared answers (%)", "",
          "| model | EN final | UR final | gap final | EN second | UR second | gap second |", "|---|---|---|---|---|---|---|"]
    for m, g in list(d.groupby("model_name")) + [("ALL", d)]:
        r = {}
        for col in ["H1", "H2"]:
            e, u = g[g.language == "en"][col].mean() * 100, g[g.language == "ur"][col].mean() * 100
            r[col] = (e, u, u - e)
        L.append(f"| {m} | {r['H1'][0]:.1f} | {r['H1'][1]:.1f} | {r['H1'][2]:+.1f} | "
                 f"{r['H2'][0]:.1f} | {r['H2'][1]:.1f} | {r['H2'][2]:+.1f} |")
    out = ROOT / "results" / f"agreement_{Path(a.second).stem}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nsaved {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--frac", type=float, default=0.5)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", default=None)
    p = sub.add_parser("label")
    p.add_argument("--provider", choices=["gemini", "openai"], default="gemini")
    p.add_argument("--model", default="gemini-3.8-flash",
                   help="Gemini model ID (run `models` to list them); for --provider openai an OpenAI model ID")
    p.add_argument("--name", default="gemini")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--sleep", type=float, default=0.0, help="seconds between calls (free-tier rate limits)")
    p.add_argument("--save-every", type=int, default=5, help="write the CSV every N answers (default 5)")
    sub.add_parser("models", help="list Gemini model IDs available to your key")
    p = sub.add_parser("agree")
    p.add_argument("--second", required=True)
    a = ap.parse_args()
    {"sample": cmd_sample, "label": cmd_label, "agree": cmd_agree, "models": cmd_models}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
