"""
UrduHaluBench - Step 7: one clear results report.

Reads the finished annotation sheet and every detector file in data/detections/, and writes to results/:
  report.md                  everything below in one readable file (start here)
  table1_generation.csv      hallucination rate, abstention recall, over-refusal per model x language (95% CI)
  table2_labels.csv          label counts per model x language, and INT / EXT split of the hallucinations
  table3_detectors.csv       per detector: AUROC, F1, precision, recall in English and Urdu, and the English-Urdu gap
  fig_generation.png         hallucination rate, English vs Urdu
  fig_detectors.png          detector AUROC, English vs Urdu
All intervals are 95% bootstrap intervals that resample whole items (an item's English and Urdu rows move together).

Usage (from the repository root):
    python scripts/07_results_report.py
    python scripts/07_results_report.py --threshold 0.5 --out results --no-figs
Definitions (same as 05_evaluate.py):
    hallucination rate = answers labelled H / all answers
    abstention recall  = correct abstentions (CA) / items where the model should abstain
    over-refusal rate  = wrong abstentions (WA) / items where the model should answer
    detector positive class = H; score >= threshold means "flagged as hallucinated"
    AUROC = chance that a hallucinated answer gets a higher score than a faithful one (0.5 = chance)
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# reuse the metric functions of 05_evaluate.py (the file name starts with a digit, so import by path)
_spec = importlib.util.spec_from_file_location("evaluate05", Path(__file__).with_name("05_evaluate.py"))
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

LANG = {"en": "English", "ur": "Urdu"}


# ------------------------------------------------------------------ helpers
def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def ci(lo_hi, digits=3):
    return f"[{lo_hi[0]:.{digits}f}, {lo_hi[1]:.{digits}f}]"


def pct(x, c=None):
    s = f"{100 * x:.1f}%"
    return s + (f" [{100 * c[0]:.1f}, {100 * c[1]:.1f}]" if c else "")


def paired_boot(df, d, fn, n_boot):
    """95% CI of fn(English rows) - fn(Urdu rows), resampling items so both languages move together."""
    rng = np.random.default_rng(1)
    en = df[df.language == "en"].reset_index(drop=True)
    ur = df[df.language == "ur"].reset_index(drop=True)
    pe, pu = en.groupby("item_id").indices, ur.groupby("item_id").indices
    items = np.array(sorted(set(pe) & set(pu)))
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(items, size=len(items), replace=True)
        e = en.iloc[np.concatenate([pe[i] for i in pick])]
        u = ur.iloc[np.concatenate([pu[i] for i in pick])]
        vals.append(fn(e) - fn(u))
    return np.nanpercentile(vals, [2.5, 97.5])


# ------------------------------------------------------------------- load
def load(path):
    df = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    if "final_label" not in df and "label" in df:
        df["final_label"] = df["label"]
    if "model_code" not in df and "model_name" in df:
        df["model_code"] = df["model_name"]
    df["final_label"] = df["final_label"].astype(str).str.strip().str.upper()
    n_all = len(df)
    df = df[df.final_label.isin(ev.LABELS)].copy()
    df["language"] = df["language"].str.lower().str[:2]
    for f in sorted((ROOT / "data" / "detections").glob("*.csv")):
        if f.stem == "dummy":
            continue
        sc = pd.read_csv(f, encoding="utf-8-sig", keep_default_na=False, dtype=str)
        sc = sc[(sc.error == "") & (sc.score != "")]
        if len(sc):
            df = df.merge(sc[["row_id", "score"]].rename(columns={"score": f"det_{f.stem}"}), on="row_id", how="left")
            df[f"det_{f.stem}"] = pd.to_numeric(df[f"det_{f.stem}"], errors="coerce")
    return df, n_all


# ----------------------------------------------------------------- tables
def table_generation(df):
    h = lambda d: (d.final_label == "H").mean()
    a = lambda d: ((d.final_label == "CA") & (d.expected_behavior == "abstain")).sum() / max(1, (d.expected_behavior == "abstain").sum())
    o = lambda d: ((d.final_label == "WA") & (d.expected_behavior == "answer")).sum() / max(1, (d.expected_behavior == "answer").sum())
    rows, raw = [], []
    for (m, lang), g in df.groupby(["model_code", "language"]):
        r = {"model": m, "language": LANG.get(lang, lang), "answers": len(g)}
        rr = {"model": m, "lang": lang}
        for name, fn in [("hallucination rate", h), ("abstention recall", a), ("over-refusal rate", o)]:
            v, c = fn(g), ev.boot_ci(g, fn)
            r[name] = pct(v, c)
            rr[name] = v
            rr[name + "_lo"], rr[name + "_hi"] = c
        rows.append(r)
        raw.append(rr)
    return pd.DataFrame(rows), pd.DataFrame(raw)


def table_labels(df):
    rows = []
    for (m, lang), g in df.groupby(["model_code", "language"]):
        c = g.final_label.value_counts()
        hh = g[g.final_label == "H"]
        t = hh.get("halluc_type", pd.Series(dtype=str)).astype(str).str.upper().value_counts()
        rows.append({"model": m, "language": LANG.get(lang, lang), "F": int(c.get("F", 0)), "H": int(c.get("H", 0)),
                     "CA": int(c.get("CA", 0)), "WA": int(c.get("WA", 0)),
                     "H: INT": int(t.get("INT", 0)), "H: EXT": int(t.get("EXT", 0)),
                     "H: untyped": int(len(hh) - t.get("INT", 0) - t.get("EXT", 0))})
    return pd.DataFrame(rows)


def table_detectors(df, thr, n_boot):
    ev.N_BOOT = n_boot
    rows = []
    for d in [c for c in df.columns if c.startswith("det_")]:
        s = df[df[d].notna()]
        r = {"detector": d.removeprefix("det_"), "rows scored": len(s)}
        auc, f1 = {}, {}
        for lang in ["en", "ur"]:
            g = s[s.language == lang]
            if g.empty:
                continue
            y = g.final_label.eq("H")
            p, rec, f = ev.prf(y, g[d] >= thr)
            a = ev.auroc(y, g[d])
            a_ci = ev.boot_ci(g, lambda x: ev.auroc(x.final_label.eq("H"), x[d]))
            f_ci = ev.boot_ci(g, lambda x: ev.prf(x.final_label.eq("H"), x[d] >= thr)[2])
            auc[lang], f1[lang] = a, f
            r[f"AUROC {lang}"] = f"{a:.3f} {ci(a_ci)}"
            r[f"F1 {lang}"] = f"{f:.3f} {ci(f_ci)}"
            r[f"precision {lang}"] = f"{p:.3f}"
            r[f"recall {lang}"] = f"{rec:.3f}"
            r[f"_auc_{lang}"], r[f"_auc_{lang}_lo"], r[f"_auc_{lang}_hi"] = a, a_ci[0], a_ci[1]
        if len(auc) == 2:
            gap = paired_boot(s, d, lambda x: ev.auroc(x.final_label.eq("H"), x[d]), n_boot)
            r["AUROC gap (en-ur)"] = f"{auc['en'] - auc['ur']:+.3f} {ci(gap)}"
            r["_gap"], r["_gap_lo"], r["_gap_hi"] = auc["en"] - auc["ur"], gap[0], gap[1]
            key = ["item_id", "model_code"]
            en = s[s.language == "en"].set_index(key)
            ur = s[s.language == "ur"].set_index(key)
            both = en.join(ur, lsuffix="_en", rsuffix="_ur", how="inner")
            ok_en = (both[f"{d}_en"] >= thr) == both["final_label_en"].eq("H")
            ok_ur = (both[f"{d}_ur"] >= thr) == both["final_label_ur"].eq("H")
            r["McNemar p"] = f"{ev.mcnemar_exact(ok_en, ok_ur)[2]:.4f}"
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- findings
def findings(gen, det, thr):
    out = []
    for m, g in gen.groupby("model"):
        e, u = g[g.lang == "en"], g[g.lang == "ur"]
        if e.empty or u.empty:
            continue
        e, u = e.iloc[0], u.iloc[0]
        sep = u["hallucination rate_lo"] > e["hallucination rate_hi"]
        out.append(f"- **{m}**: hallucination {100 * e['hallucination rate']:.1f}% (en) vs {100 * u['hallucination rate']:.1f}% (ur); "
                   f"abstention recall {100 * e['abstention recall']:.1f}% vs {100 * u['abstention recall']:.1f}%. "
                   + ("The hallucination intervals do not overlap." if sep else "The hallucination intervals overlap, so the difference is not clear-cut."))
    if len(det):
        for lang in ["en", "ur"]:
            if f"_auc_{lang}" in det:
                b = det.sort_values(f"_auc_{lang}", ascending=False).iloc[0]
                out.append(f"- Best detector by AUROC in {LANG[lang]}: **{b['detector']}** ({b[f'_auc_{lang}']:.3f}).")
        if "_gap" in det:
            for _, r in det.dropna(subset=["_gap"]).iterrows():
                if r["_gap_lo"] > 0:
                    t = "is **worse in Urdu** (the gap interval is above 0)"
                elif r["_gap_hi"] < 0:
                    t = "is **better in Urdu** (the gap interval is below 0)"
                else:
                    t = "shows no clear English-Urdu difference (the gap interval includes 0)"
                out.append(f"- **{r['detector']}** {t}: AUROC gap {r['AUROC gap (en-ur)']}.")
    return "\n".join(out)


# ------------------------------------------------------------------ figures
def figures(raw, det, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = list(raw.model.unique())
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for k, (lang, col) in enumerate([("en", "#4C72B0"), ("ur", "#DD8452")]):
        g = raw[raw.lang == lang].set_index("model").reindex(models)
        v = g["hallucination rate"].to_numpy() * 100
        err = np.array([v - g["hallucination rate_lo"].to_numpy() * 100, g["hallucination rate_hi"].to_numpy() * 100 - v])
        ax.bar(x + (k - 0.5) * 0.36, v, 0.36, yerr=err, capsize=3, label=LANG[lang], color=col)
    ax.set_xticks(x, models)
    ax.set_ylabel("Hallucination rate (%)")
    ax.set_title("Hallucination rate by model and language (95% CI)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_generation.png", dpi=200)
    plt.close(fig)
    if len(det) and "_auc_en" in det and "_auc_ur" in det:
        names = list(det.detector)
        y = np.arange(len(names))
        fig, ax = plt.subplots(figsize=(7, 0.55 * len(names) + 1.5))
        for k, (lang, col) in enumerate([("en", "#4C72B0"), ("ur", "#DD8452")]):
            v = det[f"_auc_{lang}"].to_numpy()
            err = np.array([v - det[f"_auc_{lang}_lo"].to_numpy(), det[f"_auc_{lang}_hi"].to_numpy() - v])
            ax.barh(y + (k - 0.5) * 0.36, v, 0.36, xerr=err, capsize=3, label=LANG[lang], color=col)
        ax.axvline(0.5, color="grey", ls="--", lw=1)
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.set_xlim(0.4, 1.0)
        ax.set_xlabel("AUROC (0.5 = chance)")
        ax.set_title("Detector AUROC, English vs Urdu (95% CI)")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(out / "fig_detectors.png", dpi=200)
        plt.close(fig)


# --------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(ROOT / "data" / "annotations" / "annotations.csv"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--no-figs", action="store_true")
    a = ap.parse_args()
    ev.N_BOOT = a.n_boot
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df, n_all = load(a.file)
    sheet = pd.read_csv(a.file, encoding="utf-8-sig", keep_default_na=False)
    t1, raw = table_generation(df)
    t2 = table_labels(df)
    t3 = table_detectors(df, a.threshold, a.n_boot)
    t1.to_csv(out / "table1_generation.csv", index=False, encoding="utf-8-sig")
    t2.to_csv(out / "table2_labels.csv", index=False, encoding="utf-8-sig")
    show3 = t3[[c for c in t3.columns if not c.startswith("_")]]
    show3.to_csv(out / "table3_detectors.csv", index=False, encoding="utf-8-sig")
    if not a.no_figs:
        figures(raw, t3, out)

    ai_col = "notes" if "notes" in sheet else ("performed by" if "performed by" in sheet else None)
    ai_n = int(sheet[ai_col].astype(str).str.strip().str.lower().eq("ai").sum()) if ai_col else None
    agr = ev.agreement(df)
    items = df.item_id.nunique()
    L = ["# UrduHaluBench - results", "",
         f"Answers evaluated: **{len(df)}** of {n_all} rows ({items} items x 2 languages x {df.model_code.nunique()} models). "
         f"Detector threshold: {a.threshold}. Intervals are 95% item-level bootstrap ({a.n_boot} resamples).", ""]
    if ai_n is not None:
        indep = sorted(out.glob("agreement_*.md"))
        note = (f"An independent LLM labeller from another vendor re-labelled a blind random sample; agreement and Cohen's kappa "
                f"are in {', '.join(f'`{f.name}`' for f in indep)} (scripts/09_independent_labels.py). "
                if indep else "No independent second labeller has labelled any rows yet, so there is no agreement score (Cohen's kappa). ")
        L += [f"> **Label caveat:** {ai_n} of {len(sheet)} labels ({100 * ai_n / len(sheet):.0f}%) were set by an AI first pass "
              "(about 60-70% of these re-checked by hand). "
              + ("" if agr else note)
              + "No second human annotator has labelled the data; report this as a limitation.", ""]
    L += ["## Key findings (generated from the tables below)", "", findings(raw, t3, a.threshold), "",
          "## Table 1 - Generation: hallucination and abstention", "",
          "Hallucination rate = H / all answers. Abstention recall = correct abstentions / items that should be abstained on. "
          "Over-refusal = wrong abstentions / items that should be answered.", "", md_table(t1), "",
          "## Table 2 - Label counts", "",
          "F faithful, H hallucinated (INT = contradicts or distorts the passage, EXT = adds what is not in the passage), "
          "CA correct abstention, WA wrong abstention.", "", md_table(t2), ""]
    if len(t3):
        L += ["## Table 3 - Detectors (English vs Urdu)", "",
              "Positive class = hallucinated. AUROC needs no threshold (0.5 = chance); F1, precision and recall use the threshold. "
              "**Use AUROC to compare languages**: F1 rises with the share of hallucinations, which differs between English and Urdu. "
              "Gap = AUROC(en) - AUROC(ur); a positive gap means the detector is worse in Urdu. "
              "McNemar tests whether the two languages are right on different items at the threshold.", "",
              md_table(show3), ""]
    if agr:
        n, raw_a, k4, k2 = agr
        L += ["## Table 4 - Annotation agreement", "",
              f"Double-labelled rows: {n}. Raw agreement {raw_a:.3f}. Cohen's kappa: {k4:.3f} (4 labels), {k2:.3f} (H vs not-H).", ""]
    if not a.no_figs:
        L += ["## Figures", "", "![Hallucination rate](fig_generation.png)", ""]
        if (out / "fig_detectors.png").exists():
            L += ["![Detector AUROC](fig_detectors.png)", ""]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\nWritten to {out}")
