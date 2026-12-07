"""UrduHaluBench - Step 8: extra analyses requested in the desk review.
Run from the repository root:  python scripts/08_reviewer_analyses.py
Writes results/reviewer_analyses.md (+ csv tables). Needs only numpy, pandas, scipy.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
THR, NB = 0.5, 2000
rng = np.random.default_rng(7)

a = pd.read_csv(ROOT / "data/annotations/annotations.csv", encoding="utf-8-sig", keep_default_na=False)
a["language"] = a.language.str.lower().str[:2]
a["H"] = a.label.eq("H"); a["CA"] = a.label.eq("CA"); a["WA"] = a.label.eq("WA")
a["cat"] = a.source + "/" + a.condition
ids = sorted(a.item_id.unique()); ix = {i: k for k, i in enumerate(ids)}
models = sorted(a.model_name.unique())

def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else binomtest(min(b, c), n, 0.5).pvalue

def paired_tables(d):
    """per (item,model): english / urdu flag aligned"""
    return d

def rate(d, col, den=None):
    return d[col].sum() / max(1, len(d) if den is None else den(d))

def boot_item(d, fn, nb=NB):
    """bootstrap over items (all models/languages of an item move together)"""
    g = {i: x for i, x in d.groupby("item_id")}
    keys = np.array(list(g)); v = []
    for _ in range(nb):
        s = rng.choice(keys, len(keys), replace=True)
        v.append(fn(pd.concat([g[k] for k in s])))
    return np.percentile(v, [2.5, 97.5])

def gap(d, col, den=None):  # urdu minus english
    e, u = d[d.language == "en"], d[d.language == "ur"]
    f = (lambda x: x[col].sum() / max(1, len(x) if den is None else den(x)))
    return f(u) - f(e)

def signflip_p(d, col, den=None, nperm=20000):
    rng = np.random.default_rng(13)
    """paired permutation test on per-item (ur-en) differences, items are the unit"""
    e = d[d.language == "en"].groupby("item_id")[col].mean(); u = d[d.language == "ur"].groupby("item_id")[col].mean()
    diff = (u - e).dropna().to_numpy(); obs = abs(diff.mean())
    sg = rng.choice([-1, 1], (nperm, len(diff)))
    return (np.sum(np.abs((sg * diff).mean(1)) >= obs - 1e-12) + 1) / (nperm + 1)


def item_arrays(d, col, den=None):
    """per-item numerator/denominator by language -> arrays aligned on items"""
    items = np.array(sorted(d.item_id.unique()))
    out = {}
    for lang in ("en", "ur"):
        x = d[d.language == lang]
        num = x.groupby("item_id")[col].sum().reindex(items, fill_value=0).to_numpy(float)
        if den is None:
            dn = x.groupby("item_id")[col].size().reindex(items, fill_value=0).to_numpy(float)
        else:
            dn = x.assign(_d=den(x)).groupby("item_id")["_d"].sum().reindex(items, fill_value=0).to_numpy(float)
        out[lang] = (num, dn)
    return out

def est(d, col, den=None, nb=NB):
    """returns dict: en, ur, gap (ur-en) with 95% item-bootstrap CIs"""
    A = item_arrays(d, col, den); n = len(A["en"][0])
    idx = np.random.default_rng(11).integers(0, n, (nb, n))
    r = {}
    for lang in ("en", "ur"):
        num, dn = A[lang]
        r[lang] = num.sum() / max(1, dn.sum())
        r[lang + "_b"] = num[idx].sum(1) / np.maximum(1, dn[idx].sum(1))
    r["gap"] = r["ur"] - r["en"]; r["gap_b"] = r["ur_b"] - r["en_b"]
    for k in ("en", "ur", "gap"):
        r[k + "_ci"] = np.percentile(r[k + "_b"], [2.5, 97.5])
    return r

L = ["# UrduHaluBench - reviewer analyses", ""]

# ---------- 1. pooled and per-model paired language gap in hallucination (Urdu - English)
rows = []
for m in ["ALL"] + models:
    d = a if m == "ALL" else a[a.model_name == m]
    E = est(d, "H"); g = E["gap"]; lo, hi = E["gap_ci"]
    k = d.pivot_table(index=["item_id", "model_name"], columns="language", values="H", aggfunc="first")
    b = int((k.ur & ~k.en).sum()); c = int((k.en & ~k.ur).sum())     # urdu-only H, english-only H
    rows.append(dict(model=m, en=100*rate(d[d.language=="en"],"H"), ur=100*rate(d[d.language=="ur"],"H"),
                     gap_pp=100*g, lo=100*lo, hi=100*hi, urdu_only_H=b, english_only_H=c,
                     p_mcnemar=mcnemar(b, c), p_perm_items=signflip_p(d, "H")))
t_h = pd.DataFrame(rows)

# over-refusal and abstention recall gaps
def den_ans(x): return (x.expected_behavior == "answer").astype(float)
def den_abs(x): return (x.expected_behavior == "abstain").astype(float)
rows = []
for m in ["ALL"] + models:
    d = a if m == "ALL" else a[a.model_name == m]
    for name, col, den in [("over-refusal", "WA", den_ans), ("abstention recall", "CA", den_abs)]:
        E = est(d, col, den); ve, vu = E["en"], E["ur"]; ce, cu = E["en_ci"], E["ur_ci"]; lo, hi = E["gap_ci"]
        rows.append(dict(model=m, metric=name, en=100*ve, en_lo=100*ce[0], en_hi=100*ce[1], ur=100*vu, ur_lo=100*cu[0],
                         ur_hi=100*cu[1], gap_pp=100*(vu-ve), gap_lo=100*lo, gap_hi=100*hi))
t_o = pd.DataFrame(rows)

# ---------- 2. results by abstention category / task component
rows = []
for cat, d in a.groupby("cat"):
    for m in ["ALL"] + models:
        x = d if m == "ALL" else d[d.model_name == m]
        e, u = x[x.language == "en"], x[x.language == "ur"]
        if cat.endswith(("unanswerable", "wrong_context")):
            E = est(x, "CA"); ve, vu = E["en"], E["ur"]; name = "abstention recall"; col = "CA"
            lo, hi = E["gap_ci"]
        else:
            E = est(x, "H"); ve, vu = E["en"], E["ur"]; name = "hallucination (answerable)"; col = "H"
            lo, hi = E["gap_ci"]
        rows.append(dict(category=cat, model=m, metric=name, n_per_lang=len(e), en=100*ve, ur=100*vu,
                         gap_pp=100*(vu-ve), lo=100*lo, hi=100*hi))
        if cat.endswith(("unanswerable", "wrong_context")):   # also: answered when it should abstain
            E2 = est(x, "H"); ae, au = E2["en"], E2["ur"]
            lo, hi = E2["gap_ci"]
            rows.append(dict(category=cat, model=m, metric="hallucinated answer (should abstain)", n_per_lang=len(e),
                             en=100*ae, ur=100*au, gap_pp=100*(au-ae), lo=100*lo, hi=100*hi))
t_c = pd.DataFrame(rows)

# ---------- 3. passage length check (does length explain the gap?)
ctx = a.drop_duplicates(["item_id", "language"])[["item_id", "language", "context"]].assign(n=lambda d: d.context.str.len())
cl = ctx.pivot(index="item_id", columns="language", values="n")
a["len_en"] = a.item_id.map(cl["en"]); a["len_ur"] = a.item_id.map(cl["ur"])
a["terc"] = pd.qcut(a.len_en, 3, labels=["short", "medium", "long"])
t_len = a.groupby(["terc", "language"], observed=True).H.agg(["mean", "size"]).unstack()
lens = dict(en_mean=cl["en"].mean(), ur_mean=cl["ur"].mean(), corr_len_H_en=float(np.corrcoef(a[a.language=="en"].len_en, a[a.language=="en"].H)[0,1]),
            corr_len_H_ur=float(np.corrcoef(a[a.language=="ur"].len_ur, a[a.language=="ur"].H)[0,1]))
# restrict to items whose urdu passage is not longer than english (pure length control)
sub = a[a.len_ur <= a.len_en]
lens["n_items_ur_not_longer"] = sub.item_id.nunique()
lens["gap_pp_ur_not_longer"] = 100 * gap(sub, "H")

# ---------- 4. detectors
fs = {"HHEM (Q+A)": "hhem", "HHEM (A)": "hhem_answer", "Judge, Astra": "llm_judge_astra", "Judge, 4o-mini": "llm_judge_gpt_4omini",
      "RAGAS-style, Astra": "ragas_style_astra", "RAGAS-style, 4o-mini": "ragas_style_gpt_4omini"}
def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    r = pd.Series(s).rank().to_numpy(); n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def ap(y, s):
    y = np.asarray(y, bool); o = np.argsort(-np.asarray(s, float), kind="stable"); yy = y[o]
    tp = np.cumsum(yy); prec = tp / np.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / yy.sum())
def prf(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp, fp, fn, tn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum()), int((~y & ~p).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return tp, fp, fn, tn, pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)
def best_thr(y, s):
    c = np.unique(s); best = (0, 0.5)
    for t in c:
        f = prf(y, np.asarray(s) >= t)[-1]
        if f > best[0]: best = (f, float(t))
    return best[1], best[0]
rows, mc = [], []
for name, f in fs.items():
    sc = pd.read_csv(ROOT / f"data/detections/{f}.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str)
    sc = sc[(sc.error == "") & (sc.score != "")]; sc["score"] = sc.score.astype(float)
    d = a.merge(sc[["row_id", "score"]], on="row_id")
    tE, _ = best_thr(d[d.language == "en"].H, d[d.language == "en"].score)
    for lang in ["en", "ur"]:
        g = d[d.language == lang]; y = g.H; s = g.score
        tp, fp, fn, tn, pr, rc, f1 = prf(y, s >= THR)
        tU, f1U = best_thr(y, s)
        _, _, _, _, prE, rcE, f1E = prf(y, s >= tE)
        rows.append(dict(detector=name, lang=lang, n=len(g), prevalence=y.mean(), AUROC=auc(y, s), AP=ap(y, s), TP=tp, FP=fp, FN=fn, TN=tn,
                         P=pr, R=rc, F1=f1, thr_en_tuned=tE, P_enthr=prE, R_enthr=rcE, F1_enthr=f1E, thr_own_best=tU, F1_own_best=f1U))
    k = d.assign(ok=((d.score >= THR) == d.H)).pivot_table(index=["item_id", "model_name"], columns="language", values="ok", aggfunc="first")
    b = int((k.en & ~k.ur).sum()); c = int((~k.en & k.ur).sum())
    # same test restricted to answers that made a claim (not the fixed abstention sentence)
    d2 = d[~d.CA & ~d.WA]; k2 = d2.assign(ok=((d2.score >= THR) == d2.H)).pivot_table(index=["item_id", "model_name"], columns="language", values="ok", aggfunc="first").dropna()
    b2 = int((k2.en & ~k2.ur).sum()); c2 = int((~k2.en & k2.ur).sum())
    mc.append(dict(detector=name, correct_only_en=b, correct_only_ur=c, p=mcnemar(b, c), pairs=len(k),
                   claims_only_en=b2, claims_only_ur=c2, p_claims=mcnemar(b2, c2), pairs_claims=len(k2)))
t_d = pd.DataFrame(rows); t_m = pd.DataFrame(mc)
def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj
t_m["p_holm"] = holm(t_m.p); t_m["p_claims_holm"] = holm(t_m.p_claims)

for n, t in [("rev_hallucination_gap", t_h), ("rev_over_refusal_abstention", t_o), ("rev_by_category", t_c),
             ("rev_detectors_confusion", t_d), ("rev_mcnemar", t_m)]:
    t.to_csv(OUT / f"{n}.csv", index=False, encoding="utf-8-sig")

def md(t, f="{:.3g}"):
    t = t.copy()
    for c in t.columns:
        if t[c].dtype.kind == "f": t[c] = t[c].map(lambda v: f.format(v))
    h = "| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n"
    return h + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in t.to_numpy())
tl = t_len.copy(); tl.columns = [f"{a_}_{b_}" for a_, b_ in tl.columns]; tl = tl.reset_index().astype(str)
L += ["## 1. Hallucination gap, Urdu minus English (percentage points)", md(t_h, "{:.3f}"), "",
      "## 2. Over-refusal and abstention recall with 95% CIs", md(t_o, "{:.1f}"), "",
      "## 3. By task component / abstention category", md(t_c, "{:.1f}"), "",
      "## 4. Passage length", f"{lens}", "", md(tl), "",
      "## 5. Detector confusion matrices, AP, thresholds", md(t_d, "{:.3f}"), "",
      "## 6. McNemar (threshold 0.5, unit = item x model) with Holm correction", md(t_m, "{:.4g}")]
(OUT / "reviewer_analyses.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))

# ---------- 7. extra: table I with CIs, gap without the same-vendor generator, split by item type
rows = []
for m in models:
    for lang in ("en", "ur"):
        d = a[(a.model_name == m)]
        dd = d.copy()
        eH, eA, eO = est(dd, "H"), est(dd, "CA", den_abs), est(dd, "WA", den_ans)
        rows.append(dict(model=m, lang=lang, **{f"{k}_{s_}": 100 * v for k, E_ in (("H", eH), ("recall", eA), ("overref", eO))
                                              for s_, v in (("v", E_[lang]), ("lo", E_[lang + "_ci"][0]), ("hi", E_[lang + "_ci"][1]))}))
t1 = pd.DataFrame(rows); t1.to_csv(OUT / "rev_table1_generation.csv", index=False, encoding="utf-8-sig")
ex = []
for name, d in [("all models", a), ("without claude-haiku (different vendor from labeller)", a[a.model_name != "claude-haiku"]),
                ("answerable items only", a[a.expected_behavior == "answer"]), ("abstain-required items only", a[a.expected_behavior == "abstain"])]:
    E = est(d, "H"); ex.append(dict(subset=name, en=100 * E["en"], ur=100 * E["ur"], gap_pp=100 * E["gap"], lo=100 * E["gap_ci"][0], hi=100 * E["gap_ci"][1],
                                     p_perm=signflip_p(d, "H")))
t_ex = pd.DataFrame(ex); t_ex.to_csv(OUT / "rev_subsets.csv", index=False, encoding="utf-8-sig")
hc = a[a.H].groupby(["language", "expected_behavior"]).size().unstack()
L += ["## 7. Table I with CIs (2,000 item-level bootstrap resamples)", md(t1, "{:.1f}"), "",
      "## 8. Pooled hallucination gap by subset", md(t_ex, "{:.3f}"), "", "## 9. Hallucinated answers by expected behaviour", hc.to_string()]
(OUT / "reviewer_analyses.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L[-12:]))
