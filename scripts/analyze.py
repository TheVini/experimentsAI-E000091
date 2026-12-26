"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Metric: EXTRAPOLATION test nRMSE (all inputs in the upper 30% of their ranges, never seen in training; target standardized with train statistics); log scale.
Confirmatory family (6 comparisons, one Holm): logmul / mlp on the three multiplicative formulas and wav / mlp on the three additive formulas
(ratio < 1: the structured network extrapolates better; Welch, TOST margin ln 1.10). Rule: Holm-significant and |ln ratio| >= ln 1.10 -> difference; TOST significant -> equivalent; else inconclusive.
Descriptive pre-registered thresholds: logmul / mlp <= 0.5 on multiplicative formulas; wav / mlp <= 1.0 on additive formulas.
Exploratory (uncorrected): the other arm / formula pairs, interpolation nRMSE, and the extrapolation-to-interpolation error ratio."""
import json, math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ALPHA, MARGIN = 0.05, math.log(1.10)
STRUCT = {"add1": "additive", "add2": "additive", "add3": "additive", "mul1": "multiplicative", "mul2": "multiplicative", "mul3": "multiplicative",
          "mix1": "mixed", "mix2": "mixed", "mix3": "mixed"}
TASKS = list(STRUCT)
ARMS = ["mlp", "wav", "logmul"]
CONF = [("logmul", "mlp", t) for t in TASKS if STRUCT[t] == "multiplicative"] + [("wav", "mlp", t) for t in TASKS if STRUCT[t] == "additive"]
THRESH = {"multiplicative": 0.5, "additive": 1.0}


def load(task, arm, key="extrap_nrmse"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / "final").glob(f"{task}_{arm}_seed*.json"))], dtype=float)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def compare(a, b):
    la, lb = np.log(a), np.log(b)
    na, nb = len(la), len(lb)
    va, vb = la.var(ddof=1), lb.var(ddof=1)
    diff = la.mean() - lb.mean()
    se = math.sqrt(va / na + vb / nb)
    df = se**4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    tc = stats.t.ppf(1 - ALPHA / 2, df)
    sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    p = 2 * stats.t.sf(abs(diff / se), df)
    pt = max(stats.t.sf((diff + MARGIN) / se, df), stats.t.cdf((diff - MARGIN) / se, df))
    return {"ratio": math.exp(diff), "ratio_ci95": [math.exp(diff - tc * se), math.exp(diff + tc * se)], "cohens_d": diff / sp, "p_raw": p, "p_tost": pt, "beyond_margin": bool(abs(diff) >= MARGIN)}


def main():
    out = {"cells": {}, "confirmatory": [], "exploratory": []}
    L = ["Extrapolation nRMSE (median over 10 seeds [min, max]); interpolation nRMSE in brackets; diverged runs in parentheses", "",
         "| Task | structure | mlp | wav | logmul |", "|---|---|---|---|---|"]
    for t in TASKS:
        cells = []
        for a in ARMS:
            e, i, dv = load(t, a), load(t, a, "test_nrmse"), int(load(t, a, "diverged").sum())
            out["cells"][f"{t}_{a}"] = {"extrap_median": float(np.median(e)), "interp_median": float(np.median(i)), "diverged": dv}
            cells.append(f"{np.median(e):.3g} [{e.min():.2g}, {e.max():.2g}] ({np.median(i):.3g}){' (' + str(dv) + ' div.)' if dv else ''}")
        L.append(f"| {t} | {STRUCT[t]} | " + " | ".join(cells) + " |")
    rows = []
    for tr, ba, t in CONF:
        r = compare(load(t, tr), load(t, ba)); r.update({"task": t, "pair": f"{tr}_vs_{ba}", "structure": STRUCT[t]}); rows.append(r)
    for r, ph in zip(rows, holm(np.array([r["p_raw"] for r in rows]))):
        r["p_holm"] = float(ph)
        r["verdict"] = (("structured better" if r["ratio"] < 1 else "mlp better") if (ph < ALPHA and r["beyond_margin"]) else ("equivalent" if r["p_tost"] < ALPHA else "inconclusive"))
        r["threshold"] = THRESH[r["structure"]]; r["threshold_met"] = bool(r["ratio"] <= THRESH[r["structure"]] and r["verdict"] == "structured better")
    L += ["", f"Confirmatory: extrapolation nRMSE ratio structured / mlp (geometric; < 1 = structured better; Holm over {len(rows)}; TOST margin ±10%)", "",
          "| Formula | pair | ratio (95% CI) | Cohen's d | p (Holm) | p (TOST) | verdict | pre-registered threshold (ratio <=) met |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['task']} ({r['structure']}) | {r['pair']} | {r['ratio']:.3g} [{r['ratio_ci95'][0]:.3g}, {r['ratio_ci95'][1]:.3g}] | {r['cohens_d']:+.2f} | {r['p_holm']:.4f} | {r['p_tost']:.4f} | {r['verdict']} | {r['threshold']}: {'yes' if r['threshold_met'] else 'no'} |")
    out["confirmatory"] = rows
    L += ["", "Exploratory (uncorrected): extrapolation nRMSE ratio, all other arm / formula pairs", "", "| Formula | pair | ratio (95% CI) | Cohen's d | p (raw) |", "|---|---|---|---|---|"]
    done = {(r["pair"], r["task"]) for r in rows}
    for t in TASKS:
        for tr, ba in [("logmul", "mlp"), ("wav", "mlp"), ("logmul", "wav")]:
            if (f"{tr}_vs_{ba}", t) in done:
                continue
            r = compare(load(t, tr), load(t, ba)); r.update({"task": t, "pair": f"{tr}_vs_{ba}"}); out["exploratory"].append(r)
            L.append(f"| {t} ({STRUCT[t]}) | {tr}_vs_{ba} | {r['ratio']:.3g} [{r['ratio_ci95'][0]:.3g}, {r['ratio_ci95'][1]:.3g}] | {r['cohens_d']:+.2f} | {r['p_raw']:.4f} |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
