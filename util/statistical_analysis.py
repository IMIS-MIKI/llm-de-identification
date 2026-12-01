from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests

# --------------------------------------------------------------------------
# INPUT DATA  (the only block you edit)
# --------------------------------------------------------------------------
N_DOCS = 642  # total documents = unique patients (one document per patient)

# Document-level accuracy: number of CORRECT documents per version
CORRECT = {
    "Base": 603,   # 39 errors
    "v1":   605,   # 37 errors
    "v2":   625,   # 17 errors
}

# Paired comparisons. For each, the two discordant cells:
#   corrected = error under the FIRST version, no error under the SECOND
#   new       = no error under the FIRST version, error under the SECOND
#   (concordant pairs are not needed by McNemar)
COMPARISONS = {
    "Base vs v1": {"corrected": 30, "new": 28},
    "v1 vs v2":   {"corrected": 33, "new": 13},
    "Base vs v2": {"corrected": 39, "new": 17},
}

ALPHA = 0.05  # two-sided, defined a priori


# --------------------------------------------------------------------------
# ANALYSIS
# --------------------------------------------------------------------------
def accuracy_table(correct, n):
    """Accuracy (%) with 95% Wilson CI for each version."""
    rows = []
    for name, k in correct.items():
        lo, hi = proportion_confint(k, n, alpha=1 - 0.95, method="wilson")
        rows.append((name, k, n, 100 * k / n, 100 * lo, 100 * hi))
    return rows


def mcnemar_one(corrected, new):
    """
    Exact (binomial) McNemar test plus matched-pairs OR and its exact CI.

    The exact McNemar p-value is a two-sided binomial test on the discordant
    pairs. The matched OR is corrected/new; its exact 95% CI is obtained from a
    Clopper-Pearson interval on phi = corrected/(corrected+new), transformed to
    the odds scale OR = phi/(1-phi).
    """
    # 2x2 with concordant cells set to 0 (they do not affect McNemar)
    table = [[0, corrected],
             [new, 0]]
    res = mcnemar(table, exact=True)          # exact=True -> binomial, no CC
    p = res.pvalue

    n_disc = corrected + new
    OR = float("inf") if new == 0 else corrected / new

    # exact CI on the OR via Clopper-Pearson on the discordant proportion
    lo_p, hi_p = proportion_confint(corrected, n_disc, alpha=1 - 0.95, method="beta")
    to_or = lambda ph: float("inf") if ph >= 1 else ph / (1 - ph)
    or_lo, or_hi = to_or(lo_p), to_or(hi_p)

    return {"p": p, "OR": OR, "OR_lo": or_lo, "OR_hi": or_hi,
            "corrected": corrected, "new": new, "n_disc": n_disc}


def run():
    # ---- 1. Accuracy with Wilson CIs ----
    print("=" * 70)
    print("DOCUMENT-LEVEL ACCURACY (95% Wilson CI)")
    print("=" * 70)
    print(f"{'Version':8s} {'Correct/N':>12s} {'Accuracy':>10s} {'95% CI':>20s}")
    for name, k, n, acc, lo, hi in accuracy_table(CORRECT, N_DOCS):
        print(f"{name:8s} {f'{k}/{n}':>12s} {acc:9.2f}% {f'[{lo:.2f}, {hi:.2f}]':>20s}")

    # ---- 2. McNemar per comparison ----
    print("\n" + "=" * 70)
    print("PAIRWISE COMPARISONS - exact McNemar + matched-pairs OR")
    print("=" * 70)
    print(f"{'Comparison':12s} {'corr':>5s} {'new':>5s} {'raw p':>9s} "
          f"{'OR':>6s} {'OR 95% CI':>16s}")
    results = {}
    for name, cells in COMPARISONS.items():
        r = mcnemar_one(cells["corrected"], cells["new"])
        results[name] = r
        or_s = "inf" if r["OR"] == float("inf") else f"{r['OR']:.2f}"
        ci_s = f"[{r['OR_lo']:.2f}, {r['OR_hi']:.2f}]"
        print(f"{name:12s} {r['corrected']:5d} {r['new']:5d} "
              f"{r['p']:9.4f} {or_s:>6s} {ci_s:>16s}")

    # ---- 3. Holm-Bonferroni across the three comparisons ----
    names = list(results.keys())
    raw_p = [results[n]["p"] for n in names]
    reject, adj_p, _, _ = multipletests(raw_p, alpha=ALPHA, method="holm")

    print("\n" + "=" * 70)
    print(f"HOLM-BONFERRONI CORRECTION (family-wise alpha = {ALPHA})")
    print("=" * 70)
    print(f"{'Comparison':12s} {'raw p':>9s} {'Holm p':>9s} {'verdict':>14s}")
    for n, rp, ap, rej in zip(names, raw_p, adj_p, reject):
        verdict = "significant" if rej else "not significant"
        print(f"{n:12s} {rp:9.4f} {ap:9.4f} {verdict:>14s}")

    # ---- 4. one-line sentences for the manuscript ----
    print("\n" + "=" * 70)
    print("READY-TO-PASTE RESULTS SENTENCES")
    print("=" * 70)
    for n in names:
        r = results[n]
        ap = adj_p[names.index(n)]
        or_s = "inf" if r["OR"] == float("inf") else f"{r['OR']:.2f}"
        print(f"{n}: {r['corrected']} corrected, {r['new']} newly erroneous; "
              f"exact McNemar p = {r['p']:.4f} (Holm-adjusted p = {ap:.3f}); "
              f"matched OR = {or_s} (95% CI {r['OR_lo']:.2f}-{r['OR_hi']:.2f}).")

run()
