"""Record-against-standard (RAS) evaluation: simulation study.

Everything here is synthetic. Rates for drafters, physicians and reviewers are
assumptions chosen to exercise the method, not measurements of any system.

Run:  python3 ras_sim.py            (prints tables, writes results.json)
"""
import json
import numpy as np
from scipy import stats

SEED = 20261203
rng = np.random.default_rng(SEED)
OUT = {"seed": SEED}


def cp_upper(x, n, conf=0.95):
    """One-sided exact (Clopper-Pearson) upper bound."""
    return 1.0 if x >= n else stats.beta.ppf(conf, x + 1, n - x)


def cp_lower(x, n, conf=0.95):
    return 0.0 if x == 0 else stats.beta.ppf(1 - conf, x, n - x + 1)


def cp_two_sided(x, n, conf=0.95):
    a = (1 - conf) / 2
    lo = 0.0 if x == 0 else stats.beta.ppf(a, x, n - x + 1)
    hi = 1.0 if x == n else stats.beta.ppf(1 - a, x + 1, n - x)
    return lo, hi


# --------------------------------------------------------------------------
# 1. Why a per-fact average cannot be the gate
# --------------------------------------------------------------------------
def avg_vs_case(recall=0.95, k_values=(3, 6, 10)):
    rows = []
    for k in k_values:
        rows.append({"critical_facts_per_case": k,
                     "fact_recall": recall,
                     "cases_with_critical_omission": 1 - recall ** k})
    return rows


# --------------------------------------------------------------------------
# 2. Composed pipeline: AI draft -> human review -> what survives
# --------------------------------------------------------------------------
ARCHETYPES = {
    # narrative summary: every case carries several critical facts
    "narrative_summary": dict(prevalence=1.0, k_mean=6.0,
                              ai_omit=0.030, ai_false=0.010,
                              human_omit=0.040, human_false=0.008,
                              catch_omit=0.60, catch_false=0.85),
    # reliability screening: few records hold a disqualifying item
    "reliability_screening": dict(prevalence=0.05, k_mean=1.3,
                                  ai_omit=0.050, ai_false=0.0,
                                  human_omit=0.080, human_false=0.0,
                                  catch_omit=0.40, catch_false=0.90),
    # pre-deployment screening: more records hold a limiting item
    "predeployment_screening": dict(prevalence=0.12, k_mean=1.6,
                                    ai_omit=0.050, ai_false=0.0,
                                    human_omit=0.070, human_false=0.0,
                                    catch_omit=0.50, catch_false=0.90),
}


def simulate_pipeline(p, n_cases=400_000):
    has = rng.random(n_cases) < p["prevalence"]
    k = np.where(has, 1 + rng.poisson(max(p["k_mean"] - 1, 0), n_cases), 0)
    # AI draft
    om = rng.binomial(k, p["ai_omit"])
    fa = rng.binomial(k, p["ai_false"])
    om_left = rng.binomial(om, 1 - p["catch_omit"])
    fa_left = rng.binomial(fa, 1 - p["catch_false"])
    # human-written comparator
    hom = rng.binomial(k, p["human_omit"])
    hfa = rng.binomial(k, p["human_false"])
    ai_pre = (om + fa) > 0
    ai_post = (om_left + fa_left) > 0
    hum = (hom + hfa) > 0
    disc = ai_pre != hum
    return {
        "ai_before_review": float(ai_pre.mean()),
        "ai_after_review": float(ai_post.mean()),
        "human_alone": float(hum.mean()),
        "discordance_ai_pre_vs_human": float(disc.mean()),
        "share_of_surviving_errors_that_are_omissions":
            float(((om_left > 0)).sum() / max(ai_post.sum(), 1)),
        # among records that truly hold a critical item
        "ai_after_review_given_item": float(ai_post[has].mean()),
    }


def catch_sensitivity(p, catches=(0.3, 0.5, 0.7, 0.9)):
    rows = []
    for c in catches:
        q = dict(p, catch_omit=c)
        r = simulate_pipeline(q, 200_000)
        rows.append({"catch_omit": c, "ai_after_review": r["ai_after_review"]})
    return rows


# --------------------------------------------------------------------------
# 3. Operating characteristics of the absolute gate
#    pass iff one-sided 95% exact upper bound <= tolerance
# --------------------------------------------------------------------------
def max_events(n, tol):
    x = -1
    while x + 1 <= n and cp_upper(x + 1, n) <= tol:
        x += 1
    return x


def gate_oc(ns=(30, 50, 59, 93, 149, 299, 473), tols=(0.05, 0.02, 0.01),
            truths=(0.002, 0.005, 0.01, 0.02, 0.05, 0.08)):
    rows = []
    for tol in tols:
        for n in ns:
            xmax = max_events(n, tol)
            row = {"tolerance": tol, "n": n, "max_events_allowed": xmax,
                   "upper_bound_if_zero": cp_upper(0, n)}
            for t in truths:
                row[f"P_pass_true_{t}"] = 0.0 if xmax < 0 else float(stats.binom.cdf(xmax, n, t))
            rows.append(row)
    return rows


# --------------------------------------------------------------------------
# 4. Catch-rate test: point-estimate rule vs lower-bound rule, with
#    reviewer clustering (beta-binomial across reviewers)
# --------------------------------------------------------------------------
def catch_test(ms=(30, 50, 100, 150), threshold=0.80, truths=(0.60, 0.70, 0.80, 0.90),
               reviewers=4, icc=0.05, reps=40_000):
    rows = []
    for m in ms:
        per = np.full(reviewers, m // reviewers)
        per[: m % reviewers] += 1
        for t in truths:
            a = t * (1 - icc) / icc
            b = (1 - t) * (1 - icc) / icc
            pr = rng.beta(a, b, size=(reps, reviewers))
            caught = rng.binomial(per, pr).sum(axis=1)
            est = caught / m
            lo = np.array([cp_lower(int(x), m) for x in np.unique(caught)])
            lo_map = dict(zip(np.unique(caught).tolist(), lo.tolist()))
            lows = np.array([lo_map[int(x)] for x in caught])
            rows.append({"planted": m, "true_catch": t,
                         "P_pass_point_rule": float((est >= threshold).mean()),
                         "P_pass_lower_bound_rule": float((lows >= threshold).mean()),
                         "sd_of_estimate": float(est.std())})
    return rows


def catch_ci_width(ms=(30, 50, 100, 150), rate=0.8):
    rows = []
    for m in ms:
        x = round(rate * m)
        lo, hi = cp_two_sided(x, m)
        rows.append({"planted": m, "caught": x, "ci_low": lo, "ci_high": hi})
    return rows


# --------------------------------------------------------------------------
# 5. Paired non-inferiority: power by sample size, margin and discordance
#    H0: p_ai - p_human >= margin.  Reject if one-sided 95% upper bound < margin.
# --------------------------------------------------------------------------
def ni_power(ns=(60, 150, 300, 500), margins=(0.05, 0.075, 0.10),
             discordances=(0.10, 0.20), true_diff=0.0, reps=40_000):
    rows = []
    z = stats.norm.ppf(0.95)
    for d in discordances:
        p10 = (d + true_diff) / 2      # AI wrong, human right
        p01 = (d - true_diff) / 2      # human wrong, AI right
        for n in ns:
            counts = rng.multinomial(n, [p10, p01, 1 - p10 - p01], size=reps)
            b, c = counts[:, 0], counts[:, 1]
            diff = (b - c) / n
            se = np.sqrt(np.maximum((b + c) - (b - c) ** 2 / n, 1e-9)) / n
            upper = diff + z * se
            row = {"discordance": d, "n_pairs": n}
            for m in margins:
                row[f"power_margin_{m}"] = float((upper < m).mean())
            rows.append(row)
    return rows


def mcnemar_false_comfort(ns=(30, 50, 150), d=0.20, true_diff=0.10, reps=40_000):
    """AI is truly worse by `true_diff`; how often does McNemar fail to reject?"""
    rows = []
    p10, p01 = (d + true_diff) / 2, (d - true_diff) / 2
    for n in ns:
        counts = rng.multinomial(n, [p10, p01, 1 - p10 - p01], size=reps)
        b, c = counts[:, 0], counts[:, 1]
        tot = b + c
        pvals = np.ones(reps)
        nz = tot > 0
        # exact McNemar = two-sided binomial test on discordant pairs
        k = np.minimum(b[nz], c[nz])
        pvals[nz] = np.minimum(1.0, 2 * stats.binom.cdf(k, tot[nz], 0.5))
        rows.append({"n_pairs": n, "true_excess_ai_error": true_diff,
                     "P_not_significant": float((pvals >= 0.05).mean())})
    return rows


# --------------------------------------------------------------------------
# 6. Enrichment for low-prevalence screening
# --------------------------------------------------------------------------
def enrichment(n=300, prevalences=(0.05, 0.12), sens=0.95, enriched_pos=150):
    rows = []
    for prev in prevalences:
        exp_pos = n * prev
        x = round(sens * round(exp_pos))
        lo, hi = cp_two_sided(x, round(exp_pos))
        rows.append({"design": f"random, prevalence {prev}", "n": n,
                     "positives": round(exp_pos), "sens_ci_low": lo, "sens_ci_high": hi})
    x = round(sens * enriched_pos)
    lo, hi = cp_two_sided(x, enriched_pos)
    rows.append({"design": "enriched", "n": n, "positives": enriched_pos,
                 "sens_ci_low": lo, "sens_ci_high": hi})
    return rows


if __name__ == "__main__":
    OUT["avg_vs_case"] = avg_vs_case()
    OUT["pipeline"] = {k: simulate_pipeline(v) for k, v in ARCHETYPES.items()}
    OUT["archetype_parameters"] = ARCHETYPES
    OUT["catch_sensitivity_narrative"] = catch_sensitivity(ARCHETYPES["narrative_summary"])
    OUT["catch_sensitivity_reliability"] = catch_sensitivity(ARCHETYPES["reliability_screening"])
    OUT["gate_oc"] = gate_oc()
    OUT["catch_test"] = catch_test()
    OUT["catch_ci_width"] = catch_ci_width()
    OUT["ni_power"] = ni_power()
    OUT["mcnemar_false_comfort"] = mcnemar_false_comfort()
    OUT["enrichment"] = enrichment()
    with open("results.json", "w") as f:
        json.dump(OUT, f, indent=1)
    np.set_printoptions(suppress=True)
    for key, val in OUT.items():
        print("\n==", key)
        if isinstance(val, list):
            for r in val:
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
        elif isinstance(val, dict):
            for k, r in val.items():
                print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items()} if isinstance(r, dict) else r)
        else:
            print(val)
