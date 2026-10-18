"""Knowledge-only simulator: thyroid referral cohort (primary hypothyroidism vs normal).

Usage: python simulador.py N output.csv

Generative structure
--------------------
1. Patient characteristics: age, sex, pregnancy / oestrogen exposure (raise TBG),
   non-thyroidal illness (low-T3 syndrome), thyroxine therapy.
2. Latent thyroid state: gland failure d in [0, 1] (0 = healthy, ~0.15-0.45 subclinical,
   >0.45 overt), individual TSH set-point, binding-protein (TBG) level.
   Thyroxine therapy offsets failure (effective failure d_eff) and may over-replace.
3. Measured labs conditional on latents:
   TSH log-linear in d_eff (log-linear pituitary response), T4 falls with d_eff,
   T3 preserved until failure is advanced (increased T4->T3 conversion), total hormones
   scale with binding capacity (T4U), illness lowers T3 (and somewhat T4/T4U).
4. Diagnosis (outcome) is a probabilistic clinical judgement of the latent state and the
   observed TSH / free-thyroxine index. Cohort is case-control sampled: equal numbers of
   hypothyroid and normal patients, as fixed by the specification.
"""
import sys
import csv
import numpy as np

SEED = 20261017
HEADER = [
    "thyroid-stimulating hormone value (TSH)",
    "triiodothyronine value (T3)",
    "total thyroxine value (TT4)",
    "thyroxine uptake value (T4U)",
    "outcome",
]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate_pool(rng, m):
    # ---- patient characteristics -------------------------------------------------
    female = rng.random(m) < 0.72
    age = np.clip(rng.normal(52, 18, m), 1, 94)
    child = age < 15
    age = np.where(child, rng.uniform(1, 15, m), age)

    fertile = female & (age >= 16) & (age <= 44)
    pregnant = fertile & (rng.random(m) < 0.07)
    oestrogen = female & ~pregnant & (age >= 15) & (age <= 65) & (rng.random(m) < 0.14)

    p_ill = np.clip(0.08 + 0.0025 * (age - 40), 0.04, 0.25)
    ill = rng.random(m) < p_ill
    ill_sev = np.where(ill, rng.beta(2, 3, m), 0.0)

    # ---- latent gland failure ----------------------------------------------------
    p_fail = np.where(female, 0.07, 0.025) * np.exp(0.018 * (age - 50))
    p_fail = np.clip(p_fail, 0.005, 0.35)
    failing = rng.random(m) < p_fail
    overt = failing & (rng.random(m) < 0.55)
    d = np.zeros(m)
    d_sub = rng.beta(2.5, 4.0, m) * 0.40 + 0.08          # ~0.08-0.48
    d_ovt = 0.45 + rng.beta(2.0, 1.6, m) * 0.55          # ~0.45-1.0
    d = np.where(failing & ~overt, d_sub, d)
    d = np.where(overt, d_ovt, d)
    d = np.where(~failing, np.clip(rng.exponential(0.03, m), 0, 0.12), d)

    # ---- thyroxine therapy -------------------------------------------------------
    treated = failing & (rng.random(m) < np.where(overt, 0.40, 0.25))
    treated |= (~failing) & (rng.random(m) < 0.025)      # goitre / nodule suppression
    dose = np.where(treated, rng.gamma(6.0, 1.0 / 6.0, m), 0.0)  # in units of deficit
    replace = np.where(failing, dose * d, dose * 0.25)
    d_eff = np.clip(d - replace, 0.0, 1.0)
    excess = np.clip(replace - d, 0.0, None)              # over-replacement

    # ---- binding capacity (T4U) --------------------------------------------------
    log_t4u = rng.normal(0.0, 0.085, m)
    log_t4u += np.where(pregnant, np.log(1.45), 0.0)
    log_t4u += np.where(oestrogen, np.log(1.22), 0.0)
    log_t4u += -0.12 * ill_sev
    log_t4u += 0.07 * d_eff                                # TBG rises a little in hypothyroidism
    log_t4u += np.where(child, 0.05, 0.0)
    t4u = np.exp(log_t4u)

    # ---- TSH ---------------------------------------------------------------------
    log_tsh = np.log(1.4) + rng.normal(0, 0.50, m) + 0.006 * (age - 45)
    log_tsh += 5.6 * d_eff
    log_tsh += -5.5 * excess
    log_tsh += np.where(treated & failing, rng.normal(0, 0.5, m), 0.0)   # adherence noise
    recovering = ill & (rng.random(m) < 0.10)
    log_tsh += np.where(ill & ~recovering, -0.6 * ill_sev, 0.0)
    log_tsh += np.where(recovering, rng.uniform(0.4, 1.3, m), 0.0)
    log_tsh += rng.normal(0, 0.08, m)                       # assay noise
    tsh = np.exp(log_tsh)

    # ---- T4 ----------------------------------------------------------------------
    ft4_rel = 1.0 - 0.92 * d_eff ** 1.6 + 0.75 * excess
    ft4_rel = np.where(treated, ft4_rel * 1.10, ft4_rel)     # T4 therapy: higher T4 for a given TSH
    ft4_rel *= 1.0 - 0.15 * ill_sev
    ft4_rel *= np.where(pregnant, 0.92, 1.0)
    ft4_rel = np.clip(ft4_rel, 0.02, None)
    tt4 = 103.0 * ft4_rel * t4u ** 0.95 * np.exp(rng.normal(0, 0.13, m))

    # ---- T3 ----------------------------------------------------------------------
    t3_rel = 1.0 - 0.72 * d_eff ** 2.2 + 0.45 * excess
    t3_rel *= np.where(treated, 0.95, 1.0)
    t3_rel *= np.exp(-0.75 * ill_sev)                        # low-T3 syndrome
    t3_rel *= np.clip(1.0 - 0.004 * (age - 40), 0.80, 1.10)
    t3_rel *= np.where(child, 1.15, 1.0)
    t3 = 1.95 * t3_rel * t4u ** 0.6 * np.exp(0.35 * rng.normal(0, 0.13, m) + rng.normal(0, 0.12, m))

    # ---- diagnosis ---------------------------------------------------------------
    fti = tt4 / t4u
    logit = (3.0 * (np.log(tsh) - np.log(8.0))
             + 8.0 * (d_eff - 0.20)
             - 0.02 * (fti - 85.0)
             - 0.8 * ill_sev)                              # clinicians discount TSH in illness
    p_dx = sigmoid(logit)
    outcome = (rng.random(m) < p_dx).astype(int)

    # ---- bounds / reporting precision -------------------------------------------
    tsh = np.clip(tsh, 0.005, 530.0)
    t3 = np.clip(t3, 0.05, 10.6)
    tt4 = np.clip(tt4, 2.0, 430.0)
    t4u = np.clip(t4u, 0.25, 2.32)
    return tsh, t3, tt4, t4u, outcome


def fmt_tsh(x):
    if x < 1:
        return f"{x:.3f}"
    if x < 10:
        return f"{x:.2f}"
    return f"{x:.1f}"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    rng = np.random.default_rng(SEED)
    n_case = n // 2
    n_ctrl = n - n_case
    cases, ctrls = [], []
    got_c = got_n = 0
    while got_c < n_case or got_n < n_ctrl:
        cols = simulate_pool(rng, max(20 * n, 10000))
        y = cols[4]
        arr = np.column_stack(cols)
        if got_c < n_case:
            take = arr[y == 1][: n_case - got_c]
            cases.append(take)
            got_c += len(take)
        if got_n < n_ctrl:
            take = arr[y == 0][: n_ctrl - got_n]
            ctrls.append(take)
            got_n += len(take)
    data = np.vstack(cases + ctrls)
    data = data[rng.permutation(len(data))]

    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for tsh, t3, tt4, t4u, y in data:
            w.writerow([fmt_tsh(tsh), f"{t3:.1f}", f"{tt4:.0f}", f"{t4u:.2f}", int(y)])


if __name__ == "__main__":
    main()
