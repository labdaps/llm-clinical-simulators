"""Knowledge-only simulator: adult ICU admissions with principal diagnosis of cirrhosis.

Usage: python simulador.py 20000 saida.csv

Structure (all parameters are clinical priors, no patient data used):
  1. latents: etiology, presentation subtype, hepatic severity, shock, renal
     dysfunction, infection, bleeding, diabetes, CKD, ischemic hepatitis, pancreatitis
  2. labs conditional on latents (log-normal where right-skewed, clipped to bounds)
  3. outcome = Bernoulli(logistic(latents + lab residual information))
  4. test ordering with a separate random stream (panels go missing together)
"""
import csv
import sys

import numpy as np

SEED = 70707
COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
        "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
        "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]

# presentation subtypes
SUB = ["bleed", "enceph", "sepsis", "hrs", "aclf_ah", "other"]
P_SUB_ALC = [0.30, 0.21, 0.16, 0.13, 0.15, 0.05]
P_SUB_NON = [0.29, 0.25, 0.20, 0.17, 0.03, 0.06]
#                    bleed enceph sepsis hrs  aclf  other
MU_HEP = np.array([0.00, 0.10, 0.50, 0.70, 1.00, -0.60])
MU_SHOCK = np.array([0.30, -0.30, 0.80, 0.10, 0.20, -0.40])
MU_RENAL = np.array([0.00, 0.00, 0.40, 1.30, 0.40, -0.10])
MU_INF = np.array([-0.20, 0.20, 1.50, 0.20, 0.50, -0.30])
MU_BLEED = np.array([1.60, -0.30, -0.30, -0.30, -0.10, -0.30])
OUT_SUB = np.array([-0.25, -0.10, 0.20, 0.25, 0.20, -0.30])

INTERCEPT = -2.50


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=SEED):
    rng = np.random.default_rng(seed)          # clinical state, labs, outcome
    rng_ord = np.random.default_rng(seed + 1)  # test-ordering stream
    N = rng.standard_normal

    # ---------------- 1. latents ----------------
    alc = rng.random(n) < 0.60
    sub = np.where(alc,
                   rng.choice(6, size=n, p=P_SUB_ALC),
                   rng.choice(6, size=n, p=P_SUB_NON))
    is_ah = sub == 4
    age = np.where(alc, 53.5 + 10.0 * N(n), 60.5 + 11.5 * N(n))
    age = np.clip(np.rint(age), 18, 90).astype(int)
    male = (rng.random(n) < np.where(alc, 0.72, 0.57)).astype(int)
    agez = (age - 57.0) / 11.0
    dm = rng.random(n) < np.where(alc, 0.20, 0.42)       # NASH -> more diabetes
    ckd = rng.random(n) < sig(-2.3 + 0.4 * agez + 0.6 * dm)

    hep = MU_HEP[sub] + N(n)                                    # hepatic failure severity
    shock = MU_SHOCK[sub] + 0.45 * hep + 0.9 * N(n)             # circulatory failure / hypoperfusion
    inf = MU_INF[sub] + 0.20 * hep + 0.8 * N(n)                 # infection / inflammation
    bleed = MU_BLEED[sub] + 0.7 * N(n)                          # GI blood loss
    renal = MU_RENAL[sub] + 0.40 * hep + 0.35 * shock + 0.8 * ckd + 0.15 * agez + 0.8 * N(n)
    bleed_p = np.maximum(bleed, 0.0)
    isch = rng.random(n) < sig(-3.6 + 1.2 * shock)              # ischemic hepatitis
    panc = rng.random(n) < np.where(alc, 0.04, 0.012)           # concurrent pancreatitis

    # ---------------- 2. labs ----------------
    def ln(med, lin, sd, lo, hi):
        return np.clip(np.exp(np.log(med) + lin + sd * N(n)), lo, hi)

    bili = ln(2.8, 0.85 * hep + 0.50 * is_ah + 0.20 * alc + 0.15 * inf, 0.60, 0.2, 60.0)
    inr = np.clip(1.0 + np.exp(np.log(0.60) + 0.45 * hep + 0.15 * bleed_p + 0.12 * shock
                               + 0.5 * isch + 0.35 * N(n)), 0.9, 12.0)
    alb = np.clip(2.9 - 0.30 * hep - 0.15 * inf - 0.12 * bleed_p + 0.45 * N(n), 1.0, 5.0)
    plt = ln(95.0, -0.20 * hep - 0.15 * bleed_p + 0.10 * inf - 0.10 * shock, 0.55, 5.0, 600.0)
    hct = np.clip(29.5 - 3.6 * bleed - 0.8 * hep + 1.0 * male - 0.5 * renal + 4.5 * N(n), 10.0, 55.0)
    wbc = ln(8.5, 0.30 * inf + 0.25 * is_ah + 0.15 * shock + 0.10 * bleed_p - 0.05 * hep, 0.50, 0.5, 80.0)

    crea = ln(1.00, 0.50 * renal + 0.12 * male - 0.05 * agez, 0.25, 0.3, 15.0)
    bun = ln(22.0, 0.50 * renal + 0.30 * bleed_p + 0.08 * agez - 0.08 * hep, 0.35, 3.0, 200.0)
    lact = ln(1.9, 0.45 * shock + 0.20 * hep + 0.10 * bleed_p + 0.5 * isch, 0.45, 0.5, 25.0)
    na = np.clip(136.0 - 1.8 * hep - 1.2 * renal + 0.5 * bleed + 4.5 * N(n), 105.0, 162.0)
    k = np.clip(4.5 + 0.30 * renal + 0.15 * shock + 0.10 * bleed_p + 0.60 * N(n), 2.5, 8.5)
    llac = np.log(lact / 2.2)
    bic = np.clip(22.5 - 1.5 * renal - 3.0 * llac + 3.3 * N(n), 5.0, 40.0)
    ag = np.clip(13.0 + 3.2 * llac + 1.4 * renal - 0.8 * (2.9 - alb) + 2.4 * N(n), 4.0, 42.0)
    glu = ln(138.0, 0.38 * dm + 0.10 * shock + 0.08 * inf, 0.30, 45.0, 900.0)
    ca = np.clip(8.0 + 0.75 * (alb - 2.9) - 0.15 * renal - 0.15 * bleed_p + 0.55 * N(n), 5.0, 12.5)

    isch_mult = np.where(isch, rng.uniform(1.5, 3.8, n), 0.0)
    ast = ln(75.0, 0.30 * alc + 0.55 * is_ah + 0.30 * np.maximum(shock, 0) + 0.15 * hep + isch_mult,
             0.60, 10.0, 20000.0)
    ratio = np.where(isch, -0.35, np.where(alc, -0.75, -0.30)) + 0.40 * N(n)   # AST:ALT ~2 in alcohol
    alt = np.clip(ast * np.exp(ratio), 5.0, 15000.0)
    ldh = ln(280.0, 0.25 * shock + 0.15 * hep + 0.10 * inf + 0.6 * isch_mult / 2.5 + 0.10 * bleed_p,
             0.40, 90.0, 20000.0)
    lip = ln(40.0, 0.25 * alc + 0.30 * renal + np.where(panc, 2.3, 0.0), 0.75, 5.0, 8000.0)

    # ---------------- 3. outcome ----------------
    eta = (INTERCEPT + OUT_SUB[sub]
           + 0.50 * hep + 0.55 * shock + 0.35 * renal + 0.20 * inf
           + 0.32 * agez
           + 0.35 * llac                      # labs carry extra information beyond latents
           + 0.25 * np.log(bili / 2.8)
           + 0.35 * np.log(inr / 1.6)
           + 0.25 * np.log(crea / 1.3)
           - 0.03 * (na - 134.0)
           - 0.25 * (alb - 2.8)
           + 0.45 * isch
           + 0.15 * ckd)
    outcome = (rng.random(n) < sig(eta)).astype(int)

    # ---------------- 4. test ordering (separate stream) ----------------
    U = rng_ord.random
    thor = rng_ord.standard_normal(n)              # clinician/unit thoroughness
    acu = 0.5 * shock + 0.3 * hep + 0.3 * inf      # perceived acuity
    abd = rng_ord.random(n) < sig(-1.2 + 1.8 * panc + 0.3 * alc + 0.3 * (sub == 2))  # abdominal pain

    m_cbc = U(n) < 0.996
    m_chem = U(n) < 0.996
    m_ca = m_chem & (U(n) < sig(2.6 + 0.30 * acu + 0.5 * thor))
    m_inr = U(n) < sig(3.2 + 0.40 * acu + 0.35 * bleed_p + 0.4 * thor)
    m_lft = U(n) < sig(2.0 + 0.40 * hep + 0.30 * acu + 0.6 * thor)
    m_alb = np.where(m_lft, U(n) < sig(1.4 + 0.3 * thor), U(n) < 0.08)
    m_lac = U(n) < sig(0.6 + 0.90 * shock + 0.45 * inf + 0.40 * bleed_p + 0.4 * thor)
    m_ldh = U(n) < sig(-1.9 + 0.30 * acu + 0.35 * is_ah + 0.9 * isch + 0.3 * m_lft + 0.7 * thor)
    m_lip = U(n) < sig(-1.7 + 0.35 * alc + 1.6 * abd + 0.6 * m_lft + 0.6 * thor)

    def fmt(x, dec, mask):
        s = np.char.mod("%%.%df" % dec, x)
        return np.where(mask, s, "")

    out = {
        "age": age.astype(str), "male": male.astype(str),
        "wbc_max": fmt(wbc, 1, m_cbc), "hematocrit_min": fmt(hct, 1, m_cbc),
        "platelets_min": fmt(plt, 0, m_cbc),
        "bun_max": fmt(bun, 0, m_chem), "creatinine_max": fmt(crea, 1, m_chem),
        "glucose_max": fmt(glu, 0, m_chem), "calcium_min": fmt(ca, 1, m_ca),
        "sodium_min": fmt(na, 0, m_chem), "potassium_max": fmt(k, 1, m_chem),
        "bicarbonate_min": fmt(bic, 0, m_chem), "aniongap_max": fmt(ag, 0, m_chem),
        "lactate_max": fmt(lact, 1, m_lac),
        "ast_max": fmt(ast, 0, m_lft), "alt_max": fmt(alt, 0, m_lft),
        "bilirubin_max": fmt(bili, 1, m_lft), "albumin_min": fmt(alb, 1, m_alb),
        "ldh_max": fmt(ldh, 0, m_ldh), "inr_max": fmt(inr, 1, m_inr),
        "lipase_max": fmt(lip, 0, m_lip), "outcome": outcome.astype(str),
    }
    return [out[c] for c in COLS]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    path = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    cols = simulate(n)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(zip(*cols))


if __name__ == "__main__":
    main()
