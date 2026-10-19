#!/usr/bin/env python3
# Knowledge-only synthetic ICU cohort simulator (first 24 h labs, ICU mortality).
import sys
import numpy as np

SEED = 20240611
TARGET_RATE = 0.095

HEADER = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
          "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
          "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
          "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]

NAMES = ["cardsurg", "surg", "trauma", "sepsis", "resp", "cardmed", "neuro", "gi_liver", "metab", "other"]
PROBS = [0.13, 0.14, 0.07, 0.17, 0.12, 0.12, 0.11, 0.06, 0.04, 0.04]
AGE_MU = [67, 62, 48, 66, 65, 70, 63, 57, 45, 56]
AGE_SD = [10, 15, 20, 16, 15, 13, 16, 14, 18, 18]
MALE_P = [0.70, 0.55, 0.70, 0.53, 0.52, 0.58, 0.53, 0.62, 0.50, 0.52]
SEV_MU = [-0.7, -0.2, 0.0, 0.6, 0.5, 0.2, 0.1, 0.4, -0.3, 0.0]
CAT_OFF = [-1.2, -0.2, -0.1, 0.2, 0.4, 0.1, 0.6, 0.0, -1.0, -0.3]


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def pos(x):
    return np.maximum(x, 0.0)


def simulate(n):
    rng = np.random.default_rng(SEED)
    rmiss = np.random.default_rng(SEED + 1013)  # separate stream for test ordering

    p = np.array(PROBS, dtype=float)
    p = p / p.sum()
    cat = rng.choice(len(NAMES), size=n, p=p)
    C = {nm: (cat == i).astype(float) for i, nm in enumerate(NAMES)}

    age = np.clip(rng.normal(np.array(AGE_MU, float)[cat], np.array(AGE_SD, float)[cat]), 18, 97)
    age = np.round(age)
    male = (rng.random(n) < np.array(MALE_P)[cat]).astype(int)

    # comorbid / subtype latents
    u = [rng.random(n) for _ in range(10)]
    ckd = (u[0] < sig(-2.3 + 0.04 * (age - 60) + 0.6 * C["cardmed"] + 0.3 * C["sepsis"])).astype(float)
    esrd = (u[1] < 0.025 + 0.02 * C["sepsis"] + 0.02 * C["cardmed"]).astype(float)
    ckd = np.maximum(ckd, esrd)
    dka = ((C["metab"] == 1) & (u[2] < 0.55)).astype(float)
    diabetes = np.maximum((u[3] < sig(-1.1 + 0.02 * (age - 60) + 0.4 * C["cardsurg"])).astype(float), dka)
    cirrhosis = (u[4] < 0.03 + 0.42 * C["gi_liver"] + 0.03 * C["sepsis"]).astype(float)
    malig = (u[5] < 0.10 + 0.06 * C["sepsis"] + 0.08 * C["surg"] + 0.05 * C["resp"] - 0.05 * C["trauma"]).astype(float)
    chf = (u[6] < 0.08 + 0.30 * C["cardmed"] + 0.10 * C["cardsurg"] + 0.05 * C["resp"]).astype(float)
    anticoag = (u[7] < 0.06 + 0.08 * C["cardmed"] + 0.04 * C["neuro"]).astype(float)
    pancreat = (((C["other"] == 1) & (u[8] < 0.30)) | ((C["gi_liver"] == 1) & (u[8] < 0.15))).astype(float)
    gibleed = ((C["gi_liver"] == 1) & (u[9] < 0.60) & (pancreat == 0)).astype(float)

    # severity and organ dysfunction latents
    s = (np.array(SEV_MU)[cat] + 0.012 * (age - 60) + 0.25 * malig + 0.2 * ckd + 0.3 * cirrhosis
         + 0.3 * pancreat + rng.normal(0, 1, n))
    shock = (0.6 * s + 0.7 * C["sepsis"] + 0.3 * C["cardmed"] + 0.2 * C["cardsurg"] + 0.3 * C["gi_liver"]
             + 0.3 * C["trauma"] + 0.3 * dka + rng.normal(0, 0.8, n))
    renal = 0.5 * s + 0.35 * shock + 0.3 * C["sepsis"] + 0.3 * dka + 0.2 * chf + rng.normal(0, 0.8, n)
    liver = (0.3 * s + 0.3 * pos(shock) + 1.5 * cirrhosis + 0.3 * C["gi_liver"] + 0.2 * chf
             + rng.normal(0, 0.8, n)) - 0.4
    coag = 0.3 * s + 0.4 * liver + 0.3 * C["sepsis"] + 0.2 * C["trauma"] + rng.normal(0, 0.8, n)
    inflam = 0.4 * s + 1.0 * C["sepsis"] + 0.4 * pancreat + 0.3 * C["trauma"] + rng.normal(0, 0.8, n)

    # ---- laboratory values ----
    wbc = 10.0 * np.exp(0.25 * inflam + 0.1 * s + 0.15 * (C["surg"] + C["trauma"] + C["cardsurg"]) + rng.normal(0, 0.35, n))
    leukopenia = (rng.random(n) < 0.03 + 0.05 * C["sepsis"] + 0.08 * malig)
    wbc = np.where(leukopenia, wbc * np.exp(rng.normal(np.log(0.3), 0.4, n)), wbc)
    wbc = np.clip(wbc, 0.1, 150)

    hct = (32.5 - 5.0 * C["cardsurg"] - 5.0 * gibleed - 2.5 * C["trauma"] - 1.0 * s - 1.5 * ckd
           - 1.5 * malig - 1.0 * cirrhosis + 3.0 * dka + 1.5 * male + rng.normal(0, 4.5, n))
    hct = np.clip(hct, 12, 60)

    plt = 210.0 * np.exp(-0.30 * coag - 0.30 * C["cardsurg"] - 0.45 * cirrhosis - 0.2 * malig * (rng.random(n) < 0.4)
                         + rng.normal(0, 0.38, n))
    plt = np.clip(plt, 3, 1200)

    cr_base = np.where(male == 1, 1.0, 0.8) * np.exp(rng.normal(0, 0.18, n))
    cr_base = cr_base * np.exp(ckd * (0.7 + rng.normal(0, 0.3, n)))
    cr = cr_base * np.exp(0.5 * pos(renal) + rng.normal(0, 0.1, n))
    cr = np.where(esrd == 1, np.exp(rng.normal(np.log(6.5), 0.35, n)), cr)
    cr = np.clip(cr, 0.2, 20)

    bun = 14.0 * (cr / 0.9) ** 0.75 * np.exp(0.45 * gibleed + 0.1 * s + 0.15 * chf + rng.normal(0, 0.3, n))
    bun = np.clip(bun, 2, 250)

    glu = 135.0 * np.exp(0.10 * s + 0.28 * diabetes + 0.10 * C["cardsurg"] + 0.08 * pos(shock) + rng.normal(0, 0.28, n))
    glu = np.where(dka == 1, np.exp(rng.normal(np.log(520), 0.35, n)), glu)
    glu = np.clip(glu, 40, 1500)

    alb = (3.4 - 0.22 * s - 0.25 * inflam - 0.5 * cirrhosis - 0.2 * malig - 0.2 * C["cardsurg"]
           + 0.2 * C["metab"] + rng.normal(0, 0.4, n))
    alb = np.clip(alb, 1.0, 5.2)

    ca = 8.3 + 0.6 * (alb - 3.3) - 0.15 * pos(renal) - 0.4 * pancreat + 0.4 * (esrd * 0) + rng.normal(0, 0.45, n)
    ca = np.clip(ca, 4.5, 13.5)

    na = (138.5 - 3.0 * cirrhosis - 1.5 * chf - 1.5 * dka + 1.0 * C["neuro"] + 0.4 * s * C["neuro"]
          + rng.normal(0, 3.3, n))
    hypo = rng.random(n) < 0.04
    na = np.where(hypo, na - np.abs(rng.normal(8, 5, n)), na)
    hyper = rng.random(n) < (0.02 + 0.02 * pos(s))
    na = np.where(hyper, na + np.abs(rng.normal(7, 4, n)), na)
    na = np.clip(na, 105, 175)

    k = 4.2 * np.exp(0.05 * pos(renal) + 0.04 * ckd + 0.10 * esrd + 0.12 * dka + 0.03 * pos(shock)
                     + rng.normal(0, 0.10, n))
    k = np.clip(k, 2.2, 9.0)

    lac = 1.5 * np.exp(0.45 * shock + 0.25 * pos(shock - 1.5) ** 1.5 + 0.3 * C["cardsurg"] - 0.15
                       + rng.normal(0, 0.33, n))
    lac = np.clip(lac, 0.3, 30)

    hco3 = (24.0 - 1.2 * (lac - 1.5) - 1.2 * pos(renal) - 1.5 * esrd - 11.0 * dka + 1.5 * C["resp"] * (rng.random(n) < 0.3) * 3
            + rng.normal(0, 2.6, n))
    hco3 = np.clip(hco3, 3, 45)

    ag = 12.5 + 0.8 * (lac - 1.5) + 0.7 * pos(renal) + 2.0 * esrd + 11.0 * dka + 0.5 * (alb - 3.3) + rng.normal(0, 2.0, n)
    ag = np.clip(ag, 3, 50)

    ast = 28.0 * np.exp(0.45 * liver + 0.7 * pos(shock - 1.5) + 0.3 * C["trauma"] + 0.4 * C["cardsurg"]
                        + rng.normal(0, 0.55, n))
    ast = np.clip(ast, 5, 15000)
    alt = ast * np.exp(-0.15 - 0.45 * cirrhosis - 0.3 * C["cardsurg"] + rng.normal(0, 0.4, n))
    alt = np.clip(alt, 3, 10000)

    bili = 0.65 * np.exp(0.5 * liver + 0.9 * cirrhosis + 0.1 * C["sepsis"] + rng.normal(0, 0.45, n))
    bili = np.clip(bili, 0.1, 50)

    ldh = 240.0 * np.exp(0.25 * liver + 0.3 * pos(shock) + 0.3 * malig + 0.2 * C["cardsurg"] + 0.15 * C["trauma"]
                         + rng.normal(0, 0.35, n))
    ldh = np.clip(ldh, 80, 20000)

    inr = (1.0 + 0.2 * np.exp(0.6 * coag + 1.0 * cirrhosis + rng.normal(0, 0.45, n)) + 0.2 * C["cardsurg"])
    inr = inr + anticoag * np.exp(rng.normal(np.log(1.4), 0.4, n))
    inr = np.clip(inr, 0.8, 15)

    lip = 32.0 * np.exp(0.15 * s + 0.2 * pos(renal) + rng.normal(0, 0.7, n))
    lip = np.where(pancreat == 1, np.exp(rng.normal(np.log(900), 0.9, n)), lip)
    lip = np.clip(lip, 3, 20000)

    # ---- outcome model ----
    lp_core = (0.75 * s + 0.025 * (age - 65) + 0.30 * shock + 0.20 * renal + 0.20 * liver + 0.15 * coag
               + 0.45 * malig + 0.4 * cirrhosis + 0.2 * chf + np.array(CAT_OFF)[cat] + 0.35 * C["neuro"] * s
               + 0.35 * np.log(lac / 1.5) + 0.30 * np.log(bun / 18.0) - 0.35 * (alb - 3.3)
               + 0.06 * pos(133 - na) + 0.10 * pos(na - 146) + 0.25 * np.log(inr)
               + 0.3 * pos(np.log(wbc / 12.0)) + 0.4 * pos(np.log(4.0 / wbc)) + 0.25 * pos(np.log(150.0 / plt))
               + 0.05 * pos(20 - hco3) + 0.15 * pos(np.log(bili / 1.0)) + 0.2 * pos(k - 5.5)
               - 0.15 * pancreat)
    lo, hi = -15.0, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sig(mid + lp_core).mean() < TARGET_RATE:
            lo = mid
        else:
            hi = mid
    b0 = 0.5 * (lo + hi)
    prob = sig(b0 + lp_core)
    outcome = (rng.random(n) < prob).astype(int)

    # ---- test-ordering model (separate stream) ----
    def R():
        return rmiss.random(n)
    sp = pos(s)
    bmp = R() < 0.985
    m_bun = bmp & (R() < 0.997)
    m_cr = m_bun & (R() < 0.999)
    m_glu = bmp & (R() < 0.995)
    m_na = bmp & (R() < 0.998)
    m_k = bmp & (R() < 0.997)
    m_hco3 = bmp & (R() < 0.995)
    m_ag = m_na & m_hco3 & (R() < 0.99)
    m_ca = bmp & (R() < sig(1.9 + 0.4 * sp + 0.8 * C["cardsurg"] + 0.5 * pancreat))
    cbc = R() < 0.98
    m_wbc = cbc & (R() < 0.997)
    m_hct = cbc & (R() < 0.999)
    m_plt = cbc & (R() < 0.997)
    m_lac = R() < sig(-0.9 + 1.0 * shock + 1.2 * C["sepsis"] + 1.0 * C["cardsurg"] + 0.3 * s
                      + 0.5 * C["trauma"] + 0.5 * dka + 0.3 * C["gi_liver"] - 0.5 * C["neuro"])
    lft = R() < sig(-0.9 + 0.5 * s + 1.2 * C["sepsis"] + 2.2 * C["gi_liver"] + 1.5 * cirrhosis
                    + 0.5 * C["trauma"] + 0.4 * C["metab"] - 1.0 * C["cardsurg"] + 0.6 * pos(liver - 1.0)
                    + 1.0 * pancreat)
    m_ast = lft & (R() < 0.98)
    m_alt = lft & (R() < 0.98)
    m_bili = lft & (R() < 0.985)
    m_alb = np.where(lft, R() < sig(0.6 + 0.3 * sp), R() < sig(-2.2 + 0.3 * sp + 0.5 * C["sepsis"]))
    m_ldh = R() < sig(-2.4 + 0.4 * sp + 0.8 * malig + 0.5 * pos(liver) + 0.5 * C["gi_liver"] + 0.6 * lft
                      + 0.4 * C["trauma"] + 0.4 * C["sepsis"])
    m_inr = R() < sig(0.1 + 2.0 * C["cardsurg"] + 1.2 * C["gi_liver"] + 1.0 * cirrhosis + 0.4 * s + 1.2 * anticoag
                      + 0.5 * C["sepsis"] + 0.6 * C["neuro"] + 0.8 * C["trauma"] + 0.5 * lft - 0.3 * C["metab"])
    m_lip = R() < sig(-2.8 + 4.0 * pancreat + 1.2 * C["gi_liver"] + 0.3 * sp + 0.8 * lft + 0.5 * dka)

    cols = [
        (age, 0, None), (male.astype(float), 0, None),
        (wbc, 1, m_wbc), (hct, 1, m_hct), (plt, 0, m_plt), (bun, 0, m_bun), (cr, 1, m_cr),
        (glu, 0, m_glu), (ca, 1, m_ca), (na, 0, m_na), (k, 1, m_k), (hco3, 0, m_hco3),
        (ag, 0, m_ag), (lac, 1, m_lac), (ast, 0, m_ast), (alt, 0, m_alt), (bili, 1, m_bili),
        (alb, 1, m_alb), (ldh, 0, m_ldh), (inr, 1, m_inr), (lip, 0, m_lip),
        (outcome.astype(float), 0, None),
    ]
    str_cols = []
    for vals, dec, mask in cols:
        if mask is None:
            str_cols.append([f"{v:.{dec}f}" for v in vals])
        else:
            str_cols.append([(f"{v:.{dec}f}" if m else "") for v, m in zip(vals, mask)])
    return str_cols, outcome, b0


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    str_cols, outcome, b0 = simulate(n)
    with open(out, "w", newline="") as f:
        f.write(",".join(HEADER) + "\n")
        for i in range(n):
            f.write(",".join(c[i] for c in str_cols) + "\n")
    sys.stderr.write(f"wrote {n} rows to {out}; outcome rate {outcome.mean():.4f}; intercept {b0:.3f}\n")


if __name__ == "__main__":
    main()
