# -*- coding: utf-8 -*-
"""
Knowledge-only simulator: adults admitted to ICU with principal diagnosis of
acute myocardial infarction (US tertiary academic hospital).

Usage:  python simulador.py N saida.csv

Structure (all parameters come from clinical knowledge, no patient data used):
  1. latent state : subtype / pathway, demographics, comorbidities, infarct size,
                    shock, cardiac arrest, infection, bleeding, hypoperfusion,
                    AKI, hepatic injury, inflammation/frailty
  2. labs         : worst value in the -6h..+24h window, conditional on latents
  3. outcome      : in-hospital death, logistic in latents + labs
  4. ordering     : which labs were measured (separate random stream)
"""
import csv
import sys

import numpy as np

SEED = 20261011

COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min",
        "potassium_max", "bicarbonate_min", "aniongap_max", "lactate_max",
        "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max",
        "inr_max", "lipase_max", "outcome"]

# decimals written per lab
DEC = {"wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
       "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1, "sodium_min": 0,
       "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0,
       "lactate_max": 1, "ast_max": 0, "alt_max": 0, "bilirubin_max": 1,
       "albumin_min": 1, "ldh_max": 0, "inr_max": 1, "lipase_max": 0}

# physiological bounds
BOUNDS = {"wbc_max": (0.5, 80), "hematocrit_min": (12, 58), "platelets_min": (5, 900),
          "bun_max": (3, 220), "creatinine_max": (0.3, 18), "glucose_max": (55, 1200),
          "calcium_min": (4.5, 12.5), "sodium_min": (108, 160),
          "potassium_max": (2.6, 9.5), "bicarbonate_min": (4, 45),
          "aniongap_max": (4, 45), "lactate_max": (0.4, 28), "ast_max": (8, 20000),
          "alt_max": (5, 15000), "bilirubin_max": (0.1, 40), "albumin_min": (1.0, 5.3),
          "ldh_max": (90, 20000), "inr_max": (0.8, 15), "lipase_max": (5, 5000)}

SUB_STEMI, SUB_NSTEMI, SUB_CABG, SUB_SECOND = 0, 1, 2, 3


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def bern(rng, p):
    return (rng.random(p.shape) < p).astype(float)


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_lat, s_lab, s_out, s_ord = ss.spawn(4)
    rl = np.random.default_rng(s_lat)   # latents
    rb = np.random.default_rng(s_lab)   # labs
    ro = np.random.default_rng(s_out)   # outcome
    rm = np.random.default_rng(s_ord)   # ordering / missingness

    # ------------------------------------------------------------------ latents
    # pathway: STEMI (primary PCI, CCU) / NSTEMI (CCU) / MI going to CABG
    # (cardiac surgery ICU) / MI complicating another critical illness (MICU)
    sub = rl.choice(4, size=n, p=[0.31, 0.39, 0.17, 0.13])
    is_stemi = (sub == SUB_STEMI).astype(float)
    is_nstemi = (sub == SUB_NSTEMI).astype(float)
    is_cabg = (sub == SUB_CABG).astype(float)
    is_sec = (sub == SUB_SECOND).astype(float)

    age_mu = np.array([63.0, 71.0, 68.0, 74.0])[sub]
    age_sd = np.array([13.0, 12.5, 10.0, 12.0])[sub]
    age = np.clip(np.rint(age_mu + age_sd * rl.standard_normal(n)), 18, 91)
    a10 = (age - 68.0) / 10.0

    p_male = expit(np.array([0.85, 0.40, 1.05, 0.15])[sub] - 0.28 * a10)
    male = bern(rl, p_male)

    frail = 0.35 * a10 + 0.6 * is_sec + 0.9 * rl.standard_normal(n)   # chronic burden

    diab = bern(rl, expit(-0.75 + 0.25 * is_nstemi + 0.45 * is_cabg + 0.2 * is_sec
                          - 0.25 * is_stemi + 0.15 * frail))
    ckd = bern(rl, expit(-2.2 + 0.55 * a10 + 0.7 * diab + 0.4 * frail
                         - 0.5 * is_stemi + 0.3 * is_sec))
    esrd = ckd * bern(rl, np.full(n, 0.14))
    chf = bern(rl, expit(-1.5 + 0.4 * a10 + 0.5 * ckd + 0.3 * diab + 0.4 * frail
                         - 0.6 * is_stemi))
    liver = bern(rl, expit(-3.7 + 0.5 * is_sec + 0.2 * frail))
    warf = bern(rl, expit(-3.0 + 0.4 * a10 + 0.8 * chf))

    # acute severity
    infarct = (0.8 * is_stemi - 0.1 * is_nstemi + 0.2 * is_cabg - 0.3 * is_sec
               + rl.standard_normal(n))                                # size of necrosis
    arrest = bern(rl, expit(-3.3 + 0.9 * is_stemi + 0.35 * infarct - 1.0 * is_cabg
                            + 0.3 * is_sec))
    shock = bern(rl, expit(-2.75 + 0.75 * infarct + 0.3 * a10 + 0.5 * chf
                           + 1.6 * arrest + 0.5 * is_sec - 0.2 * is_cabg
                           + 0.2 * diab))
    infect = bern(rl, expit(-3.1 + 2.6 * is_sec + 0.9 * arrest + 0.4 * shock
                            + 0.3 * frail))
    bleed = bern(rl, expit(-3.2 + 0.9 * is_sec + 0.5 * shock + 0.3 * warf + 0.2 * a10))

    # continuous hypoperfusion (drives lactate, acidosis, organ injury)
    hypo = (1.0 * shock + 1.3 * arrest + 0.55 * infect + 0.25 * is_cabg + 0.15 * bleed
            + 0.15 * infarct + 0.55 * rl.standard_normal(n))

    aki = expit(-2.3 + 1.0 * hypo + 0.9 * ckd + 0.3 * a10 + 0.3 * chf + 0.3 * diab
                + 0.4 * infect + 0.3 * is_cabg)
    aki = bern(rl, aki) * (1 - esrd)
    aki_sev = aki * np.exp(0.25 + 0.45 * rl.standard_normal(n) + 0.15 * np.clip(hypo, 0, 3))

    shock_liver = bern(rl, expit(-5.0 + 1.5 * np.clip(hypo, -1, 4) + 0.6 * chf + 0.8 * liver))
    congest = 0.6 * chf + 0.7 * shock + 0.4 * rl.standard_normal(n)     # hepatic congestion
    inflam = (0.5 * infarct + 1.2 * infect + 0.6 * arrest + 0.4 * shock + 0.5 * is_cabg
              + 0.7 * rl.standard_normal(n))

    # ------------------------------------------------------------------ labs
    z = lambda: rb.standard_normal(n)
    L = {}

    L["wbc_max"] = np.exp(np.log(10.3) + 0.17 * inflam + 0.33 * z()
                          - 0.04 * a10 + 0.25 * infect * z())

    hct = (39.5 * male + 36.0 * (1 - male) - 0.9 * a10 - 3.2 * ckd - 2.0 * esrd
           - 1.5 * chf - 8.5 * is_cabg - 6.5 * bleed - 2.0 * infect - 1.2 * shock
           - 1.0 * np.clip(frail, -2, 3) + 4.3 * z())
    L["hematocrit_min"] = hct

    L["platelets_min"] = np.exp(np.log(215) - 0.09 * male - 0.03 * a10 - 0.42 * is_cabg
                                - 0.45 * liver - 0.12 * infect - 0.10 * shock
                                - 0.10 * bleed + 0.05 * inflam + 0.33 * z()
                                - 0.35 * infect * shock * np.abs(z()))

    cr_base = np.exp(np.log(0.92) + 0.17 * male + 0.04 * a10 + 0.20 * z())
    cr_ckd = np.exp(ckd * (0.55 + 0.30 * z())) * np.where(esrd > 0, np.exp(1.05 + 0.35 * z()), 1.0)
    cr = cr_base * cr_ckd * np.exp(0.55 * aki_sev) * np.exp(0.06 * np.clip(hypo, -1, 3))
    L["creatinine_max"] = cr

    # BUN follows creatinine, plus prerenal / catabolic / GI-bleed / age component
    L["bun_max"] = np.exp(np.log(17.5) + 0.82 * np.log(cr / 0.95) + 0.09 * a10
                          + 0.18 * chf + 0.25 * bleed + 0.10 * infect + 0.10 * shock
                          - 0.25 * esrd - 0.10 * is_cabg + 0.28 * z())

    L["glucose_max"] = np.exp(np.log(138) + 0.42 * diab + 0.07 * infarct + 0.14 * shock
                              + 0.22 * arrest + 0.12 * is_cabg + 0.06 * infect
                              + 0.24 * z() + 0.22 * diab * np.abs(z()))

    alb = (3.75 - 0.10 * a10 - 0.50 * infect - 0.35 * is_sec - 0.45 * is_cabg
           - 0.45 * liver - 0.20 * shock - 0.15 * chf - 0.15 * ckd - 0.15 * bleed
           - 0.18 * np.clip(frail, -2, 3) + 0.40 * z())
    L["albumin_min"] = alb

    L["calcium_min"] = (8.55 + 0.55 * (np.clip(alb, 1.5, 5) - 3.6) - 0.35 * is_cabg
                        - 0.30 * shock - 0.25 * infect - 0.25 * arrest - 0.20 * aki
                        + 0.15 * esrd - 0.25 * bleed + 0.52 * z())

    L["sodium_min"] = (138.2 - 1.3 * chf - 0.9 * shock - 0.8 * infect - 0.6 * liver
                       - 0.012 * (np.clip(L["glucose_max"], 60, 800) - 140)
                       - 0.5 * ckd - 0.3 * a10 + 0.8 * is_cabg + 3.4 * z())

    lact = np.exp(np.log(1.45) + 0.42 * np.clip(hypo, -1.5, 5) + 0.30 * shock_liver
                  + 0.25 * liver + 0.10 * diab + 0.33 * z())
    L["lactate_max"] = lact

    lcr = np.log(np.clip(cr, 0.3, 18) / 0.95)
    lex = np.clip(lact - 1.6, -1.0, 20)                 # lactate excess
    L["bicarbonate_min"] = (24.3 - 0.85 * lex - 1.7 * np.clip(lcr, 0, 3) - 1.0 * shock
                            - 0.8 * infect - 0.8 * is_cabg + 1.2 * chf * (1 - shock)
                            + 2.9 * z())
    L["aniongap_max"] = (13.2 + 0.80 * lex + 2.1 * np.clip(lcr, 0, 3) + 1.5 * esrd
                         + 0.5 * diab + 0.6 * (np.clip(alb, 1.5, 5) - 3.6)
                         - 1.0 * is_cabg + 2.4 * z())
    L["potassium_max"] = (4.35 + 0.42 * np.clip(lcr, -0.3, 3) + 0.45 * esrd
                          + 0.035 * np.clip(24 - L["bicarbonate_min"], -5, 15)
                          + 0.25 * arrest + 0.20 * is_cabg + 0.10 * diab + 0.48 * z()
                          + 0.25 * np.abs(z()) * (aki + shock > 0))

    # myocardial necrosis releases AST and LDH; ALT only with hepatic injury
    hep = shock_liver * np.exp(2.3 + 0.9 * z())            # multiplicative ischemic hepatitis
    hepf = np.where(shock_liver > 0, hep, 1.0)
    L["ast_max"] = np.exp(np.log(52) + 0.62 * infarct + 0.35 * is_stemi + 0.25 * arrest
                          + 0.22 * np.clip(congest, -1, 3) + 0.30 * liver
                          + 0.10 * is_cabg + 0.62 * z()) * hepf
    L["alt_max"] = np.exp(np.log(27) + 0.16 * infarct + 0.20 * arrest
                          + 0.25 * np.clip(congest, -1, 3) + 0.25 * liver - 0.06 * a10
                          + 0.55 * z()) * np.where(shock_liver > 0, hep * 0.75, 1.0)
    L["bilirubin_max"] = np.exp(np.log(0.55) + 0.28 * np.clip(congest, -1, 3)
                                + 0.9 * liver + 0.45 * shock_liver + 0.20 * infect
                                + 0.15 * is_cabg + 0.08 * male + 0.45 * z())
    L["ldh_max"] = np.exp(np.log(300) + 0.42 * infarct + 0.25 * is_stemi + 0.20 * arrest
                          + 0.15 * infect + 0.10 * np.clip(hypo, -1, 4)
                          + 0.40 * z()) * np.where(shock_liver > 0, hep ** 0.6, 1.0)
    L["inr_max"] = (1.0 + np.exp(np.log(0.16) + 0.30 * np.clip(congest, -1, 3)
                                 + 0.9 * liver + 1.0 * shock_liver + 0.35 * infect
                                 + 0.45 * is_cabg + 0.25 * bleed + 0.55 * z())
                    + warf * np.exp(np.log(1.1) + 0.55 * z()))
    L["lipase_max"] = np.exp(np.log(32) + 0.35 * np.clip(lcr, 0, 3) + 0.15 * np.clip(hypo, -1, 4)
                             + 0.60 * z() + 1.6 * (rb.random(n) < 0.02))

    for k, (lo, hi) in BOUNDS.items():
        L[k] = np.clip(L[k], lo, hi)

    # ------------------------------------------------------------------ outcome
    lp = (-3.85
          + 0.50 * a10
          + 1.05 * shock + 1.30 * arrest + 0.60 * infect + 0.35 * bleed
          - 0.90 * is_cabg + 0.45 * is_sec + 0.15 * is_stemi
          + 0.30 * np.clip(frail, -2, 3) + 0.25 * liver + 0.25 * esrd
          + 0.75 * np.log(L["lactate_max"] / 1.5)
          + 0.45 * np.log(L["bun_max"] / 18.0)
          + 0.30 * aki
          - 0.045 * (L["bicarbonate_min"] - 24)
          - 0.45 * (L["albumin_min"] - 3.5)
          + 0.55 * shock_liver
          + 0.10 * np.clip(infarct, -2, 3))
    outcome = bern(ro, expit(lp))

    # ------------------------------------------------------------------ ordering
    # acuity as seen by the clinician at the bedside (drives suspicion-based tests)
    acu = (1.0 * shock + 1.0 * arrest + 0.8 * infect + 0.4 * bleed + 0.5 * aki
           + 0.3 * is_sec + 0.25 * np.clip(frail, -2, 3) + 0.5 * rm.standard_normal(n))

    M = {}
    # routine panels: essentially everyone; a few very short stays / transfers lack them
    m_cbc = bern(rm, np.full(n, 0.992))
    m_chem = bern(rm, np.full(n, 0.992))
    m_chem = np.maximum(m_chem, m_cbc * bern(rm, np.full(n, 0.5)))   # usually drawn together
    for k in ("hematocrit_min", "platelets_min"):
        M[k] = m_cbc
    M["wbc_max"] = m_cbc * bern(rm, np.full(n, 0.998))
    for k in ("bun_max", "creatinine_max", "sodium_min", "potassium_max",
              "bicarbonate_min"):
        M[k] = m_chem
    M["glucose_max"] = m_chem * bern(rm, np.full(n, 0.997))
    M["aniongap_max"] = m_chem * bern(rm, np.full(n, 0.995))
    # Ca/Mg/Phos add-on: very common in ICU, a bit less in stable CCU patients
    M["calcium_min"] = m_chem * bern(rm, expit(2.2 + 0.6 * acu + 0.8 * is_cabg + 0.4 * ckd))
    # coagulation: heparin, cath lab, surgery -> most patients
    M["inr_max"] = bern(rm, expit(1.7 + 0.5 * acu + 1.8 * is_cabg + 0.9 * warf
                                  + 0.4 * is_stemi + 0.8 * bleed))
    # lactate: blood-gas based; routine after cardiac surgery, otherwise on suspicion
    M["lactate_max"] = bern(rm, expit(-1.25 + 1.25 * acu + 2.3 * is_cabg + 0.6 * is_sec
                                      + 0.25 * np.clip(hypo, -1, 3)))
    # liver panel: AST/ALT/bilirubin ordered as one set
    m_lft = bern(rm, expit(-0.75 + 0.75 * acu + 0.5 * is_sec + 0.8 * liver - 0.5 * is_cabg
                           + 0.3 * chf + 0.25 * is_stemi))
    M["ast_max"] = m_lft
    M["alt_max"] = m_lft
    M["bilirubin_max"] = m_lft * bern(rm, np.full(n, 0.97))
    # albumin: mostly rides with the liver panel, rarely alone
    M["albumin_min"] = np.where(m_lft > 0,
                                bern(rm, expit(0.1 + 0.4 * acu + 0.5 * is_sec)),
                                bern(rm, expit(-3.3 + 0.5 * acu)))
    # LDH: old "cardiac enzymes" habit / hemolysis work-up; selective
    M["ldh_max"] = np.where(m_lft > 0,
                            bern(rm, expit(-0.9 + 0.35 * acu + 0.3 * is_stemi)),
                            bern(rm, expit(-3.4 + 0.3 * acu)))
    # lipase: abdominal / epigastric pain or undifferentiated sick patient
    M["lipase_max"] = np.where(m_lft > 0,
                               bern(rm, expit(-1.5 + 0.35 * acu + 0.6 * is_sec - 0.5 * is_cabg)),
                               bern(rm, expit(-4.2 + 0.3 * acu)))

    return age.astype(int), male.astype(int), L, M, outcome.astype(int)


def write_csv(path, n, seed=SEED):
    age, male, L, M, y = simulate(n, seed)
    labs = COLS[2:-1]
    cols = []
    for k in labs:
        d = DEC[k]
        fmt = "%d" if d == 0 else "%." + str(d) + "f"
        v = np.round(L[k], d)
        m = M[k] > 0
        if d == 0:
            cols.append([fmt % int(x) if mm else "" for x, mm in zip(v, m)])
        else:
            cols.append([fmt % x if mm else "" for x, mm in zip(v, m)])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            w.writerow([age[i], male[i]] + [c[i] for c in cols] + [y[i]])


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    write_csv(out, n)
