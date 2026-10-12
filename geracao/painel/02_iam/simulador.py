"""Knowledge-only simulator: ICU patients with acute myocardial infarction.

Usage: python simulador.py N saida.csv

Generative structure (no patient data used anywhere):
  1. latents  : MI subtype, age/sex, comorbid state, acute complications,
                continuous hypoperfusion and infarct-size factors
  2. labs     : worst value in first 24 h, conditional on latents
  3. outcome  : in-hospital death, logistic in latents + a few labs
  4. ordering : which labs were drawn (separate random stream)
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

DECIMALS = {"wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
            "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1,
            "sodium_min": 0, "potassium_max": 1, "bicarbonate_min": 0,
            "aniongap_max": 0, "lactate_max": 1, "ast_max": 0, "alt_max": 0,
            "bilirubin_max": 1, "albumin_min": 1, "ldh_max": 0, "inr_max": 1,
            "lipase_max": 0}

INTERCEPT = -4.00  # tuned once so that in-hospital mortality is about 12%


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def bern(rng, p):
    return (rng.random(p.shape) < p).astype(float)


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    r_lat, r_lab, r_out, r_ord = [np.random.default_rng(s) for s in ss.spawn(4)]

    # ------------------------------------------------------------ 1. latents
    # subtype: 0 = STEMI, 1 = NSTEMI type 1, 2 = type 2 / MI complicating
    # another critical illness (sepsis, respiratory failure, bleeding)
    sub = r_lat.choice(3, size=n, p=[0.36, 0.44, 0.20])
    stemi = (sub == 0).astype(float)
    type2 = (sub == 2).astype(float)

    age = r_lat.normal(np.array([64.0, 71.0, 73.0])[sub], np.array([13.0, 12.0, 12.5])[sub])
    age = np.clip(np.rint(age), 18, 96)
    ac = age - 68.0

    male = bern(r_lat, sig(0.65 - 0.030 * ac + 0.25 * stemi))
    dm = bern(r_lat, sig(-0.75 + 0.35 * (1 - stemi) - 0.008 * np.abs(ac)))
    ckd = bern(r_lat, sig(-1.75 + 0.035 * ac + 0.6 * dm + 0.3 * type2))
    esrd = ckd * bern(r_lat, np.full(n, 0.16))
    chf = bern(r_lat, sig(-1.5 + 0.030 * ac + 0.5 * ckd + 0.3 * dm + 0.4 * type2))
    liver = bern(r_lat, np.full(n, 0.03))
    warfarin = bern(r_lat, sig(-2.9 + 0.035 * ac + 0.6 * chf))
    frail = r_lat.normal(0, 1, n) + 0.035 * ac + 0.4 * ckd + 0.3 * chf + 0.4 * type2

    cabg = bern(r_lat, np.array([0.09, 0.27, 0.03])[sub] * np.where(age > 84, 0.3, 1.0))
    sepsis = bern(r_lat, np.array([0.05, 0.06, 0.42])[sub])
    arrest = bern(r_lat, np.array([0.09, 0.04, 0.05])[sub])
    shock = bern(r_lat, sig(-2.45 + 0.5 * stemi + 1.5 * arrest + 0.45 * chf
                            + 0.015 * ac + 1.0 * sepsis - 0.3 * cabg))
    # continuous hypoperfusion / acute severity factor
    h = (0.65 * r_lat.normal(0, 1, n) + 1.3 * shock + 0.9 * arrest
         + 0.55 * sepsis + 0.2 * chf)
    hp = np.maximum(h, 0.0)
    vent = bern(r_lat, sig(-1.9 + 2.6 * arrest + 1.3 * shock + 2.3 * cabg
                           + 0.9 * sepsis + 0.4 * type2 + 0.3 * h))
    aki = bern(r_lat, sig(-2.2 + 0.85 * h + 0.8 * ckd + 0.02 * ac + 0.4 * cabg
                          + 0.4 * sepsis)) * (1 - esrd)
    bleed = bern(r_lat, np.clip(0.05 + 0.10 * cabg + 0.06 * shock + 0.06 * type2, 0, 1))
    shockliver = bern(r_lat, sig(-4.3 + 1.3 * h + 0.9 * arrest + 0.4 * chf))
    infarct = r_lat.normal(0, 1, n) + 0.8 * stemi - 0.6 * type2  # myocardial necrosis
    pancreatitis = bern(r_lat, np.full(n, 0.012))

    # --------------------------------------------------------------- 2. labs
    N = lambda s=1.0: r_lab.normal(0, s, n)
    L = {}

    L["wbc_max"] = np.clip(11.3 * np.exp(0.10 * infarct + 0.28 * sepsis + 0.10 * h
                                         + 0.15 * cabg + 0.12 * arrest + N(0.33)), 0.4, 90)

    L["hematocrit_min"] = np.clip(
        36.0 + 2.6 * male - 3.2 * ckd - 1.5 * esrd - 1.0 * frail - 7.5 * cabg
        - 6.5 * bleed - 1.8 * sepsis - 0.8 * hp - 0.04 * ac + N(4.3), 13, 56)

    L["platelets_min"] = np.clip(
        212 * np.exp(-0.32 * cabg - 0.16 * sepsis - 0.55 * liver - 0.07 * hp
                     - 0.10 * bleed - 0.25 * shockliver - 0.003 * ac + N(0.34)), 6, 950)

    cr = (0.88 + 0.14 * male) * np.exp(0.004 * ac + N(0.20))
    cr = cr * np.where(ckd == 1, np.exp(0.55 + N(0.40)), 1.0)
    cr = np.where(esrd == 1, 6.0 * np.exp(N(0.35)), cr)
    cr = cr * np.where(aki == 1, np.exp(0.45 + 0.40 * np.abs(N()) + 0.10 * hp), 1.0)
    cr = cr * np.exp(0.05 * hp)
    L["creatinine_max"] = np.clip(cr, 0.3, 16)

    ratio = 18.5 * np.exp(0.15 * chf + 0.08 * hp + 0.004 * ac + 0.12 * bleed
                          + 0.10 * sepsis - 0.75 * esrd + N(0.33))
    L["bun_max"] = np.clip(cr * ratio, 3, 220)

    stress = 0.10 * hp + 0.14 * arrest + 0.08 * stemi + 0.10 * cabg + 0.06 * sepsis
    L["glucose_max"] = np.clip(
        132 * np.exp(0.42 * dm + stress + N(0.24) * (1 + 0.6 * dm)), 55, 1100)

    lact = np.clip(1.45 * np.exp(0.42 * h + 0.45 * arrest + 0.30 * cabg + 0.20 * sepsis
                                 + 0.30 * liver + 0.45 * shockliver + N(0.42)), 0.4, 28)
    L["lactate_max"] = lact

    logcr = np.log(L["creatinine_max"])
    acid = 0.9 * np.maximum(lact - 2.0, 0) + 1.6 * np.maximum(logcr, 0) + 1.0 * aki
    bic = np.clip(25.0 - np.minimum(acid, 16) + 1.0 * chf - 0.6 * sepsis - 0.8 * cabg
                  + N(2.7), 4, 45)
    L["bicarbonate_min"] = bic

    L["aniongap_max"] = np.clip(
        13.3 + 0.85 * np.maximum(lact - 1.5, 0) + 1.9 * np.maximum(logcr, 0)
        + 1.5 * esrd + 0.004 * np.maximum(L["glucose_max"] - 250, 0) - 0.8 * cabg
        + N(2.3), 4, 45)

    L["sodium_min"] = np.clip(
        137.8 - 1.3 * chf - 0.7 * frail - 1.5 * liver - 0.6 * sepsis - 0.5 * ckd
        - 0.006 * np.maximum(L["glucose_max"] - 150, 0) + N(3.2), 108, 165)

    L["potassium_max"] = np.clip(
        4.30 + 0.33 * logcr + 0.25 * aki + 0.03 * np.maximum(24 - bic, 0)
        + 0.25 * cabg + 0.10 * hp + 0.25 * np.abs(N()) * (1 + 0.5 * aki) + N(0.42),
        2.6, 9.0)

    alb = np.clip(3.65 - 0.30 * frail - 0.45 * sepsis - 0.50 * liver - 0.55 * cabg
                  - 0.12 * hp - 0.15 * chf - 0.008 * ac - 0.2 * bleed + N(0.42), 1.1, 5.3)
    L["albumin_min"] = alb

    L["calcium_min"] = np.clip(
        8.55 + 0.55 * (alb - 3.5) - 0.18 * hp - 0.20 * aki - 0.25 * esrd
        - 0.30 * cabg - 0.2 * bleed + N(0.48), 4.8, 12.5)

    sl = shockliver * np.exp(2.3 + N(0.9))  # multiplicative hepatocellular injury
    e_liv = N(0.35)                          # shared AST/ALT noise
    L["ast_max"] = np.clip(
        48 * np.exp(0.65 * infarct + 0.35 * stemi + 0.15 * hp + 0.5 * liver + 0.3 * arrest
                    + e_liv + N(0.45)) * np.where(shockliver == 1, sl, 1.0), 7, 20000)
    L["alt_max"] = np.clip(
        29 * np.exp(0.22 * infarct + 0.12 * hp + 0.3 * liver + 0.2 * arrest - 0.004 * ac
                    + e_liv + N(0.40)) * np.where(shockliver == 1, 0.7 * sl, 1.0), 4, 15000)

    L["bilirubin_max"] = np.clip(
        0.58 * np.exp(0.18 * hp + 1.0 * liver + 0.45 * shockliver + 0.22 * chf
                      + 0.2 * sepsis + 0.1 * cabg + N(0.50)), 0.1, 35)

    L["ldh_max"] = np.clip(
        310 * np.exp(0.42 * infarct + 0.2 * stemi + 0.15 * hp + 0.15 * sepsis
                     + N(0.38)) * np.where(shockliver == 1, np.sqrt(sl), 1.0), 90, 15000)

    L["inr_max"] = np.clip(
        1.14 * np.exp(0.05 * hp + 0.30 * liver + 0.35 * shockliver + 0.13 * cabg
                      + 0.10 * sepsis + 0.05 * chf + N(0.09))
        * np.where(warfarin == 1, np.exp(0.55 + N(0.35)), 1.0), 0.8, 14)

    L["lipase_max"] = np.clip(
        30 * np.exp(0.25 * np.maximum(logcr, 0) + 0.12 * hp + N(0.60))
        * np.where(pancreatitis == 1, np.exp(2.3 + N(0.7)), 1.0), 4, 6000)

    # ------------------------------------------------------------ 3. outcome
    z = np.log
    lin = (INTERCEPT
           + 0.050 * ac
           + 1.00 * shock + 0.95 * arrest + 0.70 * sepsis + 0.35 * type2
           + 0.55 * aki + 0.25 * ckd + 0.35 * esrd + 0.25 * chf + 0.70 * liver
           + 0.30 * frail + 0.40 * vent - 1.10 * cabg + 0.25 * bleed
           + 0.60 * shockliver + 0.25 * h + 0.10 * infarct
           # direct lab terms (information beyond the discrete latents)
           + 0.45 * z(lact / 1.5)
           + 0.30 * z(L["bun_max"] / 22.0)
           - 0.35 * (alb - 3.4)
           - 0.035 * (bic - 23.0)
           + 0.20 * z(L["wbc_max"] / 11.5)
           + 0.15 * z(L["glucose_max"] / 150.0) * (1 - dm)
           + 0.020 * np.abs(L["sodium_min"] - 138.0))
    outcome = bern(r_out, sig(lin))

    # ----------------------------------------------- 4. test-ordering model
    # workup intensity: how hard the team is looking, driven by how sick
    w = 0.7 * h + 0.5 * sepsis + 0.4 * vent + 0.3 * type2 + r_ord.normal(0, 1, n)
    U = lambda p: r_ord.random(n) < p

    cbc = U(np.where(w > 0, 0.996, 0.988))
    chem = U(np.where(w > 0, 0.996, 0.988))
    both_missed = U(np.full(n, 0.004))            # no blood drawn in window at all
    cbc &= ~both_missed
    chem &= ~both_missed
    drop = lambda: ~U(np.full(n, 0.003))          # isolated cancelled/hemolysed result

    ca = chem & U(sig(1.7 + 0.45 * w + 1.2 * cabg + 0.5 * aki + 0.6 * esrd))
    coag = U(sig(1.15 + 0.35 * w + 1.3 * cabg + 0.45 * stemi + 1.2 * warfarin
                 + 0.6 * bleed + 0.6 * liver))
    lac = U(sig(-1.75 + 0.95 * h + 1.5 * vent + 0.9 * sepsis + 0.9 * cabg
                + 0.6 * shock + 0.3 * r_ord.normal(0, 1, n)))
    lft = U(sig(-0.95 + 0.55 * w + 0.4 * sepsis + 1.0 * liver + 0.4 * shock
                + 0.4 * arrest + 0.8 * shockliver - 0.5 * cabg + 0.3 * type2))
    bil = lft & U(np.full(n, 0.97))
    albm = np.where(lft, U(sig(0.3 + 0.3 * w + 0.4 * frail * 0.5)),
                    U(sig(-2.9 + 0.3 * w + 0.5 * sepsis)))
    ldhm = U(sig(-2.9 + 0.35 * w + 0.9 * lft + 0.5 * bleed + 0.3 * type2))
    lipm = U(sig(-3.5 + 0.30 * w + 1.3 * lft + 0.4 * sepsis + 1.5 * pancreatitis
                 - 0.8 * cabg))

    measured = {
        "wbc_max": cbc & drop(), "hematocrit_min": cbc, "platelets_min": cbc & drop(),
        "bun_max": chem & drop(), "creatinine_max": chem, "glucose_max": chem,
        "sodium_min": chem, "potassium_max": chem, "bicarbonate_min": chem & drop(),
        "aniongap_max": chem & drop(), "calcium_min": ca, "lactate_max": lac,
        "ast_max": lft, "alt_max": lft, "bilirubin_max": bil, "albumin_min": albm,
        "ldh_max": ldhm, "inr_max": coag, "lipase_max": lipm,
    }
    # a patient with nothing measured still has a bedside glucose in practice;
    # anion gap cannot exist without bicarbonate
    measured["aniongap_max"] &= measured["bicarbonate_min"]

    return age.astype(int), male.astype(int), L, measured, outcome.astype(int)


def write_csv(path, n):
    age, male, L, M, y = simulate(n)
    cols = {}
    for c in COLS[2:-1]:
        d = DECIMALS[c]
        v = np.round(L[c], d)
        txt = np.array([f"{x:.{d}f}" for x in v], dtype=object)
        txt[~M[c]] = ""
        cols[c] = txt
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(COLS)
        for i in range(n):
            wr.writerow([age[i], male[i]] + [cols[c][i] for c in COLS[2:-1]] + [y[i]])


if __name__ == "__main__":
    n_rows = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    write_csv(out, n_rows)
