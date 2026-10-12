#!/usr/bin/env python
"""Knowledge-only simulator: adult ICU admissions with principal diagnosis of
pulmonary embolism. Usage: python simulador.py N saida.csv

Structure (generative / causal):
  1. latents  : demographics, comorbid state, PE risk class, haemodynamic
                severity, organ dysfunctions, complications
  2. labs     : conditional on the latents (log-normal / skewed, correlated)
  3. outcome  : in-hospital death = f(latents, labs)
  4. ordering : which labs were measured (separate random stream)
No patient data were used; every number is a prior from clinical knowledge.
"""
import csv
import sys

import numpy as np

SEED_PATIENT = 20261011
SEED_ORDER = 77061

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


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n):
    rng = np.random.default_rng(SEED_PATIENT)
    N = rng.standard_normal
    U = rng.random

    # ------------------------------------------------------------ 1. latents
    # age: a younger provoked group (OCP, trauma, post-partum, thrombophilia)
    # and an older group (cancer, immobility, cardiopulmonary disease)
    young = U(n) < 0.22
    age = np.where(young, 40 + 11 * N(n), 66 + 13 * N(n))
    age = np.clip(np.round(age), 18, 97)
    a10 = (age - 62) / 10.0
    male = (U(n) < 0.52).astype(int)

    cancer = U(n) < sig(-1.35 + 0.30 * a10)                 # active malignancy ~22%
    metast = cancer & (U(n) < 0.45)
    ckd = U(n) < sig(-2.3 + 0.45 * a10)
    liver = U(n) < 0.035                                   # chronic liver disease
    diabetes = U(n) < sig(-1.35 + 0.25 * a10)
    cardiopulm = U(n) < sig(-1.6 + 0.45 * a10)             # CHF / COPD
    postop = U(n) < 0.20                                   # recent surgery/trauma
    warfarin = U(n) < 0.09                                 # prior VTE / AF on VKA
    frailty = 0.35 * a10 + 0.8 * cancer + 0.5 * metast + 0.4 * ckd \
        + 0.4 * cardiopulm + 0.7 * N(n)

    # PE risk class (ESC): 0 low / monitoring or catheter-directed therapy,
    # 1 intermediate (RV strain), 2 high-risk (shock / massive)
    pm = sig(-2.55 + 0.10 * a10 + 0.35 * cardiopulm + 0.2 * metast)
    r = U(n)
    cls = np.where(r < pm, 2, np.where(r < pm + 0.54, 1, 0))
    massive = cls == 2
    # continuous haemodynamic severity (RV failure -> low output)
    sev = np.select([cls == 2, cls == 1], [2.1 + 0.8 * N(n), 0.45 + 0.7 * N(n)],
                    -0.55 + 0.6 * N(n))
    sev = sev + 0.25 * cardiopulm + 0.10 * a10
    arrest = massive & (U(n) < sig(-1.6 + 0.6 * (sev - 2.1)))
    sev = sev + 1.0 * arrest
    sp = np.maximum(sev, 0.0)                              # hypoperfusion part

    # concurrent infection / pulmonary infarct with pneumonia, sepsis
    infect = U(n) < sig(-2.2 + 0.3 * sp + 0.4 * cancer + 0.3 * postop)
    # systemic thrombolysis and major bleeding
    lysis = U(n) < np.select([cls == 2, cls == 1], [0.45, 0.08], 0.01)
    bleed = U(n) < (0.035 + 0.07 * lysis + 0.03 * postop + 0.02 * cancer)
    # organ dysfunction
    aki = U(n) < sig(-2.4 + 0.75 * sp + 0.7 * ckd + 0.2 * a10 + 0.5 * infect)
    shock_liver = U(n) < sig(-5.2 + 1.25 * sp + 0.8 * arrest + 0.5 * liver)
    pancreatitis = U(n) < 0.012
    neutropenic = cancer & (U(n) < 0.06)

    # ------------------------------------------------------------- 2. labs
    z_inflam = N(n)            # shared acute-phase factor
    z_hep = N(n)               # shared hepatocellular factor
    z_ren = N(n)               # shared renal factor

    lactate = np.exp(np.log(1.45) + 0.36 * sp + 0.05 * sev + 0.75 * arrest
                     + 0.25 * liver + 0.25 * infect + 0.30 * shock_liver
                     + 0.38 * N(n))
    lactate = np.clip(lactate, 0.4, 28)

    albumin = 3.65 - 0.22 * frailty - 0.25 * cancer - 0.45 * liver \
        - 0.12 * sp - 0.25 * infect - 0.15 * postop - 0.12 * z_inflam \
        + 0.42 * N(n)
    albumin = np.clip(albumin, 1.2, 5.2)

    creat = np.exp(np.log(0.82) + 0.16 * male + 0.04 * a10 + 0.85 * ckd
                   + aki * (0.45 + 0.35 * np.abs(N(n))) + 0.06 * sp
                   + 0.20 * z_ren + 0.12 * N(n))
    esrd = ckd & (U(n) < 0.12)
    creat = np.where(esrd, creat * 2.2, creat)
    creat = np.clip(creat, 0.3, 14)

    bun = np.exp(np.log(15.5) + 0.80 * np.log(creat / 0.9) + 0.07 * a10
                 + 0.10 * sp + 0.15 * bleed + 0.12 * cardiopulm
                 + 0.10 * z_ren + 0.28 * N(n))
    bun = np.clip(bun, 3, 180)

    wbc = np.exp(np.log(10.3) + 0.07 * sp + 0.30 * infect + 0.12 * postop
                 + 0.20 * arrest + 0.10 * z_inflam + 0.33 * N(n))
    wbc = np.where(neutropenic, wbc * 0.15, wbc)
    wbc = np.clip(wbc, 0.1, 90)

    hct = 36.5 + 1.8 * male - 3.5 * cancer - 3.0 * ckd - 3.0 * postop \
        - 1.0 * frailty - 0.5 * sp - 7.5 * bleed - 1.5 * infect \
        + 1.5 * cardiopulm * (U(n) < 0.3) + 5.2 * N(n)
    hct = np.clip(hct, 12, 60)

    plt_ = np.exp(np.log(205) - 0.12 * cancer - 0.50 * liver - 0.07 * sp
                  - 0.20 * shock_liver - 0.10 * infect + 0.10 * z_inflam
                  - 0.06 * a10 + 0.38 * N(n))
    hit_dic = U(n) < (0.01 + 0.05 * arrest + 0.03 * infect)
    plt_ = np.where(hit_dic, plt_ * 0.35, plt_)
    plt_ = np.where(neutropenic, plt_ * 0.4, plt_)
    plt_ = np.clip(plt_, 4, 1100)

    glucose = np.exp(np.log(128) + 0.38 * diabetes + 0.07 * sp + 0.20 * arrest
                     + 0.08 * infect + 0.25 * N(n)
                     + 0.25 * diabetes * np.abs(N(n)))
    glucose = np.clip(glucose, 55, 900)

    calcium = 8.55 + 0.55 * (albumin - 3.5) - 0.12 * sp - 0.25 * aki \
        - 0.3 * arrest + 0.45 * N(n)
    hypercal = metast & (U(n) < 0.05)
    calcium = np.where(hypercal, calcium + 2.2, calcium)
    calcium = np.clip(calcium, 4.8, 14.5)

    sodium = 138.2 - 0.9 * cancer - 1.0 * cardiopulm - 2.0 * liver \
        - 0.3 * a10 - 0.4 * sp - 0.008 * (glucose - 130) + 3.0 * N(n)
    sodium = sodium - (U(n) < 0.10) * rng.exponential(5.0, n)   # SIADH tail
    sodium = sodium + (U(n) < 0.02) * rng.exponential(5.0, n)
    sodium = np.clip(sodium, 108, 165)

    acid = np.maximum(lactate - 2.0, 0.0)
    potassium = 4.25 + 0.45 * np.log(creat / 0.9) + 0.06 * acid \
        + 0.4 * arrest + 0.15 * diabetes + 0.42 * N(n) \
        + 0.25 * np.abs(N(n)) * (U(n) < 0.25)
    potassium = np.clip(potassium, 2.6, 8.5)

    bicarb = 23.8 - 0.95 * np.minimum(acid, 14) - 1.6 * np.log(creat / 0.9) \
        + 2.2 * cardiopulm * (U(n) < 0.4) - 0.5 * sp - 0.8 * infect \
        + 2.7 * N(n)
    bicarb = np.clip(bicarb, 4, 45)

    aniongap = 13.2 + 0.85 * np.minimum(acid, 16) + 2.2 * np.log(creat / 0.9) \
        + 0.9 * (albumin - 3.5) + 0.3 * sp + 0.004 * (glucose - 130) \
        + 2.3 * N(n)
    aniongap = np.clip(aniongap, 4, 45)

    sl_mag = shock_liver * (2.0 + 0.9 * np.abs(N(n)))          # log scale
    congest = 0.22 * sp + 0.25 * arrest
    ast = np.exp(np.log(29) + congest + 0.55 * liver + sl_mag + 0.15 * infect
                 + 0.40 * z_hep + 0.35 * N(n))
    alt = np.exp(np.log(25) + 0.9 * congest + 0.35 * liver + 0.9 * sl_mag
                 - 0.06 * a10 + 0.42 * z_hep + 0.38 * N(n))
    ast = np.clip(ast, 6, 15000)
    alt = np.clip(alt, 4, 12000)

    bili = np.exp(np.log(0.55) + 0.14 * sp + 1.0 * liver + 0.45 * shock_liver
                  + 0.15 * metast + 0.15 * infect + 0.12 * z_hep + 0.45 * N(n))
    bili = np.clip(bili, 0.1, 35)

    ldh = np.exp(np.log(255) + 0.13 * sp + 0.22 * cancer + 0.35 * metast
                 + 0.55 * sl_mag / 2.0 * 1.6 + 0.12 * infect + 0.2 * arrest
                 + 0.10 * z_hep + 0.30 * N(n))
    ldh = np.clip(ldh, 90, 12000)

    inr = np.exp(np.log(1.17) + 0.04 * sp + 0.25 * liver + 0.35 * shock_liver
                 + 0.08 * infect - 0.06 * (albumin - 3.5) + 0.10 * hit_dic
                 + 0.10 * N(n))
    inr = np.where(warfarin, inr * (1.3 + 1.1 * U(n)), inr)
    inr = inr * np.where(U(n) < 0.03, 1.0 + rng.exponential(0.5, n), 1.0)
    inr = np.clip(inr, 0.8, 14)

    lipase = np.exp(np.log(30) + 0.30 * np.log(creat / 0.9) + 0.08 * sp
                    + 0.60 * N(n))
    lipase = np.where(pancreatitis, lipase * (6 + 20 * U(n)), lipase)
    lipase = np.clip(lipase, 4, 6000)

    labs = {"wbc_max": wbc, "hematocrit_min": hct, "platelets_min": plt_,
            "bun_max": bun, "creatinine_max": creat, "glucose_max": glucose,
            "calcium_min": calcium, "sodium_min": sodium,
            "potassium_max": potassium, "bicarbonate_min": bicarb,
            "aniongap_max": aniongap, "lactate_max": lactate, "ast_max": ast,
            "alt_max": alt, "bilirubin_max": bili, "albumin_min": albumin,
            "ldh_max": ldh, "inr_max": inr, "lipase_max": lipase}

    # ---------------------------------------------------------- 3. outcome
    lp = (-4.30
          + 0.38 * a10
          + 0.55 * massive + 1.10 * arrest + 0.30 * sp
          + 0.85 * cancer + 0.75 * metast
          + 0.35 * cardiopulm + 0.45 * liver + 0.15 * ckd
          + 0.45 * infect + 0.55 * bleed + 0.50 * shock_liver + 0.35 * aki
          + 0.20 * np.minimum(acid, 10)
          + 0.010 * np.minimum(np.maximum(bun - 20, 0), 90)
          - 0.55 * (albumin - 3.4)
          + 0.10 * np.maximum(135 - sodium, 0) / 3.0
          + 0.25 * np.log(bili / 0.6)
          + 0.25 * (plt_ < 100)
          + 0.15 * np.maximum(wbc - 12, 0) / 5.0
          + 0.03 * np.maximum(24 - bicarb, 0))
    outcome = (U(n) < sig(lp)).astype(int)

    # --------------------------------------------- 4. ordering (own stream)
    org = np.random.default_rng(SEED_ORDER)
    OU = org.random
    w = org.standard_normal(n)       # clinician / unit work-up intensity
    sick = sp + 1.0 * arrest
    measured = {}

    # routine panels on ICU arrival: CBC and basic metabolic panel
    cbc = OU(n) < 0.995
    for c in ("wbc_max", "hematocrit_min", "platelets_min"):
        measured[c] = cbc
    measured["wbc_max"] = cbc & (OU(n) < 0.999)
    bmp = OU(n) < 0.994
    for c in ("bun_max", "creatinine_max", "glucose_max", "sodium_min",
              "potassium_max", "bicarbonate_min", "aniongap_max"):
        measured[c] = bmp
    measured["aniongap_max"] = bmp & (OU(n) < 0.997)
    measured["glucose_max"] = bmp & (OU(n) < 0.998)
    # Ca/Mg/Phos add-on: usual in ICU but not universal
    measured["calcium_min"] = bmp & (OU(n) < sig(2.3 + 0.5 * w + 0.4 * sick))
    # coagulation: nearly always because of anticoagulation / lysis decisions
    measured["inr_max"] = OU(n) < sig(2.4 + 0.4 * w + 0.5 * sick
                                      + 1.5 * warfarin + 1.0 * lysis
                                      + 0.8 * liver)
    # lactate: suspicion of hypoperfusion (blood gas)
    measured["lactate_max"] = OU(n) < sig(-0.45 + 0.95 * sick + 0.6 * w
                                          + 0.8 * infect + 0.4 * (cls == 1))
    # hepatic panel: AST/ALT/bilirubin together
    lft = OU(n) < sig(-0.35 + 0.50 * sick + 0.8 * w + 1.3 * liver
                      + 0.5 * cancer + 1.5 * shock_liver + 0.4 * infect
                      + 1.2 * pancreatitis + 0.6 * lysis)
    measured["ast_max"] = lft
    measured["alt_max"] = lft
    measured["bilirubin_max"] = lft & (OU(n) < 0.985)
    # albumin: mostly rides on the hepatic panel, more often in the frail
    measured["albumin_min"] = np.where(
        lft, OU(n) < sig(0.35 + 0.3 * w + 0.25 * frailty + 0.4 * liver),
        OU(n) < 0.06)
    # LDH: only on specific suspicion (malignancy work-up, haemolysis, tissue injury)
    measured["ldh_max"] = OU(n) < sig(-2.5 + 0.7 * w + 0.7 * cancer
                                      + 0.25 * sick + 0.9 * lft
                                      + 0.6 * hit_dic + 0.5 * neutropenic)
    # lipase: abdominal / chest pain work-up, usually sent with the hepatic panel
    measured["lipase_max"] = OU(n) < sig(-3.3 + 0.6 * w + 1.5 * lft
                                         + 3.0 * pancreatitis + 0.1 * sick)

    info = {"cls": cls, "arrest": arrest, "cancer": cancer}
    return age.astype(int), male, labs, measured, outcome, info


def write_csv(n, path):
    age, male, labs, measured, outcome, _ = simulate(n)
    cols = {}
    for c, v in labs.items():
        d = DECIMALS[c]
        fmt = "%." + str(d) + "f"
        m = measured[c]
        cols[c] = [(fmt % x) if ok else "" for x, ok in zip(v, m)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(COLS)
        for i in range(n):
            row = [int(age[i]), int(male[i])]
            row += [cols[c][i] for c in COLS[2:-1]]
            row.append(int(outcome[i]))
            wr.writerow(row)


if __name__ == "__main__":
    n_ = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out_ = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    write_csv(n_, out_)
