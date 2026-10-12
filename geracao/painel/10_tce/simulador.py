# -*- coding: utf-8 -*-
"""Knowledge-only simulator: adult ICU patients with traumatic intracranial injury.

Usage: python simulador.py N saida.csv

Generative structure (no patient data used; every number is a prior from
clinical knowledge):
  1. latents  : case-mix class, brain-injury severity, extracranial injury /
                haemorrhagic shock, comorbid state (anticoagulation, alcohol,
                cirrhosis, CKD, diabetes, frailty)
  2. labs     : conditional on latents, log-normal noise, shared noise factors
  3. outcome  : logistic in latents + lab-specific residual physiology
  4. ordering : which tests were drawn in the window (separate random stream)
"""
import csv
import sys

import numpy as np

SEED_CLINICAL = 20261011
SEED_ORDERING = 77003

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

BOUNDS = {"wbc_max": (0.5, 60), "hematocrit_min": (10, 58),
          "platelets_min": (5, 900), "bun_max": (2, 180),
          "creatinine_max": (0.2, 15), "glucose_max": (50, 900),
          "calcium_min": (4.5, 12.5), "sodium_min": (112, 165),
          "potassium_max": (2.4, 8.5), "bicarbonate_min": (5, 40),
          "aniongap_max": (4, 40), "lactate_max": (0.4, 22),
          "ast_max": (6, 12000), "alt_max": (4, 9000),
          "bilirubin_max": (0.1, 30), "albumin_min": (1.0, 5.3),
          "ldh_max": (90, 9000), "inr_max": (0.8, 12), "lipase_max": (4, 4000)}


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n):
    r = np.random.default_rng(SEED_CLINICAL)   # clinical stream
    ro = np.random.default_rng(SEED_ORDERING)  # ordering stream

    # ------------------------------------------------------------------ 1. latents
    # case mix: 0 elderly ground-level fall (SDH, often on antithrombotics)
    #           1 high-energy polytrauma (MVC, fall from height) - younger
    #           2 alcohol-related fall / assault - middle-aged men
    #           3 other isolated head injury (mixed ages, milder)
    cls = r.choice(4, size=n, p=[0.44, 0.28, 0.16, 0.12])
    age = np.empty(n)
    m = cls == 0; age[m] = r.normal(77, 9.5, m.sum())
    m = cls == 1; age[m] = 18 + r.gamma(2.0, 11.5, m.sum())
    m = cls == 2; age[m] = r.normal(52, 11, m.sum())
    m = cls == 3; age[m] = r.uniform(18, 90, m.sum())
    age = np.clip(np.rint(age), 18, 91 - 1 + 0)  # ages cap at 90 (de-identified style)
    p_male = np.array([0.52, 0.74, 0.82, 0.60])[cls]
    male = (r.random(n) < p_male).astype(int)
    a10 = (age - 60) / 10.0

    # brain-injury severity (think: inverse GCS / mass effect), standardised
    sev = r.normal(np.array([0.0, 0.35, -0.15, -0.55])[cls], 1.0)
    # extracranial injury burden / haemorrhagic shock (>=0)
    has_ext = r.random(n) < np.array([0.06, 0.50, 0.10, 0.05])[cls]
    shock = np.where(has_ext, r.gamma(2.0, 0.55, n), 0.0)
    shock = np.minimum(shock, 5.0)

    # comorbid state
    frail = np.clip(r.normal(0.35 * a10, 1.0), -3, 4)                 # frailty / chronic illness
    warf = r.random(n) < sig(-3.6 + 0.75 * a10 + 0.3 * (cls == 0))    # vit-K antagonist with raised INR
    etoh = r.random(n) < np.array([0.07, 0.28, 0.75, 0.15])[cls]      # intoxicated / chronic alcohol
    cirr = r.random(n) < np.where(etoh, 0.13, 0.015)
    ckd = r.random(n) < sig(-3.3 + 0.55 * a10 + 0.3 * frail)
    ckd_sev = np.where(ckd, r.gamma(2.0, 0.5, n), 0.0)                # 0..~4
    dm = r.random(n) < sig(-2.0 + 0.35 * a10 - 0.02 * a10 ** 2 + 0.2 * frail)
    seiz = r.random(n) < sig(-2.6 + 0.3 * sev + 0.6 * etoh)           # early seizure / agitation
    hts = r.random(n) < sig(-2.2 + 1.5 * sev)                         # hyperosmolar therapy for ICP

    # shared noise factors (give residual correlation between labs)
    z_inflam = r.normal(size=n)   # stress / catecholamine response
    z_vol = r.normal(size=n)      # volume status / haemodilution
    z_perf = r.normal(size=n)     # perfusion / acid-base
    z_liver = r.normal(size=n)    # hepatocellular
    z_renal = r.normal(size=n)
    z_coag = r.normal(size=n)     # trauma-induced coagulopathy

    def ln(sd):
        return r.normal(0, sd, n)

    L = {}
    # ------------------------------------------------------------------ 2. labs
    # --- CBC
    L["wbc_max"] = np.exp(np.log(10.8) + 0.10 * sev + 0.09 * shock + 0.12 * z_inflam
                          - 0.02 * a10 - 0.12 * cirr + 0.08 * seiz + ln(0.27))
    hct = (38.5 + 2.6 * male - 0.75 * np.maximum(a10, -1) - 4.3 * shock - 1.6 * ckd_sev
           - 3.0 * cirr - 0.9 * frail - 0.5 * np.maximum(sev, 0) - 1.6 * z_vol
           + 1.2 * etoh * (shock == 0) + r.normal(0, 3.6, n))
    L["hematocrit_min"] = hct
    L["platelets_min"] = np.exp(np.log(212) - 0.035 * a10 - 0.17 * shock - 0.55 * cirr
                                - 0.14 * etoh - 0.07 * np.maximum(sev, 0) - 0.06 * z_vol
                                - 0.08 * z_coag + 0.05 * z_inflam + ln(0.30))
    # --- chemistry
    aki = np.maximum(0, 0.35 * shock + 0.10 * frail + 0.45 * z_renal - 0.35)
    crea = np.exp(np.log(0.82) + 0.16 * male + 0.035 * np.maximum(a10, 0) + 0.50 * ckd_sev
                  + 0.38 * aki - 0.05 * (cls == 2) + ln(0.19))
    L["creatinine_max"] = crea
    L["bun_max"] = np.exp(np.log(14.0) + 0.115 * a10 + 0.37 * ckd_sev + 0.30 * aki
                          + 0.06 * shock - 0.22 * etoh + 0.10 * z_renal + 0.05 * frail + ln(0.30))
    L["glucose_max"] = np.exp(np.log(128) + 0.36 * dm + 0.085 * sev + 0.05 * shock
                              + 0.07 * z_inflam + 0.02 * a10 + 0.25 * dm * (r.random(n) < 0.25)
                              + ln(0.22))
    alb = (3.85 - 0.11 * a10 - 0.17 * frail - 0.42 * shock - 0.75 * cirr - 0.16 * z_vol
           - 0.06 * np.maximum(sev, 0) + r.normal(0, 0.36, n))
    L["albumin_min"] = alb
    L["calcium_min"] = (8.55 + 0.55 * (alb - 3.6) - 0.33 * shock - 0.12 * ckd_sev
                        - 0.10 * np.maximum(sev, 0) - 0.08 * z_vol + r.normal(0, 0.42, n))
    # sodium: thiazide/SIADH hyponatraemia in the old and in drinkers; hyperosmolar
    # therapy and saline resuscitation push the minimum up in severe injury
    hypo = r.random(n) < sig(-3.0 + 0.45 * a10 + 0.8 * cirr + 0.5 * etoh)
    L["sodium_min"] = (138.6 - np.where(hypo, r.gamma(2.0, 3.0, n), 0.0)
                       + np.where(hts, r.gamma(2.0, 2.2, n), 0.0) + 0.35 * sev
                       + 0.3 * shock + r.normal(0, 2.7, n))
    lact = np.exp(np.log(1.55) + 0.30 * shock + 0.13 * sev + 0.33 * etoh + 0.45 * seiz
                  + 0.25 * cirr + 0.22 * z_perf + 0.08 * z_inflam + ln(0.38))
    L["lactate_max"] = lact
    keto = np.where(etoh, r.gamma(1.2, 1.5, n) * (r.random(n) < 0.35), 0.0)  # alcoholic ketoacidosis
    uraem = 1.3 * ckd_sev + 1.4 * aki
    bic = (24.6 - 0.95 * (lact - 1.5) - 0.8 * keto - 0.55 * uraem - 0.6 * shock
           - 0.5 * np.maximum(sev, 0) * (r.random(n) < 0.5)   # hyperventilation / saline load
           - 0.7 * z_perf + r.normal(0, 2.4, n))
    L["bicarbonate_min"] = bic
    L["aniongap_max"] = (12.6 + 0.85 * (lact - 1.5) + 0.9 * keto + 0.75 * uraem
                         + 0.9 * (alb - 3.6) + 0.5 * z_perf + 0.3 * z_inflam
                         + r.normal(0, 2.2, n))
    L["potassium_max"] = (4.18 + 0.20 * ckd_sev + 0.28 * aki + 0.10 * shock
                          - 0.05 * (bic - 24) * 0.6 - 0.06 * z_inflam   # catecholamine shift
                          + 0.04 * a10 + r.normal(0, 0.44, n))
    # --- liver / tissue injury (rhabdo and solid-organ injury raise AST>ALT, LDH)
    tissue = shock + 0.6 * has_ext * r.gamma(1.5, 0.6, n)
    ast = np.exp(np.log(27) + 0.42 * tissue + 0.55 * etoh + 0.50 * cirr + 0.06 * sev
                 + 0.30 * z_liver + 0.25 * seiz + 0.04 * male
                 + 1.6 * (r.random(n) < 0.02 + 0.05 * np.minimum(shock, 3)) + ln(0.42))
    L["ast_max"] = ast
    L["alt_max"] = np.exp(np.log(22) + 0.36 * tissue + 0.22 * etoh + 0.10 * cirr - 0.07 * a10
                          + 0.30 * z_liver + 0.55 * (np.log(ast) - np.log(27) - 0.42 * tissue
                                                     - 0.55 * etoh - 0.5 * cirr - 0.3 * z_liver)
                          + ln(0.38))
    L["bilirubin_max"] = np.exp(np.log(0.55) + 0.85 * cirr + 0.13 * etoh + 0.10 * shock
                                + 0.05 * a10 * 0.5 + 0.10 * male + 0.12 * z_liver + ln(0.42))
    L["ldh_max"] = np.exp(np.log(225) + 0.24 * tissue + 0.06 * sev + 0.05 * a10 * 0.5
                          + 0.10 * z_liver + 0.10 * z_inflam + 0.15 * seiz + ln(0.27))
    L["inr_max"] = (np.exp(np.log(1.10) + 0.055 * shock + 0.045 * np.maximum(sev, 0)
                           + 0.22 * cirr + 0.03 * frail * 0.5 + 0.035 * z_coag
                           + 0.012 * a10 + ln(0.07))
                    + np.where(warf, r.gamma(2.2, 0.55, n), 0.0))
    L["lipase_max"] = np.exp(np.log(30) + 0.30 * etoh + 0.25 * ckd_sev * 0.6
                             + 0.18 * shock + 0.08 * sev      # neurogenic hyperlipasaemia, mild
                             + 2.0 * (r.random(n) < 0.012 + 0.03 * etoh + 0.02 * has_ext)
                             + ln(0.55))

    for k in L:
        lo, hi = BOUNDS[k]
        L[k] = np.clip(L[k], lo, hi)

    # ------------------------------------------------------------------ 3. outcome
    # main drivers (IMPACT/CRASH-style): age, neurological severity, hypotension /
    # extracranial injury, coagulopathy, hyperglycaemia, anaemia; plus comorbidity.
    lp = (-3.55
          + 1.25 * sev + 0.18 * np.maximum(sev, 0) ** 2
          + 0.36 * a10 + 0.10 * np.maximum(a10 - 1.5, 0)      # steeper >75 (limits of care)
          + 0.55 * shock
          + 0.45 * warf + 0.25 * (np.log(L["inr_max"]) - np.log(1.1)) / 0.2 * 0.5
          + 0.50 * cirr + 0.22 * ckd_sev + 0.22 * frail
          + 0.35 * (np.log(L["glucose_max"]) - np.log(130)) / 0.3 * 0.5
          + 0.20 * z_coag + 0.15 * z_perf
          + 0.12 * (L["sodium_min"] > 146)
          - 0.25 * etoh * (cls == 2)                           # intoxication inflates apparent severity
          + 0.05 * male)
    outcome = (r.random(n) < sig(lp)).astype(int)

    # ------------------------------------------------------------------ 4. ordering
    polyt = (cls == 1) | has_ext
    sick = sev + shock                                         # perceived acuity
    meas = {}
    # CBC and basic metabolic panel: drawn on essentially everyone, as blocks
    cbc = ro.random(n) < 0.993
    bmp = ro.random(n) < 0.991
    for k in ("wbc_max", "hematocrit_min", "platelets_min"):
        meas[k] = cbc & (ro.random(n) < 0.998)
    # haematocrit also arrives via serial H/H checks
    meas["hematocrit_min"] |= ro.random(n) < 0.5
    for k in ("bun_max", "creatinine_max", "glucose_max", "sodium_min",
              "potassium_max", "bicarbonate_min", "aniongap_max"):
        meas[k] = bmp & (ro.random(n) < 0.998)
    # Ca/Mg/Phos add-on: routine in ICU but not universal; more when sicker / transfused
    meas["calcium_min"] = bmp & (ro.random(n) < sig(1.9 + 0.5 * sick + 0.4 * polyt))
    # coagulation: near-routine in intracranial haemorrhage, certain if anticoagulated
    meas["inr_max"] = ro.random(n) < sig(2.4 + 0.5 * sick + 2.0 * warf + 0.8 * cirr + 0.3 * a10 * 0.5)
    # lactate: with blood gas - trauma activations, ventilated, shocked
    meas["lactate_max"] = ro.random(n) < sig(-0.95 + 0.75 * sev + 1.1 * shock + 0.9 * polyt
                                             + 0.4 * seiz + 0.3 * etoh)
    # hepatic panel: on suspicion (polytrauma work-up, alcohol, liver disease, shock)
    lft = ro.random(n) < sig(-1.55 + 0.9 * polyt + 0.5 * shock + 0.8 * etoh + 1.5 * cirr
                             + 0.2 * sev + 0.15 * frail)
    for k in ("ast_max", "alt_max", "bilirubin_max"):
        meas[k] = lft & (ro.random(n) < 0.985)
    # albumin: mostly rides on the hepatic panel, occasionally nutritional work-up
    meas["albumin_min"] = (lft & (ro.random(n) < 0.72)) | (ro.random(n) < sig(-3.6 + 0.3 * frail))
    # LDH: rarely ordered (haemolysis / rhabdo / malignancy question)
    meas["ldh_max"] = (lft & (ro.random(n) < sig(-2.1 + 0.4 * shock + 0.3 * frail))) | (ro.random(n) < 0.012)
    # lipase: abdominal trauma or alcohol with abdominal complaint
    meas["lipase_max"] = (lft & (ro.random(n) < sig(-1.3 + 0.9 * polyt + 0.6 * etoh))) | (ro.random(n) < 0.015)

    return age.astype(int), male, L, meas, outcome


def write_csv(n, path):
    age, male, L, meas, outcome = simulate(n)
    labs = COLS[2:-1]
    fmt = {}
    for k in labs:
        d = DECIMALS[k]
        vals = np.round(L[k], d)
        fmt[k] = [("%.*f" % (d, v)) if mk else "" for v, mk in zip(vals, meas[k])]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            w.writerow([int(age[i]), int(male[i])] + [fmt[k][i] for k in labs] + [int(outcome[i])])


if __name__ == "__main__":
    n_rows = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    write_csv(n_rows, out)
