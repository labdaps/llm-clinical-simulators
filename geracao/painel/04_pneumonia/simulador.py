#!/usr/bin/env python3
"""Knowledge-only simulator: adult ICU admissions with principal diagnosis of pneumonia.

Usage: python simulador.py N saida.csv

Structure (all parameters chosen from clinical knowledge, no patient data used):
  1. latents  : demographics, comorbid state, pneumonia subtype, sepsis severity,
                organ dysfunctions (shock, respiratory failure, AKI, hypoxic hepatitis, DIC)
  2. labs     : most abnormal value in the -6h/+24h window, conditional on latents
  3. outcome  : in-hospital death, logistic in latents + (true) labs
  4. ordering : which labs were measured, separate random stream
"""
import csv
import sys

import numpy as np

SEED = 20240404
COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
        "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
        "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]
DECIMALS = {"age": 0, "male": 0, "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0,
            "bun_max": 0, "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1,
            "sodium_min": 0, "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0,
            "lactate_max": 1, "ast_max": 0, "alt_max": 0, "bilirubin_max": 1,
            "albumin_min": 1, "ldh_max": 0, "inr_max": 1, "lipase_max": 0, "outcome": 0}
INTERCEPT = -3.40  # tuned once so that in-hospital mortality is ~20%


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=SEED):
    rng = np.random.default_rng(seed)          # clinical stream
    rng_ord = np.random.default_rng(seed + 1)  # test-ordering stream
    N = rng.standard_normal
    U = rng.random

    def bern(p):
        return (U(n) < p).astype(float)

    # ---------------------------------------------------------------- 1. latents
    # age: mostly elderly, with a younger tail (immunocompromised, viral, substance use)
    young = U(n) < 0.22
    age = np.where(young, rng.normal(45, 12, n), rng.normal(71, 12.5, n))
    age = np.clip(np.round(age), 18, 97)
    a = (age - 65.0) / 15.0
    male = bern(0.56)

    # comorbid state
    immuno = bern(sig(-1.75 - 0.25 * a))                 # heme/solid cancer on chemo, transplant, HIV
    ckd = bern(sig(-1.75 + 0.55 * a))
    esrd = ckd * bern(0.22)
    diabetes = bern(sig(-0.85 + 0.25 * a - 0.15 * a * a))
    alcohol = bern(sig(-2.3 - 0.35 * a + 0.5 * male))
    cirrhosis = bern(sig(-3.3 - 0.2 * a + 1.8 * alcohol))
    chf = bern(sig(-1.35 + 0.7 * a))
    copd = bern(sig(-1.25 + 0.35 * a))
    frail = bern(sig(-1.6 + 1.0 * a + 0.5 * immuno))     # malnutrition / nursing-home / debility
    warfarin = bern(sig(-2.9 + 0.9 * a + 0.6 * chf))     # anticoagulated (AF, valves)

    # pneumonia subtype: 0 typical bacterial CAP, 1 viral (influenza etc.),
    # 2 hospital/healthcare-associated gram-negative/MRSA, 3 opportunistic (PJP, fungal, CMV)
    w = np.stack([0.50 + 0 * a, 0.14 + 0 * a, 0.26 + 0.10 * frail + 0.06 * immuno,
                  0.01 + 0.22 * immuno], axis=1)
    w = w / w.sum(1, keepdims=True)
    subtype = (U(n)[:, None] > np.cumsum(w, 1)).sum(1)
    viral = (subtype == 1).astype(float)
    hap = (subtype == 2).astype(float)
    opport = (subtype == 3).astype(float)

    # global sepsis severity (standardised-ish)
    sev = (N(n) + 0.20 * a + 0.30 * immuno + 0.25 * hap + 0.25 * cirrhosis
           + 0.15 * frail - 0.10 * viral - 0.12)
    # organ dysfunctions
    shock = bern(sig(-1.55 + 1.35 * sev + 0.3 * cirrhosis))
    resp = 0.55 * sev + 0.84 * N(n) + 0.45 * viral + 0.55 * opport + 0.15 * copd  # hypoxaemia / ARDS
    aki = bern(sig(-1.05 + 0.85 * sev + 0.8 * shock + 0.5 * ckd + 0.25 * a + 0.4 * cirrhosis)) * (1 - esrd)
    aki_mag = aki * np.abs(rng.normal(0.55, 0.40, n))     # log-multiplier on creatinine
    hyp_liver = bern(sig(-4.3 + 0.9 * sev + 1.6 * shock + 0.7 * chf))          # hypoxic hepatitis
    dic = bern(sig(-4.2 + 1.1 * sev + 1.1 * shock + 0.5 * immuno))
    neutropenic = immuno * bern(0.17)
    hypercap = copd * bern(0.40)                           # chronic CO2 retainer
    dehyd = 0.6 * N(n) + 0.35 * frail + 0.25 * a + 0.3 * sev   # volume depletion / prerenal state
    stress = 0.6 * sev + 0.8 * N(n)                        # catecholamine / steroid drive
    nutr = N(n)                                            # shared nutritional / inflammatory factor

    # ---------------------------------------------------------------- 2. labs
    L = {}
    # white cells
    wbc = np.exp(np.log(13.2) + 0.48 * N(n) + 0.10 * sev - 0.28 * viral - 0.15 * opport
                 + 0.15 * stress * 0.5)
    lowresp = bern(sig(-3.6 + 0.6 * sev + 0.5 * a))        # overwhelming sepsis with leukopenia
    wbc = np.where(lowresp == 1, np.exp(np.log(2.8) + 0.45 * N(n)), wbc)
    wbc = np.where(neutropenic == 1, np.exp(np.log(0.7) + 0.9 * N(n)), wbc)
    cll = bern(0.004)
    wbc = np.where(cll == 1, wbc * np.exp(1.2 + 0.5 * np.abs(N(n))), wbc)
    L["wbc_max"] = np.clip(wbc, 0.1, 250)

    # hematocrit
    hct = (32.0 + 5.3 * N(n) + 1.6 * male - 3.2 * ckd - 2.0 * esrd - 3.5 * immuno
           - 2.0 * cirrhosis - 0.9 * sev - 1.2 * frail + 2.2 * hypercap + 1.0 * dehyd
           - 0.5 * np.maximum(a, 0))
    L["hematocrit_min"] = np.clip(hct, 12, 58)

    # platelets
    plt = np.exp(np.log(205) + 0.43 * N(n) - 0.62 * cirrhosis - 0.75 * dic - 0.30 * immuno
                 - 0.9 * neutropenic - 0.10 * sev - 0.12 * shock - 0.10 * viral
                 + 0.12 * hap)
    L["platelets_min"] = np.clip(plt, 3, 1100)

    # renal
    e_ren = N(n)
    creat = np.exp(np.log(0.86) + 0.13 * male + 0.24 * e_ren + 0.62 * ckd + 1.15 * esrd
                   + aki_mag * (1.0 + 0.5 * shock) - 0.12 * frail * (1 - ckd) - 0.10 * cirrhosis * (1 - aki)
                   + 0.12 * dehyd)
    L["creatinine_max"] = np.clip(creat, 0.2, 18)
    steroid_gi = bern(0.08)                                # catabolic / GI-bleed urea load
    bun = np.exp(np.log(17.5) + 0.85 * np.log(creat / 0.9) - 0.30 * esrd + 0.22 * dehyd
                 + 0.12 * a + 0.30 * N(n) + 0.35 * steroid_gi + 0.10 * chf - 0.15 * cirrhosis * (1 - aki))
    L["bun_max"] = np.clip(bun, 2, 240)
    uremia = np.maximum(np.log(creat / 1.3), 0)

    # glucose
    glu = np.exp(np.log(128) + 0.24 * N(n) + diabetes * (0.38 + 0.30 * np.abs(N(n)))
                 + 0.10 * stress + 0.06 * copd)
    dka_hhs = diabetes * bern(0.02)
    glu = np.where(dka_hhs == 1, glu * np.exp(0.7 + 0.3 * np.abs(N(n))), glu)
    L["glucose_max"] = np.clip(glu, 45, 1400)

    # albumin (negative acute phase reactant + nutrition + liver synthesis)
    alb = (3.05 + 0.42 * nutr + 0.25 * N(n) - 0.22 * sev - 0.15 * shock - 0.45 * cirrhosis
           - 0.30 * frail - 0.20 * immuno - 0.10 * a - 0.12 * hap + 0.12 * viral)
    alb = np.clip(alb, 1.0, 5.0)
    L["albumin_min"] = alb

    # calcium (total; tracks albumin; falls in sepsis and renal failure)
    ca = (8.25 + 0.55 * (alb - 3.0) + 0.50 * N(n) - 0.15 * sev - 0.15 * shock - 0.25 * ckd
          - 0.20 * aki + 0.05 * dehyd)
    hyperca = immuno * bern(0.03)
    ca = np.where(hyperca == 1, 11.3 + 1.2 * np.abs(N(n)), ca)
    L["calcium_min"] = np.clip(ca, 4.5, 15.5)

    # sodium: SIADH / hypervolaemic hyponatraemia vs. hypernatraemia of the dehydrated frail
    na = 137.3 + 3.6 * N(n) - 1.8 * cirrhosis - 1.0 * chf + 1.4 * dehyd * frail - 0.4 * sev
    siadh = bern(sig(-2.2 + 0.3 * a + 0.4 * alcohol))
    na = na - siadh * (5.0 + 4.0 * np.abs(N(n)))
    hyperna = bern(sig(-3.6 + 1.3 * frail + 0.7 * dehyd + 0.3 * a))
    na = na + hyperna * (8.0 + 5.0 * np.abs(N(n)))
    na = na - 1.6 * np.maximum((glu - 250) / 100.0, 0)     # dilutional effect of hyperglycaemia
    L["sodium_min"] = np.clip(na, 104, 178)

    # lactate
    lac = np.exp(np.log(1.55) + 0.40 * N(n) + 0.20 * sev + 0.55 * shock + 0.30 * cirrhosis
                 + 0.80 * hyp_liver + 0.10 * stress + 0.25 * dic)
    L["lactate_max"] = np.clip(lac, 0.3, 28)

    # acid-base
    ketosis = dka_hhs * (6 + 6 * U(n)) + alcohol * bern(0.05) * 5
    e_ag = N(n)
    ag = (13.3 + 2.3 * e_ag + 1.05 * np.maximum(lac - 1.5, 0) + 3.2 * uremia + 1.5 * esrd
          + ketosis + 0.8 * (alb - 3.0))
    L["aniongap_max"] = np.clip(ag, 3, 48)
    hco3 = (24.2 + 3.1 * N(n) + 6.0 * hypercap + 1.0 * copd * (1 - hypercap) + 1.0 * chf
            - 0.90 * np.maximum(lac - 1.5, 0) - 2.6 * uremia - 0.8 * ketosis
            - 0.6 * sev - 0.5 * e_ag + 0.8 * np.maximum(resp, 0) * copd)
    L["bicarbonate_min"] = np.clip(hco3, 4, 50)

    # potassium
    k = (4.35 + 0.50 * N(n) + 0.45 * uremia + 0.35 * esrd + 0.035 * np.maximum(24 - hco3, 0) * 2
         + 0.08 * shock + 0.10 * diabetes - 0.08 * stress)
    L["potassium_max"] = np.clip(k, 2.4, 9.5)

    # liver panel
    e_tr = N(n)                                            # shared hepatocellular noise
    hl_mag = hyp_liver * (2.2 + 1.1 * np.abs(N(n)))
    ast = np.exp(np.log(31) + 0.50 * e_tr + 0.30 * N(n) + hl_mag + 0.45 * cirrhosis
                 + 0.45 * alcohol + 0.20 * shock + 0.12 * sev + 0.20 * viral + 0.10 * chf)
    alt = np.exp(np.log(24) + 0.50 * e_tr + 0.38 * N(n) + 0.85 * hl_mag + 0.10 * cirrhosis
                 + 0.05 * alcohol + 0.15 * shock + 0.08 * sev + 0.20 * viral - 0.12 * a
                 + 0.10 * chf)
    L["ast_max"] = np.clip(ast, 5, 20000)
    L["alt_max"] = np.clip(alt, 3, 15000)
    bili = np.exp(np.log(0.55) + 0.50 * N(n) + 1.15 * cirrhosis * (0.6 + 0.8 * U(n))
                  + 0.16 * sev + 0.22 * shock + 0.45 * hyp_liver + 0.25 * dic
                  + 0.12 * chf + 0.10 * male)
    L["bilirubin_max"] = np.clip(bili, 0.1, 50)

    # LDH: lung injury, opportunistic infection, hepatocyte necrosis, haematological malignancy
    ldh = np.exp(np.log(265) + 0.33 * N(n) + 0.16 * np.maximum(resp, -1) + 0.38 * opport
                 + 0.20 * immuno + 0.30 * hl_mag + 0.15 * shock + 0.20 * dic + 0.10 * viral
                 + 0.08 * sev)
    L["ldh_max"] = np.clip(ldh, 80, 12000)

    # INR
    inr = np.exp(np.log(1.15) + 0.09 * N(n) + 0.07 * np.maximum(sev, -1) + 0.10 * shock
                 + 0.30 * cirrhosis + 0.35 * dic + 0.14 * hl_mag + 0.05 * frail
                 + 0.07 * (3.0 - alb))
    inr = np.where(warfarin == 1, inr * np.exp(0.70 + 0.35 * N(n) + 0.15 * sev), inr)
    L["inr_max"] = np.clip(inr, 0.8, 16)

    # lipase
    lip = np.exp(np.log(27) + 0.65 * N(n) + 0.35 * uremia + 0.15 * shock + 0.10 * alcohol)
    panc = bern(sig(-5.0 + 1.2 * alcohol + 0.5 * shock))
    lip = np.where(panc == 1, lip * np.exp(2.2 + 0.8 * np.abs(N(n))), lip)
    L["lipase_max"] = np.clip(lip, 3, 6000)

    # ---------------------------------------------------------------- 3. outcome
    lp = (INTERCEPT
          + 0.50 * a + 0.08 * np.maximum(a, 0) ** 2
          + 0.05 * male
          + 0.28 * sev + 0.45 * shock
          + 0.40 * resp
          + 0.75 * immuno + 0.35 * opport + 0.20 * hap
          + 0.55 * cirrhosis + 0.40 * frail + 0.15 * chf
          - 0.15 * esrd - 0.10 * diabetes
          + 0.55 * hyp_liver + 0.50 * dic
          # labs as carriers of extra prognostic information
          + 0.55 * np.log(L["lactate_max"] / 1.6)
          + 0.35 * np.log(L["bun_max"] / 20.0)
          - 0.35 * (L["albumin_min"] - 3.0)
          - 0.25 * np.log(L["platelets_min"] / 200.0)
          + 0.20 * np.log(L["bilirubin_max"] / 0.6)
          + 0.35 * np.log(np.minimum(L["inr_max"], 3.0) / 1.2) * (1 - 0.6 * warfarin)
          - 0.03 * (np.minimum(L["bicarbonate_min"], 24) - 24)
          + 0.03 * (L["aniongap_max"] - 13.5)
          + 0.35 * (L["wbc_max"] < 4.0) + 0.15 * (L["wbc_max"] > 25.0)
          + 0.04 * np.maximum(L["sodium_min"] - 145, 0) + 0.02 * np.maximum(133 - L["sodium_min"], 0)
          - 0.012 * (L["hematocrit_min"] - 31.0)
          + 0.15 * np.log(L["ldh_max"] / 280.0)
          )
    outcome = (U(n) < sig(lp)).astype(float)

    # ---------------------------------------------------------------- 4. test ordering
    R = rng_ord.random
    work = 0.5 * sev + 0.87 * rng_ord.standard_normal(n)   # per-patient intensity of work-up
    M = {}
    # CBC: one tube, three results
    cbc = R(n) < 0.997
    M["wbc_max"] = cbc
    M["hematocrit_min"] = cbc | (R(n) < 0.5)               # hct may also come from a blood gas
    M["platelets_min"] = cbc & (R(n) < 0.998)              # occasional clumped sample
    # basic metabolic panel: seven results that go missing together
    bmp = R(n) < 0.997
    for c in ("bun_max", "creatinine_max", "sodium_min", "potassium_max",
              "bicarbonate_min", "aniongap_max"):
        M[c] = bmp
    M["potassium_max"] = bmp | (R(n) < 0.5)                # whole-blood K from gas analyser
    M["sodium_min"] = M["potassium_max"] & (bmp | (R(n) < 0.8))
    M["glucose_max"] = bmp & (R(n) < 0.997)
    M["aniongap_max"] = bmp & (R(n) < 0.995)
    # Ca/Mg/Phos add-on: near-routine in ICU, slightly less in the mildest patients
    M["calcium_min"] = bmp & (R(n) < sig(2.5 + 0.6 * sev + 0.5 * work + 0.8 * ckd))
    # coagulation: lines, procedures, anticoagulation, liver disease, sepsis screen
    M["inr_max"] = R(n) < sig(1.15 + 0.55 * sev + 0.6 * work + 2.0 * warfarin + 1.5 * cirrhosis
                              + 0.9 * shock + 1.2 * dic + 0.4 * immuno)
    # lactate: sepsis bundle / shock / blood-gas analyser in ventilated patients
    M["lactate_max"] = R(n) < sig(0.35 + 0.70 * sev + 0.6 * work + 1.4 * shock + 0.45 * resp
                                  + 0.6 * cirrhosis)
    # hepatic panel: AST, ALT (always together) and bilirubin
    lft = R(n) < sig(-0.05 + 0.45 * sev + 0.7 * work + 1.6 * cirrhosis + 0.6 * alcohol
                     + 0.6 * shock + 1.5 * hyp_liver + 0.4 * immuno + 0.3 * chf)
    M["ast_max"] = lft
    M["alt_max"] = lft
    M["bilirubin_max"] = lft & (R(n) < 0.975)
    # albumin: mostly rides with the hepatic panel; alone for nutrition / calcium correction
    M["albumin_min"] = np.where(lft, R(n) < sig(0.75 + 0.3 * work + 0.5 * cirrhosis + 0.3 * frail),
                                R(n) < sig(-2.3 + 0.4 * work + 0.5 * frail))
    # LDH: ordered on suspicion (PJP, haemolysis, lymphoma, pleural-fluid Light's criteria)
    M["ldh_max"] = R(n) < sig(-2.55 + 1.5 * immuno + 1.0 * opport + 0.5 * viral + 0.35 * resp
                              + 0.5 * work + 0.7 * lft + 0.8 * dic)
    # lipase: abdominal pain, alcohol, unexplained shock, abnormal liver tests
    M["lipase_max"] = R(n) < sig(-3.2 + 0.9 * alcohol + 1.0 * lft + 0.3 * sev + 0.4 * work
                                 + 2.5 * panc + 0.4 * diabetes * dka_hhs)

    data = {"age": age, "male": male, "outcome": outcome}
    data.update(L)
    return data, M


def fmt(v, d):
    return str(int(round(v))) if d == 0 else f"{v:.{d}f}"


def main(argv):
    if len(argv) != 3:
        sys.exit("usage: python simulador.py N saida.csv")
    n = int(argv[1])
    data, M = simulate(n)
    with open(argv[2], "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(COLS)
        cols = [(c, data[c], M.get(c), DECIMALS[c]) for c in COLS]
        for i in range(n):
            wr.writerow([fmt(v[i], d) if (m is None or m[i]) else "" for c, v, m, d in cols])


if __name__ == "__main__":
    main(sys.argv)
