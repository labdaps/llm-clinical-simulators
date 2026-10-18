"""Knowledge-only simulator: ICU patients with a principal diagnosis of GI hemorrhage
(still in the ICU at 30 h), labs = most abnormal value in the first 24 h, outcome =
in-hospital death.

Structure
  1. latent factors: bleeding source subtype, cirrhosis and liver-failure severity,
     comorbidities (CKD, diabetes, anticoagulation, heart disease, active malignancy,
     alcohol use, infection/sepsis), hemorrhage volume, shock/hypoperfusion severity,
     acute kidney injury, ischemic hepatitis, frailty.
  2. labs conditional on latents (log-normal or bounded normal), with shared latent
     drivers plus correlated residual noise between related labs.
  3. outcome: logistic function of latents and labs.
  4. ordering model (separate RNG stream): panels drawn together (CBC, BMP, hepatic
     panel), INR, and suspicion-driven tests (lactate, lipase, LDH).

Usage: python simulador.py N saida.csv
Only stdlib + numpy. Fixed seeds, deterministic output.
"""
import csv
import sys

import numpy as np

SEED_MAIN = 20261016
SEED_ORDER = 777013

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
    "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
    "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome",
]

# (decimals, lower bound, upper bound)
FMT = {
    "wbc_max": (1, 0.3, 80.0),
    "hematocrit_min": (1, 9.0, 55.0),
    "platelets_min": (0, 4.0, 800.0),
    "bun_max": (0, 3.0, 250.0),
    "creatinine_max": (2, 0.2, 15.0),
    "glucose_max": (0, 45.0, 900.0),
    "calcium_min": (1, 5.0, 11.5),
    "sodium_min": (0, 112.0, 158.0),
    "potassium_max": (1, 2.6, 8.5),
    "bicarbonate_min": (0, 5.0, 40.0),
    "aniongap_max": (0, 4.0, 40.0),
    "lactate_max": (1, 0.4, 25.0),
    "ast_max": (0, 6.0, 12000.0),
    "alt_max": (0, 4.0, 8000.0),
    "bilirubin_max": (1, 0.1, 40.0),
    "albumin_min": (1, 1.0, 5.0),
    "ldh_max": (0, 80.0, 8000.0),
    "inr_max": (1, 0.8, 12.0),
    "lipase_max": (0, 3.0, 6000.0),
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n):
    rng = np.random.default_rng(SEED_MAIN)

    # ------------------------------------------------------------------ 1. latents
    # Bleeding source: 0 non-variceal upper (PUD, gastritis, esophagitis, M-W, Dieulafoy),
    # 1 variceal / portal hypertensive, 2 lower GI (diverticular, angioectasia,
    # post-polypectomy, ischemic colitis), 3 bleeding GI malignancy.
    subtype = rng.choice(4, size=n, p=[0.45, 0.21, 0.27, 0.07])
    nvu, var, lgi, mal = (subtype == k for k in range(4))

    age_mu = np.select([nvu, var, lgi, mal], [66.0, 56.0, 73.0, 68.0])
    age_sd = np.select([nvu, var, lgi, mal], [15.0, 11.0, 12.0, 12.0])
    age = np.clip(rng.normal(age_mu, age_sd), 18, 99)
    age_z = (age - 65.0) / 14.0

    p_male = np.select([nvu, var, lgi, mal], [0.60, 0.68, 0.50, 0.58])
    male = (rng.random(n) < p_male).astype(int)

    # Cirrhosis: all variceal; some non-variceal bleeds in cirrhotics (PHG, ulcers).
    p_cirr = np.select([nvu, var, lgi, mal], [0.10, 1.0, 0.05, 0.12])
    cirrhosis = rng.random(n) < p_cirr
    alcohol = np.where(cirrhosis, rng.random(n) < 0.55, rng.random(n) < 0.09)
    # liver-failure severity (MELD-like latent), only meaningful in cirrhosis
    liver = np.where(cirrhosis, rng.normal(0.0, 1.0, n) + 0.35 * alcohol, 0.0)
    alc_hepatitis = cirrhosis & alcohol & (rng.random(n) < 0.18)

    ckd = rng.random(n) < sigmoid(-1.7 + 0.55 * age_z)
    dialysis = ckd & (rng.random(n) < 0.18)
    diabetes = rng.random(n) < sigmoid(-0.95 + 0.25 * age_z)
    heart = rng.random(n) < sigmoid(-1.4 + 0.75 * age_z)              # CAD / HF / AF
    anticoag = rng.random(n) < sigmoid(-2.3 + 0.65 * age_z + 0.9 * heart
                                       + 0.4 * lgi - 1.5 * cirrhosis)
    malignancy = mal | (rng.random(n) < 0.06)                          # incl. non-GI cancer
    metastatic = malignancy & (rng.random(n) < np.where(mal, 0.40, 0.30))
    infection = rng.random(n) < sigmoid(-2.3 + 1.0 * cirrhosis + 0.4 * liver
                                        + 0.3 * age_z + 0.5 * malignancy)
    frailty = rng.normal(0.0, 1.0, n) + 0.4 * age_z + 0.3 * malignancy + 0.3 * ckd

    # Hemorrhage volume (blood loss) and shock severity.
    bleed = (rng.normal(0.0, 1.0, n) + np.select([nvu, var, lgi, mal], [0.1, 0.35, -0.25, -0.1])
             + 0.25 * anticoag)
    shock = (0.6 * bleed + 0.8 * rng.normal(0.0, 1.0, n) + 0.9 * infection
             + 0.25 * liver + 0.15 * heart)
    # Acute kidney injury: hypoperfusion, cirrhosis (HRS), infection, contrast
    aki = (0.55 * shock + 0.4 * np.maximum(liver, 0) + 0.3 * infection
           + 0.2 * age_z + rng.normal(0.0, 0.8, n))
    ischemic_liver = (shock > 1.9) & (rng.random(n) < 0.35 + 0.25 * heart)
    hemolysis_or_dic = rng.random(n) < sigmoid(-4.0 + 0.8 * shock + 0.8 * infection)

    # ------------------------------------------------------------------ 2. labs
    # correlated residual noise for related labs
    names = ["bun", "cre", "ast", "alt", "ldh", "lac", "bil", "inr", "alb", "plt"]
    C = np.eye(len(names))

    def setc(a, b, r):
        i, j = names.index(a), names.index(b)
        C[i, j] = C[j, i] = r

    setc("bun", "cre", 0.55)
    setc("ast", "alt", 0.75)
    setc("ast", "ldh", 0.45)
    setc("alt", "ldh", 0.30)
    setc("lac", "ast", 0.15)
    setc("bil", "inr", 0.30)
    setc("bil", "alb", -0.20)
    setc("inr", "alb", -0.20)
    setc("plt", "inr", -0.15)
    setc("plt", "bil", -0.15)
    L = np.linalg.cholesky(C)
    E = rng.standard_normal((n, len(names))) @ L.T
    e = {nm: E[:, k] for k, nm in enumerate(names)}

    cir = cirrhosis.astype(float)
    lv = liver
    # Hematocrit nadir: blood loss lowers, transfusion target ~21-24; slight floor
    hct = (28.0 - 3.6 * bleed - 1.2 * ckd - 1.0 * malignancy - 0.8 * cir
           - 0.6 * (1 - male) + rng.normal(0.0, 3.2, n))
    hct = np.where(hct < 20, 20 - (20 - hct) * 0.55, hct)  # transfusion compresses tail

    wbc = np.exp(np.log(9.5) + 0.20 * shock + 0.35 * infection - 0.30 * cir
                 + 0.15 * malignancy + 0.15 * alc_hepatitis + rng.normal(0, 0.38, n))
    plt_ = np.exp(np.log(205) - 0.85 * cir - 0.18 * lv * cir - 0.12 * bleed
                  - 0.25 * infection - 0.10 * shock + 0.10 * malignancy
                  + 0.38 * e["plt"])

    # BUN: upper GI blood digestion raises BUN; renal function; age
    upper = (nvu | var).astype(float)
    cre = np.exp(np.log(0.95) + 0.10 * male + 1.05 * ckd + 0.9 * dialysis
                 + 0.30 * aki + 0.10 * age_z + 0.30 * e["cre"])
    bun = np.exp(np.log(17) + 0.45 * upper + 0.15 * mal + 0.22 * bleed
                 + 0.55 * np.log(cre) + 0.12 * age_z + 0.30 * e["bun"])

    glucose = np.exp(np.log(140) + 0.40 * diabetes + 0.10 * shock + 0.06 * age_z
                     + 0.10 * infection + rng.normal(0, 0.24, n))

    albumin = (3.15 - 0.55 * cir - 0.20 * np.maximum(lv, 0) * cir - 0.25 * malignancy
               - 0.20 * infection - 0.12 * frailty - 0.10 * bleed + 0.32 * e["alb"])
    # total calcium: albumin, citrate from transfusion, renal failure
    calcium = (8.15 + 0.55 * (albumin - 3.0) - 0.12 * bleed - 0.15 * ckd
               - 0.10 * shock + rng.normal(0, 0.42, n))

    sodium = (138.5 - 3.2 * cir - 1.0 * lv * cir - 0.6 * infection
              + rng.normal(0, 3.0, n))
    potassium = (4.15 + 0.35 * np.log(cre) + 0.25 * ckd + 0.10 * shock + 0.10 * diabetes
                 + rng.normal(0, 0.42, n))
    lactate = np.exp(np.log(1.7) + 0.38 * shock + 0.20 * cir + 0.08 * lv * cir
                     + 0.25 * alc_hepatitis + 0.35 * ischemic_liver + 0.36 * e["lac"])
    bicarb = (23.0 - 1.6 * (lactate - 1.7) - 1.3 * np.log(cre) - 0.8 * ckd
              + rng.normal(0, 2.0, n))
    aniongap = (12.5 + 0.9 * (lactate - 1.7) + 1.6 * np.log(cre) + 0.5 * ckd
                + rng.normal(0, 2.0, n))

    ast = np.exp(np.log(26) + 0.85 * cir + 0.15 * lv * cir + 0.8 * alc_hepatitis
                 + 0.20 * alcohol + 2.4 * ischemic_liver + 0.15 * shock
                 + 0.25 * metastatic + 0.45 * e["ast"])
    alt = np.exp(np.log(20) + 0.40 * cir + 0.20 * alc_hepatitis + 2.3 * ischemic_liver
                 + 0.10 * shock + 0.15 * metastatic - 0.10 * age_z + 0.50 * e["alt"])
    bili = np.exp(np.log(0.65) + 1.15 * cir + 0.60 * lv * cir + 0.6 * alc_hepatitis
                  + 0.20 * infection + 0.20 * metastatic + 0.12 * hemolysis_or_dic
                  + 0.45 * e["bil"])
    ldh = np.exp(np.log(230) + 0.18 * shock + 0.35 * malignancy + 0.25 * metastatic
                 + 0.15 * cir + 1.3 * ischemic_liver + 0.5 * hemolysis_or_dic
                 + 0.30 * e["ldh"])
    inr = np.exp(np.log(1.15) + 0.30 * cir + 0.18 * lv * cir + 0.15 * alc_hepatitis
                 + 0.70 * anticoag + 0.08 * shock + 0.25 * hemolysis_or_dic
                 + 0.25 * ischemic_liver + 0.11 * e["inr"])
    # lipase: mostly normal; mild rise with renal failure, occasional pancreatitis/ulcer
    pancreatitis = rng.random(n) < 0.03 + 0.03 * alcohol
    lipase = np.exp(np.log(32) + 0.35 * np.log(cre) + 0.15 * shock + 2.0 * pancreatitis
                    + rng.normal(0, 0.65, n))

    labs = {
        "wbc_max": wbc, "hematocrit_min": hct, "platelets_min": plt_, "bun_max": bun,
        "creatinine_max": cre, "glucose_max": glucose, "calcium_min": calcium,
        "sodium_min": sodium, "potassium_max": potassium, "bicarbonate_min": bicarb,
        "aniongap_max": aniongap, "lactate_max": lactate, "ast_max": ast,
        "alt_max": alt, "bilirubin_max": bili, "albumin_min": albumin, "ldh_max": ldh,
        "inr_max": inr, "lipase_max": lipase,
    }
    for k, v in labs.items():
        d, lo, hi = FMT[k]
        labs[k] = np.round(np.clip(v, lo, hi), d)

    # ------------------------------------------------------------------ 3. outcome
    meld_like = (3.78 * np.log(np.maximum(labs["bilirubin_max"], 1.0))
                 + 11.2 * np.log(np.maximum(labs["inr_max"], 1.0))
                 + 9.57 * np.log(np.clip(labs["creatinine_max"], 1.0, 4.0)))
    logit = (-4.50
             + 0.50 * age_z
             + 0.055 * meld_like
             + 0.32 * np.log(labs["lactate_max"] / 1.5)
             + 0.30 * cir
             + 0.55 * malignancy + 0.75 * metastatic
             + 0.65 * infection
             + 0.40 * shock
             + 0.25 * frailty
             + 0.25 * heart
             - 0.45 * (labs["albumin_min"] - 3.0)
             - 0.04 * (labs["bicarbonate_min"] - 22.0)
             + 0.22 * np.log(labs["bun_max"] / 30.0)
             + 0.25 * np.log(labs["wbc_max"] / 10.0)
             - 0.30 * np.log(labs["platelets_min"] / 150.0) * (labs["platelets_min"] < 150)
             - 0.025 * (labs["sodium_min"] - 136.0) * (labs["sodium_min"] < 136)
             + 0.60 * ischemic_liver
             + 0.35 * dialysis
             + 0.15 * np.maximum(labs["potassium_max"] - 5.0, 0))
    outcome = (rng.random(n) < sigmoid(logit)).astype(int)

    # ------------------------------------------------------------------ 4. ordering
    ro = np.random.default_rng(SEED_ORDER)
    sick = 0.6 * shock + 0.5 * infection + 0.4 * cir  # clinician-perceived acuity
    # patient-level "workup intensity" (attending/team habits, admission source)
    intensity = ro.normal(0.0, 0.6, n)

    measured = {}
    # CBC: essentially universal in an ICU GI bleed (serial Hct)
    cbc = ro.random(n) < 0.995
    # BMP / chem-7 (+ calcium on most analysers): universal
    bmp = ro.random(n) < 0.99
    # Hepatic function panel: always in cirrhosis/alcohol, often otherwise as part of
    # the admission comprehensive panel; more likely when sicker
    p_hep = sigmoid(0.45 + 3.5 * cir + 1.2 * alcohol + 0.35 * sick + 0.5 * malignancy
                    + intensity)
    hep = ro.random(n) < p_hep
    # Coagulation: standard in GI bleed (pre-endoscopy, anticoagulation reversal)
    p_inr = sigmoid(2.4 + 2.5 * cir + 2.0 * anticoag + 0.4 * sick + 0.5 * intensity)
    coag = ro.random(n) < p_inr
    # Lactate: drawn on suspicion of shock / sepsis; cirrhosis teams also order
    p_lac = sigmoid(-0.55 + 0.95 * shock + 1.0 * infection + 0.4 * cir + 0.6 * intensity)
    lac_m = ro.random(n) < p_lac
    # Lipase: ED abdominal-pain panel, alcohol, epigastric pain; not serially repeated
    p_lip = sigmoid(-1.0 + 0.7 * upper + 0.7 * alcohol + 0.3 * (age < 50) + 0.6 * intensity
                    + 2.0 * pancreatitis)
    lip_m = ro.random(n) < p_lip
    # LDH: hemolysis / TMA work-up, malignancy, shock liver; rarely routine
    p_ldh = sigmoid(-2.3 + 1.2 * hemolysis_or_dic + 0.8 * malignancy + 0.5 * shock
                    + 0.9 * ischemic_liver + 0.3 * cir + 0.6 * intensity)
    ldh_m = ro.random(n) < p_ldh

    def within(panel, p):
        return panel & (ro.random(n) < p)

    measured["wbc_max"] = within(cbc, 0.998)
    measured["hematocrit_min"] = within(cbc, 0.999)
    measured["platelets_min"] = within(cbc, 0.997)
    for k in ["bun_max", "creatinine_max", "glucose_max", "sodium_min",
              "potassium_max", "bicarbonate_min"]:
        measured[k] = within(bmp, 0.997)
    measured["aniongap_max"] = measured["sodium_min"] & measured["bicarbonate_min"] & (ro.random(n) < 0.995)
    # calcium is on BMP in US labs but occasionally not resulted/added
    measured["calcium_min"] = within(bmp, 0.95)
    measured["ast_max"] = within(hep, 0.985)
    measured["alt_max"] = within(hep, 0.99)
    measured["bilirubin_max"] = within(hep, 0.985)
    # albumin: on hepatic/CMP panel; sometimes ordered alone for nutrition/ascites
    measured["albumin_min"] = within(hep, 0.92) | (~hep & (ro.random(n) < 0.08))
    measured["inr_max"] = coag
    measured["lactate_max"] = lac_m
    measured["lipase_max"] = lip_m
    measured["ldh_max"] = ldh_m

    return age, male, labs, measured, outcome


def fmt(v, d):
    if d == 0:
        return str(int(round(v)))
    return f"{v:.{d}f}"


def main():
    if len(sys.argv) != 3:
        print("usage: python simulador.py N saida.csv")
        sys.exit(1)
    n = int(sys.argv[1])
    out = sys.argv[2]
    age, male, labs, measured, outcome = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            row = [str(int(round(age[i]))), str(int(male[i]))]
            for k in COLUMNS[2:-1]:
                if measured[k][i]:
                    row.append(fmt(labs[k][i], FMT[k][0]))
                else:
                    row.append("")
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == "__main__":
    main()
