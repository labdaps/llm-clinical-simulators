"""Knowledge-only simulator: adults in the ICU with non-traumatic intracerebral
hemorrhage (ICH), still in the ICU 30 h after admission. Labs summarise the
first 24 h; outcome = in-hospital death.

Usage: python simulador.py N saida.csv

Structure
  1. Latent factors: ICH subtype (deep hypertensive, lobar/amyloid,
     anticoagulant-associated, secondary/other), comorbid state (CKD, diabetes,
     chronic liver disease/alcohol, active cancer, heart failure), neurological
     severity (continuous, ~ GCS / hematoma volume / IVH), systemic stress,
     early infection/aspiration, hypoperfusion, care-limitation propensity.
  2. Labs conditional on latents (log-normal / bounded normal, with shared
     latent drivers plus correlated residual noise inside physiological groups).
  3. Outcome: logistic function of latents and labs.
  4. Test ordering: separate RNG stream; panels go missing together
     (CBC, BMP, hepatic panel), suspicion-driven tests (lactate, LDH, lipase)
     depend on latent state.

Only standard library + numpy. Fixed seeds -> deterministic output.
"""
import csv
import sys

import numpy as np

SEED_MAIN = 20261016
SEED_ORDER = 9091

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min",
    "potassium_max", "bicarbonate_min", "aniongap_max", "lactate_max",
    "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max",
    "inr_max", "lipase_max", "outcome",
]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n):
    rng = np.random.default_rng(SEED_MAIN)

    # ------------------------------------------------------------------
    # 1. Latent factors
    # ------------------------------------------------------------------
    # Subtype: 0 deep/hypertensive, 1 lobar (CAA), 2 anticoagulant-associated,
    # 3 secondary/other (AVM, tumor, coagulopathy, sympathomimetic)
    subtype = rng.choice(4, size=n, p=[0.52, 0.24, 0.15, 0.09])

    # Age depends on subtype
    age_mu = np.choose(subtype, [63.0, 75.0, 76.0, 52.0])
    age_sd = np.choose(subtype, [13.0, 9.0, 9.0, 17.0])
    age = rng.normal(age_mu, age_sd)
    age = np.clip(np.round(age), 18, 95).astype(int)
    agez = (age - 66.0) / 14.0

    male = (rng.random(n) < np.choose(subtype, [0.60, 0.48, 0.55, 0.52])).astype(int)

    # Comorbidities (probabilities rise with age where appropriate)
    p_ckd = np.clip(0.10 + 0.06 * agez + 0.05 * (subtype == 0), 0.02, 0.5)
    ckd = rng.random(n) < p_ckd
    p_dm = np.clip(0.28 + 0.03 * agez + 0.06 * (subtype == 0), 0.05, 0.6)
    dm = rng.random(n) < p_dm
    p_liver = np.where(subtype == 3, 0.12, 0.04) + 0.03 * (male == 1)
    liver = rng.random(n) < p_liver
    alcohol = rng.random(n) < np.clip(0.07 + 0.05 * male + 0.4 * liver, 0, 0.8)
    cancer = rng.random(n) < np.where(subtype == 3, 0.18, 0.05)
    hf = rng.random(n) < np.clip(0.07 + 0.05 * agez + 0.10 * (subtype == 2), 0.01, 0.5)
    # Anticoagulant class within subtype 2: warfarin vs DOAC
    warfarin = (subtype == 2) & (rng.random(n) < 0.45)
    doac = (subtype == 2) & ~warfarin

    # Neurological severity (higher = worse: lower GCS, larger volume, IVH)
    sev = rng.normal(0.0, 1.0, n)
    sev += np.choose(subtype, [0.0, -0.15, 0.45, 0.10])
    sev += 0.12 * agez
    sev += 0.25 * liver  # coagulopathy -> expansion
    ivh = rng.random(n) < sigmoid(-0.9 + 0.9 * sev + 0.6 * (subtype == 0))
    sev = sev + 0.35 * ivh

    # Systemic stress response (catecholamine surge) tied to severity
    stress = 0.6 * sev + rng.normal(0, 0.8, n)

    # Early infection / aspiration pneumonia, more with low GCS and age
    infection = rng.random(n) < sigmoid(-2.4 + 0.7 * sev + 0.25 * agez)

    # Hypoperfusion / shock-like state (rare in ICH; herniation, sepsis, HF)
    hypoperf = (0.35 * sev + 0.8 * infection + 0.5 * hf + rng.normal(0, 1, n)) > 1.9

    # Care-limitation propensity (DNR / withdrawal) — age, severity, frailty
    frailty = 0.5 * agez + 0.4 * ckd + 0.5 * cancer + 0.4 * hf + 0.3 * liver + rng.normal(0, 0.6, n)
    climit = 0.9 * sev + 0.6 * agez + 0.3 * cancer + rng.normal(0, 0.7, n)

    # ------------------------------------------------------------------
    # 2. Labs
    # ------------------------------------------------------------------
    # Correlated residual noise (standard normal), groups:
    # 0 bun, 1 creat, 2 hct, 3 albumin, 4 calcium, 5 ast, 6 alt, 7 ldh, 8 bili, 9 wbc, 10 plt
    k = 11
    R = np.eye(k)

    def setc(i, j, r):
        R[i, j] = R[j, i] = r

    setc(0, 1, 0.65)   # BUN-creatinine
    setc(2, 3, 0.35)   # hct-albumin (hemodilution, nutrition)
    setc(3, 4, 0.55)   # albumin-calcium (total Ca bound)
    setc(2, 4, 0.20)
    setc(5, 6, 0.75)   # AST-ALT
    setc(5, 7, 0.45)   # AST-LDH
    setc(6, 7, 0.25)
    setc(5, 8, 0.20)
    setc(9, 10, 0.15)  # reactive WBC-platelets
    L = np.linalg.cholesky(R)
    z = rng.standard_normal((n, k)) @ L.T

    # Hemodilution / volume (fluids) latent
    dil = rng.normal(0, 1, n)

    # WBC (stress leukocytosis + infection)
    wbc = np.exp(np.log(9.5) + 0.12 * stress + 0.30 * infection + 0.06 * sev
                 - 0.15 * cancer * (rng.random(n) < 0.3) + 0.28 * z[:, 9])
    wbc = np.clip(wbc, 1.0, 60.0)

    # Hematocrit min
    hct = (np.where(male == 1, 39.0, 35.5) - 1.0 * agez - 3.5 * ckd - 3.0 * liver
           - 2.5 * cancer - 1.0 * dil - 0.5 * infection + 3.2 * z[:, 2])
    hct = np.clip(hct, 15.0, 58.0)

    # Platelets min
    plt = np.exp(np.log(205) - 0.07 * agez - 0.55 * liver - 0.18 * alcohol
                 - 0.20 * cancer - 0.05 * dil - 0.08 * infection
                 + 0.30 * z[:, 10] + 0.05 * z[:, 9])
    plt = np.clip(plt, 5.0, 900.0)

    # Kidney: creatinine, BUN
    cr = np.exp(np.log(0.85) + 0.18 * male + 0.08 * agez + 0.85 * ckd + 0.15 * hf
                + 0.12 * dm + 0.15 * hypoperf + 0.25 * z[:, 1])
    cr = np.clip(cr, 0.3, 15.0)
    bun = np.exp(np.log(15.0) + 0.15 * agez + 0.70 * ckd + 0.25 * hf + 0.10 * infection
                 + 0.15 * hypoperf + 0.15 * liver * alcohol + 0.30 * z[:, 0])
    bun = np.clip(bun, 3.0, 180.0)

    # Glucose max (stress hyperglycemia + diabetes)
    glu = np.exp(np.log(132) + 0.11 * stress + 0.35 * dm + 0.06 * sev + 0.08 * infection
                 + rng.normal(0, 0.20, n))
    glu = np.clip(glu, 55.0, 900.0)

    # Lactate max (seizure, catecholamine surge, hypoperfusion, liver)
    lac = np.exp(np.log(1.6) + 0.14 * stress + 0.55 * hypoperf + 0.20 * liver
                 + 0.10 * dm + rng.normal(0, 0.38, n))
    lac = np.clip(lac, 0.4, 20.0)

    # Albumin min
    alb = (3.75 - 0.15 * agez - 0.45 * liver - 0.35 * cancer - 0.25 * infection
           - 0.15 * ckd - 0.15 * dil - 0.10 * sev + 0.38 * z[:, 3])
    alb = np.clip(alb, 1.2, 5.3)

    # Calcium min (tracks albumin; low in CKD)
    ca = 8.75 + 0.55 * (alb - 3.75) - 0.20 * ckd - 0.10 * dil + 0.30 * z[:, 4]
    ca = np.clip(ca, 5.5, 11.8)

    # Sodium min (hyponatremia: SIADH, cerebral salt wasting; mild hypertonic use
    # raises the floor in the most severe)
    na = (138.5 - 0.6 * agez - 1.5 * liver - 1.0 * hf - 0.6 * dm + 0.5 * sev
          + rng.normal(0, 2.8, n))
    sw = rng.random(n) < 0.05  # SIADH/CSW early
    na = na - sw * rng.uniform(3, 10, n)
    na = np.clip(np.round(na), 110, 165)

    # Potassium max
    k_ = (4.15 + 0.45 * ckd + 0.10 * hf + 0.08 * dm + 0.15 * hypoperf
          - 0.10 * stress + rng.normal(0, 0.38, n))
    k_ = np.clip(k_, 2.5, 7.5)

    # Bicarbonate min
    hco3 = (23.3 - 2.0 * ckd - 1.4 * np.log(lac / 1.6) * 2.0 - 1.5 * hypoperf
            - 0.4 * dil + rng.normal(0, 2.0, n))
    hco3 = np.clip(np.round(hco3), 6, 40)

    # Anion gap max (lactate, uremia)
    ag = (12.5 + 1.2 * (lac - 1.6) + 1.5 * ckd + 0.025 * (bun - 15) + 0.3 * (23.3 - hco3) * 0.3
          + rng.normal(0, 1.8, n))
    ag = np.clip(np.round(ag), 3, 40)

    # Liver enzymes
    ast = np.exp(np.log(25) + 0.70 * liver + 0.35 * alcohol + 0.25 * hypoperf
                 + 0.04 * sev + 0.10 * hf + 0.40 * z[:, 5])
    ast = np.clip(ast, 6, 5000)
    alt = np.exp(np.log(21) + 0.10 * male + 0.50 * liver + 0.20 * alcohol + 0.20 * hypoperf
                 - 0.08 * agez + 0.45 * z[:, 6])
    alt = np.clip(alt, 4, 5000)
    bili = np.exp(np.log(0.6) + 0.75 * liver + 0.15 * alcohol + 0.15 * hf + 0.15 * infection
                  + 0.10 * male + 0.40 * z[:, 8])
    bili = np.clip(bili, 0.1, 30.0)
    ldh = np.exp(np.log(230) + 0.25 * liver + 0.30 * cancer + 0.20 * hypoperf + 0.05 * sev
                 + 0.08 * agez + 0.25 * z[:, 7])
    ldh = np.clip(ldh, 90, 5000)

    # INR max: anticoagulant (pre-reversal value), liver disease
    inr = np.exp(np.log(1.08) + 0.05 * agez + 0.35 * liver + 0.08 * hf + rng.normal(0, 0.07, n))
    inr_w = np.exp(rng.normal(np.log(2.6), 0.35, n))   # warfarin admission INR
    inr_d = np.exp(rng.normal(np.log(1.30), 0.15, n))  # DOAC effect (mild)
    inr = np.where(warfarin, np.maximum(inr, inr_w), inr)
    inr = np.where(doac, np.maximum(inr, inr_d), inr)
    inr = np.clip(inr, 0.8, 12.0)

    # Lipase max
    lip = np.exp(np.log(30) + 0.25 * ckd + 0.35 * alcohol + 0.10 * sev
                 + rng.normal(0, 0.55, n))
    pancreatitis = rng.random(n) < (0.005 + 0.03 * alcohol)
    lip = np.where(pancreatitis, lip * rng.uniform(3, 15, n), lip)
    lip = np.clip(lip, 3, 5000)

    # ------------------------------------------------------------------
    # 3. Outcome: in-hospital death (mostly after withdrawal of care)
    # ------------------------------------------------------------------
    lp = (-2.65
          + 1.05 * sev
          + 0.55 * agez
          + 0.45 * np.maximum(climit - 1.0, 0)
          + 0.35 * frailty
          + 0.35 * ivh
          + 0.40 * infection
          + 0.60 * hypoperf
          + 0.30 * (subtype == 2)
          - 0.25 * (subtype == 3) * (age < 50)
          # lab contributions (beyond latents)
          + 0.45 * np.log(glu / 132)
          + 0.35 * np.log(wbc / 9.5)
          + 0.25 * np.log(lac / 1.6)
          + 0.20 * np.log(cr / 0.9)
          + 0.15 * np.log(bun / 15)
          - 0.30 * (alb - 3.75)
          - 0.25 * np.log(plt / 205)
          + 0.35 * np.log(inr / 1.08)
          + 0.04 * np.maximum(135 - na, 0)
          + 0.08 * np.maximum(na - 148, 0)
          - 0.04 * (hco3 - 23)
          + 0.20 * np.log(bili / 0.6))
    p_death = sigmoid(lp)
    outcome = (rng.random(n) < p_death).astype(int)

    # ------------------------------------------------------------------
    # 4. Test-ordering model (separate random stream)
    # ------------------------------------------------------------------
    orng = np.random.default_rng(SEED_ORDER)
    acuity = 0.5 * sev + 0.8 * infection + 1.0 * hypoperf + 0.4 * liver
    # CBC: virtually universal in ICU first day
    cbc = orng.random(n) < 0.985
    # BMP (Na, K, HCO3, BUN, Cr, glucose, AG; calcium usually in panel)
    bmp = orng.random(n) < 0.985
    ca_in = bmp & (orng.random(n) < 0.96)
    # Coagulation: ICH workup -> PT/INR nearly always on admission
    coag = orng.random(n) < sigmoid(2.6 + 1.0 * (subtype == 2) + 0.5 * liver)
    # Hepatic function panel (AST, ALT, bili, albumin) - CMP vs BMP practice,
    # higher with liver disease, alcohol, anticoagulant, acuity
    p_hep = sigmoid(-0.35 + 0.30 * acuity + 1.6 * liver + 0.8 * alcohol
                    + 0.4 * (subtype == 2) + 0.4 * cancer + 0.1 * agez)
    hep = orng.random(n) < p_hep
    # Albumin sometimes ordered alone (or not resulted in hepatic panel)
    alb_m = (hep & (orng.random(n) < 0.95)) | (~hep & (orng.random(n) < 0.08))
    bili_m = hep & (orng.random(n) < 0.97)
    # Lactate: ABG/VBG on suspicion of hypoperfusion, sepsis, seizure, intubated
    p_lac = sigmoid(-1.0 + 0.55 * sev + 1.0 * infection + 2.2 * hypoperf + 0.8 * liver
                    + 0.6 * (lac > 2.5))
    lac_m = orng.random(n) < p_lac
    # LDH: hemolysis, malignancy, TTP suspicion with low platelets
    p_ldh = sigmoid(-2.4 + 1.2 * cancer + 1.4 * (plt < 100) + 0.6 * liver + 0.3 * acuity
                    + 0.8 * hep - 0.8)
    ldh_m = orng.random(n) < p_ldh
    # Lipase: abdominal suspicion, alcohol, deranged LFTs
    p_lip = sigmoid(-2.6 + 1.3 * alcohol + 0.9 * liver + 0.5 * hep + 0.8 * (ast > 80)
                    + 0.2 * acuity)
    lip_m = orng.random(n) < p_lip

    def mask(x, m):
        return np.where(m, x, np.nan)

    data = {
        "age": age,
        "male": male,
        "wbc_max": mask(np.round(wbc, 1), cbc),
        "hematocrit_min": mask(np.round(hct, 1), cbc),
        "platelets_min": mask(np.round(plt), cbc),
        "bun_max": mask(np.round(bun), bmp),
        "creatinine_max": mask(np.round(cr, 2), bmp),
        "glucose_max": mask(np.round(glu), bmp | (orng.random(n) < 0.5)),
        "calcium_min": mask(np.round(ca, 1), ca_in),
        "sodium_min": mask(na, bmp),
        "potassium_max": mask(np.round(k_, 1), bmp),
        "bicarbonate_min": mask(hco3, bmp),
        "aniongap_max": mask(ag, bmp),
        "lactate_max": mask(np.round(lac, 1), lac_m),
        "ast_max": mask(np.round(ast), hep),
        "alt_max": mask(np.round(alt), hep),
        "bilirubin_max": mask(np.round(bili, 1), bili_m),
        "albumin_min": mask(np.round(alb, 1), alb_m),
        "ldh_max": mask(np.round(ldh), ldh_m),
        "inr_max": mask(np.round(inr, 1), coag),
        "lipase_max": mask(np.round(lip), lip_m),
        "outcome": outcome,
    }
    return data


INT_COLS = {"platelets_min", "bun_max", "glucose_max", "sodium_min",
            "bicarbonate_min", "aniongap_max", "ast_max", "alt_max", "ldh_max",
            "lipase_max"}


def fmt(col, v):
    if col in ("age", "male", "outcome"):
        return str(int(v))
    if np.isnan(v):
        return ""
    if col in INT_COLS:
        return str(int(round(float(v))))
    return repr(round(float(v), 2))


def main():
    if len(sys.argv) != 3:
        print("usage: python simulador.py N saida.csv")
        sys.exit(1)
    n = int(sys.argv[1])
    out = sys.argv[2]
    data = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            w.writerow([fmt(c, data[c][i]) for c in COLUMNS])


if __name__ == "__main__":
    main()
