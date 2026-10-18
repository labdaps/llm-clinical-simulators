"""Knowledge-only simulator of an unselected adult ICU cohort (stay >= 30 h).

Usage: python simulador.py N saida.csv

Generative structure
  1. Latent state: admission category (case mix), comorbidities, global severity,
     and organ-dysfunction scores (shock/hypoperfusion, inflammation, renal,
     hepatic, coagulopathy, bleeding, hemodilution).
  2. Labs (worst value in the first 24 h) conditional on the latent state.
  3. ICU death as a logistic function of the latent state and the true labs.
  4. Test ordering (separate random stream): panels drawn together go missing
     together; suspicion-driven tests depend on category and severity.

Only numpy and the standard library. Fixed seeds -> deterministic output.
"""
import csv
import sys

import numpy as np

SEED_PATIENT = 20261016
SEED_ORDERING = 7130901

COLUMNS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
           "creatinine_max", "glucose_max", "calcium_min", "sodium_min",
           "potassium_max", "bicarbonate_min", "aniongap_max", "lactate_max",
           "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max",
           "inr_max", "lipase_max", "outcome"]

# ---------------------------------------------------------------------------
# Case mix among patients still in the ICU at 30 h (short uncomplicated stays,
# e.g. routine post-op and overdoses, are depleted by the inclusion rule).
# columns: name, prob, age mean, age sd, P(male), severity mean,
#          shock, inflammation, bleeding, hepatic, renal, death-logit offset
# ---------------------------------------------------------------------------
CATS = [
    ("sepsis",        0.22, 67, 15, 0.53,  0.45, 0.9, 1.6, 0.0, 0.35, 0.6,  0.15),
    ("resp_failure",  0.12, 66, 15, 0.52,  0.25, 0.3, 0.6, 0.0, 0.0,  0.1,  0.15),
    ("cardiac_med",   0.12, 69, 14, 0.60,  0.15, 0.6, 0.0, 0.0, 0.2,  0.4,  0.10),
    ("cardiac_surg",  0.08, 66, 11, 0.72, -0.45, 0.4, 0.3, 0.5, 0.0,  0.2, -1.10),
    ("general_surg",  0.10, 63, 15, 0.52, -0.10, 0.3, 0.6, 0.5, 0.0,  0.1, -0.35),
    ("trauma",        0.06, 50, 20, 0.70, -0.05, 0.3, 0.3, 1.0, 0.0, -0.1, -0.20),
    ("neuro",         0.12, 64, 16, 0.52,  0.00,-0.3, 0.0, 0.0, 0.0, -0.3,  0.45),
    ("gi_bleed",      0.06, 64, 15, 0.60,  0.05, 0.4, 0.0, 1.6, 0.4,  0.4, -0.20),
    ("liver_failure", 0.03, 56, 12, 0.64,  0.55, 0.4, 0.4, 0.5, 2.2,  0.9,  0.35),
    ("metabolic_tox", 0.05, 46, 17, 0.52, -0.40, 0.1, 0.0, 0.0, 0.0,  0.5, -1.20),
    ("pancreatitis",  0.02, 52, 15, 0.58,  0.10, 0.5, 1.2, 0.0, 0.5,  0.4, -0.25),
    ("other_onc",     0.02, 62, 14, 0.52,  0.35, 0.3, 0.5, 0.2, 0.3,  0.2,  0.40),
]
CAT_NAMES = [c[0] for c in CATS]
CI = {n: i for i, n in enumerate(CAT_NAMES)}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    return np.log(p / (1.0 - p))


def simulate(n):
    rng = np.random.default_rng(SEED_PATIENT)
    par = np.array([c[1:] for c in CATS], dtype=float)
    probs = par[:, 0] / par[:, 0].sum()
    cat = rng.choice(len(CATS), size=n, p=probs)
    is_ = {name: (cat == CI[name]) for name in CAT_NAMES}

    # ---------------- demographics ----------------
    age = rng.normal(par[cat, 1], par[cat, 2])
    # soft reflection of the lower tail (adults only), cap at 91
    age = np.where(age < 18, 18 + rng.uniform(0, 6, n), age)
    age = np.clip(age, 18, 91)
    male = (rng.random(n) < par[cat, 3]).astype(int)
    agez = (age - 65.0) / 15.0

    # ---------------- comorbidities ----------------
    def comorb(base_logit):
        return rng.random(n) < sigmoid(base_logit)

    diabetes = comorb(-1.0 + 0.25 * agez + 1.5 * is_["metabolic_tox"]
                      + 0.4 * is_["cardiac_med"] + 0.3 * is_["cardiac_surg"])
    ckd = comorb(-2.0 + 0.45 * agez + 0.6 * diabetes + 0.3 * is_["cardiac_med"])
    chf = comorb(-1.9 + 0.5 * agez + 1.6 * is_["cardiac_med"] + 0.5 * ckd)
    cirrhosis = comorb(-3.6 + 4.5 * is_["liver_failure"] + 1.6 * is_["gi_bleed"]
                       + 0.4 * is_["sepsis"])
    malignancy = comorb(-2.1 + 0.2 * agez + 3.2 * is_["other_onc"] + 0.4 * is_["sepsis"]
                        + 0.3 * is_["general_surg"])
    copd = comorb(-2.3 + 0.3 * agez + 1.3 * is_["resp_failure"])
    anticoag = comorb(-2.6 + 0.5 * agez + 0.9 * chf + 0.6 * is_["neuro"])
    dka = is_["metabolic_tox"] & (rng.random(n) < 0.45)
    diabetes = diabetes | dka
    hemolysis = rng.random(n) < (0.01 + 0.04 * malignancy + 0.02 * is_["sepsis"])
    neutropenic = malignancy & (rng.random(n) < 0.18)

    # ---------------- global severity ----------------
    sev = (par[cat, 4] + 0.18 * agez + 0.25 * malignancy + 0.15 * chf
           + 0.25 * cirrhosis + rng.normal(0, 1.0, n))

    # ---------------- organ dysfunction latents (continuous, ~0 = none) -------
    shock = par[cat, 5] + 0.75 * sev + rng.normal(0, 0.8, n)
    inflam = par[cat, 6] + 0.30 * sev + rng.normal(0, 0.7, n)
    bleed = par[cat, 7] + rng.normal(0, 0.6, n)
    hepatic = (par[cat, 8] + 1.4 * cirrhosis + 0.30 * np.maximum(shock, 0)
               + 0.15 * sev + rng.normal(0, 0.6, n))
    renal = (par[cat, 9] - 0.45 + 0.45 * np.maximum(shock, 0) + 0.25 * sev + 0.3 * agez
             + 0.4 * dka + rng.normal(0, 0.7, n))
    coag = (0.55 * np.maximum(hepatic, 0) + 0.35 * np.maximum(inflam - 1, 0)
            + 0.20 * np.maximum(shock, 0) + 0.3 * is_["cardiac_surg"]
            + rng.normal(0, 0.35, n))
    hemodil = (0.6 * is_["cardiac_surg"] + 0.3 * is_["general_surg"] + 0.3 * is_["trauma"]
               + 0.25 * np.maximum(shock, 0) + 0.15 * sev + rng.normal(0, 0.5, n))

    shock_p = np.maximum(shock, 0)
    renal_p = np.maximum(renal, 0)
    hep_p = np.maximum(hepatic, 0)

    # correlated residual noise for the labs (biological variability shared by labs)
    eps = rng.normal(0, 1, (n, 19))

    def lognorm(median_log, sd, k):
        return np.exp(median_log + sd * eps[:, k])

    # ---------------- labs ----------------
    # WBC: leukocytosis with inflammation/stress; neutropenia in subset of malignancy
    wbc = lognorm(np.log(9.5) + 0.28 * inflam + 0.08 * sev + 0.10 * is_["trauma"]
                  + 0.10 * is_["cardiac_surg"], 0.36, 0)
    wbc = np.where(neutropenic, wbc * np.exp(rng.normal(-1.9, 0.7, n)), wbc)
    wbc = np.clip(wbc, 0.1, 150)

    # Hematocrit minimum
    hct = (34.5 - 3.8 * bleed - 2.8 * hemodil - 2.5 * ckd - 2.0 * malignancy
           - 1.5 * cirrhosis + 1.2 * male + 1.0 * copd + 4.5 * eps[:, 1])
    hct = np.clip(hct, 12, 60)

    # Platelets minimum: consumption (sepsis/DIC), hypersplenism, bypass, dilution
    plt_ = lognorm(np.log(235) - 0.22 * np.maximum(inflam - 0.8, 0) - 0.25 * coag
                   - 0.55 * cirrhosis - 0.20 * hemodil - 0.30 * malignancy * 0.6
                   - 0.6 * neutropenic, 0.42, 2)
    plt_ = np.clip(plt_, 4, 900)

    # Creatinine maximum: baseline (sex, CKD) + AKI
    cr_log = (np.log(0.85) + 0.15 * male + 0.95 * ckd + 0.42 * renal_p
              + 0.08 * renal + 0.27 * eps[:, 3])
    creat = np.clip(np.exp(cr_log), 0.2, 20)

    # BUN maximum: tracks creatinine, plus GI bleeding, catabolism, age, CHF
    bun_log = (np.log(17) + 0.75 * (cr_log - np.log(0.9)) + 0.35 * is_["gi_bleed"]
               + 0.10 * agez + 0.15 * chf + 0.06 * sev + 0.28 * eps[:, 4]
               + 0.25 * eps[:, 3])
    bun = np.clip(np.exp(bun_log), 2, 250)

    # Glucose maximum: stress hyperglycaemia, diabetes, DKA
    glu_log = (np.log(140) + 0.35 * diabetes + 0.06 * sev + 0.05 * inflam
               + 0.10 * is_["cardiac_surg"] + 0.12 * is_["neuro"] + 0.30 * eps[:, 5])
    glu = np.exp(glu_log)
    glu = np.where(dka, np.exp(rng.normal(np.log(520), 0.35, n)), glu)
    glu = np.clip(glu, 35, 1500)

    # Albumin minimum: acute phase, capillary leak, cirrhosis, malnutrition, dilution
    alb = (3.25 - 0.20 * sev - 0.18 * np.maximum(inflam, 0) - 0.55 * cirrhosis
           - 0.25 * malignancy - 0.20 * hemodil - 0.10 * agez + 0.45 * eps[:, 6])
    alb = np.clip(alb, 1.0, 5.2)

    # Calcium minimum (total): follows albumin, low in pancreatitis/sepsis/CKD
    ca = (8.4 + 0.65 * (alb - 3.2) - 0.8 * is_["pancreatitis"] - 0.15 * shock_p
          - 0.25 * ckd + 1.6 * (malignancy & (rng.random(n) < 0.15))  # hypercalcaemia
          + 0.42 * eps[:, 7])
    ca = np.clip(ca, 4.5, 15)

    # Sodium minimum: hyponatraemia in cirrhosis, CHF, SIADH, DKA (translocational)
    na = (137.5 - 3.5 * cirrhosis - 1.8 * chf - 1.2 * is_["neuro"] * 0.5
          - 0.016 * (glu - 140).clip(0, None) - 0.4 * sev + 3.6 * eps[:, 8])
    # subset with hypernatraemia (neuro, free-water deficit in elderly)
    hyper = rng.random(n) < (0.03 + 0.04 * is_["neuro"] + 0.02 * (agez > 1))
    na = np.where(hyper, na + rng.gamma(2.0, 3.0, n), na)
    na = np.clip(na, 105, 175)

    # Bicarbonate minimum: lactic acidosis, uraemic acidosis, DKA; COPD compensation
    bic = (24.0 - 1.8 * shock_p - 1.3 * renal_p - 0.8 * ckd + 3.5 * copd
           - 0.5 * is_["gi_bleed"] + 2.3 * eps[:, 9] - 0.4 * eps[:, 10])
    bic = np.where(dka, rng.normal(9, 3.5, n), bic)
    bic = np.clip(bic, 3, 45)

    # Lactate maximum: hypoperfusion; liver clearance; post-bypass
    lac_log = (np.log(1.5) + 0.38 * shock + 0.18 * hep_p * 0.5 + 0.25 * is_["cardiac_surg"]
               + 0.15 * dka + 0.40 * eps[:, 10])
    lac = np.clip(np.exp(lac_log), 0.3, 30)

    # Potassium maximum: renal failure, acidosis, DKA, tissue injury, haemolysis
    k = (4.25 + 0.28 * renal_p + 0.25 * ckd + 0.04 * np.maximum(24 - bic, 0)
         + 0.5 * dka + 0.30 * hemolysis + 0.45 * eps[:, 11])
    k = np.clip(k, 2.2, 9.0)

    # Anion gap maximum: lactate, ketones, uraemic anions; lowered by hypoalbuminaemia
    ag = (13.0 + 0.9 * (lac - 1.2) + 0.8 * renal_p + 0.3 * ckd + 11.0 * dka
          + 2.3 * (alb - 3.5) * 0.5 + 2.3 * eps[:, 12])
    ag = np.clip(ag, 3, 50)

    # Liver enzymes: shock liver (AST >> ALT, very high), hepatitis, congestion
    shockliver = (shock > 1.7) & (rng.random(n) < sigmoid(2.2 * (shock - 2.4)))
    ast_log = (np.log(32) + 0.45 * hep_p + 0.20 * shock_p + 0.25 * is_["trauma"]
               + 0.15 * is_["cardiac_surg"] + 0.55 * eps[:, 13])
    ast = np.exp(ast_log)
    ast = np.where(shockliver, ast * np.exp(rng.normal(2.6, 0.8, n)), ast)
    ast = np.where(hemolysis, ast * 1.8, ast)
    ast = np.clip(ast, 6, 20000)

    alt_log = (np.log(27) + 0.38 * hep_p + 0.12 * shock_p + 0.15 * is_["trauma"]
               + 0.80 * (ast_log - np.log(32) - 0.45 * hep_p - 0.20 * shock_p)  # shared
               + 0.35 * eps[:, 14])
    alt = np.exp(alt_log)
    alt = np.where(shockliver, alt * np.exp(rng.normal(2.0, 0.8, n)), alt)
    alt = np.clip(alt, 4, 15000)

    bili_log = (np.log(0.65) + 0.55 * hep_p + 0.20 * np.maximum(inflam - 0.8, 0)
                + 0.5 * hemolysis + 0.10 * male + 0.50 * eps[:, 15])
    bili = np.clip(np.exp(bili_log), 0.1, 50)

    # LDH: tissue injury, haemolysis, malignancy, shock
    ldh_log = (np.log(260) + 0.20 * shock_p + 0.15 * hep_p + 0.30 * malignancy
               + 0.9 * hemolysis + 0.35 * (np.log(ast) - np.log(32)) + 0.30 * eps[:, 16])
    ldh = np.clip(np.exp(ldh_log), 90, 20000)

    # INR maximum: synthetic failure, consumption, anticoagulation, post-bypass
    inr_log = (np.log(1.15) + 0.20 * coag + 0.10 * hep_p + 0.55 * anticoag
               + 0.10 * eps[:, 17])
    inr = np.clip(np.exp(inr_log), 0.8, 15)

    # Lipase: pancreatitis, renal clearance, gut ischaemia/biliary disease
    lip_log = (np.log(28) + 3.2 * is_["pancreatitis"] + 0.25 * renal_p
               + 0.20 * is_["gi_bleed"] + 0.15 * is_["general_surg"] + 0.20 * dka
               + 0.60 * eps[:, 18])
    lip = np.clip(np.exp(lip_log), 3, 10000)

    # ---------------- outcome: death in ICU ----------------
    # latent part: age, global severity, organ failures, case mix, comorbidity
    lp_latent = (0.40 * agez
                 + 0.30 * sev
                 + 0.15 * shock_p
                 + 0.08 * renal_p
                 + 0.12 * hep_p
                 + par[cat, 10]
                 + 0.50 * malignancy + 0.20 * chf + 0.35 * cirrhosis)
    # lab part: worst values in the first 24 h (true values, measured or not)
    lp_labs = (0.45 * np.log(lac / 1.5)
               + 0.30 * np.log(bun / 18)
               + 0.12 * np.log(creat / 1.0)
               - 0.45 * (alb - 3.0)
               + 0.20 * np.log(bili / 0.8)
               + 0.35 * np.log(inr / 1.2)
               + 0.30 * np.maximum(np.log(150 / plt_), 0)
               + 0.25 * np.maximum(np.log(wbc / 12), 0)
               + 0.45 * np.maximum(np.log(4 / wbc), 0)
               - 0.03 * (hct - 30)
               + 0.08 * np.maximum(k - 5.0, 0)
               - 0.04 * (bic - 22)
               + 0.04 * np.maximum(ag - 14, 0)
               + 0.05 * np.maximum(132 - na, 0) + 0.08 * np.maximum(na - 145, 0)
               + 0.25 * np.maximum(7.5 - ca, 0)
               + 0.10 * np.log(ast / 40).clip(0, None)
               + 0.12 * np.log(ldh / 300).clip(0, None)
               + 0.15 * np.log(glu / 180).clip(0, None))
    # unmeasured risk: frailty, goals-of-care decisions, events after 24 h
    lp_unobs = rng.normal(0, 0.8, n)
    lp = -3.90 + lp_latent + 0.55 * lp_labs + lp_unobs
    p_death = sigmoid(lp)
    outcome = (rng.random(n) < p_death).astype(int)

    labs = {
        "wbc_max": wbc, "hematocrit_min": hct, "platelets_min": plt_, "bun_max": bun,
        "creatinine_max": creat, "glucose_max": glu, "calcium_min": ca,
        "sodium_min": na, "potassium_max": k, "bicarbonate_min": bic,
        "aniongap_max": ag, "lactate_max": lac, "ast_max": ast, "alt_max": alt,
        "bilirubin_max": bili, "albumin_min": alb, "ldh_max": ldh, "inr_max": inr,
        "lipase_max": lip,
    }

    # ---------------- test-ordering model (separate stream) ----------------
    ro = np.random.default_rng(SEED_ORDERING)
    sv = sev  # sicker -> more tests ordered
    measured = {}

    # CBC: wbc, hematocrit, platelets drawn together (near universal)
    cbc = ro.random(n) < 0.985
    for col in ("wbc_max", "hematocrit_min", "platelets_min"):
        measured[col] = cbc & (ro.random(n) < 0.997)

    # Basic metabolic panel: Na, K, HCO3, BUN, Cr, glucose (+Cl -> anion gap)
    bmp = ro.random(n) < 0.988
    for col in ("sodium_min", "potassium_max", "bicarbonate_min", "bun_max",
                "creatinine_max", "glucose_max"):
        measured[col] = bmp & (ro.random(n) < 0.998)
    measured["aniongap_max"] = (measured["sodium_min"] & measured["bicarbonate_min"]
                                & (ro.random(n) < 0.995))
    # Calcium: usually added to the chemistry, a bit more when sicker
    measured["calcium_min"] = bmp & (ro.random(n) < sigmoid(2.0 + 0.4 * sv
                                                            + 1.0 * is_["pancreatitis"]))

    # Coagulation (INR): near universal post cardiac surgery, bleeding, liver
    inr_off = np.select(
        [is_["cardiac_surg"], is_["liver_failure"], is_["gi_bleed"], is_["trauma"],
         is_["sepsis"], is_["neuro"], is_["general_surg"], is_["pancreatitis"]],
        [3.8, 3.2, 2.6, 2.0, 1.2, 0.9, 1.0, 1.0], default=0.3)
    measured["inr_max"] = ro.random(n) < sigmoid(inr_off + 0.45 * sv + 1.2 * anticoag
                                                 + 0.8 * cirrhosis)

    # Lactate: driven by suspicion of sepsis/shock; routine on post-bypass blood gases
    lac_off = np.select(
        [is_["sepsis"], is_["cardiac_surg"], is_["trauma"], is_["liver_failure"],
         is_["gi_bleed"], is_["metabolic_tox"], is_["pancreatitis"], is_["neuro"]],
        [1.6, 2.0, 0.8, 0.7, 0.3, 0.3, 0.6, -1.0], default=-0.3)
    measured["lactate_max"] = ro.random(n) < sigmoid(lac_off + 0.55 * sv + 0.35 * shock_p)

    # Hepatic panel: AST, ALT, bilirubin drawn together; albumin often with them
    lft_off = np.select(
        [is_["liver_failure"], is_["pancreatitis"], is_["sepsis"], is_["gi_bleed"],
         is_["other_onc"], is_["metabolic_tox"], is_["trauma"], is_["general_surg"],
         is_["cardiac_surg"], is_["neuro"]],
        [4.0, 3.5, 0.6, 0.9, 0.6, 0.2, 0.0, -0.1, -0.6, -0.9], default=-0.3)
    lft = ro.random(n) < sigmoid(lft_off + 0.45 * sv + 1.5 * cirrhosis + 0.3 * malignancy)
    measured["ast_max"] = lft & (ro.random(n) < 0.995)
    measured["alt_max"] = lft & (ro.random(n) < 0.995)
    measured["bilirubin_max"] = lft & (ro.random(n) < 0.98)
    measured["albumin_min"] = np.where(lft, ro.random(n) < 0.80,
                                       ro.random(n) < sigmoid(-2.6 + 0.3 * sv))

    # LDH: ordered on suspicion (haemolysis, malignancy, liver injury, shock)
    measured["ldh_max"] = ro.random(n) < sigmoid(
        -2.4 + 0.30 * sv + 0.9 * malignancy + 2.5 * hemolysis + 1.0 * lft
        + 1.0 * is_["liver_failure"] + 0.6 * is_["pancreatitis"] + 0.4 * neutropenic)

    # Lipase: abdominal presentations, pancreatitis, liver disease, DKA
    lip_off = np.select(
        [is_["pancreatitis"], is_["liver_failure"], is_["metabolic_tox"], is_["gi_bleed"],
         is_["general_surg"], is_["sepsis"]],
        [5.0, 0.3, -0.3, -0.8, -1.2, -1.6], default=-2.8)
    measured["lipase_max"] = ro.random(n) < sigmoid(lip_off + 0.20 * sv + 0.7 * lft
                                                    + 0.8 * dka)

    return age, male, labs, measured, outcome


FMT = {
    "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
    "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1, "sodium_min": 0,
    "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0, "lactate_max": 1,
    "ast_max": 0, "alt_max": 0, "bilirubin_max": 1, "albumin_min": 1, "ldh_max": 0,
    "inr_max": 1, "lipase_max": 0,
}


def fmt(v, d):
    if d == 0:
        return str(int(round(float(v))))
    return f"{float(v):.{d}f}"


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python simulador.py N saida.csv")
    n = int(sys.argv[1])
    out = sys.argv[2]
    age, male, labs, measured, outcome = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for i in range(n):
            row = [str(int(round(age[i]))), str(int(male[i]))]
            for col in COLUMNS[2:-1]:
                row.append(fmt(labs[col][i], FMT[col]) if measured[col][i] else "")
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == "__main__":
    main()
