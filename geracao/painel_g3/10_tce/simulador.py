"""Knowledge-only simulator: adults in the ICU with traumatic intracranial injury
(still in the ICU at 30 h), labs = most abnormal value in the first 24 h of ICU,
outcome = in-hospital death.

Usage:  python simulador.py N output.csv

Structure (generative / causal):
  1. Latent factors: case-mix subtype, TBI severity, extracranial injury burden,
     hemorrhagic shock, TBI-associated coagulopathy, chronic comorbidity
     (CKD, diabetes, chronic liver disease / alcohol use), acute intoxication,
     pre-injury anticoagulation.
  2. Labs conditional on the latents (log-normal / skewed, shared factors give
     correlations, clipped to physiological bounds).
  3. Outcome = Bernoulli(logistic(latent state + labs)).
  4. Test-ordering model (own random stream): routine panels go missing
     together; suspicion-driven tests depend on how sick the patient looks.

Only Python standard library + numpy. Fixed seeds, deterministic output.
"""

import csv
import sys

import numpy as np

SEED_MAIN = 20261017
SEED_ORDER = 77031

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min",
    "potassium_max", "bicarbonate_min", "aniongap_max", "lactate_max",
    "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max",
    "inr_max", "lipase_max", "outcome",
]

# number of decimals written for each lab
DECIMALS = {
    "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
    "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1, "sodium_min": 0,
    "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0,
    "lactate_max": 1, "ast_max": 0, "alt_max": 0, "bilirubin_max": 1,
    "albumin_min": 1, "ldh_max": 0, "inr_max": 1, "lipase_max": 0,
}

# Calibrated intercept of the outcome model (target ~12-13% in-hospital death)
OUTCOME_INTERCEPT = -4.35


def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# 1. Latent factors
# ---------------------------------------------------------------------------
def sample_latents(n, rng):
    L = {}
    # Case-mix subtypes of a tertiary-centre neuro/trauma ICU TBI population
    #   0 elderly ground-level fall, mostly isolated SDH / contusion
    #   1 young/middle-aged high-energy mechanism with polytrauma (MVC, MCC, fall from height)
    #   2 moderate-severe largely isolated TBI in adults (assault, fall, pedestrian)
    #   3 mild TBI admitted for neuro-checks (small SAH/contusion, intoxication, interval CT)
    probs = np.array([0.38, 0.20, 0.24, 0.18])
    sub = rng.choice(4, size=n, p=probs)
    L["sub"] = sub

    # age
    age = np.empty(n)
    m = sub == 0
    age[m] = 79.0 + rng.normal(0, 8.0, m.sum())
    age[m] = np.clip(age[m], 60, 100)
    m = sub == 1
    age[m] = 18.0 + rng.gamma(2.0, 11.0, m.sum())
    m = sub == 2
    age[m] = 20.0 + rng.gamma(4.0, 9.0, m.sum())
    m = sub == 3
    age[m] = 18.0 + rng.gamma(2.6, 15.0, m.sum())
    age = np.clip(age, 18, 99)
    L["age"] = age

    # sex: falls in the very old are balanced, high-energy trauma and assault male
    p_male = np.choose(sub, [0.50, 0.76, 0.72, 0.64])
    L["male"] = (rng.random(n) < p_male).astype(int)

    # TBI severity (latent, ~ standard scale; higher = lower GCS, bigger lesions,
    # midline shift, raised ICP).  Survivors-to-30h selection trims the far tail.
    sev_mu = np.choose(sub, [0.05, 0.45, 0.55, -1.05])
    sev = sev_mu + rng.normal(0, 0.85, n)
    L["sev"] = np.clip(sev, -2.8, 3.0)

    # extracranial injury burden (chest, abdomen, pelvis, long bones), >= 0
    h_shape = np.choose(sub, [0.6, 3.0, 0.9, 0.5])
    h_scale = np.choose(sub, [0.25, 0.45, 0.30, 0.20])
    L["h"] = rng.gamma(h_shape, h_scale)

    age_z = (age - 55.0) / 20.0
    L["age_z"] = age_z

    # chronic comorbidity
    L["ckd"] = (rng.random(n) < logistic(-3.2 + 1.3 * age_z + 0.9 * (age > 75))).astype(int)
    L["dm"] = (rng.random(n) < logistic(-1.9 + 0.8 * age_z)).astype(int)
    p_liver = logistic(-3.1 + 0.6 * L["male"] + np.choose(sub, [-0.3, 0.0, 0.4, 0.6]))
    L["liver"] = (rng.random(n) < p_liver).astype(int)  # chronic liver dz / heavy alcohol
    # count of other comorbidities (CHF, COPD, CAD, dementia, ...)
    L["cmb"] = rng.poisson(np.exp(-0.6 + 0.65 * age_z)) + L["ckd"] + L["dm"] + L["liver"]

    # acute alcohol / drug intoxication on arrival
    p_intox = logistic(-1.6 - 0.9 * np.clip(age_z, -2, 3) + 0.5 * L["male"]
                       + 0.8 * L["liver"] + np.choose(sub, [-1.0, 0.2, 0.3, 0.6]))
    L["intox"] = (rng.random(n) < p_intox).astype(int)

    # pre-injury anticoagulation (warfarin vs DOAC) and antiplatelets in older adults
    p_ac = logistic(-3.4 + 1.1 * age_z + np.choose(sub, [0.5, -0.8, 0.0, 0.0]))
    ac = rng.random(n) < p_ac
    warf = ac & (rng.random(n) < 0.35)
    L["warf"] = warf.astype(int)
    L["doac"] = (ac & ~warf).astype(int)

    # hemorrhagic shock / hypoperfusion (continuous, >= 0), driven by extracranial bleeding
    shock_lin = -2.6 + 1.5 * L["h"] + 0.25 * np.clip(L["sev"], 0, None) + rng.normal(0, 0.8, n)
    L["shock"] = np.log1p(np.exp(shock_lin))  # softplus -> mostly ~0, tail for shocked pts

    # TBI-associated coagulopathy (consumptive / hyperfibrinolytic), continuous >= 0
    coag_lin = -2.3 + 0.8 * L["sev"] + 0.7 * L["h"] + 0.6 * L["shock"] + 0.15 * age_z \
        + rng.normal(0, 0.7, n)
    L["coag"] = np.log1p(np.exp(coag_lin))

    # resuscitation / hemodilution volume
    L["dil"] = 0.5 * L["h"] + 0.6 * L["shock"] + 0.15 * np.clip(L["sev"], 0, None) \
        + np.abs(rng.normal(0, 0.25, n))

    # acute kidney injury (shock, CKD, age, contrast)
    aki_lin = -3.0 + 1.0 * L["shock"] + 1.0 * L["ckd"] + 0.4 * age_z + rng.normal(0, 0.5, n)
    L["aki"] = np.log1p(np.exp(aki_lin))

    # abdominal solid-organ / pancreatic injury flags (only plausible with extracranial burden)
    L["liver_lac"] = (rng.random(n) < logistic(-4.2 + 1.3 * L["h"])).astype(int)
    L["panc_inj"] = (rng.random(n) < logistic(-6.2 + 1.2 * L["h"])).astype(int)
    return L


# ---------------------------------------------------------------------------
# 2. Laboratory values
# ---------------------------------------------------------------------------
def sample_labs(L, rng):
    n = L["age"].shape[0]
    age_z, sev, h = L["age_z"], L["sev"], L["h"]
    shock, coag, dil = L["shock"], L["coag"], L["dil"]
    male, ckd, dm, liver = L["male"], L["ckd"], L["dm"], L["liver"]
    intox, aki, sevp = L["intox"], L["aki"], np.clip(L["sev"], 0, None)

    # shared noise factors to induce lab-lab correlation
    f_inflam = rng.normal(0, 1, n)   # stress/inflammatory response
    f_kidney = rng.normal(0, 1, n)   # renal function beyond modelled terms
    f_tissue = rng.normal(0, 1, n)   # tissue injury / cell lysis
    f_nutr = rng.normal(0, 1, n)     # nutritional/protein status
    e = lambda: rng.normal(0, 1, n)

    X = {}
    # CBC
    X["wbc_max"] = np.exp(np.log(10.2) + 0.10 * sev + 0.16 * h + 0.10 * shock
                          + 0.10 * intox - 0.06 * age_z + 0.17 * f_inflam + 0.20 * e())
    X["hematocrit_min"] = (38.0 + 2.5 * male - 1.2 * np.clip(age_z, 0, None)
                           - 3.8 * dil - 1.5 * ckd - 1.2 * liver + 1.2 * f_nutr + 3.0 * e())
    X["platelets_min"] = np.exp(np.log(225) - 0.06 * age_z - 0.18 * h - 0.20 * coag
                                - 0.10 * shock - 0.35 * liver + 0.30 * e())

    # renal
    cr_base = np.where(male == 1, 0.95, 0.75) * np.exp(0.10 * age_z)
    X["creatinine_max"] = cr_base * np.exp(0.85 * ckd + 0.45 * aki + 0.12 * f_kidney + 0.12 * e())
    X["bun_max"] = np.exp(np.log(14.5) + 0.22 * age_z + 0.75 * ckd + 0.35 * aki
                          + 0.10 * male + 0.15 * h + 0.20 * f_kidney - 0.10 * intox + 0.25 * e())

    # glucose: stress hyperglycaemia with TBI severity, diabetes
    X["glucose_max"] = np.exp(np.log(128) + 0.45 * dm + 0.10 * sev + 0.10 * shock
                              + 0.04 * h + 0.08 * f_inflam + 0.20 * e())

    # albumin then calcium (total Ca tracks albumin)
    X["albumin_min"] = (3.95 - 0.18 * np.clip(age_z, -1.5, None) - 0.32 * dil - 0.45 * liver
                        - 0.06 * L["cmb"] - 0.05 * sevp + 0.17 * f_nutr + 0.30 * e())
    X["calcium_min"] = (8.55 + 0.55 * (X["albumin_min"] - 3.6) - 0.22 * shock
                        - 0.12 * dil - 0.15 * ckd + 0.30 * e())

    # electrolytes
    X["sodium_min"] = (138.6 - 1.3 * np.clip(age_z, 0, None) - 1.6 * intox
                       - 0.6 * liver - 0.5 * dil + 0.6 * sevp       # hyperosmolar therapy
                       + 2.4 * rng.standard_t(5, n))
    X["potassium_max"] = np.exp(np.log(4.05) + 0.12 * ckd + 0.10 * aki + 0.04 * shock
                                + 0.03 * h - 0.025 * sevp   # catecholamine shift
                                + 0.08 * e())
    lact = np.exp(np.log(1.45) + 0.42 * shock + 0.12 * h + 0.28 * intox
                  + 0.05 * sevp + 0.10 * f_inflam + 0.32 * e())
    X["lactate_max"] = lact
    X["bicarbonate_min"] = (24.0 - 2.4 * np.log(lact / 1.3) - 1.4 * ckd - 1.2 * aki
                            - 0.7 * dil - 0.5 * intox + 1.7 * e())
    X["aniongap_max"] = (12.5 + 2.0 * np.log(lact / 1.3) + 0.9 * ckd + 0.8 * aki
                         + 1.0 * intox + 0.35 * f_kidney + 1.8 * e())

    # liver / tissue injury
    ast_log = (np.log(30) + 0.32 * h + 0.25 * shock + 0.10 * sevp + 0.55 * liver
               + 0.25 * intox + 1.6 * L["liver_lac"] + 0.30 * f_tissue + 0.35 * e())
    X["ast_max"] = np.exp(ast_log)
    X["alt_max"] = np.exp(np.log(26) + 0.80 * (ast_log - np.log(30)) - 0.15 * (1 - male)
                          - 0.12 * age_z + 0.30 * e())
    X["bilirubin_max"] = np.exp(np.log(0.62) + 0.45 * liver + 0.12 * h + 0.12 * male
                                + 0.10 * shock + 0.38 * e())
    X["ldh_max"] = np.exp(np.log(240) + 0.22 * h + 0.18 * shock + 0.08 * sevp
                          + 0.12 * liver + 0.20 * f_tissue + 0.22 * e())

    # coagulation
    inr = np.exp(np.log(1.06) + 0.10 * coag + 0.03 * h + 0.18 * liver + 0.05 * shock
                 + 0.05 * e())
    warf = L["warf"] == 1
    inr_warf = np.exp(np.log(2.3) + 0.32 * rng.normal(0, 1, n))
    inr = np.where(warf, np.maximum(inr, inr_warf), inr)
    inr = np.where(L["doac"] == 1, inr * np.exp(0.06 + 0.05 * rng.normal(0, 1, n)), inr)
    X["inr_max"] = inr

    lip = np.exp(np.log(27) + 0.10 * h + 0.28 * intox + 0.30 * ckd + 0.25 * aki
                 + 0.20 * liver + 0.50 * e())
    lip = np.where(L["panc_inj"] == 1, lip * np.exp(1.8 + 0.6 * rng.normal(0, 1, n)), lip)
    X["lipase_max"] = lip

    bounds = {
        "wbc_max": (1.0, 70.0), "hematocrit_min": (12.0, 58.0),
        "platelets_min": (8.0, 800.0), "bun_max": (3.0, 180.0),
        "creatinine_max": (0.3, 14.0), "glucose_max": (55.0, 900.0),
        "calcium_min": (5.0, 11.5), "sodium_min": (112.0, 158.0),
        "potassium_max": (2.6, 8.0), "bicarbonate_min": (6.0, 38.0),
        "aniongap_max": (4.0, 40.0), "lactate_max": (0.4, 22.0),
        "ast_max": (8.0, 8000.0), "alt_max": (5.0, 6000.0),
        "bilirubin_max": (0.1, 25.0), "albumin_min": (1.2, 5.3),
        "ldh_max": (90.0, 6000.0), "inr_max": (0.8, 10.0),
        "lipase_max": (3.0, 4000.0),
    }
    for k, (lo, hi) in bounds.items():
        X[k] = np.clip(X[k], lo, hi)
    return X


# ---------------------------------------------------------------------------
# 3. Outcome: in-hospital death
# ---------------------------------------------------------------------------
def sample_outcome(L, X, rng):
    age_z, sev = L["age_z"], L["sev"]
    lin = (OUTCOME_INTERCEPT
           + 1.15 * sev                                   # TBI severity dominates
           + 0.95 * age_z                                 # age (incl. goals-of-care decisions)
           + 0.25 * np.clip(age_z, 1.0, None)             # extra in the very old
           + 0.40 * L["shock"]
           + 0.30 * L["coag"]
           + 0.30 * (L["warf"] + L["doac"]) * (sev > 0)   # lesion expansion on anticoagulation
           + 0.12 * L["cmb"]
           + 0.15 * L["h"]
           - 0.35 * L["intox"]                            # GCS depressed by EtOH, not by injury
           # labs carry information beyond the latent summaries
           + 0.45 * np.log(X["lactate_max"] / 1.5)
           + 0.55 * np.log(X["glucose_max"] / 130.0)
           + 0.70 * np.log(X["inr_max"] / 1.1)
           - 0.25 * np.log(X["platelets_min"] / 200.0)
           + 0.20 * np.log(X["bun_max"] / 15.0)
           - 0.20 * (X["albumin_min"] - 3.5)
           - 0.12 * (X["bicarbonate_min"] - 23.0) / 3.0
           + 0.04 * (X["sodium_min"] - 139.0) ** 2 / 9.0  # dysnatraemia both ways
           )
    p = logistic(lin)
    return (rng.random(p.shape[0]) < p).astype(int), p


# ---------------------------------------------------------------------------
# 4. Test-ordering model (separate random stream)
# ---------------------------------------------------------------------------
def sample_measured(L, rng_o):
    n = L["age"].shape[0]
    sev, h, shock = L["sev"], L["h"], L["shock"]
    sevp = np.clip(sev, 0, None)
    sub = L["sub"]
    intox, liver = L["intox"], L["liver"]
    anticoag = (L["warf"] + L["doac"]) > 0
    u = lambda: rng_o.random(n)

    M = {}
    # Basic metabolic panel: drawn on ICU admission / AM labs almost always;
    # the electrolytes, BUN, creatinine, glucose go missing together.
    bmp = u() < 0.988
    for c in ["bun_max", "creatinine_max", "glucose_max", "sodium_min",
              "potassium_max", "bicarbonate_min"]:
        M[c] = bmp.copy()
    # anion gap needs chloride as well: tiny extra loss
    M["aniongap_max"] = bmp & (u() < 0.995)
    # CBC: also routine, missing together
    cbc = u() < 0.985
    M["wbc_max"] = cbc.copy()
    M["hematocrit_min"] = cbc.copy()
    M["platelets_min"] = cbc & (u() < 0.997)     # clumped / cancelled specimen

    # Comprehensive vs basic panel: hepatic panel (AST, ALT, bilirubin, albumin)
    # ordered for trauma work-up, alcohol, known liver disease, sicker patients.
    p_lft = logistic(-0.55 + 0.75 * h + 0.35 * shock + 0.20 * sevp + 0.7 * intox
                     + 0.9 * liver + np.choose(sub, [0.0, 0.6, 0.1, -0.3]))
    lft = u() < p_lft
    M["ast_max"] = lft.copy()
    M["alt_max"] = lft.copy()
    M["bilirubin_max"] = lft & (u() < 0.985)
    M["albumin_min"] = (lft & (u() < 0.93)) | (~lft & (u() < 0.07))

    # Calcium: in the BMP at many labs, otherwise in a Ca/Mg/Phos add-on that
    # neuro ICUs order routinely; more often missing when only a BMP was drawn.
    p_ca = np.where(lft, 0.97, 0.86)
    M["calcium_min"] = bmp & (u() < p_ca)

    # Coagulation (PT/INR): routine in TBI (reversal decisions, pre-procedure),
    # near-certain if anticoagulated or neurosurgical candidate.
    p_inr = logistic(1.0 + 0.6 * sevp + 0.6 * h + 0.5 * shock + 2.5 * anticoag
                     + 0.6 * liver + np.choose(sub, [0.2, 0.5, 0.3, -0.5]))
    M["inr_max"] = u() < p_inr

    # Lactate: only on suspicion of hypoperfusion / sepsis / intoxication.
    p_lac = logistic(-1.5 + 1.3 * shock + 0.6 * h + 0.25 * sevp + 0.6 * intox)
    M["lactate_max"] = u() < p_lac

    # Lipase: abdominal trauma work-up or alcohol; usually sent with the LFTs.
    p_lip = logistic(-3.0 + 0.6 * h + 0.6 * intox + 0.4 * liver + 1.4 * lft)
    M["lipase_max"] = u() < p_lip

    # LDH: rarely ordered (hemolysis / tissue-injury questions); add-on to LFTs.
    p_ldh = logistic(-3.4 + 0.4 * h + 0.4 * shock + 1.0 * lft)
    M["ldh_max"] = u() < p_ldh
    return M


# ---------------------------------------------------------------------------
def fmt(v, d):
    if d == 0:
        return str(int(round(float(v))))
    return f"{float(v):.{d}f}"


def simulate(n):
    rng = np.random.default_rng(SEED_MAIN)
    rng_o = np.random.default_rng(SEED_ORDER)
    L = sample_latents(n, rng)
    X = sample_labs(L, rng)
    y, p = sample_outcome(L, X, rng)
    M = sample_measured(L, rng_o)
    return L, X, y, p, M


def main():
    if len(sys.argv) != 3:
        print("usage: python simulador.py N output.csv")
        sys.exit(1)
    n = int(sys.argv[1])
    out = sys.argv[2]
    L, X, y, p, M = simulate(n)
    age = np.floor(L["age"]).astype(int)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for i in range(n):
            row = [str(age[i]), str(int(L["male"][i]))]
            for c in COLUMNS[2:-1]:
                row.append(fmt(X[c][i], DECIMALS[c]) if M[c][i] else "")
            row.append(str(int(y[i])))
            w.writerow(row)


if __name__ == "__main__":
    main()
