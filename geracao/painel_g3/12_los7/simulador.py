"""Knowledge-only simulator: adult ICU stays still in the ICU at 30 h,
labs from the first 24 h, outcome = ICU length of stay > 7 days.

Usage: python simulador.py N saida.csv

Structure
  1. Latent state: admission category (case mix), age, sex, chronic
     comorbidities, global severity, inflammatory load, and binary organ
     dysfunctions (shock, invasive ventilation, AKI, hepatic injury,
     coagulopathy).
  2. True lab values conditional on the latent state (log-normal / skewed,
     correlated through shared latents and explicit lab-to-lab links).
  3. Outcome: prolonged stay propensity (latent + labs) competing with
     early death (death between 30 h and day 7 ends the stay -> outcome 0).
  4. Test-ordering model (separate random stream): panels drawn together,
     suspicion-driven tests depend on category and severity.

Only the Python standard library and numpy. Fixed seed, deterministic.
"""
import csv
import sys

import numpy as np

SEED = 20261017

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min",
    "potassium_max", "bicarbonate_min", "aniongap_max", "lactate_max",
    "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max",
    "inr_max", "lipase_max", "outcome",
]

# ---------------------------------------------------------------------------
# Case mix. Each category: prevalence, severity shift, mean age, sd age,
# P(male), inflammatory load shift, prolonged-stay log-odds shift.
# ---------------------------------------------------------------------------
CATS = [
    # name        prev  sev   age  sdage male  infl  long
    ("sepsis",    0.17, 0.60, 66, 15, 0.54, 1.30, 0.45),
    ("resp",      0.13, 0.30, 65, 15, 0.52, 0.60, 0.60),
    ("cardsurg",  0.10, -0.50, 66, 11, 0.70, 0.50, -1.30),
    ("gensurg",   0.08, 0.00, 62, 15, 0.52, 0.60, 0.10),
    ("trauma",    0.06, 0.10, 48, 20, 0.70, 0.40, 0.55),
    ("neuro",     0.12, -0.10, 62, 16, 0.52, 0.00, 0.40),
    ("cardmed",   0.11, 0.00, 68, 14, 0.58, 0.10, -0.45),
    ("gibleed",   0.06, -0.20, 63, 16, 0.58, 0.00, -0.90),
    ("dka",       0.04, -0.40, 42, 16, 0.50, 0.30, -1.60),
    ("tox",       0.04, -0.40, 40, 15, 0.55, 0.10, -0.80),
    ("liver",     0.04, 0.40, 56, 12, 0.62, 0.40, 0.30),
    ("pancreat",  0.02, 0.30, 52, 15, 0.58, 1.20, 0.65),
    ("othermed",  0.03, 0.00, 62, 16, 0.50, 0.20, -0.35),
]
NAMES = [c[0] for c in CATS]
K = len(CATS)


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def cat_vec(cat, mapping, default=0.0):
    """Per-patient value from a {category_name: value} mapping."""
    table = np.array([mapping.get(n, default) for n in NAMES])
    return table[cat]


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_main, s_order = ss.spawn(2)
    rng = np.random.default_rng(s_main)     # latent state, labs, outcome
    rng_o = np.random.default_rng(s_order)  # test-ordering model only

    # ------------------------------------------------------------------ 1
    prev = np.array([c[1] for c in CATS])
    prev = prev / prev.sum()
    cat = rng.choice(K, size=n, p=prev)
    is_ = {nm: (cat == i) for i, nm in enumerate(NAMES)}

    sev_mu = np.array([c[2] for c in CATS])[cat]
    age_mu = np.array([c[3] for c in CATS])[cat]
    age_sd = np.array([c[4] for c in CATS])[cat]
    p_male = np.array([c[5] for c in CATS])[cat]
    infl_mu = np.array([c[6] for c in CATS])[cat]
    long_shift = np.array([c[7] for c in CATS])[cat]

    age = np.clip(np.round(rng.normal(age_mu, age_sd)), 18, 98)
    male = (rng.random(n) < p_male).astype(int)
    a10 = (age - 60.0) / 10.0

    # Chronic comorbidities
    ckd = rng.random(n) < expit(-2.3 + 0.35 * a10 + cat_vec(cat, {"othermed": 1.6, "cardmed": 0.5, "cardsurg": 0.3, "dka": 0.3}))
    esrd = ckd & (rng.random(n) < 0.22)
    diabetes = rng.random(n) < expit(-0.95 + 0.12 * a10 + cat_vec(cat, {"cardsurg": 0.5, "cardmed": 0.4, "dka": 4.0, "othermed": 0.4, "trauma": -0.7, "tox": -0.6}))
    cirrhosis = rng.random(n) < expit(-3.4 + cat_vec(cat, {"liver": 4.5, "gibleed": 2.2, "sepsis": 0.6, "pancreat": 0.8}))
    chf = rng.random(n) < expit(-2.0 + 0.4 * a10 + cat_vec(cat, {"cardmed": 1.5, "cardsurg": 0.7, "resp": 0.6}))
    malignancy = rng.random(n) < expit(-2.1 + 0.15 * a10 + cat_vec(cat, {"sepsis": 0.4, "resp": 0.4, "gensurg": 0.7, "neuro": 0.2, "trauma": -1.2, "tox": -1.2, "dka": -1.2}))
    anticoag = rng.random(n) < expit(-2.3 + 0.3 * a10 + cat_vec(cat, {"cardmed": 1.0, "cardsurg": 0.8, "neuro": 0.4, "gibleed": 0.6}))

    # Global severity (continuous) and inflammatory load
    sev = rng.normal(sev_mu + 0.10 * a10 + 0.25 * malignancy + 0.20 * cirrhosis + 0.15 * ckd, 1.0)
    infl = rng.normal(infl_mu + 0.35 * sev, 0.7)

    # Organ dysfunctions (binary latents)
    shock = rng.random(n) < expit(-1.6 + 1.2 * sev + cat_vec(cat, {"sepsis": 1.2, "cardmed": 0.4, "cardsurg": 0.3, "liver": 0.4, "pancreat": 0.4, "gibleed": 0.2, "trauma": 0.2, "tox": -0.3, "dka": -1.2, "neuro": -1.5}))
    vent = rng.random(n) < expit(-0.7 + 1.0 * sev + 0.4 * shock + cat_vec(cat, {"resp": 2.2, "neuro": 0.9, "trauma": 0.9, "tox": 0.7, "sepsis": 0.3, "cardsurg": -0.2, "gensurg": 0.2, "dka": -2.2, "gibleed": -1.0, "cardmed": -0.5, "liver": -0.2}))
    aki = rng.random(n) < expit(-1.8 + 0.9 * sev + 1.1 * ckd + 0.9 * shock + 0.3 * chf + cat_vec(cat, {"sepsis": 0.5, "liver": 0.7, "pancreat": 0.4, "othermed": 1.2, "dka": 0.8, "neuro": -0.9, "tox": 0.2, "cardsurg": 0.1}))
    hepatic = rng.random(n) < expit(-3.0 + 0.7 * sev + 1.1 * shock + 2.0 * cirrhosis + 0.5 * chf + cat_vec(cat, {"liver": 2.0, "sepsis": 0.4, "tox": 0.9, "pancreat": 0.6, "cardsurg": 0.3}))
    coag = rng.random(n) < expit(-2.7 + 0.9 * sev + 0.8 * shock + 1.0 * cirrhosis + cat_vec(cat, {"sepsis": 0.6, "trauma": 0.8, "liver": 0.8, "cardsurg": 0.4, "gibleed": 0.3}))
    acetaminophen = is_["tox"] & (rng.random(n) < 0.12)
    leukopenia = (is_["sepsis"] & (rng.random(n) < 0.07)) | (malignancy & (rng.random(n) < 0.06))
    hemorrhage = rng.random(n) < cat_vec(cat, {"gibleed": 0.85, "trauma": 0.45, "cardsurg": 0.30, "gensurg": 0.20, "liver": 0.25})

    shock_f = shock.astype(float)
    vent_f = vent.astype(float)
    aki_f = aki.astype(float)
    hep_f = hepatic.astype(float)
    coag_f = coag.astype(float)

    # ------------------------------------------------------------------ 2
    # Albumin (needed by calcium and anion gap)
    albumin = rng.normal(3.35 - 0.18 * sev - 0.18 * infl - 0.55 * cirrhosis - 0.20 * malignancy
                         + cat_vec(cat, {"cardsurg": -0.35, "trauma": -0.30, "dka": 0.40, "tox": 0.40, "neuro": 0.25, "cardmed": 0.15}), 0.45)
    albumin = np.clip(albumin, 1.0, 5.5)

    # Lactate
    lac_log = (np.log(1.3) + 0.28 * sev + 0.55 * shock_f + 0.35 * hep_f + 0.2 * cirrhosis
               + cat_vec(cat, {"cardsurg": 0.45, "tox": 0.25, "dka": 0.35, "trauma": 0.30, "gibleed": 0.15, "neuro": -0.15})
               + rng.normal(0, 0.42, n))
    lactate = np.clip(np.exp(lac_log), 0.3, 30.0)

    # Creatinine: baseline + CKD + AKI
    base_cr = np.where(male == 1, 0.95, 0.75) * np.exp(rng.normal(0, 0.15, n))
    base_cr = base_cr * np.where(ckd, np.exp(rng.normal(0.75, 0.30, n)), 1.0)
    base_cr = np.where(esrd, np.exp(rng.normal(np.log(6.5), 0.35, n)), base_cr)
    aki_mult = np.where(aki, np.exp(np.abs(rng.normal(0.65, 0.45, n))), 1.0)
    creatinine = np.clip(base_cr * aki_mult * np.exp(rng.normal(0.02 * sev, 0.08, n)), 0.2, 20.0)

    # BUN tracks creatinine; GI bleeding and catabolism push it up
    bun_log = (np.log(15) + 0.85 * np.log(creatinine / 0.9) + 0.05 * a10 + 0.08 * sev
               + 0.45 * is_["gibleed"] + 0.15 * chf + 0.15 * is_["dka"] + rng.normal(0, 0.30, n))
    bun = np.clip(np.exp(bun_log), 2, 250)

    # Glucose
    glu_log = (np.log(130) + 0.35 * diabetes + 0.07 * sev + 0.08 * infl
               + cat_vec(cat, {"cardsurg": 0.15, "neuro": 0.05, "trauma": 0.05}) + rng.normal(0, 0.22, n))
    glu_log = np.where(is_["dka"], rng.normal(np.log(520), 0.30, n), glu_log)
    glucose = np.clip(np.exp(glu_log), 30, 2000)

    # Bicarbonate (min): lactate, renal acid retention, ketoacidosis, COPD compensation
    bicarb = (24.5 - 0.9 * (lactate - 1.3) - 2.2 * aki_f - 1.2 * esrd - 0.6 * sev
              + 3.5 * (is_["resp"] & (rng.random(n) < 0.35)) + rng.normal(0, 2.4, n))
    bicarb = np.where(is_["dka"], rng.normal(10, 4.0, n), bicarb)
    bicarb = np.clip(bicarb, 3, 50)

    # Anion gap (max): lactate, uremic anions, ketones, minus hypoalbuminaemia
    ketone = np.where(is_["dka"], np.abs(rng.normal(11, 4.5, n)), 0.0)
    aniongap = (12.5 + 0.85 * (lactate - 1.3) + 2.2 * np.log(creatinine / 0.9) + ketone
                + 2.0 * (albumin - 3.5) + 0.4 * sev + rng.normal(0, 2.0, n))
    aniongap = np.clip(aniongap, 3, 50)

    # Sodium (min)
    # glucose term: dilutional (translocational) hyponatraemia, ~1.6 mEq/L per 100 mg/dL
    sodium = (138.5 - 3.0 * cirrhosis - 1.5 * chf - 0.016 * np.maximum(glucose - 120, 0)
              + cat_vec(cat, {"neuro": 0.5, "pancreat": -1.0, "resp": -0.5, "othermed": -1.5})
              + rng.normal(0, 3.3, n))
    hypona = rng.random(n) < 0.04
    sodium = sodium - hypona * np.abs(rng.normal(9, 4, n))
    sodium = np.clip(sodium, 100, 175)

    # Potassium (max)
    potassium = (4.15 + 0.45 * aki_f + 0.7 * esrd + 0.15 * shock_f + 0.1 * sev
                 + 0.04 * (24 - bicarb) + 0.9 * is_["dka"] + 0.2 * is_["cardsurg"]
                 + rng.gamma(2.0, 0.18, n) - 0.36 + rng.normal(0, 0.3, n))
    potassium = np.clip(potassium, 2.0, 9.0)

    # Calcium (min, total)
    calcium = (8.65 + 0.75 * (albumin - 3.4) - 0.15 * sev - 0.25 * aki_f
               + cat_vec(cat, {"pancreat": -0.6, "cardsurg": -0.2, "trauma": -0.2})
               + 0.15 * malignancy + rng.normal(0, 0.45, n))
    calcium = np.clip(calcium, 4.0, 14.0)

    # CBC
    wbc_log = np.log(9.5) + 0.22 * infl + 0.08 * sev + 0.1 * is_["dka"] + rng.normal(0, 0.33, n)
    wbc_log = np.where(leukopenia, rng.normal(np.log(2.2), 0.55, n), wbc_log)
    wbc = np.clip(np.exp(wbc_log), 0.1, 150)

    hct = (32.5 + 2.5 * male - 1.2 * sev - 3.0 * ckd - 2.5 * malignancy - 2.5 * cirrhosis
           - 7.0 * hemorrhage + cat_vec(cat, {"cardsurg": -3.0, "dka": 5.0, "tox": 4.0, "resp": 1.0, "neuro": 2.0})
           + rng.normal(0, 4.5, n))
    hematocrit = np.clip(hct, 12, 62)

    plt_log = (np.log(205) - 0.15 * sev - 0.75 * coag_f - 0.65 * cirrhosis - 0.15 * malignancy
               + 0.10 * infl + cat_vec(cat, {"cardsurg": -0.40, "trauma": -0.15, "liver": -0.10})
               + rng.normal(0, 0.40, n))
    platelets = np.clip(np.exp(plt_log), 5, 1200)

    # Liver tests
    ast_log = (np.log(28) + 0.25 * sev + 0.9 * hep_f + 0.4 * cirrhosis + 0.4 * shock_f
               + cat_vec(cat, {"trauma": 0.5, "cardsurg": 0.5, "pancreat": 0.5, "liver": 0.5})
               + rng.normal(0, 0.55, n))
    shock_liver = hepatic & shock & (rng.random(n) < 0.25)
    ast_log = ast_log + shock_liver * rng.normal(2.6, 0.6, n) + acetaminophen * rng.normal(3.5, 1.0, n)
    ast = np.clip(np.exp(ast_log), 5, 25000)
    alt_log = np.log(ast) - 0.15 - 0.45 * cirrhosis - 0.3 * is_["liver"] - 0.3 * is_["trauma"] + rng.normal(0, 0.35, n)
    alt = np.clip(np.exp(alt_log), 3, 15000)

    bili_log = (np.log(0.6) + 0.18 * sev + 0.8 * hep_f + 1.3 * cirrhosis + 0.25 * is_["sepsis"]
                + 0.4 * is_["pancreat"] + 0.2 * chf + rng.normal(0, 0.50, n))
    bilirubin = np.clip(np.exp(bili_log), 0.1, 50)

    ldh_log = (np.log(210) + 0.20 * sev + 0.35 * (np.log(ast) - np.log(28)) + 0.30 * malignancy
               + 0.25 * coag_f + 0.15 * is_["resp"] + rng.normal(0, 0.30, n))
    ldh = np.clip(np.exp(ldh_log), 80, 25000)

    inr_log = (np.log(1.15) + 0.06 * sev + 0.40 * cirrhosis + 0.18 * coag_f + 0.12 * hep_f
               + 0.45 * anticoag * rng.random(n) + 0.12 * is_["cardsurg"] + 0.6 * acetaminophen
               + np.abs(rng.normal(0, 0.10, n)) - 0.05)
    inr = np.clip(np.exp(inr_log), 0.8, 15)

    lip_log = (np.log(32) + 0.15 * sev + 0.35 * aki_f + 0.2 * is_["dka"]
               + is_["pancreat"] * rng.normal(2.6, 0.9, n) + rng.normal(0, 0.70, n))
    lipase = np.clip(np.exp(lip_log), 3, 20000)

    # ------------------------------------------------------------------ 3
    # Prolonged-stay propensity among those who survive the first week.
    unobserved = rng.normal(0, 0.9, n)  # complications, delirium, VAP, placement
    logit_long = (-2.95 + long_shift + 0.45 * sev + 1.35 * vent_f + 0.55 * shock_f + 0.40 * aki_f
                  + 0.25 * hep_f + 0.25 * coag_f + 0.04 * a10 + 0.20 * malignancy + 0.2 * esrd
                  + 0.15 * np.log(wbc / 10.0) - 0.35 * (albumin - 3.2) + 0.25 * np.log(lactate / 1.5)
                  + 0.20 * np.log(bun / 20.0) - 0.20 * np.log(platelets / 200.0)
                  + 0.15 * np.log(bilirubin / 0.8) - 0.15 * (hematocrit - 30) / 5
                  + 0.10 * np.log(inr / 1.2) - 0.03 * (sodium - 138) - 0.03 * (bicarb - 22)
                  + unobserved)
    p_long = expit(logit_long)
    # Death between 30 h and day 7 ends the stay early (counts as outcome 0).
    logit_death = (-3.9 + 0.75 * sev + 0.8 * shock_f + 0.5 * vent_f + 0.25 * a10
                   + 0.5 * malignancy + 0.5 * cirrhosis + 0.35 * np.log(lactate / 1.5)
                   + cat_vec(cat, {"neuro": 0.7, "liver": 0.4, "cardsurg": -1.0, "dka": -1.5, "tox": -0.8}))
    p_death7 = expit(logit_death)
    long_stay = rng.random(n) < p_long
    early_death = rng.random(n) < p_death7
    outcome = (long_stay & ~early_death).astype(int)

    # ------------------------------------------------------------------ 4
    # Test-ordering model (own random stream rng_o).
    def draw(logit):
        return rng_o.random(n) < expit(logit)

    sick = sev + 0.6 * shock_f + 0.4 * vent_f

    cbc = draw(3.7 + 0.4 * sick)
    bmp = draw(3.9 + 0.4 * sick)
    cmp_lft = draw(-0.45 + 0.55 * sick + 1.0 * hep_f + 1.8 * cirrhosis
                   + cat_vec(cat, {"liver": 3.0, "pancreat": 2.6, "sepsis": 0.7, "gibleed": 0.9,
                                    "tox": 1.3, "trauma": 0.3, "gensurg": 0.5, "dka": 0.2,
                                    "cardsurg": -1.3, "neuro": -0.8, "cardmed": -0.3, "resp": 0.0}))
    coag_panel = draw(0.5 + 0.5 * sick + 1.5 * anticoag + 1.8 * cirrhosis + 0.8 * coag_f
                      + cat_vec(cat, {"cardsurg": 3.0, "gensurg": 1.0, "trauma": 1.8, "liver": 2.5,
                                       "gibleed": 2.0, "neuro": 0.8, "sepsis": 0.5, "dka": -1.0,
                                       "tox": -0.2, "cardmed": 0.6}))
    blood_gas = draw(-0.3 + 0.7 * sick + 1.3 * vent_f
                     + cat_vec(cat, {"cardsurg": 2.5, "trauma": 0.6, "dka": 0.4, "resp": 0.5}))
    lact_order = draw(-1.1 + 0.6 * sick + 1.3 * shock_f + 1.2 * blood_gas
                      + cat_vec(cat, {"sepsis": 1.3, "cardsurg": 1.0, "trauma": 0.6, "liver": 0.5,
                                       "gibleed": 0.3, "dka": 0.4, "pancreat": 0.4, "neuro": -0.8,
                                       "cardmed": -0.3}))

    meas = {}
    for col in ("wbc_max", "hematocrit_min", "platelets_min"):
        meas[col] = cbc & (rng_o.random(n) > 0.004)
    for col in ("sodium_min", "potassium_max", "bicarbonate_min", "bun_max", "creatinine_max"):
        meas[col] = bmp & (rng_o.random(n) > 0.004)
    meas["glucose_max"] = bmp & (rng_o.random(n) > 0.01)
    meas["aniongap_max"] = meas["sodium_min"] & meas["bicarbonate_min"] & (rng_o.random(n) > 0.008)
    # Calcium: usually added to the chemistry panel in ICUs; more so after surgery / pancreatitis / AKI
    meas["calcium_min"] = bmp & draw(1.7 + 0.3 * sick + 0.6 * aki_f + 1.2 * cmp_lft
                                     + cat_vec(cat, {"cardsurg": 1.0, "pancreat": 1.5, "trauma": 0.5, "othermed": 0.5}))
    # Liver panel: AST/ALT/bilirubin drawn together
    meas["ast_max"] = cmp_lft & (rng_o.random(n) > 0.01)
    meas["alt_max"] = cmp_lft & (rng_o.random(n) > 0.01)
    meas["bilirubin_max"] = cmp_lft & (rng_o.random(n) > 0.03)
    # Albumin: part of comprehensive panel most of the time; rarely alone
    meas["albumin_min"] = np.where(cmp_lft, draw(1.0 + 0.3 * sick), draw(-3.0 + 0.4 * sick))
    meas["inr_max"] = coag_panel
    meas["lactate_max"] = lact_order
    # LDH: hemolysis / DIC / malignancy / liver / PCP work-up
    meas["ldh_max"] = draw(-2.4 + 0.35 * sick + 0.9 * cmp_lft + 0.9 * malignancy + 0.8 * coag_f + 0.5 * hep_f
                           + cat_vec(cat, {"liver": 0.6, "resp": 0.4, "pancreat": 0.7, "sepsis": 0.2,
                                            "cardsurg": -0.8, "neuro": -0.4}))
    # Lipase: abdominal suspicion
    meas["lipase_max"] = draw(-2.6 + 0.2 * sick + 1.1 * cmp_lft
                              + cat_vec(cat, {"pancreat": 5.0, "gensurg": 0.5, "liver": 1.0, "dka": 1.3,
                                               "gibleed": 0.5, "sepsis": 0.3, "tox": 0.6, "cardsurg": -1.0,
                                               "neuro": -0.8}))

    # ------------------------------------------------------------------ output
    values = {
        "wbc_max": (wbc, 1), "hematocrit_min": (hematocrit, 1), "platelets_min": (platelets, 0),
        "bun_max": (bun, 0), "creatinine_max": (creatinine, 1), "glucose_max": (glucose, 0),
        "calcium_min": (calcium, 1), "sodium_min": (sodium, 0), "potassium_max": (potassium, 1),
        "bicarbonate_min": (bicarb, 0), "aniongap_max": (aniongap, 0), "lactate_max": (lactate, 1),
        "ast_max": (ast, 0), "alt_max": (alt, 0), "bilirubin_max": (bilirubin, 1),
        "albumin_min": (albumin, 1), "ldh_max": (ldh, 0), "inr_max": (inr, 1), "lipase_max": (lipase, 0),
    }
    rows = []
    for i in range(n):
        row = [str(int(age[i])), str(int(male[i]))]
        for col in COLUMNS[2:-1]:
            v, d = values[col]
            if meas[col][i]:
                row.append(str(int(round(v[i]))) if d == 0 else f"{v[i]:.{d}f}")
            else:
                row.append("")
        row.append(str(int(outcome[i])))
        rows.append(row)
    return rows


def main():
    if len(sys.argv) != 3:
        print("usage: python simulador.py N saida.csv")
        sys.exit(1)
    n = int(sys.argv[1])
    out = sys.argv[2]
    rows = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)


if __name__ == "__main__":
    main()
