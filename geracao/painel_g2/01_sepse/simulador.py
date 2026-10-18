"""Knowledge-only simulator of an adult sepsis ICU cohort (first 24 h labs, hospital death).

Usage:  python simulador.py N saida.csv

Structure (all parameters are clinical priors, no data were consulted):
  1. Latents: demographics, comorbidities, infection source (+ abdominal subtype),
     acute severity S, septic shock, hypoperfusion H, AKI, hepatocellular injury,
     ischaemic hepatitis, coagulopathy/DIC, chronic frailty F.
  2. Labs conditional on latents (log-normal style, shared latents + shared noise
     for correlated panels, physiological clipping, lab-style rounding).
  3. Outcome: logistic function of latents and true lab values; intercept calibrated
     by bisection to a chosen hospital mortality.
  4. Ordering model (separate random stream): panel-level ordering (CBC, chemistry,
     LFT, coagulation), lactate driven by suspicion of shock, suspicion-only tests
     (LDH, lipase), all depending on how sick the patient looks.
Deterministic: fixed seed.
"""
import csv
import sys

import numpy as np

SEED = 20261016
TARGET_MORTALITY = 0.22  # hospital death, sepsis ICU survivors of the first 30 h

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
    "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
    "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome",
]

# decimals used when writing (lab-style precision)
DECIMALS = {
    "age": 0, "male": 0, "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0,
    "bun_max": 0, "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1,
    "sodium_min": 0, "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0,
    "lactate_max": 1, "ast_max": 0, "alt_max": 0, "bilirubin_max": 1,
    "albumin_min": 1, "ldh_max": 0, "inr_max": 1, "lipase_max": 0, "outcome": 0,
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.log1p(np.exp(x))


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_main, s_order = ss.spawn(2)
    rng = np.random.default_rng(s_main)      # latents, labs, outcome
    rng_o = np.random.default_rng(s_order)   # test-ordering model only

    def bern(p):
        return (rng.random(n) < p).astype(float)

    def nrm(sd=1.0, mu=0.0):
        return rng.normal(mu, sd, n)

    # ------------------------------------------------------------------ 1. latents
    age = 18.0 + 73.0 * rng.beta(3.3, 1.7, n)          # mean ~66, left-skewed, max 91
    age = np.floor(age)
    male = bern(0.54)
    a = (age - 65.0) / 10.0                              # age per decade, centred

    diabetes = bern(sigmoid(-0.85 + 0.10 * a))
    chf = bern(sigmoid(-1.45 + 0.45 * a))
    ckd = bern(sigmoid(-1.75 + 0.30 * a + 0.55 * diabetes + 0.35 * chf))
    esrd = ckd * bern(0.25)                              # dialysis-dependent subset
    cirrhosis = bern(sigmoid(-2.55 - 0.25 * a + 0.45 * male))
    malignancy = bern(sigmoid(-1.55 + 0.10 * a))
    u = rng.random(n)
    heme = malignancy * (u < 0.28)                       # haematological malignancy
    metastatic = malignancy * ((u >= 0.28) & (u < 0.62))
    anticoag = bern(sigmoid(-2.7 + 0.45 * a + 0.9 * chf))  # warfarin-type anticoagulation
    copd = bern(sigmoid(-1.9 + 0.2 * a))

    # infection source: pulmonary, urinary, abdominal, skin/soft tissue, bloodstream/line/other
    base = np.array([0.0, -0.55, -0.70, -1.45, -0.55])
    logits = np.tile(base, (n, 1))
    logits[:, 0] += 0.55 * copd + 0.30 * heme + 0.15 * male
    logits[:, 1] += 0.65 * (1 - male) + 0.20 * diabetes + 0.25 * a
    logits[:, 2] += 1.10 * cirrhosis + 0.20 * metastatic
    logits[:, 3] += 0.65 * diabetes - 0.15 * a
    logits[:, 4] += 1.10 * esrd + 0.80 * heme
    pr = np.exp(logits)
    pr /= pr.sum(1, keepdims=True)
    cum = pr.cumsum(1)
    src = (rng.random(n)[:, None] > cum).sum(1)
    pulm, uri, abd, skin, blood = [(src == k).astype(float) for k in range(5)]

    # abdominal subtype: biliary, pancreatitis-associated, perforation/peritonitis, SBP
    ua = rng.random(n)
    sbp = abd * cirrhosis * (ua < 0.60)
    nc = abd * (1 - sbp)
    biliary = nc * (ua < 0.30) * (1 - cirrhosis) + nc * cirrhosis * (ua >= 0.60) * (ua < 0.75)
    ub = rng.random(n)
    pancreat = nc * (1 - biliary) * (ub < 0.14)
    perfor = nc * (1 - biliary) * (1 - pancreat)

    # chronic frailty / limitation-of-care propensity (unobserved)
    F = (0.30 * a + 0.35 * chf + 0.30 * ckd + 0.45 * malignancy + 0.35 * metastatic
         + 0.20 * copd + nrm(0.75))

    # acute severity (illness severity not captured by any single lab)
    S = (nrm(1.0) + 0.20 * pulm + 0.30 * abd - 0.35 * uri - 0.25 * skin
         + 0.25 * heme + 0.25 * cirrhosis + 0.30 * pancreat + 0.08 * a)
    shock = bern(sigmoid(-0.35 + 1.35 * S))
    H = 0.55 * S + 0.85 * shock + nrm(0.55)              # hypoperfusion
    shock_liver = bern(sigmoid(-5.2 + 1.25 * H + 0.6 * chf))
    hep_z = 0.35 * H + 0.30 * S + nrm(0.9)                # diffuse hepatocellular injury
    coag_z = 0.55 * S + 0.35 * H + 0.5 * shock_liver + nrm(0.75)   # consumptive coagulopathy
    dic = softplus(1.3 * coag_z - 1.6)
    aki_z = (0.65 * S + 0.55 * shock + 0.35 * ckd + 0.30 * chf + 0.20 * diabetes
             + 0.15 * a + 0.25 * uri + 0.20 * cirrhosis + nrm(0.80))
    neutropenic = heme * bern(0.40) + (1 - heme) * malignancy * bern(0.06)
    overwhelm_leukopenia = bern(sigmoid(-3.9 + 0.85 * S))

    # --------------------------------------------------------------- 2. lab values
    lab = {}

    # creatinine / BUN
    base_cr = np.where(male == 1, 0.95, 0.75) * np.exp(nrm(0.18))
    base_cr = np.where(ckd == 1, base_cr * 2.0 * np.exp(nrm(0.30)), base_cr)
    base_cr = np.where(esrd == 1, 6.0 * np.exp(nrm(0.35)), base_cr)
    aki_gain = 0.95 * softplus(1.0 * aki_z - 1.2)
    aki_gain = np.where(esrd == 1, 0.15 * aki_gain, aki_gain)
    cr = base_cr * np.exp(aki_gain + nrm(0.10))
    lab["creatinine_max"] = np.clip(cr, 0.2, 20.0)
    bun = 17.0 * cr ** 0.80 * np.exp(0.05 * a + 0.15 * chf + 0.10 * S + nrm(0.25))
    lab["bun_max"] = np.clip(bun, 2.0, 250.0)

    # liver
    ast = 32.0 * np.exp(0.38 * hep_z + 0.45 * cirrhosis + 0.55 * biliary + 0.20 * pancreat
                        + shock_liver * rng.normal(2.8, 0.6, n) + nrm(0.35))
    # ALT: shares the hepatocellular signal; lower than AST in cirrhosis/shock liver
    alt_noise = 0.7 * np.log(ast / 32.0) + nrm(0.35)
    alt = 26.0 * np.exp(alt_noise - 0.35 * cirrhosis + 0.25 * biliary - 0.15 * a * 0.5
                        - 0.3 * shock_liver)
    lab["ast_max"] = np.clip(ast, 5.0, 20000.0)
    lab["alt_max"] = np.clip(alt, 3.0, 15000.0)
    bili = 0.70 * np.exp(0.22 * S + 0.15 * H + 1.20 * cirrhosis * np.exp(nrm(0.35))
                         + 1.30 * biliary + 0.45 * shock_liver + 0.30 * pancreat
                         + 0.25 * heme + nrm(0.55))
    lab["bilirubin_max"] = np.clip(bili, 0.1, 50.0)
    alb = (3.15 - 0.22 * S - 0.55 * cirrhosis - 0.30 * malignancy - 0.15 * F
           - 0.15 * abd - 0.10 * shock + nrm(0.42))
    lab["albumin_min"] = np.clip(alb, 1.0, 5.0)

    # haematology
    inr = 1.18 * np.exp(0.06 * S + 0.10 * H + 0.40 * cirrhosis + 0.12 * biliary
                        + 0.30 * dic + anticoag * rng.normal(0.75, 0.30, n)
                        + 0.25 * shock_liver + nrm(0.11))
    lab["inr_max"] = np.clip(inr, 0.8, 15.0)
    plt = 205.0 * np.exp(-0.12 * S - 0.40 * dic - 0.65 * cirrhosis - 0.95 * heme
                         - 0.25 * malignancy * (1 - heme) + nrm(0.45))
    lab["platelets_min"] = np.clip(plt, 3.0, 900.0)
    hct = (30.5 + 2.0 * male - 1.0 * S - 2.0 * ckd - 1.5 * esrd - 2.5 * cirrhosis
           - 2.5 * malignancy - 0.8 * F + nrm(4.3))
    lab["hematocrit_min"] = np.clip(hct, 12.0, 55.0)
    wbc = 12.5 * np.exp(0.18 * S + 0.18 * abd + 0.10 * uri + 0.10 * shock_liver
                        + nrm(0.45))
    wbc = np.where(neutropenic == 1, wbc * np.exp(rng.normal(-2.6, 0.9, n)), wbc)
    wbc = np.where(overwhelm_leukopenia == 1, wbc * np.exp(rng.normal(-1.3, 0.5, n)), wbc)
    lab["wbc_max"] = np.clip(wbc, 0.1, 150.0)

    # perfusion and acid-base
    lac = 1.55 * np.exp(0.42 * H + 0.25 * cirrhosis + 0.70 * shock_liver + 0.10 * S
                        + nrm(0.38))
    lac = np.clip(lac, 0.3, 25.0)
    lab["lactate_max"] = lac
    ag = (14.0 + 0.90 * np.maximum(lac - 1.0, 0.0) + 0.06 * np.maximum(bun - 20.0, 0.0)
          + 1.5 * esrd - 2.3 * (4.0 - alb) + nrm(2.3))
    ag = np.clip(ag, 3.0, 45.0)
    lab["aniongap_max"] = ag
    hyperchlor = np.abs(nrm(1.2, 1.0)) * (0.5 + 0.5 * shock)   # saline resuscitation
    chronic_resp = copd * bern(0.35) * rng.normal(6.0, 2.0, n)  # compensated CO2 retention
    bic = 25.5 - 0.85 * (ag - 12.0) - hyperchlor - 0.4 * softplus(aki_z) + chronic_resp + nrm(2.3)
    lab["bicarbonate_min"] = np.clip(bic, 4.0, 45.0)
    na = (137.0 - 3.0 * cirrhosis - 2.0 * chf - 0.6 * S - 0.4 * diabetes + nrm(4.0))
    hypernat = bern(sigmoid(-3.3 + 0.35 * a + 0.4 * uri))   # dehydrated elderly
    na = na + hypernat * np.abs(rng.normal(9.0, 4.0, n))
    lab["sodium_min"] = np.clip(na, 105.0, 175.0)
    k = (4.10 + 0.35 * np.log(cr) + 0.45 * esrd + 0.04 * (24.0 - bic) + 0.10 * shock
         + nrm(0.55))
    lab["potassium_max"] = np.clip(k, 2.0, 9.0)
    ca = (8.40 + 0.45 * (alb - 3.0) - 0.08 * S - 0.70 * pancreat - 0.25 * np.log(cr)
          + 0.6 * metastatic * bern(0.08) * 3.0 + nrm(0.50))
    lab["calcium_min"] = np.clip(ca, 4.0, 15.0)

    # glucose (max): stress hyperglycaemia, diabetes
    glu = np.where(diabetes == 1,
                   215.0 * np.exp(0.07 * S + 0.05 * H + nrm(0.38)),
                   140.0 * np.exp(0.09 * S + 0.07 * H + 0.15 * cirrhosis * 0 + nrm(0.25)))
    lab["glucose_max"] = np.clip(glu, 40.0, 1500.0)

    # LDH and lipase
    ldh = 280.0 * np.exp(0.25 * hep_z + 1.0 * shock_liver + 0.55 * heme + 0.15 * S
                         + 0.20 * pulm + 0.30 * dic + 0.20 * metastatic + nrm(0.40))
    lab["ldh_max"] = np.clip(ldh, 80.0, 20000.0)
    lip = 28.0 * np.exp(0.35 * np.log(cr) + 0.20 * abd + 0.12 * S
                        + pancreat * rng.normal(2.6, 0.8, n) + 0.4 * biliary + nrm(0.75))
    lab["lipase_max"] = np.clip(lip, 3.0, 20000.0)

    # round to reported precision before the outcome and ordering use them
    for c, v in lab.items():
        lab[c] = np.round(v, DECIMALS[c])

    # ------------------------------------------------------------------ 3. outcome
    L = lab
    wbc_v = L["wbc_max"]
    lp = (0.32 * a
          + 0.35 * S + 0.30 * shock + 0.35 * F
          + 0.55 * np.log(L["lactate_max"] / 2.0)
          + 0.45 * np.log(L["bun_max"] / 25.0)
          + 0.10 * np.log(L["creatinine_max"]) - 0.35 * esrd
          + 0.35 * np.log(L["bilirubin_max"] / 0.8)
          + 0.50 * np.log(L["inr_max"] / 1.3)
          - 0.40 * (L["albumin_min"] - 2.8)
          - 0.30 * np.log(L["platelets_min"] / 170.0)
          + 0.06 * (L["aniongap_max"] - 12.0)
          - 0.035 * (L["bicarbonate_min"] - 21.0)
          + 0.15 * (L["potassium_max"] - 4.4)
          - 0.025 * np.minimum(L["sodium_min"] - 137.0, 0.0)
          + 0.45 * (L["sodium_min"] > 146)
          - 0.10 * (L["calcium_min"] - 8.0)
          - 0.02 * (L["hematocrit_min"] - 30.0)
          + 0.20 * np.log(L["ast_max"] / 40.0) + 0.03 * np.log(L["alt_max"] / 30.0)
          + 0.25 * np.log(L["ldh_max"] / 300.0)
          + 0.12 * np.log(np.maximum(wbc_v, 0.1) / 12.0) + 0.75 * (wbc_v < 4.0)
          + (1 - diabetes) * 0.25 * np.log(L["glucose_max"] / 150.0)
          + 0.65 * malignancy + 0.45 * metastatic + 0.45 * heme
          + 0.65 * cirrhosis + 0.20 * chf
          - 0.50 * uri - 0.30 * skin + 0.15 * pulm)
    # what happens after hour 24 (source control, nosocomial complications, goals of care)
    # is not determined by the first-day state: unobserved course term
    lp = 0.65 * lp + nrm(1.35)
    lo, hi = -10.0, 5.0
    for _ in range(80):                       # deterministic intercept calibration
        mid = 0.5 * (lo + hi)
        if sigmoid(mid + lp).mean() < TARGET_MORTALITY:
            lo = mid
        else:
            hi = mid
    p_death = sigmoid(0.5 * (lo + hi) + lp)
    outcome = (rng.random(n) < p_death).astype(int)

    # --------------------------------------------------- 4. test-ordering model
    ro = rng_o
    acuity = S + 0.6 * shock                              # how sick the patient looks
    meas = {}

    def b(p):
        return ro.random(n) < p

    # labs drawn pre-ICU (ED/ward) and not repeated in the window: affects every panel
    predrawn = b(0.02)
    cbc = np.where(predrawn, b(0.30), b(0.994))
    chem = np.where(predrawn, b(0.30), b(0.994))
    for c in ("wbc_max", "hematocrit_min", "platelets_min"):
        meas[c] = cbc & b(0.998)
    for c in ("sodium_min", "bun_max", "creatinine_max", "glucose_max", "bicarbonate_min"):
        meas[c] = chem & b(0.998)
    meas["potassium_max"] = chem & b(0.993)                # occasional haemolysed sample
    meas["aniongap_max"] = chem & meas["sodium_min"] & meas["bicarbonate_min"] & b(0.995)
    meas["calcium_min"] = chem & b(sigmoid(2.3 + 0.35 * acuity + 0.8 * pancreat))

    # lactate: ordered when hypoperfusion suspected
    p_lac = sigmoid(0.95 + 0.65 * acuity + 0.9 * shock + 0.3 * cirrhosis)
    meas["lactate_max"] = b(np.where(predrawn, 0.3 * p_lac, p_lac))

    # liver panel (AST, ALT, bilirubin drawn together)
    p_lft = sigmoid(0.25 + 0.45 * acuity + 1.4 * abd + 1.6 * cirrhosis + 0.5 * malignancy
                    + 0.4 * (L["inr_max"] > 1.6))
    lft = b(np.where(predrawn, 0.3 * p_lft, p_lft))
    meas["ast_max"] = lft & b(0.995)
    meas["alt_max"] = lft & b(0.995)
    meas["bilirubin_max"] = (lft & b(0.985)) | (~lft & b(0.04))
    p_alb = np.where(lft, sigmoid(0.9 + 0.8 * cirrhosis + 0.2 * acuity),
                     sigmoid(-2.2 + 0.3 * acuity))
    meas["albumin_min"] = b(p_alb)

    # coagulation panel
    p_inr = sigmoid(0.95 + 0.50 * acuity + 1.6 * cirrhosis + 2.2 * anticoag + 0.7 * heme
                    + 0.35 * abd + 0.6 * (L["platelets_min"] < 100))
    meas["inr_max"] = b(np.where(predrawn, 0.3 * p_inr, p_inr))

    # suspicion-only tests
    p_ldh = sigmoid(-1.75 + 0.35 * acuity + 1.5 * heme + 0.6 * malignancy + 0.35 * pulm
                    + 0.9 * (L["platelets_min"] < 100) + 0.5 * lft + 0.6 * shock_liver)
    meas["ldh_max"] = b(p_ldh)
    p_lip = sigmoid(-2.2 + 2.3 * abd + 1.8 * pancreat + 0.8 * biliary + 0.25 * acuity
                    + 0.7 * lft)
    meas["lipase_max"] = b(p_lip)

    out = {"age": age, "male": male.astype(int), "outcome": outcome}
    for c in COLUMNS:
        if c in lab:
            out[c] = np.where(meas[c], lab[c], np.nan)
    return out


def fmt(v, d):
    if isinstance(v, float) and np.isnan(v):
        return ""
    if d == 0:
        return str(int(round(float(v))))
    return f"{float(v):.{d}f}"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    path = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    data = simulate(n)
    cols = [data[c].tolist() for c in COLUMNS]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for i in range(n):
            w.writerow([fmt(cols[j][i], DECIMALS[c]) for j, c in enumerate(COLUMNS)])


if __name__ == "__main__":
    main()
