"""Knowledge-only simulator: adults with principal diagnosis of pneumonia in the ICU,
still in the ICU at 30 h. Labs = most abnormal value in the first 24 h; outcome = in-hospital death.

Usage: python simulador.py N output.csv

Structure (generative / causal):
  1. Latent case mix: pneumonia subtype, age, sex, comorbidities, global severity S,
     organ dysfunctions (shock, AKI, hepatic injury, coagulopathy, invasive ventilation),
     and continuous physiological factors (perfusion, renal, hepatic, inflammation).
  2. Labs conditional on latents (log-normal style, correlated through shared latents,
     clipped to physiological bounds).
  3. Outcome = Bernoulli(logistic(latent state + labs)), intercept calibrated to a
     target in-hospital mortality.
  4. Test-ordering model on a separate random stream: panels drawn together, targeted
     tests ordered on suspicion that rises with severity.
Only the Python standard library and numpy are used. Fixed seed -> deterministic output.
"""
import csv
import math
import sys

import numpy as np

SEED = 20261016
TARGET_MORTALITY = 0.23  # in-hospital death, ICU pneumonia surviving >30 h in the ICU

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
    "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
    "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome",
]

# number of decimals written for each lab
DECIMALS = {
    "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
    "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1, "sodium_min": 0,
    "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0, "lactate_max": 1,
    "ast_max": 0, "alt_max": 0, "bilirubin_max": 1, "albumin_min": 1, "ldh_max": 0,
    "inr_max": 1, "lipase_max": 0,
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def phi(x):
    """Standard normal CDF (vectorised, via erf)."""
    erf = np.vectorize(math.erf)
    return 0.5 * (1.0 + erf(np.asarray(x) / math.sqrt(2.0)))


def bern(rng, p):
    return (rng.random(len(p)) < p).astype(float)


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_lat, s_lab, s_out, s_ord = ss.spawn(4)
    rng = np.random.default_rng(s_lat)      # latent state
    rl = np.random.default_rng(s_lab)       # lab noise
    ro = np.random.default_rng(s_out)       # outcome draw
    rord = np.random.default_rng(s_ord)     # test-ordering model (separate stream)

    # ------------------------------------------------------------------ 1. latents
    # subtype: 0 bacterial CAP, 1 hospital-acquired / healthcare-associated (incl. VAP),
    #          2 viral (influenza, RSV, SARS-CoV-2), 3 immunocompromised host (PJP, fungal,
    #          opportunistic, neutropenic)
    subtype = rng.choice(4, size=n, p=[0.50, 0.22, 0.16, 0.12])
    hap = (subtype == 1).astype(float)
    viral = (subtype == 2).astype(float)
    immuno = (subtype == 3).astype(float)

    age_mu = np.array([69.0, 67.0, 62.0, 58.0])[subtype]
    age_sd = np.array([15.0, 14.0, 16.0, 14.0])[subtype]
    age = np.clip(rng.normal(age_mu, age_sd), 18, 91)
    age = np.round(age)
    age_z = (age - 65.0) / 15.0

    male = bern(rng, np.where(hap == 1, 0.60, 0.54))

    old = np.clip((age - 40.0) / 40.0, 0, 1.3)
    copd = bern(rng, 0.12 + 0.22 * old - 0.05 * immuno)
    chf = bern(rng, 0.04 + 0.20 * old)
    diabetes = bern(rng, 0.18 + 0.15 * old)
    ckd = bern(rng, 0.05 + 0.17 * old + 0.05 * diabetes)
    esrd = bern(rng, 0.18 * ckd)                       # on dialysis
    cirrhosis = bern(rng, np.full(n, 0.055))
    alcohol = bern(rng, 0.06 + 0.4 * cirrhosis)
    cancer = np.maximum(immuno * bern(rng, np.full(n, 0.65)),
                        bern(rng, np.full(n, 0.09)))  # active malignancy
    neutropenic = immuno * bern(rng, np.full(n, 0.18))
    warfarin = bern(rng, 0.03 + 0.06 * old)
    copd_retainer = copd * bern(rng, np.full(n, 0.30))

    # global severity (patients alive at 30 h: extreme early deaths already removed)
    S = (rng.normal(0, 1, n) + 0.20 * hap + 0.10 * viral + 0.30 * immuno
         + 0.10 * age_z + 0.15 * chf + 0.10 * ckd + 0.20 * cirrhosis)
    # invasive mechanical ventilation (common in ICU pneumonia)
    vent = bern(rng, phi(0.15 + 0.60 * S + 0.25 * viral - 0.10 * age_z))
    shock = bern(rng, phi(-0.55 + 0.85 * S + 0.15 * hap))
    aki = bern(rng, phi(-0.85 + 0.65 * S + 0.55 * shock + 0.35 * ckd + 0.15 * age_z))
    aki = np.where(esrd == 1, 0.0, aki)
    liver_inj = bern(rng, phi(-1.75 + 0.45 * S + 0.75 * shock + 0.6 * cirrhosis + 0.3 * viral))
    coag = bern(rng, phi(-1.65 + 0.55 * S + 0.55 * shock + 1.0 * cirrhosis))

    # continuous physiological factors (shared -> lab correlations)
    perf = 0.55 * S + 1.15 * shock + rng.normal(0, 0.55, n)
    renal = (0.25 * S + 1.0 * aki + 0.9 * ckd + 0.15 * perf + 0.2 * age_z
             + rng.normal(0, 0.45, n))
    hep = (0.25 * S + 1.2 * liver_inj + 0.9 * cirrhosis + 0.30 * perf
           + 0.3 * alcohol + rng.normal(0, 0.50, n))
    inflam = (0.40 * S + 0.25 * (subtype == 0) + 0.15 * hap - 0.35 * viral
              + rng.normal(0, 0.70, n))
    frailty = rng.normal(0, 1, n)  # nutritional / chronic illness burden

    # ------------------------------------------------------------------ 2. labs
    L = {}
    # WBC: bacterial leukocytosis, viral lower, immunocompromised/neutropenic low;
    # sepsis-related leukopenia rises with severity
    lw = (np.log(12.0) + 0.28 * inflam - 0.45 * immuno + 0.12 * hap
          + rl.normal(0, 0.33, n))
    leukopenia = bern(rl, phi(-2.3 + 0.45 * S + 0.6 * alcohol))
    lw = np.where(leukopenia == 1, lw - 1.1, lw)
    lw = np.where(neutropenic == 1, np.log(0.9) + rl.normal(0, 0.8, n), lw)
    L["wbc_max"] = np.clip(np.exp(lw), 0.1, 150.0)

    # Hematocrit (min): falls with severity/fluids, CKD, cancer, cirrhosis; higher in men, COPD
    hct = (33.0 - 1.4 * S - 1.0 * shock - 2.5 * ckd - 1.5 * esrd - 2.5 * cancer
           - 2.0 * cirrhosis + 1.6 * male + 1.0 * copd - 0.8 * age_z
           - 0.6 * frailty + rl.normal(0, 3.8, n))
    L["hematocrit_min"] = np.clip(hct, 15.0, 58.0)

    # Platelets (min): consumption in sepsis/DIC, cirrhosis, chemo; reactive thrombocytosis tail
    lp = (np.log(205.0) - 0.15 * S - 0.45 * coag - 0.65 * cirrhosis - 0.55 * immuno
          - 0.25 * alcohol + 0.10 * inflam + rl.normal(0, 0.38, n))
    L["platelets_min"] = np.clip(np.exp(lp), 3.0, 1100.0)

    # Creatinine / BUN
    lc = (np.log(0.80) + 0.15 * male + 0.42 * renal + rl.normal(0, 0.18, n))
    lc = np.where(esrd == 1, np.log(5.5) + rl.normal(0, 0.35, n), lc)
    cr = np.clip(np.exp(lc), 0.2, 16.0)
    L["creatinine_max"] = cr
    lb = (np.log(17.0) + 0.80 * np.log(cr / 0.9) + 0.12 * age_z + 0.15 * S
          + 0.10 * chf + rl.normal(0, 0.24, n))
    L["bun_max"] = np.clip(np.exp(lb), 2.0, 220.0)

    # Glucose (max): diabetes, stress hyperglycaemia, steroids
    lg = (np.log(135.0) + 0.38 * diabetes + 0.07 * S + 0.08 * shock + 0.06 * copd
          + rl.normal(0, 0.22, n))
    L["glucose_max"] = np.clip(np.exp(lg), 35.0, 1500.0)

    # Albumin (min): negative acute-phase protein, malnutrition, liver disease
    alb = (3.05 - 0.22 * S - 0.45 * cirrhosis - 0.25 * cancer - 0.10 * age_z
           - 0.18 * frailty - 0.10 * shock + rl.normal(0, 0.40, n))
    L["albumin_min"] = np.clip(alb, 1.0, 5.2)

    # Calcium (min): tracks albumin, low in sepsis and renal failure
    ca = (8.15 + 0.55 * (L["albumin_min"] - 3.0) - 0.15 * S - 0.20 * aki
          - 0.10 * shock + rl.normal(0, 0.42, n))
    L["calcium_min"] = np.clip(ca, 4.5, 12.5)

    # Sodium (min): hyponatraemia (SIADH, Legionella, CHF, cirrhosis, diuretics);
    # occasional hypernatraemia from dehydration in the elderly
    hypo = bern(rl, sigmoid(-2.0 + 0.6 * chf + 0.8 * cirrhosis + 0.2 * S + 0.2 * (subtype == 0)))
    na = np.where(hypo == 1, rl.normal(128.5, 3.8, n),
                  rl.normal(137.0, 3.0, n) - 0.3 * S)
    hyper = bern(rl, 0.04 + 0.03 * np.clip(age_z, 0, None))
    na = np.where((hyper == 1) & (hypo == 0), rl.normal(148.0, 3.5, n), na)
    L["sodium_min"] = np.clip(na, 108.0, 170.0)

    # Lactate (max): hypoperfusion / shock, also liver dysfunction (clearance)
    ll = (np.log(1.45) + 0.36 * perf + 0.12 * hep + 0.10 * alcohol + rl.normal(0, 0.28, n))
    L["lactate_max"] = np.clip(np.exp(ll), 0.3, 25.0)

    # Anion gap (max): lactate, uraemia; reported uncorrected so low albumin lowers it
    ag = (13.5 + 1.0 * (L["lactate_max"] - 1.5) + 1.3 * np.log(cr / 0.9)
          + 2.0 * (L["albumin_min"] - 3.0) + 0.8 * aki + rl.normal(0, 2.5, n))
    L["aniongap_max"] = np.clip(ag, 3.0, 45.0)

    # Bicarbonate (min): metabolic acidosis (AG and non-AG), compensation for CO2 retention
    hco3 = (24.0 - 0.75 * (L["aniongap_max"] - 13.0) - 0.8 * renal - 0.4 * shock
            + 5.0 * copd_retainer + rl.normal(0, 2.8, n))
    L["bicarbonate_min"] = np.clip(hco3, 4.0, 48.0)

    # Potassium (max): renal failure, acidosis, cell injury; slight right skew
    lk = (np.log(4.25) + 0.06 * renal + 0.008 * (24.0 - L["bicarbonate_min"])
          + 0.05 * esrd + rl.normal(0, 0.11, n))
    L["potassium_max"] = np.clip(np.exp(lk), 2.2, 9.0)

    # AST / ALT (max): shock liver, viral/hepatic injury, alcohol (AST>ALT)
    la = (np.log(30.0) + 0.62 * hep + 0.15 * viral + 0.25 * alcohol + rl.normal(0, 0.45, n))
    ast = np.clip(np.exp(la), 6.0, 20000.0)
    L["ast_max"] = ast
    lalt = (np.log(24.0) + 0.85 * np.log(ast / 30.0) - 0.25 * alcohol - 0.10 * age_z
            + rl.normal(0, 0.35, n))
    L["alt_max"] = np.clip(np.exp(lalt), 3.0, 12000.0)

    # Bilirubin (max): cholestasis of sepsis, cirrhosis, haemolysis
    lbi = (np.log(0.60) + 0.35 * hep + 0.70 * cirrhosis + 0.10 * S + rl.normal(0, 0.42, n))
    L["bilirubin_max"] = np.clip(np.exp(lbi), 0.1, 45.0)

    # LDH (max): lung injury (PJP, viral, ARDS), tissue hypoperfusion, haemolysis
    lld = (np.log(270.0) + 0.15 * S + 0.55 * immuno + 0.30 * viral + 0.15 * vent
           + 0.30 * np.log(ast / 30.0) + rl.normal(0, 0.30, n))
    L["ldh_max"] = np.clip(np.exp(lld), 80.0, 15000.0)

    # INR (max): DIC/sepsis coagulopathy, liver synthetic failure, warfarin
    li = (np.log(1.18) + 0.06 * S + 0.25 * coag + 0.35 * cirrhosis + 0.08 * hep
          + rl.normal(0, 0.09, n))
    li = np.where(warfarin == 1, np.log(2.3) + 0.08 * S + rl.normal(0, 0.30, n), li)
    L["inr_max"] = np.clip(np.exp(li), 0.8, 15.0)

    # Lipase (max): reduced renal clearance, splanchnic hypoperfusion; rare pancreatitis
    lli = (np.log(28.0) + 0.22 * renal + 0.15 * perf + 0.2 * alcohol + rl.normal(0, 0.65, n))
    panc = bern(rl, np.full(n, 0.008) + 0.02 * alcohol)
    lli = np.where(panc == 1, np.log(600.0) + rl.normal(0, 0.8, n), lli)
    L["lipase_max"] = np.clip(np.exp(lli), 3.0, 8000.0)

    # ------------------------------------------------------------------ 3. outcome
    wbc = L["wbc_max"]
    eta = (0.50 * S + 0.38 * shock + 0.25 * vent + 0.65 * age_z
           + 0.70 * cancer + 0.35 * immuno + 0.60 * cirrhosis + 0.15 * chf + 0.10 * ckd
           + 0.10 * copd - 0.15 * viral
           + 0.40 * np.log(L["lactate_max"] / 1.5)
           + 0.40 * np.log(L["bun_max"] / 20.0)
           - 0.45 * (L["albumin_min"] - 3.0)
           + 0.25 * np.log(L["bilirubin_max"] / 0.6)
           + 0.50 * np.log(L["inr_max"] / 1.2)
           - 0.25 * np.log(L["platelets_min"] / 200.0)
           + 0.55 * (wbc < 4.0) + 0.20 * (wbc > 20.0)
           - 0.025 * (L["bicarbonate_min"] - 24.0)
           + 0.020 * (L["aniongap_max"] - 13.0)
           + 0.15 * (L["sodium_min"] < 130.0) + 0.30 * (L["sodium_min"] > 145.0)
           + 0.20 * (L["potassium_max"] > 5.5)
           - 0.015 * (L["hematocrit_min"] - 30.0)
           + 0.10 * np.log(L["ast_max"] / 30.0)
           + 0.10 * np.log(L["ldh_max"] / 270.0)
           + 0.15 * (L["glucose_max"] > 250.0)
           + 0.20 * frailty
           + rng.normal(0, 0.45, n))  # unmeasured: goals of care, response to therapy
    # deterministic intercept calibration (bisection on mean risk)
    lo, hi = -10.0, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sigmoid(mid + eta).mean() > TARGET_MORTALITY:
            hi = mid
        else:
            lo = mid
    p_death = sigmoid(0.5 * (lo + hi) + eta)
    outcome = (ro.random(n) < p_death).astype(int)

    # ------------------------------------------------------------------ 4. ordering
    # Routine ICU admission labs: CBC and basic metabolic panel (drawn together).
    cbc = bern(rord, np.full(n, 0.985))
    bmp = bern(rord, np.full(n, 0.990))
    meas = {}
    for c in ("wbc_max", "hematocrit_min", "platelets_min"):
        meas[c] = cbc * bern(rord, np.full(n, 0.998))
    for c in ("bun_max", "creatinine_max", "glucose_max", "sodium_min",
              "potassium_max", "bicarbonate_min"):
        meas[c] = bmp * bern(rord, np.full(n, 0.997))
    # anion gap is calculated whenever Na, Cl and HCO3 are resulted
    meas["aniongap_max"] = meas["sodium_min"] * meas["bicarbonate_min"]
    # calcium: on the extended chemistry (Ca/Mg/Phos) most ICUs add on admission
    meas["calcium_min"] = bmp * bern(rord, sigmoid(1.6 + 0.3 * S + 0.4 * aki + 0.4 * esrd))
    # lactate: sepsis bundles / ABG with lactate in ventilated or shocked patients
    meas["lactate_max"] = bern(rord, sigmoid(-0.10 + 0.55 * S + 1.30 * shock + 0.55 * vent
                                             + 0.15 * hap))
    # hepatic panel (AST/ALT/bilirubin together): on suspicion, sicker, liver disease,
    # viral pneumonia (transaminases, drug monitoring), immunocompromised
    lft = bern(rord, sigmoid(-0.25 + 0.45 * S + 0.55 * shock + 1.6 * cirrhosis
                             + 0.6 * alcohol + 0.45 * viral + 0.55 * immuno
                             + 0.30 * liver_inj))
    meas["ast_max"] = lft * bern(rord, np.full(n, 0.995))
    meas["alt_max"] = lft * bern(rord, np.full(n, 0.995))
    meas["bilirubin_max"] = lft * bern(rord, np.full(n, 0.975))
    # albumin: usually with a full hepatic/comprehensive panel, occasionally alone
    meas["albumin_min"] = np.where(lft == 1, bern(rord, np.full(n, 0.80)),
                                   bern(rord, sigmoid(-2.0 + 0.3 * S + 0.5 * cirrhosis)))
    # coagulation panel: lines/procedures, shock, anticoagulation, liver disease
    meas["inr_max"] = bern(rord, sigmoid(0.45 + 0.40 * S + 0.55 * shock + 0.6 * vent
                                         + 1.6 * cirrhosis + 1.8 * warfarin + 0.3 * lft))
    # LDH: ordered when PJP, viral/COVID, haemolysis or ARDS is suspected
    meas["ldh_max"] = bern(rord, sigmoid(-1.85 + 1.30 * viral + 1.60 * immuno + 0.25 * S
                                         + 0.30 * vent + 0.35 * lft))
    # lipase: abdominal symptoms, alcohol, alongside an abdominal work-up
    meas["lipase_max"] = bern(rord, sigmoid(-2.90 + 0.65 * lft + 0.25 * S + 0.9 * alcohol
                                            + 0.4 * cirrhosis))

    return age, male, L, meas, outcome


def fmt(x, d):
    if d == 0:
        return str(int(round(float(x))))
    return f"{float(x):.{d}f}"


def main():
    if len(sys.argv) != 3:
        print("usage: python simulador.py N output.csv")
        sys.exit(1)
    n = int(sys.argv[1])
    out = sys.argv[2]
    age, male, L, meas, outcome = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for i in range(n):
            row = [str(int(age[i])), str(int(male[i]))]
            for c in COLUMNS[2:-1]:
                row.append(fmt(L[c][i], DECIMALS[c]) if meas[c][i] == 1 else "")
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == "__main__":
    main()
