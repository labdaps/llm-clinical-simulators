"""Knowledge-only simulator: adult ICU patients with a principal discharge diagnosis of
acute myocardial infarction, still in the ICU 30 h after admission.

Structure (generative / causal):
  1. Latent state: case-mix subtype, age, sex, comorbidities, infarct size, severity,
     hypoperfusion, AKI, ischaemic/congestive liver injury, infection, bleeding,
     ventilation, anoxic brain injury (post-arrest), frailty.
  2. Selection: candidates who die (<30 h) or leave the ICU (<30 h) are discarded.
  3. Labs (worst value in the first 24 h) conditional on the latents, with correlated
     residuals, right-skewed distributions and physiological bounds.
  4. Outcome (in-hospital death) as a logistic function of latents and labs.
  5. Test ordering on a separate random stream: panels drawn together go missing
     together; suspicion-driven tests depend on how sick the patient looks.

Usage: python simulador.py N saida.csv
Only the standard library and numpy are used. Fixed seed, deterministic output.
"""
import sys
import numpy as np

SEED = 20261017

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
    "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
    "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome",
]
LABS = COLUMNS[2:-1]
NLAB = len(LABS)
IDX = {name: i for i, name in enumerate(LABS)}

# decimals used when writing each column
DECIMALS = {
    "age": 0, "male": 0, "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0,
    "bun_max": 0, "creatinine_max": 2, "glucose_max": 0, "calcium_min": 1,
    "sodium_min": 0, "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0,
    "lactate_max": 1, "ast_max": 0, "alt_max": 0, "bilirubin_max": 1,
    "albumin_min": 1, "ldh_max": 0, "inr_max": 2, "lipase_max": 0, "outcome": 0,
}

# physiological bounds (applied after sampling)
BOUNDS = {
    "wbc_max": (0.3, 90.0), "hematocrit_min": (12.0, 60.0), "platelets_min": (5.0, 1000.0),
    "bun_max": (2.0, 250.0), "creatinine_max": (0.2, 20.0), "glucose_max": (30.0, 1500.0),
    "calcium_min": (4.5, 13.5), "sodium_min": (108.0, 165.0), "potassium_max": (2.3, 9.0),
    "bicarbonate_min": (4.0, 45.0), "aniongap_max": (3.0, 45.0), "lactate_max": (0.3, 25.0),
    "ast_max": (5.0, 15000.0), "alt_max": (3.0, 10000.0), "bilirubin_max": (0.1, 40.0),
    "albumin_min": (1.0, 5.5), "ldh_max": (80.0, 20000.0), "inr_max": (0.8, 12.0),
    "lipase_max": (3.0, 6000.0),
}

# ---------------------------------------------------------------- case mix
# Subtypes among AMI ICU admissions *before* the 30 h selection.
SUBTYPES = ["stemi", "nstemi", "cabg", "shock", "arrest", "type2"]
P_SUB = np.array([0.33, 0.33, 0.14, 0.08, 0.05, 0.07])
ST = {s: i for i, s in enumerate(SUBTYPES)}
AGE_MU = np.array([62.0, 70.0, 66.0, 69.0, 64.0, 74.0])
AGE_SD = np.array([12.5, 13.0, 9.5, 12.0, 14.0, 12.0])
P_MALE = np.array([0.72, 0.60, 0.76, 0.64, 0.68, 0.52])
P_DIAB = np.array([0.30, 0.38, 0.45, 0.38, 0.33, 0.40])
SEV_SHIFT = np.array([0.0, -0.1, -0.2, 1.6, 1.4, 0.7])
INFARCT_MU = np.array([0.8, -0.3, 0.0, 1.1, 0.6, -0.6])
P_INFECT = np.array([0.04, 0.06, 0.05, 0.20, 0.35, 0.45])
P_VENT = np.array([0.08, 0.10, 0.30, 0.60, 0.95, 0.35])
TRANSFER_B = np.array([0.6, 0.5, 0.0, -2.0, -3.0, -0.1])
# outcome: subtype log-odds relative to STEMI
OUT_SUB = np.array([0.0, 0.1, -1.1, 0.8, 1.4, 0.4])
OUT_INTERCEPT = -5.43  # calibrated once (see calibrate()); fixed, not refit per run

# residual correlations between labs (beyond the shared latents)
PAIR_CORR = [
    ("wbc_max", "platelets_min", 0.20), ("wbc_max", "glucose_max", 0.10),
    ("hematocrit_min", "platelets_min", 0.10), ("hematocrit_min", "albumin_min", 0.15),
    ("bun_max", "creatinine_max", 0.55), ("creatinine_max", "potassium_max", 0.15),
    ("calcium_min", "albumin_min", 0.35), ("bicarbonate_min", "aniongap_max", -0.45),
    ("bicarbonate_min", "lactate_max", -0.30), ("lactate_max", "aniongap_max", 0.30),
    ("ast_max", "alt_max", 0.65), ("ast_max", "ldh_max", 0.45), ("alt_max", "ldh_max", 0.25),
    ("bilirubin_max", "ast_max", 0.15), ("inr_max", "bilirubin_max", 0.15),
    ("sodium_min", "glucose_max", -0.10), ("bun_max", "potassium_max", 0.10),
]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def residual_cholesky():
    r = np.eye(NLAB)
    for a, b, c in PAIR_CORR:
        r[IDX[a], IDX[b]] = r[IDX[b], IDX[a]] = c
    w, v = np.linalg.eigh(r)
    w = np.clip(w, 1e-3, None)
    r = (v * w) @ v.T
    d = np.sqrt(np.diag(r))
    r = r / np.outer(d, d)
    return np.linalg.cholesky(r)


CHOL = residual_cholesky()


# ---------------------------------------------------------------- latent state
def sample_latents(rng, m):
    z = {}
    sub = rng.choice(len(SUBTYPES), size=m, p=P_SUB)
    male = (rng.random(m) < P_MALE[sub]).astype(float)
    age = rng.normal(AGE_MU[sub] + 3.0 * (1 - male), AGE_SD[sub])
    age = np.clip(age, 18.0, 99.0)
    a65 = age - 65.0

    diab = (rng.random(m) < P_DIAB[sub]).astype(float)
    ckd = (rng.random(m) < sigmoid(-2.3 + 0.045 * a65 + 0.6 * diab + 0.3 * (sub == ST["type2"]))).astype(float)
    esrd = ckd * (rng.random(m) < 0.12)
    chf = (rng.random(m) < sigmoid(-2.0 + 0.03 * a65 + 0.5 * ckd + 0.4 * diab + 0.4 * (sub == ST["nstemi"]))).astype(float)
    liverdz = (rng.random(m) < 0.025).astype(float)
    warfarin = (rng.random(m) < sigmoid(-3.3 + 0.04 * a65)).astype(float)
    frail = rng.normal(0.03 * a65, 1.0)

    infarct = rng.normal(INFARCT_MU[sub], 0.6)  # log-scale enzyme release
    sev = (rng.normal(SEV_SHIFT[sub], 0.8) + 0.015 * a65 + 0.2 * chf + 0.15 * ckd
           + 0.25 * np.maximum(infarct, 0))
    # hypoperfusion (0 = none, ~2 = established cardiogenic shock)
    hypo = softplus(1.2 * (sev - 1.0) + 1.0 * (sub == ST["shock"]) + rng.normal(0, 0.5, m))
    # acute kidney injury (continuous)
    aki = softplus(-2.0 + 0.9 * sev + 0.8 * ckd + 0.8 * hypo + 0.3 * (sub == ST["cabg"]) + rng.normal(0, 0.6, m))
    # ischaemic hepatitis / congestive hepatopathy
    liver = softplus(-3.0 + 1.5 * hypo + 0.5 * chf + rng.normal(0, 0.7, m))
    congest = softplus(-1.0 + 1.0 * chf + 0.5 * sev + rng.normal(0, 0.5, m))
    infect = (rng.random(m) < P_INFECT[sub]).astype(float)
    gibleed = ((sub == ST["type2"]) & (rng.random(m) < 0.35)).astype(float)
    vent = (rng.random(m) < np.clip(P_VENT[sub] + 0.1 * np.maximum(sev - 1, 0), 0, 1)).astype(float)
    neuro = np.where(sub == ST["arrest"], rng.normal(0.0, 1.0, m), 0.0)  # anoxic injury
    pancreat = (rng.random(m) < 0.01).astype(float)  # incidental pancreatic injury
    infl = 0.35 * sev + 1.0 * infect + 0.5 * (sub == ST["arrest"]) + rng.normal(0, 0.5, m)

    z.update(sub=sub, male=male, age=age, a65=a65, diab=diab, ckd=ckd, esrd=esrd, chf=chf,
             liverdz=liverdz, warfarin=warfarin, frail=frail, infarct=infarct, sev=sev,
             hypo=hypo, aki=aki, liver=liver, congest=congest, infect=infect,
             gibleed=gibleed, vent=vent, neuro=neuro, pancreat=pancreat, infl=infl)
    for s in SUBTYPES:
        z[s] = (sub == ST[s]).astype(float)
    return z


def select_30h(rng, z):
    """Keep only patients alive and still in the ICU 30 h after admission."""
    m = len(z["age"])
    p_early_death = sigmoid(-4.8 + 0.9 * z["sev"] + 0.8 * z["hypo"] + 0.6 * z["neuro"])
    early_death = rng.random(m) < p_early_death
    p_transfer = sigmoid(TRANSFER_B[z["sub"]] - 1.2 * z["sev"] - 0.5 * z["hypo"]
                         - 0.01 * z["a65"] - 1.5 * z["vent"])
    early_out = rng.random(m) < p_transfer
    return ~(early_death | early_out)


# ---------------------------------------------------------------- labs
def sample_labs(rng, z):
    m = len(z["age"])
    e = rng.standard_normal((m, NLAB)) @ CHOL.T
    E = {name: e[:, IDX[name]] for name in LABS}
    L = {}
    sevp = np.maximum(z["sev"], 0.0)
    fem = 1.0 - z["male"]
    # saturating versions: physiology plateaus (dialysis started, lactate clearance limits)
    aki_s = 2.0 * np.tanh(z["aki"] / 2.0) * (1.0 - 0.7 * z["esrd"])
    hypo_s = 2.5 * np.tanh(z["hypo"] / 2.5)

    L["wbc_max"] = np.exp(np.log(8.8) + 0.25 * z["infl"] + 0.12 * z["infarct"]
                          + 0.25 * z["cabg"] + 0.28 * E["wbc_max"])
    L["hematocrit_min"] = (39.5 - 2.5 * fem - 0.06 * z["a65"] - 3.0 * z["ckd"] - 3.0 * z["esrd"]
                           - 9.0 * z["cabg"] - 8.0 * z["gibleed"] - 1.5 * sevp
                           + 3.8 * E["hematocrit_min"])
    L["platelets_min"] = np.exp(np.log(225) + 0.06 * fem - 0.004 * z["a65"] - 0.40 * z["cabg"]
                                - 0.15 * z["hypo"] - 0.25 * z["infect"] - 0.6 * z["liverdz"]
                                - 0.10 * z["liver"] + 0.28 * E["platelets_min"])
    lcr = (np.log(0.82) + 0.20 * z["male"] + 0.008 * z["a65"] + 0.70 * z["ckd"]
           + 1.40 * z["esrd"] + 0.45 * aki_s + 0.22 * E["creatinine_max"])
    L["creatinine_max"] = np.exp(lcr)
    L["bun_max"] = np.exp(np.log(16) + 0.75 * (lcr - np.log(0.95)) + 0.15 * z["chf"]
                          + 0.40 * z["gibleed"] + 0.06 * z["sev"] + 0.004 * z["a65"]
                          + 0.22 * E["bun_max"])
    L["glucose_max"] = np.exp(np.log(132) + 0.38 * z["diab"] + 0.10 * z["infarct"]
                              + 0.12 * z["sev"] + 0.15 * z["cabg"] + 0.12 * z["arrest"]
                              + 0.25 * E["glucose_max"])
    alb = (3.75 - 0.012 * z["a65"] - 0.22 * sevp - 0.35 * z["infect"] - 0.6 * z["liverdz"]
           - 0.15 * z["ckd"] - 0.35 * z["cabg"] - 0.15 * z["chf"] - 0.1 * z["congest"]
           + 0.38 * E["albumin_min"])
    L["albumin_min"] = alb
    L["calcium_min"] = (8.55 + 0.55 * (np.clip(alb, 1, 5.5) - 3.6) - 0.15 * aki_s
                        - 0.10 * hypo_s + 0.30 * E["calcium_min"])
    na = (138.5 - 1.5 * z["chf"] - 0.6 * z["congest"] - 0.7 * sevp
          - 0.016 * (L["glucose_max"] - 140) + 2.8 * E["sodium_min"])
    hypona = rng.random(m) < 0.04 + 0.04 * z["chf"]
    na = na - hypona * np.abs(rng.normal(0, 6, m))
    L["sodium_min"] = na
    lac = np.exp(np.log(1.4) + 0.55 * hypo_s + 0.35 * z["arrest"] + 0.55 * z["cabg"]
                 + 0.15 * z["liver"] + 0.08 * z["diab"] + 0.10 * z["infect"]
                 + 0.38 * E["lactate_max"])
    L["lactate_max"] = lac
    L["bicarbonate_min"] = (24.5 - 10.0 * np.tanh(0.08 * (lac - 1.4)) - 1.2 * aki_s - 2.0 * z["esrd"]
                            - 0.6 * hypo_s + 2.4 * E["bicarbonate_min"])
    L["aniongap_max"] = (12.5 + 12.0 * np.tanh(0.06 * (lac - 1.4)) + 1.0 * aki_s + 2.0 * z["esrd"]
                         - 1.5 * (3.7 - np.clip(alb, 1, 5.5)) + 2.2 * E["aniongap_max"])
    L["potassium_max"] = (4.25 + 0.35 * lcr + 0.25 * z["esrd"] + 0.15 * aki_s
                          + 0.05 * np.maximum(24 - L["bicarbonate_min"], 0) + 0.10 * z["cabg"]
                          + 0.40 * E["potassium_max"] + 0.08 * (E["potassium_max"] ** 2 - 1))
    infarct_rel = np.exp(z["infarct"])
    L["ast_max"] = ((22 + 55 * infarct_rel + 400 * z["liver"] ** 1.5 + 40 * z["cabg"]
                     + 20 * z["liverdz"]) * np.exp(0.40 * E["ast_max"]))
    L["alt_max"] = ((19 + 5 * z["male"] + 6 * infarct_rel + 250 * z["liver"] ** 1.5
                     + 10 * z["cabg"] + 15 * z["liverdz"]) * np.exp(0.45 * E["alt_max"]))
    L["bilirubin_max"] = np.exp(np.log(0.55) + 0.35 * z["congest"] + 0.30 * z["liver"]
                                + 0.40 * z["infect"] + 1.0 * z["liverdz"] + 0.35 * z["cabg"]
                                + 0.10 * z["male"] + 0.45 * E["bilirubin_max"])
    L["ldh_max"] = ((185 + 110 * infarct_rel + 900 * z["liver"] ** 1.3 + 80 * z["cabg"]
                     + 60 * z["gibleed"]) * np.exp(0.30 * E["ldh_max"]))
    w = z["warfarin"]
    L["inr_max"] = np.exp(np.log(1.07) + w * rng.normal(0.75, 0.30, m) + 0.18 * z["liver"]
                          + 0.12 * z["cabg"] + 0.06 * z["hypo"] + 0.35 * z["liverdz"]
                          + 0.10 * z["infect"] + 0.07 * E["inr_max"])
    L["lipase_max"] = np.exp(np.log(28) + 0.45 * z["hypo"] + 0.35 * z["ckd"] + 0.8 * z["esrd"]
                             + 0.25 * z["aki"] + 2.5 * z["pancreat"] + 0.60 * E["lipase_max"])

    for name in LABS:
        lo, hi = BOUNDS[name]
        L[name] = np.clip(L[name], lo, hi)
    return L


# ---------------------------------------------------------------- outcome
def outcome_logit(z, L, intercept=OUT_INTERCEPT):
    lg = (intercept + OUT_SUB[z["sub"]]
          + 0.035 * z["a65"] + 0.35 * z["frail"] + 0.45 * z["sev"] + 1.0 * z["neuro"]
          + 0.30 * z["chf"] + 0.30 * z["infect"] + 0.40 * z["vent"]
          + 0.45 * np.log(L["lactate_max"] / 1.5)
          + 0.40 * np.log(L["bun_max"] / 18) + 0.15 * np.log(L["creatinine_max"])
          - 0.04 * (L["bicarbonate_min"] - 24)
          + 0.30 * np.log(L["glucose_max"] / 140)
          + 0.35 * np.log(L["wbc_max"] / 10)
          - 0.025 * (L["hematocrit_min"] - 35)
          - 0.30 * np.log(L["platelets_min"] / 200)
          + 0.20 * (L["potassium_max"] - 4.3)
          - 0.03 * (L["sodium_min"] - 138)
          - 0.45 * (L["albumin_min"] - 3.5)
          + 0.20 * np.log(L["bilirubin_max"] / 0.7)
          + 0.50 * np.log(L["inr_max"] / 1.1)
          + 0.12 * np.log(L["ast_max"] / 40) + 0.05 * np.log(L["alt_max"] / 30)
          + 0.20 * np.log(L["ldh_max"] / 250)
          - 0.12 * (L["calcium_min"] - 8.6)
          + 0.03 * (L["aniongap_max"] - 13)
          + 0.05 * np.log(L["lipase_max"] / 30))
    return lg


# ---------------------------------------------------------------- test ordering
def sample_ordering(rng_o, z, L):
    """Returns a boolean matrix (m, NLAB): True = measured in the window."""
    m = len(z["age"])
    meas = np.zeros((m, NLAB), dtype=bool)
    # clinician-perceived sickness: latent severity + visible shock + noise
    susp = z["sev"] + 0.6 * z["hypo"] + rng_o.normal(0, 0.5, m)
    any_labs = rng_o.random(m) >= 0.008  # labs all drawn before ICU arrival

    cbc = any_labs & (rng_o.random(m) < 0.985)
    bmp = any_labs & (rng_o.random(m) < np.where(cbc, 0.985, 0.5))
    for name, p_ind in (("wbc_max", 0.002), ("hematocrit_min", 0.002), ("platelets_min", 0.005)):
        meas[:, IDX[name]] = cbc & (rng_o.random(m) >= p_ind)
    for name, p_ind in (("bun_max", 0.003), ("creatinine_max", 0.002), ("glucose_max", 0.003),
                        ("sodium_min", 0.002), ("potassium_max", 0.010),
                        ("bicarbonate_min", 0.004)):
        meas[:, IDX[name]] = bmp & (rng_o.random(m) >= p_ind)
    meas[:, IDX["aniongap_max"]] = (meas[:, IDX["sodium_min"]] & meas[:, IDX["bicarbonate_min"]]
                                    & (rng_o.random(m) >= 0.005))  # needs chloride too
    p_ca = sigmoid(1.6 + 0.6 * susp + 1.5 * z["cabg"] + 0.5 * z["esrd"])
    meas[:, IDX["calcium_min"]] = bmp & (rng_o.random(m) < p_ca)

    p_inr = sigmoid(1.1 + 0.6 * susp + 3.0 * z["cabg"] + 2.0 * z["warfarin"]
                    + 1.0 * z["liverdz"] + 0.5 * z["stemi"])
    meas[:, IDX["inr_max"]] = any_labs & (rng_o.random(m) < p_inr)

    p_lft = sigmoid(-0.8 + 0.9 * susp + 0.8 * z["infect"] + 1.0 * z["liverdz"] + 0.5 * z["chf"]
                    + 0.4 * z["arrest"] - 0.5 * z["cabg"] + 0.25 * (z["age"] > 75))
    lft = any_labs & (rng_o.random(m) < p_lft)
    meas[:, IDX["ast_max"]] = lft & (rng_o.random(m) >= 0.005)
    meas[:, IDX["alt_max"]] = lft & (rng_o.random(m) >= 0.010)
    meas[:, IDX["bilirubin_max"]] = lft & (rng_o.random(m) >= 0.030)

    p_alb = np.where(lft, sigmoid(1.0 + 0.3 * susp), sigmoid(-2.6 + 0.4 * susp + 0.5 * z["ckd"]))
    meas[:, IDX["albumin_min"]] = any_labs & (rng_o.random(m) < p_alb)
    p_ldh = np.where(lft, sigmoid(-1.0 + 0.5 * susp + 0.8 * z["gibleed"]),
                     sigmoid(-3.0 + 0.4 * susp))
    meas[:, IDX["ldh_max"]] = any_labs & (rng_o.random(m) < p_ldh)
    p_lip = np.where(lft, sigmoid(-1.6 + 0.3 * susp + 2.0 * z["pancreat"]),
                     sigmoid(-3.3 + 0.3 * susp + 2.0 * z["pancreat"]))
    meas[:, IDX["lipase_max"]] = any_labs & (rng_o.random(m) < p_lip)

    p_lac = sigmoid(-1.2 + 1.0 * susp + 2.5 * z["vent"] + 2.5 * z["cabg"] + 1.0 * z["infect"])
    meas[:, IDX["lactate_max"]] = any_labs & (rng_o.random(m) < p_lac)
    return meas


# ---------------------------------------------------------------- driver
def build_cohort(n, rng, intercept=OUT_INTERCEPT):
    zs, ls = [], []
    kept = 0
    while kept < n:
        m = max(int((n - kept) * 2.2), 1000)
        z = sample_latents(rng, m)
        keep = select_30h(rng, z)
        z = {k: v[keep] for k, v in z.items()}
        L = sample_labs(rng, z)
        zs.append(z)
        ls.append(L)
        kept += int(keep.sum())
    z = {k: np.concatenate([d[k] for d in zs])[:n] for k in zs[0]}
    L = {k: np.concatenate([d[k] for d in ls])[:n] for k in ls[0]}
    p = sigmoid(outcome_logit(z, L, intercept) + rng.normal(0, 0.4, n))
    y = (rng.random(n) < p).astype(int)
    return z, L, y


def simulate(n):
    ss = np.random.SeedSequence(SEED)
    s_main, s_order = ss.spawn(2)
    rng = np.random.default_rng(s_main)
    rng_o = np.random.default_rng(s_order)  # separate stream for test ordering
    z, L, y = build_cohort(n, rng)
    meas = sample_ordering(rng_o, z, L)
    return z, L, y, meas


def fmt(v, d):
    s = f"{v:.{d}f}"
    return "0" if s in ("-0", "-0.0") else s


def write_csv(path, z, L, y, meas):
    n = len(y)
    cols = {"age": np.round(z["age"]), "male": z["male"], "outcome": y}
    cols.update(L)
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(",".join(COLUMNS) + "\n")
        for i in range(n):
            row = []
            for c in COLUMNS:
                if c in IDX and not meas[i, IDX[c]]:
                    row.append("")
                else:
                    row.append(fmt(float(cols[c][i]), DECIMALS[c]))
            f.write(",".join(row) + "\n")


def calibrate(target=0.125, n=100000):
    """Find the outcome intercept giving the target rate; run once, result hardcoded."""
    rng = np.random.default_rng(np.random.SeedSequence(SEED + 99))
    z, L, _ = build_cohort(n, rng)
    noise = rng.normal(0, 0.4, n)
    lo, hi = -10.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if sigmoid(outcome_logit(z, L, mid) + noise).mean() > target:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def main(argv):
    if len(argv) == 2 and argv[1] == "--calibrate":
        print(f"{calibrate():.3f}")
        return 0
    if len(argv) != 3:
        print("usage: python simulador.py N saida.csv", file=sys.stderr)
        return 2
    n = int(argv[1])
    z, L, y, meas = simulate(n)
    write_csv(argv[2], z, L, y, meas)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
