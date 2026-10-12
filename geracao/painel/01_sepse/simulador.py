"""Knowledge-only synthetic simulator: adult ICU admissions with principal diagnosis of sepsis.

Usage: python simulador.py N saida.csv

Structure (all parameters chosen from clinical knowledge, no patient data used):
  1. latents  : demographics, comorbid state, infection source, global severity, shock,
                organ-dysfunction axes (hypoperfusion, renal, hepatic, coagulation)
  2. labs     : conditional on latents, log-normal / bounded, correlated through shared latents
  3. outcome  : in-hospital death, logistic in latents + labs + unobserved frailty
  4. ordering : which tests were drawn in the window (separate random stream)
"""
import sys
import numpy as np

SEED_CLINICAL = 20261011
SEED_ORDERING = 77012345
INTERCEPT = -2.66  # calibrated once on a large run to give ~22% in-hospital mortality

COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
        "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
        "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]
DECIMALS = {"wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
            "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1, "sodium_min": 0,
            "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0, "lactate_max": 1,
            "ast_max": 0, "alt_max": 0, "bilirubin_max": 1, "albumin_min": 1, "ldh_max": 0,
            "inr_max": 1, "lipase_max": 0}


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def relu(x):
    return np.maximum(x, 0.0)


def simulate(n):
    r = np.random.default_rng(SEED_CLINICAL)
    N = lambda sd=1.0: r.normal(0.0, sd, n)
    B = lambda p: (r.random(n) < p).astype(float)

    # ---------------- 1. latents ----------------
    # age: mostly elderly, with a younger tail (IVDU, immunosuppressed, cirrhosis)
    young = r.random(n) < 0.14
    age = np.where(young, r.normal(42, 11, n), r.normal(69, 13, n))
    age = np.clip(np.abs(age - 18) + 18, 18, 95)
    age = np.round(age)
    az = (age - 65) / 15.0
    male = B(0.56)

    cirr = B(sig(-2.45 + 0.35 * male - 0.25 * az))            # ~8-9%
    alcohol = np.where(cirr == 1, B(0.55), B(0.05 + 0.03 * male))
    ckd = B(sig(-1.75 + 0.45 * az))                           # ~16%
    esrd = B(0.055) * 1.0
    ckd = np.where(esrd == 1, 1.0, ckd)
    diab = B(sig(-0.8 + 0.15 * az + 0.5 * ckd))               # ~33%
    chf = B(sig(-1.6 + 0.6 * az + 0.5 * ckd))
    heme = B(0.06)                                            # haematological malignancy
    solid = np.where(heme == 1, 0.0, B(sig(-1.75 + 0.3 * az)))  # solid tumour ~15%
    metast = solid * B(0.45)
    neutropenic = heme * B(0.40) + (1 - heme) * solid * B(0.06)
    warfarin = B(sig(-3.0 + 0.8 * az + 0.6 * chf)) * (1 - cirr)  # anticoagulated

    # infection source: 0 lung, 1 urinary, 2 abdominal/biliary, 3 skin-soft tissue,
    # 4 bloodstream/line/endocarditis, 5 unknown/other
    w = np.stack([
        0.36 + 0.05 * az + 0.06 * heme,
        0.20 + 0.07 * (1 - male) + 0.05 * relu(az),
        0.17 + 0.12 * cirr + 0.04 * solid,
        0.07 + 0.03 * diab,
        0.09 + 0.10 * esrd + 0.05 * heme,
        0.09 + 0.0 * az,
    ], axis=1)
    w = np.clip(w, 0.01, None)
    w /= w.sum(1, keepdims=True)
    src = (r.random(n)[:, None] > np.cumsum(w, 1)).sum(1)
    lung, uri, abd, sst, bsi, unk = [(src == k).astype(float) for k in range(6)]
    biliary = abd * B(0.35)
    pancreatitis = abd * B(0.10)

    # global acute severity and shock
    S = (N() + 0.15 * az + 0.35 * cirr + 0.20 * heme + 0.15 * metast
         - 0.35 * uri + 0.15 * abd + 0.10 * lung + 0.10 * unk)
    shock = B(sig(-0.7 + 1.3 * S))                           # vasopressor-dependent, ~38%

    # organ-dysfunction axes (share S, plus own variance)
    H = 0.75 * S + 0.65 * N() + 0.45 * shock + 0.25 * cirr           # hypoperfusion
    R = 0.60 * S + 0.80 * N() + 0.30 * shock + 0.25 * ckd + 0.15 * az  # acute kidney injury
    L = 0.45 * S + 0.80 * N() + 0.80 * cirr + 0.70 * biliary + 0.2 * shock  # hepatic/cholestatic
    C = 0.60 * S + 0.70 * N() + 0.30 * shock + 0.30 * bsi            # consumptive coagulopathy
    frailty = N(0.55)                                        # unobserved (functional status etc.)

    # ---------------- 2. labs ----------------
    lab = {}

    # albumin (negative acute-phase, nutrition, liver synthesis)
    alb = (2.95 - 0.28 * S - 0.40 * cirr - 0.15 * (solid + heme) - 0.10 * az
           - 0.12 * frailty + 0.10 * uri + N(0.48))
    alb = np.clip(alb, 1.0, 5.0)
    lab["albumin_min"] = alb

    # lactate
    lact = np.exp(np.log(1.75) + 0.50 * H + 0.20 * relu(L) * 0.5 + N(0.30))
    lact = np.clip(lact, 0.4, 28.0)
    lab["lactate_max"] = lact

    # creatinine: baseline x CKD x AKI
    base = np.exp(np.log(np.where(male == 1, 0.95, 0.75)) + N(0.15))
    chronic = np.where(esrd == 1, np.exp(r.normal(1.85, 0.35, n)),
                       np.where(ckd == 1, np.exp(r.normal(0.65, 0.30, n)), 1.0))
    aki = np.where(esrd == 1, 0.0, 0.55 * relu(R + 0.25) ** 1.15)
    cr = np.clip(base * chronic * np.exp(aki), 0.2, 18.0)
    lab["creatinine_max"] = cr
    renal = np.log(cr / base)                                 # total renal impairment

    bun = np.exp(np.log(18.0) + 0.80 * np.where(esrd == 1, 0.55 * renal, renal)
                 + 0.12 * az + 0.15 * relu(S) + N(0.33))
    lab["bun_max"] = np.clip(bun, 2.0, 220.0)

    # bicarbonate, anion gap, potassium
    hypercap = lung * B(0.18)                                # chronic CO2 retention
    hco3 = (24.0 - 1.9 * np.log(lact / 1.5).clip(-0.3, None) * 1.6 - 1.7 * renal
            - 0.8 * S + 5.0 * hypercap + N(3.2))
    hco3 = np.clip(hco3, 4.0, 48.0)
    lab["bicarbonate_min"] = hco3
    ag = (12.5 + 0.85 * relu(lact - 1.5) + 2.2 * renal + 2.3 * (alb - 3.0)
          + 0.5 * S + N(2.4))
    ketosis = diab * B(0.03)
    ag = ag + ketosis * r.gamma(3.0, 3.0, n)
    lab["aniongap_max"] = np.clip(ag, 4.0, 50.0)
    k = 4.35 + 0.33 * renal + 0.035 * (24 - hco3) + 0.25 * esrd + 0.2 * ketosis + N(0.55)
    k = k + B(0.03) * r.gamma(2.0, 0.5, n)                   # haemolysed / true spikes
    lab["potassium_max"] = np.clip(k, 2.4, 9.5)

    # sodium (min)
    na = (137.5 - 3.0 * cirr - 1.2 * chf - 1.0 * lung - 0.5 * relu(S) + N(4.3))
    dehydr = B(sig(-3.0 + 0.7 * az + 0.5 * uri))             # hypernatraemic, elderly
    na = na + dehydr * r.gamma(2.5, 3.0, n)
    lab["sodium_min"] = np.clip(na, 105.0, 172.0)

    # glucose (max): stress hyperglycaemia + diabetes
    glu = np.exp(np.log(np.where(diab == 1, 215.0, 142.0)) + 0.06 * S
                 + r.normal(0, np.where(diab == 1, 0.40, 0.27), n))
    glu = glu * np.where(ketosis == 1, np.exp(r.normal(0.8, 0.3, n)), 1.0)
    lab["glucose_max"] = np.clip(glu, 45.0, 1300.0)

    # calcium (total, min): tracks albumin, falls with severity and renal failure
    ca = 8.05 + 0.75 * (alb - 2.95) - 0.22 * S - 0.12 * renal - 0.5 * pancreatitis + N(0.55)
    ca = ca + metast * B(0.06) * r.gamma(2.0, 1.2, n)        # hypercalcaemia of malignancy
    lab["calcium_min"] = np.clip(ca, 4.5, 14.5)

    # haematology
    wbc = np.exp(np.log(13.5) + 0.10 * S + 0.12 * abd + N(0.50))
    wbc = np.where(neutropenic == 1, np.exp(r.normal(np.log(1.0), 0.9, n)), wbc)
    blast = heme * (1 - neutropenic) * B(0.12)
    wbc = np.where(blast == 1, np.exp(r.normal(np.log(60.0), 0.6, n)), wbc)
    lab["wbc_max"] = np.clip(wbc, 0.1, 250.0)

    hct = (30.5 + 2.0 * male - 2.5 * ckd - 1.5 * esrd - 3.5 * heme - 2.0 * solid
           - 2.0 * cirr - 1.0 * S - 0.6 * frailty + N(5.0))
    lab["hematocrit_min"] = np.clip(hct, 12.0, 56.0)

    plt_ = np.exp(np.log(195.0) - 0.30 * relu(C + 0.3) - 0.65 * cirr - 0.9 * neutropenic
                  - 0.4 * heme * (1 - neutropenic) + 0.10 * (lung + sst) + N(0.48))
    lab["platelets_min"] = np.clip(plt_, 3.0, 1100.0)

    inr = np.exp(np.log(1.22) + 0.13 * relu(C + 0.5) + 0.30 * cirr + 0.10 * relu(L)
                 - 0.10 * (alb - 2.95) + N(0.13))
    inr = inr * np.where(warfarin == 1, np.exp(r.normal(0.75, 0.40, n)), 1.0)
    lab["inr_max"] = np.clip(inr, 0.8, 16.0)

    # liver
    bili = np.exp(np.log(0.65) + 0.55 * L + 0.85 * cirr + 0.60 * biliary + N(0.60))
    lab["bilirubin_max"] = np.clip(bili, 0.1, 55.0)

    shockliver = B(sig(-4.6 + 1.1 * H + 0.8 * shock + 0.4 * chf))   # ischaemic hepatitis
    ast = np.exp(np.log(31.0) + 0.38 * relu(L + 0.5) + 0.25 * relu(H) + 0.35 * alcohol
                 + 0.30 * biliary + N(0.50))
    ast = ast * np.where(shockliver == 1, np.exp(r.normal(2.6, 0.9, n)), 1.0)
    ratio = np.exp(r.normal(-0.32, 0.42, n) - 0.40 * alcohol - 0.15 * cirr
                   + 0.25 * biliary - 0.10 * az)
    alt = ast * ratio
    lab["ast_max"] = np.clip(ast, 6.0, 25000.0)
    lab["alt_max"] = np.clip(alt, 4.0, 15000.0)

    ldh = np.exp(np.log(255.0) + 0.22 * S + 0.30 * np.log(lab["ast_max"] / 36.0)
                 + 0.55 * heme + 0.20 * metast + 0.12 * lung + N(0.33))
    lab["ldh_max"] = np.clip(ldh, 90.0, 20000.0)

    lip = np.exp(np.log(27.0) + 0.25 * renal + 0.15 * alcohol + N(0.65))
    lip = lip * np.where(pancreatitis == 1, np.exp(r.normal(3.0, 0.9, n)), 1.0)
    lab["lipase_max"] = np.clip(lip, 3.0, 12000.0)

    # ---------------- 3. outcome ----------------
    eta = (INTERCEPT
           + 0.50 * az
           + 0.55 * S + 0.45 * shock
           + 0.45 * np.log(lact / 1.75)
           + 0.30 * aki + 0.20 * esrd
           + 0.22 * np.log(lab["bilirubin_max"] / 0.65)
           + 0.35 * np.log(lab["inr_max"] / 1.22) * (1 - 0.6 * warfarin)
           - 0.25 * np.log(lab["platelets_min"] / 195.0)
           - 0.40 * (alb - 2.95)
           + 0.55 * cirr + 0.65 * metast + 0.20 * solid + 0.45 * heme + 0.20 * chf
           + 0.35 * shockliver
           - 0.45 * uri + 0.20 * lung + 0.15 * unk - 0.10 * sst
           + 0.05 * male
           + frailty)
    outcome = (r.random(n) < sig(eta)).astype(int)

    # ---------------- 4. test ordering (separate stream) ----------------
    o = np.random.default_rng(SEED_ORDERING)
    U = lambda: o.random(n)
    meas = {}
    # died or went comfort-care very early: fewer discretionary tests
    cbc = U() < 0.996
    chem = U() < 0.996
    for c in ("wbc_max", "hematocrit_min", "platelets_min"):
        meas[c] = cbc & (U() < 0.999)
    for c in ("bun_max", "creatinine_max", "glucose_max", "sodium_min", "potassium_max",
              "bicarbonate_min", "aniongap_max"):
        meas[c] = chem & (U() < 0.998)
    meas["aniongap_max"] &= meas["bicarbonate_min"] & meas["sodium_min"]   # derived value
    # Ca/Mg/Phos add-on: near-routine in ICU
    meas["calcium_min"] = chem & (U() < sig(2.3 + 0.4 * S + 0.6 * ckd))
    # lactate: sepsis bundle, more (and repeated) the sicker the patient
    meas["lactate_max"] = U() < sig(1.25 + 0.80 * S + 0.90 * shock + 0.3 * abd)
    # coagulation
    meas["inr_max"] = U() < sig(1.15 + 0.45 * S + 0.5 * shock + 1.5 * cirr + 2.5 * warfarin
                                + 0.4 * relu(C) + 0.4 * abd)
    # hepatic panel (AST/ALT/bilirubin drawn together)
    lft = U() < sig(0.35 + 0.45 * S + 0.4 * shock + 1.2 * abd + 1.6 * cirr
                    + 0.35 * relu(L) + 0.4 * alcohol + 0.3 * heme - 0.3 * uri)
    for c in ("ast_max", "alt_max", "bilirubin_max"):
        meas[c] = lft & (U() < 0.985)
    # albumin: usually rides with the hepatic panel, rarely alone
    meas["albumin_min"] = np.where(lft, U() < sig(0.75 + 0.3 * S + 0.6 * cirr),
                                   U() < 0.10)
    # LDH: on suspicion (haemolysis, lymphoma/TLS, PJP, ischaemia)
    meas["ldh_max"] = U() < sig(-2.35 + 1.9 * heme + 0.5 * solid + 0.35 * lung + 0.30 * S
                                + 0.7 * lft + 0.5 * shockliver + 0.4 * (plt_ < 60))
    # lipase: abdominal pain / suspected pancreatitis
    meas["lipase_max"] = U() < sig(-2.55 + 1.7 * abd + 2.5 * pancreatitis + 0.5 * alcohol
                                   + 0.7 * lft + 0.3 * unk + 0.1 * S)

    return age.astype(int), male.astype(int), lab, meas, outcome


def write_csv(path, n):
    age, male, lab, meas, outcome = simulate(n)
    cols = []
    for c in COLS:
        if c == "age":
            cols.append([str(v) for v in age])
        elif c == "male":
            cols.append([str(v) for v in male])
        elif c == "outcome":
            cols.append([str(v) for v in outcome])
        else:
            d = DECIMALS[c]
            vals = np.round(lab[c], d)
            m = meas[c]
            fmt = "%.{}f".format(d)
            cols.append([(fmt % v) if ok else "" for v, ok in zip(vals, m)])
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        f.write(",".join(COLS) + "\n")
        for row in zip(*cols):
            f.write(",".join(row) + "\n")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    write_csv(out, n)
