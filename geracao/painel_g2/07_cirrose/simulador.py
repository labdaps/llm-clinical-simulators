"""Knowledge-only simulator: ICU patients with cirrhosis (still in ICU at 30 h).

Usage: python simulador.py N saida.csv

Generative structure (all parameters come from clinical knowledge, no data):
  1. Latents: etiology (alcohol vs non-alcohol), age/sex, admission reason
     (variceal/GI bleed, infection/sepsis incl. SBP, hepatic encephalopathy /
     decompensation, AKI/hepatorenal, alcoholic hepatitis, other), diabetes,
     continuous severity axes: liver failure (L), kidney dysfunction (R),
     circulatory failure / shock (S), plus rare events (ischemic hepatitis,
     pancreatitis, hemolysis) and a frailty term.
  2. Labs conditional on latents (log-normal / bounded normal, shared latents
     induce correlations; anion gap, bicarbonate and calcium derived partly from
     other labs).
  3. Outcome (in-hospital death) = Bernoulli(logistic(MELD-Na from labs,
     lactate, shock, kidney, age, admission reason, frailty)).
  4. Test-ordering model on a separate random stream: panels (CBC, BMP, hepatic
     panel, coagulation) missing together; lactate, LDH, lipase on suspicion,
     driven by a noisy clinician perception of the latent state.
"""
import sys
import csv
import numpy as np

SEED_MAIN = 20261016
SEED_ORDER = 7070707

COLUMNS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
           "creatinine_max", "glucose_max", "calcium_min", "sodium_min",
           "potassium_max", "bicarbonate_min", "aniongap_max", "lactate_max",
           "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max",
           "inr_max", "lipase_max", "outcome"]

# admission reasons
BLEED, INFECT, HE, AKI, AH, OTHER = range(6)
P_REASON_ALC = np.array([0.24, 0.23, 0.17, 0.08, 0.15, 0.13])
P_REASON_NON = np.array([0.24, 0.28, 0.22, 0.10, 0.00, 0.16])

# intercept of the outcome model, calibrated once offline (target ~35% death)
B0 = -1.30


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n):
    rng = np.random.Generator(np.random.PCG64(SEED_MAIN))
    z = lambda: rng.standard_normal(n)

    # ---------------- 1. latent factors ----------------
    alcohol = rng.random(n) < 0.60
    age = np.where(alcohol, 54 + 10 * z(), 62 + 11 * z())
    age = np.clip(np.round(age), 18, 95)
    male = (rng.random(n) < np.where(alcohol, 0.72, 0.55)).astype(int)

    u = rng.random(n)
    cum_a, cum_n = np.cumsum(P_REASON_ALC), np.cumsum(P_REASON_NON)
    reason = np.where(alcohol, np.searchsorted(cum_a, u), np.searchsorted(cum_n, u))
    reason = np.minimum(reason, OTHER)
    rb = {k: (reason == k) for k in range(6)}

    diabetes = rng.random(n) < np.where(alcohol, 0.22, 0.50)

    # liver failure axis (MELD-like): shifted by admission reason
    shiftL = (np.select([rb[AH], rb[AKI], rb[HE], rb[INFECT], rb[BLEED], rb[OTHER]],
                        [0.9, 0.5, 0.35, 0.2, -0.25, -0.45]))
    L = shiftL + z()
    # kidney axis, correlated with liver failure (HRS physiology)
    R = (0.35 * L + np.select([rb[AKI], rb[INFECT], rb[AH], rb[BLEED], rb[HE], rb[OTHER]],
                              [1.5, 0.45, 0.4, 0.15, 0.1, -0.2]) + 0.9 * z())
    # circulatory failure / shock axis
    S = (0.25 * L + 0.15 * R + np.select([rb[INFECT], rb[BLEED], rb[AH], rb[AKI], rb[HE], rb[OTHER]],
                                         [0.9, 0.55, 0.3, 0.1, -0.3, -0.1]) + 0.9 * z())
    ischemic_hep = rng.random(n) < expit(-4.2 + 0.9 * S)      # shock liver
    pancreatitis = rng.random(n) < np.where(alcohol, 0.025, 0.008)
    hemolysis = rng.random(n) < 0.03 + 0.04 * rb[AH]
    frailty = 0.5 * z()

    # ---------------- 2. laboratory values ----------------
    bili = np.exp(np.log(2.6) + 0.85 * L + 0.55 * rb[AH] + 0.15 * S + 0.45 * z())
    bili = np.clip(bili, 0.2, 60)

    inr = 1.0 + np.exp(np.log(0.65) + 0.40 * L + 0.25 * rb[AH] + 0.10 * S + 0.30 * z())
    inr = np.clip(inr, 0.9, 12)

    albumin = 2.85 - 0.28 * L - 0.15 * rb[INFECT] - 0.1 * S + 0.45 * z()
    albumin = np.clip(albumin, 1.0, 4.8)

    plt_ = np.exp(np.log(85) - 0.22 * L + 0.45 * rb[AH] - 0.12 * rb[BLEED]
                  - 0.10 * np.maximum(S, 0) + 0.50 * z())
    plt_ = np.clip(plt_, 5, 650)

    hct = (29.5 - 6.0 * rb[BLEED] - 1.0 * L - 0.6 * np.maximum(R, 0) + 1.5 * rb[AH]
           - 0.6 * np.maximum(S, 0) + 4.2 * z())
    hct = np.clip(hct, 10, 55)

    wbc = np.exp(np.log(8.5) + 0.45 * rb[INFECT] + 0.65 * rb[AH] + 0.15 * S
                 + 0.05 * L + 0.12 * rb[BLEED] + 0.45 * z())
    wbc = np.clip(wbc, 0.3, 80)

    cr = np.exp(np.log(1.05) + 0.48 * R - 0.15 * (1 - male) + 0.28 * z())
    cr = np.clip(cr, 0.2, 15)

    bun = np.exp(np.log(24) + 0.50 * R + 0.45 * rb[BLEED] + 0.25 * z())
    bun = np.clip(bun, 2, 250)

    sodium = (134.5 - 2.4 * L - 0.8 * R + 4.0 * z())
    sodium = np.clip(np.round(sodium), 108, 162)

    potassium = 4.3 + 0.35 * R + 0.15 * np.maximum(S, 0) + 0.5 * z()
    potassium = np.clip(np.round(potassium, 1), 2.4, 8.5)

    lactate = np.exp(np.log(2.1) + 0.45 * S + 0.15 * L + 0.9 * ischemic_hep + 0.38 * z())
    lactate = np.clip(lactate, 0.3, 25)

    bicarb = (23.5 - 1.0 * (lactate - 1.5) - 1.1 * np.maximum(R, 0) - 0.4 * np.maximum(S, 0)
              + 3.0 * z())
    bicarb = np.clip(np.round(bicarb), 4, 40)

    # lactate and uremic anions raise the gap; hypoalbuminemia lowers it
    aniongap = (12.5 + 0.9 * (lactate - 1.0) + 3.0 * np.maximum(np.log(cr / 1.2), 0)
                - 1.6 * (3.0 - albumin) + 2.4 * z())
    aniongap = np.clip(np.round(aniongap), 3, 45)

    calcium = (7.6 + 0.55 * (albumin - 2.8) - 0.20 * np.maximum(S, 0) - 0.35 * rb[BLEED]
               - 0.1 * np.maximum(R, 0) + 0.55 * z())
    calcium = np.clip(np.round(calcium, 1), 4.0, 12.5)

    glucose = np.exp(np.log(135) + 0.35 * diabetes + 0.08 * S + 0.08 * rb[INFECT] + 0.30 * z())
    glucose = np.clip(np.round(glucose), 40, 1200)

    ast = np.exp(np.log(65) + 0.75 * rb[AH] + 0.15 * L + 0.12 * S + 0.65 * z()
                 + ischemic_hep * (2.6 + 0.5 * z()))
    ratio = np.exp(np.where(alcohol, np.log(2.1), np.log(1.3)) - 0.6 * ischemic_hep + 0.30 * z())
    alt = ast / ratio
    ast = np.clip(np.round(ast), 8, 20000)
    alt = np.clip(np.round(alt), 4, 12000)

    ldh = np.exp(np.log(260) + 0.30 * np.log(ast / 65) + 0.10 * S + 0.9 * hemolysis + 0.30 * z())
    ldh = np.clip(np.round(ldh), 80, 15000)

    lipase = np.exp(np.log(45) + 0.25 * np.maximum(R, 0) + pancreatitis * (2.4 + 0.6 * z())
                    + 0.70 * z())
    lipase = np.clip(np.round(lipase), 3, 10000)

    # ---------------- 3. outcome ----------------
    cr_m = np.clip(cr, 1.0, 4.0)
    bili_m = np.maximum(bili, 1.0)
    inr_m = np.maximum(inr, 1.0)
    meld = 3.78 * np.log(bili_m) + 11.2 * np.log(inr_m) + 9.57 * np.log(cr_m) + 6.43
    na_m = np.clip(sodium, 125, 137)
    meldna = meld + 1.32 * (137 - na_m) - 0.033 * meld * (137 - na_m)
    lp = (B0 + 0.095 * (meldna - 22) + 0.55 * np.log(lactate / 2.0) + 0.35 * S
          + 0.20 * np.maximum(R, 0) + 0.025 * (age - 57) - 0.25 * (albumin - 2.8)
          + 0.25 * np.log(wbc / 9.0) - 0.15 * np.log(plt_ / 85)
          + np.select([rb[BLEED], rb[INFECT], rb[HE], rb[AKI], rb[AH], rb[OTHER]],
                      [-0.35, 0.25, -0.10, 0.20, 0.30, -0.30])
          + frailty)
    outcome = (rng.random(n) < expit(lp)).astype(int)

    labs = {"wbc_max": np.round(wbc, 1), "hematocrit_min": np.round(hct, 1),
            "platelets_min": np.round(plt_), "bun_max": np.round(bun),
            "creatinine_max": np.round(cr, 2), "glucose_max": glucose,
            "calcium_min": calcium, "sodium_min": sodium, "potassium_max": potassium,
            "bicarbonate_min": bicarb, "aniongap_max": aniongap,
            "lactate_max": np.round(lactate, 1), "ast_max": ast, "alt_max": alt,
            "bilirubin_max": np.round(bili, 1), "albumin_min": np.round(albumin, 1),
            "ldh_max": ldh, "inr_max": np.round(inr, 2), "lipase_max": lipase}

    # ---------------- 4. test-ordering model (separate stream) ----------------
    ro = np.random.Generator(np.random.PCG64(SEED_ORDER))
    oz = lambda: ro.standard_normal(n)
    # clinician's noisy perception of how sick the patient is
    sick = 0.5 * S + 0.35 * L + 0.25 * R + 0.5 * oz()
    style = 0.5 * oz()                     # unit/attending ordering intensity
    meas = {}

    def b(p):
        return ro.random(n) < p

    # CBC: hematocrit, WBC, platelets drawn together
    cbc = b(0.985)
    meas["hematocrit_min"] = cbc
    meas["wbc_max"] = cbc & b(0.995)
    meas["platelets_min"] = cbc & b(0.993)
    # BMP: Na, K, BUN, Cr, glucose, bicarbonate together; anion gap needs Cl too
    bmp = b(0.985)
    for c in ["sodium_min", "potassium_max", "bun_max", "creatinine_max", "glucose_max",
              "bicarbonate_min"]:
        meas[c] = bmp & b(0.996)
    meas["aniongap_max"] = meas["sodium_min"] & meas["bicarbonate_min"] & b(0.985)
    meas["calcium_min"] = bmp & b(expit(2.0 + 0.4 * sick + style))
    # Hepatic panel: routine in cirrhosis, more so when jaundice/AH/HE is suspected
    hep = b(expit(1.7 + 0.5 * sick + 0.8 * rb[AH] + 0.4 * rb[HE] + style))
    for c in ["ast_max", "alt_max", "bilirubin_max"]:
        meas[c] = hep & b(0.99)
    meas["albumin_min"] = (hep & b(0.93)) | (~hep & b(0.15))
    # Coagulation: routine in cirrhosis, near-universal in bleeding
    meas["inr_max"] = b(expit(1.9 + 0.5 * sick + 1.5 * rb[BLEED] + 0.5 * rb[AH] + style))
    # Lactate: ordered when shock / sepsis / bleeding is suspected
    meas["lactate_max"] = b(expit(0.2 + 0.9 * sick + 0.9 * rb[INFECT] + 0.5 * rb[BLEED]
                                  - 0.4 * rb[HE] + style))
    # LDH: ordered on suspicion of hemolysis, ischemic hepatitis, or sepsis work-up
    meas["ldh_max"] = b(expit(-1.4 + 0.35 * sick + 1.5 * ischemic_hep + 1.2 * hemolysis
                              + 0.4 * rb[AH] + 0.3 * rb[INFECT] + style))
    # Lipase: alcohol / abdominal pain / suspected pancreatitis
    meas["lipase_max"] = b(expit(-1.5 + 0.7 * alcohol + 0.6 * rb[AH] + 2.5 * pancreatitis
                                 + 0.2 * sick + 0.2 * rb[INFECT] + style))

    return age, male, labs, meas, outcome


def fmt(v):
    if float(v).is_integer():
        return str(int(v))
    return repr(float(v))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "sint.csv"
    age, male, labs, meas, outcome = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            row = [fmt(age[i]), str(int(male[i]))]
            for c in COLUMNS[2:-1]:
                row.append(fmt(labs[c][i]) if meas[c][i] else "")
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == "__main__":
    main()
