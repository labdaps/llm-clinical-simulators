"""Knowledge-only simulator: ICU patients with non-traumatic intracerebral
hemorrhage (ICH), still in the ICU 30 h after admission.

Usage: python simulador.py 20000 saida.csv

Structure: latent state (etiology subtype, comorbid state, neurological
severity, systemic severity, shock, ventilation) -> labs (worst value in the
first 24 h) -> in-hospital death -> test-ordering model (separate RNG stream).
No patient data were used; every number is a prior from clinical knowledge.
"""
import csv
import sys

import numpy as np

SEED_CLINICAL = 20240917
SEED_ORDERING = 97531

COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min",
        "potassium_max", "bicarbonate_min", "aniongap_max", "lactate_max",
        "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max",
        "inr_max", "lipase_max", "outcome"]

DECIMALS = {"wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
            "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1,
            "sodium_min": 0, "potassium_max": 1, "bicarbonate_min": 0,
            "aniongap_max": 0, "lactate_max": 1, "ast_max": 0, "alt_max": 0,
            "bilirubin_max": 1, "albumin_min": 1, "ldh_max": 0, "inr_max": 1,
            "lipase_max": 0}

# etiology subtypes
HTN, CAA, ANTICOAG, COAG, VASC, OTHER = range(6)
SUB_P = [0.42, 0.18, 0.14, 0.05, 0.09, 0.12]
AGE_MU = np.array([64.0, 77.0, 76.0, 58.0, 48.0, 66.0])
AGE_SD = np.array([13.0, 8.0, 10.0, 13.0, 15.0, 14.0])
MALE_P = np.array([0.57, 0.48, 0.55, 0.64, 0.50, 0.55])
NEURO_SHIFT = np.array([0.0, -0.10, 0.35, 0.30, -0.25, 0.05])


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n):
    rng = np.random.default_rng(SEED_CLINICAL)
    N = lambda sd=1.0: rng.normal(0.0, sd, n)
    B = lambda p: (rng.random(n) < p).astype(float)

    # ---------------- 1. latent state ----------------
    sub = rng.choice(6, size=n, p=SUB_P)
    age = np.clip(AGE_MU[sub] + AGE_SD[sub] * N(), 18, 95)
    male = B(MALE_P[sub])
    a = age - 65.0

    is_coag = (sub == COAG).astype(float)
    liver = B(np.where(sub == COAG, 0.55, 0.035))            # cirrhosis
    heme = is_coag * (1 - liver) * B(0.75)                   # leukemia / marrow failure / ITP
    alcohol = B(np.clip(0.07 + 0.05 * male + 0.45 * liver, 0, 1))
    malig = np.maximum(B(np.where(sub == OTHER, 0.35, 0.05)), heme)
    diabetes = B(expit(-1.25 + 0.012 * a + 0.3 * (sub == HTN)))
    ckd = B(expit(-2.3 + 0.035 * a + 0.5 * (sub == HTN) + 0.5 * diabetes))
    esrd = ckd * B(0.16)
    warfarin = (sub == ANTICOAG) * B(0.70) + (sub != ANTICOAG) * B(0.03)
    warfarin = np.minimum(warfarin, 1.0)
    other_ac = (sub == ANTICOAG) * (1 - warfarin)            # DOAC / heparin

    # neurological severity: hematoma volume, IVH, low GCS, infratentorial
    neuro = NEURO_SHIFT[sub] + 0.012 * a + N(0.92)
    # systemic severity: aspiration, sepsis, organ dysfunction
    sysv = (0.40 * neuro + 0.45 * liver + 0.40 * esrd + 0.30 * malig
            + 0.30 * heme + 0.008 * a + N(0.85))
    shock = B(expit(-3.6 + 1.15 * sysv))
    vent = B(expit(-0.7 + 1.5 * neuro + 0.5 * sysv))
    infection = B(expit(-2.0 + 0.6 * sysv + 0.6 * vent))
    hypertonic = B(expit(-1.6 + 1.3 * neuro))                # osmotherapy
    aki = np.maximum(0.0, 0.22 * sysv + 0.55 * shock + N(0.25))

    # ---------------- 2. labs ----------------
    # hematology
    wbc = 10.3 * np.exp(0.11 * neuro + 0.12 * sysv + 0.25 * infection
                        + 0.10 * shock + N(0.30))
    hm = heme * rng.random(n)
    wbc = np.where(hm > 0.6, wbc * np.exp(1.2 + N(0.8)), wbc)      # blasts
    wbc = np.where((hm > 0) & (hm <= 0.35), wbc * 0.25, wbc)       # aplasia
    wbc = np.clip(wbc, 0.2, 250)

    hct = (36.0 + 1.8 * male - 0.04 * a - 3.0 * ckd - 2.0 * esrd - 4.0 * liver
           - 2.5 * malig - 5.0 * heme - 1.3 * sysv - 1.5 * shock + N(4.4))
    hct = np.clip(hct, 12, 56)

    plt = 208 * np.exp(-0.65 * liver - 1.6 * heme * B(0.8) - 0.10 * sysv
                       - 0.25 * shock - 0.003 * a + N(0.32))
    plt = np.clip(plt, 4, 900)

    # renal
    lcr = (np.log(0.80 + 0.14 * male) + 0.65 * ckd + 1.45 * esrd + aki
           + 0.003 * a + N(0.20))
    creat = np.clip(np.exp(lcr), 0.3, 15)
    bun = 16.0 * np.exp(0.85 * (lcr - np.log(0.87)) - 0.35 * esrd + 0.007 * a
                        + 0.08 * sysv + 0.15 * liver * shock + N(0.27))
    bun = np.clip(bun, 3, 180)
    renal = np.clip(lcr - np.log(0.9), 0, None)

    # glucose: stress hyperglycemia tracks neurological severity
    glu = 132 * np.exp(0.38 * diabetes + 0.13 * neuro + 0.07 * sysv
                       + N(0.22) + diabetes * N(0.22))
    glu = np.clip(glu, 55, 900)

    # albumin first (drives calcium and anion gap)
    alb = (3.75 - 0.012 * a - 0.65 * liver - 0.35 * malig - 0.28 * sysv
           - 0.25 * shock - 0.15 * ckd + N(0.42))
    alb = np.clip(alb, 1.2, 5.2)

    lact = 1.45 * np.exp(0.22 * sysv + 0.75 * shock + 0.10 * neuro
                         + 0.30 * liver + 0.10 * (glu > 200) + N(0.38))
    lact = np.clip(lact, 0.4, 25)

    bic = (24.0 - 1.1 * sysv - 2.0 * shock - 2.2 * renal - 0.6 * vent
           - 0.9 * (lact - 1.5).clip(0, 12) + N(2.5))
    bic = np.clip(bic, 5, 40)

    ag = (13.0 + 0.8 * (lact - 1.5).clip(-1, 15) + 2.2 * renal + 1.5 * esrd
          + 0.9 * (alb - 3.6) - 0.22 * (bic - 24.0) + 0.004 * (glu - 130)
          + N(2.0))
    ag = np.clip(ag, 4, 40)

    sod = (139.3 + 0.5 * neuro + 2.5 * hypertonic - 1.6 * liver - 0.5 * sysv
           - 0.012 * (glu - 130) + N(3.2))
    hypo = B(0.035 + 0.02 * (age > 75))                      # thiazide / SIADH tail
    sod = np.clip(sod - hypo * rng.gamma(2.0, 3.0, n), 108, 168)

    pot = (4.15 - 0.10 * neuro + 0.55 * renal + 0.5 * esrd + 0.12 * sysv
           + 0.25 * shock - 0.03 * (bic - 24.0) + np.abs(N(0.30)) + N(0.33))
    pot = np.clip(pot, 2.4, 8.5)

    cal = (8.65 + 0.55 * (alb - 3.6) - 0.15 * sysv - 0.30 * shock - 0.20 * ckd
           - 0.25 * esrd + 0.5 * malig * B(0.12) + N(0.50))
    cal = np.clip(cal, 4.8, 13.5)

    # liver panel: shared hepatocellular factor, ischemic hepatitis tail
    hep = N(1.0)
    shockliver = shock * B(0.22)
    lt = 0.45 * liver + 0.15 * sysv + 0.35 * shock + 2.6 * shockliver * rng.random(n)
    ast = 27 * np.exp(lt + 0.45 * alcohol + 0.38 * hep + N(0.28))
    alt = 21 * np.exp(0.8 * lt + 0.10 * alcohol - 0.006 * a + 0.38 * hep + N(0.30))
    ast = np.clip(ast, 6, 12000)
    alt = np.clip(alt, 4, 9000)
    bili = 0.52 * np.exp(1.05 * liver + 0.15 * sysv + 0.30 * shock
                         + 0.5 * shockliver + 0.12 * hep + 0.08 * male + N(0.42))
    bili = np.clip(bili, 0.1, 40)

    ldh = 235 * np.exp(0.15 * sysv + 0.35 * shock + 1.0 * shockliver + 0.55 * heme
                       + 0.30 * malig + 0.10 * hep + N(0.30))
    ldh = np.clip(ldh, 90, 9000)

    # INR: worst value in the ICU window, after partial reversal in the ED
    linr = (np.log(1.10) + N(0.09) + 0.30 * liver + 0.05 * sysv.clip(0, None)
            + 0.20 * shock + 0.35 * shockliver + 0.12 * other_ac
            + warfarin * (0.50 + np.abs(N(0.40))))
    inr = np.clip(np.exp(linr), 0.8, 12)

    lip = 31 * np.exp(0.30 * ckd + 0.25 * alcohol + 0.10 * sysv + N(0.55))
    lip = np.where(B(0.012 + 0.03 * alcohol) > 0, lip * np.exp(1.5 + np.abs(N(0.9))), lip)
    lip = np.clip(lip, 5, 5000)

    # ---------------- 3. outcome ----------------
    lp = (-2.30
          + 0.034 * (age - 68) + 0.25 * (age >= 80)
          + 1.30 * neuro + 0.50 * sysv + 0.70 * shock + 0.35 * vent
          + 0.35 * malig + 0.40 * liver + 0.30 * heme + 0.25 * esrd
          + 0.55 * np.log(inr / 1.1) + 0.30 * np.log(glu / 132)
          + 0.20 * np.log(creat / 0.9) + 0.25 * np.log(lact / 1.45)
          - 0.20 * (alb - 3.6) - 0.15 * np.log(plt / 208)
          - 0.20 * (sub == VASC))
    outcome = (rng.random(n) < expit(lp)).astype(int)

    labs = {"wbc_max": wbc, "hematocrit_min": hct, "platelets_min": plt,
            "bun_max": bun, "creatinine_max": creat, "glucose_max": glu,
            "calcium_min": cal, "sodium_min": sod, "potassium_max": pot,
            "bicarbonate_min": bic, "aniongap_max": ag, "lactate_max": lact,
            "ast_max": ast, "alt_max": alt, "bilirubin_max": bili,
            "albumin_min": alb, "ldh_max": ldh, "inr_max": inr,
            "lipase_max": lip}

    # ---------------- 4. test ordering (separate stream) ----------------
    ro = np.random.default_rng(SEED_ORDERING)
    U = lambda: ro.random(n)
    # clinician's perceived acuity -> intensity of work-up
    w = 0.55 * sysv + 0.30 * neuro + ro.normal(0, 0.9, n)

    cbc = U() < 0.996                       # routine, drawn together
    bmp = U() < 0.994                       # routine chem-7, drawn together
    chem_ext = bmp & (U() < expit(2.5 + 0.6 * w + 0.5 * ckd))      # Ca/Mg/Phos add-on
    coag = U() < expit(2.6 + 1.5 * warfarin + 0.8 * other_ac + 0.8 * liver + 0.35 * w)
    lft = U() < expit(-0.75 + 0.75 * w + 1.6 * liver + 0.9 * shock
                      + 0.5 * alcohol + 0.4 * malig + 0.4 * heme)
    alb_m = np.where(lft, U() < 0.72, U() < expit(-3.0 + 0.5 * w + 0.5 * malig))
    lac_m = U() < expit(-1.25 + 0.85 * w + 0.9 * vent + 1.6 * shock + 0.4 * infection)
    ldh_m = U() < expit(-3.0 + 0.45 * w + 2.0 * heme + 0.9 * malig + 0.7 * lft)
    lip_m = U() < expit(-3.6 + 0.35 * w + 1.7 * lft + 0.5 * alcohol)

    measured = {
        "wbc_max": cbc, "hematocrit_min": cbc | (U() < 0.5),   # Hct also from serial H/H, gases
        "platelets_min": cbc,
        "bun_max": bmp, "creatinine_max": bmp,
        "glucose_max": bmp, "sodium_min": bmp, "potassium_max": bmp,
        "bicarbonate_min": bmp, "aniongap_max": bmp & (U() < 0.997),
        "calcium_min": chem_ext,
        "lactate_max": lac_m,
        "ast_max": lft, "alt_max": lft, "bilirubin_max": lft & (U() < 0.97),
        "albumin_min": alb_m, "ldh_max": ldh_m, "inr_max": coag,
        "lipase_max": lip_m,
    }
    return age, male, labs, measured, outcome


def write_csv(path, n):
    age, male, labs, measured, outcome = simulate(n)
    txt = {}
    for c, v in labs.items():
        d = DECIMALS[c]
        s = np.char.mod("%." + str(d) + "f", np.round(v, d))
        txt[c] = np.where(measured[c], s, "")
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(COLS)
        for i in range(n):
            row = [str(int(round(age[i]))), str(int(male[i]))]
            row += [txt[c][i] for c in COLS[2:-1]]
            row.append(str(int(outcome[i])))
            wr.writerow(row)


if __name__ == "__main__":
    n_rows = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    write_csv(out, n_rows)
