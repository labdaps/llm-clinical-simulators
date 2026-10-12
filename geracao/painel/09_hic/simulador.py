"""Knowledge-only simulator: adult ICU patients with non-traumatic intracerebral hemorrhage.

Usage: python simulador.py N saida.csv
Generative structure: latents -> labs -> outcome ; separate random stream -> test ordering.
No patient data were used; every number is a clinical prior.
"""
import sys
import csv
import numpy as np

SEED_CLINICAL = 90917
SEED_ORDERING = 90918

COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
        "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
        "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]

DECIMALS = {"wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
            "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1, "sodium_min": 0,
            "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0, "lactate_max": 1,
            "ast_max": 0, "alt_max": 0, "bilirubin_max": 1, "albumin_min": 1,
            "ldh_max": 0, "inr_max": 1, "lipase_max": 0}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n):
    rng = np.random.default_rng(SEED_CLINICAL)   # latents, labs, outcome
    rord = np.random.default_rng(SEED_ORDERING)  # test-ordering model only

    # ---------------- 1. LATENTS ----------------
    # Etiologic subtype: 0 hypertensive deep, 1 lobar/amyloid (older), 2 anticoagulant-
    # associated, 3 systemic coagulopathy (liver disease / hematologic), 4 structural or
    # other (AVM, tumour, sympathomimetic; younger)
    sub = rng.choice(5, size=n, p=[0.44, 0.22, 0.16, 0.06, 0.12])
    age_mu = np.array([64.0, 76.0, 77.0, 60.0, 50.0])[sub]
    age_sd = np.array([13.0, 9.0, 9.0, 13.0, 15.0])[sub]
    age = np.clip(np.rint(rng.normal(age_mu, age_sd)), 18, 97)
    male = (rng.random(n) < np.array([0.58, 0.48, 0.55, 0.62, 0.52])[sub]).astype(int)
    az = (age - 68.0) / 14.0

    # comorbid state
    diabetes = rng.random(n) < sigmoid(-1.25 + 0.15 * az + 0.25 * (sub == 0))
    ckd = rng.random(n) < sigmoid(-2.2 + 0.45 * az + 0.6 * diabetes + 0.4 * (sub == 0))
    esrd = ckd & (rng.random(n) < 0.18)
    liver = (sub == 3) & (rng.random(n) < 0.60)
    liver = liver | (rng.random(n) < 0.025)
    heme = (sub == 3) & ~liver & (rng.random(n) < 0.6)   # leukaemia, ITP, marrow failure
    warfarin = (sub == 2) & (rng.random(n) < 0.62)        # rest: DOAC / heparin, INR near normal
    frailty = rng.normal(0.35 * az + 0.5 * ckd + 0.7 * liver + 0.6 * heme, 1.0)

    # neurological severity (hematoma volume, IVH, coma, infratentorial): the dominant latent
    sev = rng.normal(0.0, 1.0, n) + 0.45 * (sub == 2) + 0.35 * (sub == 3) \
        - 0.25 * (sub == 4) + 0.10 * az
    # herniation / catastrophic bleed tail
    catastrophic = rng.random(n) < sigmoid(-3.3 + 1.3 * sev)
    sev = sev + 1.0 * catastrophic

    # systemic stress response (catecholamine surge), driven by severity
    stress = 0.65 * sev + rng.normal(0, 0.75, n)
    # early extracranial organ dysfunction
    infection = rng.random(n) < sigmoid(-2.4 + 0.55 * sev + 0.25 * frailty)   # aspiration
    shock = rng.random(n) < sigmoid(-4.0 + 0.7 * sev + 0.35 * frailty + 1.0 * infection
                                    + 0.8 * liver)
    aki = rng.random(n) < sigmoid(-2.9 + 0.3 * sev + 0.7 * ckd + 1.6 * shock + 0.3 * az
                                  + 0.7 * liver)
    hyperosm = rng.random(n) < sigmoid(-1.3 + 1.1 * sev)   # hypertonic saline / mannitol

    # ---------------- 2. LABS ----------------
    def ln(median, sd, shift=0.0):
        return median * np.exp(shift + rng.normal(0, sd, n))

    wbc = ln(9.6, 0.30, 0.13 * stress + 0.28 * infection + 0.15 * shock)
    wbc = np.where(heme, wbc * np.exp(rng.normal(-0.3, 1.0, n)), wbc)
    wbc = np.clip(wbc, 0.3, 120)

    hct = rng.normal(37.0 + 2.5 * male, 4.6, n) - 1.4 * np.clip(frailty, -2, 3) \
        - 3.5 * ckd - 2.5 * esrd - 4.5 * liver - 8.0 * heme - 2.5 * shock - 0.6 * az
    hct = np.clip(hct, 13, 55)

    plt = ln(215.0, 0.33, -0.05 * az - 0.75 * liver - 0.12 * shock + 0.06 * infection)
    plt = np.where(heme, plt * np.exp(rng.normal(-1.5, 0.8, n)), plt)
    plt = np.clip(plt, 4, 900)

    renal_noise = rng.normal(0, 1, n)
    gfr_shift = 0.16 * az + 0.75 * ckd + 0.9 * esrd + 0.6 * aki + 0.25 * shock
    creat = (0.78 + 0.17 * male) * np.exp(gfr_shift + 0.22 * renal_noise
                                         + rng.normal(0, 0.12, n))
    creat = np.clip(creat, 0.3, 14)
    bun = 15.5 * np.exp(0.9 * gfr_shift + 0.10 * az + 0.22 * renal_noise
                        + rng.normal(0, 0.28, n) + 0.05 * stress)
    bun = np.clip(bun, 3, 180)

    glucose = ln(132.0, 0.20, 0.13 * stress + 0.38 * diabetes + 0.10 * infection)
    glucose = np.clip(glucose, 60, 850)

    albumin = rng.normal(3.85, 0.42, n) - 0.20 * np.clip(frailty, -2, 3) - 0.6 * liver \
        - 0.3 * infection - 0.3 * shock - 0.12 * az - 0.10 * np.clip(sev, -2, 3)
    albumin = np.clip(albumin, 1.2, 5.2)

    calcium = rng.normal(8.75, 0.48, n) + 0.55 * (albumin - 3.7) - 0.12 * np.clip(sev, -2, 3) \
        - 0.3 * shock - 0.25 * ckd
    calcium = np.clip(calcium, 5.0, 12.0)

    sodium = rng.normal(138.2, 3.0, n) + 1.8 * hyperosm - 2.5 * liver \
        - 0.8 * np.clip(frailty, -2, 3) * (rng.random(n) < 0.4)
    # occasional marked hyponatraemia (thiazides, SIADH)
    sodium = sodium - (rng.random(n) < 0.04) * rng.gamma(2.0, 3.0, n)
    sodium = np.clip(sodium, 112, 165)

    lactate = ln(1.45, 0.38, 0.16 * stress + 0.75 * shock + 0.20 * infection + 0.35 * liver
                 + 0.25 * catastrophic)
    lactate = np.clip(lactate, 0.4, 22)

    potassium = rng.normal(4.15, 0.45, n) + 0.35 * ckd + 0.5 * esrd + 0.35 * aki \
        + 0.25 * shock + 0.10 * np.clip(sev, -2, 3)  # max over window
    potassium = np.clip(potassium, 2.6, 8.5)

    bicarb = rng.normal(23.6, 2.7, n) - 1.6 * ckd - 1.5 * aki - 0.9 * (lactate - 1.5).clip(0, 12) \
        - 0.5 * np.clip(sev, -2, 3)   # hyperventilation, saline load
    bicarb = np.clip(bicarb, 5, 40)

    aniongap = rng.normal(13.6, 2.4, n) + 0.8 * (lactate - 1.5).clip(0, 14) + 1.6 * ckd \
        + 2.5 * esrd + 1.5 * aki + 0.4 * stress - 1.2 * (3.8 - albumin).clip(0, 2)
    aniongap = np.clip(aniongap, 5, 40)

    hep_noise = rng.normal(0, 1, n)
    hep_shift = 0.75 * liver + 0.10 * stress + 0.55 * shock
    ischemic_hep = shock & (rng.random(n) < 0.15)
    ast = 27.0 * np.exp(hep_shift + 0.35 * hep_noise + rng.normal(0, 0.30, n)
                        + 2.5 * ischemic_hep + 0.15 * (sub == 4))
    alt = 22.0 * np.exp(0.7 * hep_shift + 0.35 * hep_noise + rng.normal(0, 0.33, n)
                        + 2.2 * ischemic_hep - 0.10 * az)
    ast = np.clip(ast, 6, 15000)
    alt = np.clip(alt, 4, 12000)

    bili = ln(0.55, 0.42, 1.3 * liver + 0.25 * shock + 0.3 * heme + 0.05 * stress)
    bili = np.clip(bili, 0.1, 40)

    ldh = ln(225.0, 0.27, 0.10 * stress + 0.45 * shock + 0.6 * heme + 0.2 * liver
             + 0.15 * infection + 1.0 * ischemic_hep)
    ldh = np.clip(ldh, 90, 9000)

    inr = 1.08 * np.exp(rng.normal(0, 0.07, n) + 0.06 * np.clip(frailty, -2, 3) * 0.5
                        + 0.35 * liver + 0.15 * shock + 0.05 * (sub == 2))
    inr = np.where(warfarin, 1.0 + rng.gamma(3.2, 0.50, n), inr)
    inr = np.clip(inr, 0.8, 12)

    lipase = ln(30.0, 0.55, 0.25 * ckd + 0.15 * shock)
    lipase = np.where(rng.random(n) < 0.015, lipase * rng.uniform(4, 25, n), lipase)
    lipase = np.clip(lipase, 5, 4000)

    # ---------------- 3. OUTCOME ----------------
    lp = (-2.02
          + 1.20 * sev                       # volume / coma / IVH: the ICH-score core
          + 0.50 * az                        # age (ICH score >= 80)
          + 0.45 * (inr > 1.4)               # anticoagulant-related expansion
          + 0.20 * np.log(inr)
          + 0.35 * np.log(glucose / 130.0)   # admission hyperglycaemia
          + 0.55 * np.log(creat / 0.9).clip(-0.5, 2.5) * 0.6
          + 0.45 * np.log(lactate / 1.5)
          + 0.20 * np.log(wbc / 10.0).clip(-1, 2)
          + 0.60 * shock + 0.35 * infection
          + 0.50 * liver + 0.45 * heme
          + 0.20 * np.clip(frailty, -2, 3)
          + 0.30 * (plt < 100)               # thrombocytopenia raises risk
          )
    outcome = (rng.random(n) < sigmoid(lp)).astype(int)

    labs = {"wbc_max": wbc, "hematocrit_min": hct, "platelets_min": plt, "bun_max": bun,
            "creatinine_max": creat, "glucose_max": glucose, "calcium_min": calcium,
            "sodium_min": sodium, "potassium_max": potassium, "bicarbonate_min": bicarb,
            "aniongap_max": aniongap, "lactate_max": lactate, "ast_max": ast, "alt_max": alt,
            "bilirubin_max": bili, "albumin_min": albumin, "ldh_max": ldh, "inr_max": inr,
            "lipase_max": lipase}

    # ---------------- 4. TEST ORDERING (separate stream) ----------------
    u = lambda: rord.random(n)
    sick = np.clip(sev, -2.5, 3.5)
    systemic = shock | infection | aki
    # a few patients have essentially no ICU-window labs (drawn before the window at an
    # outside hospital / very early comfort care)
    nolabs = u() < 0.006
    m = {}
    cbc = (u() < 0.992) & ~nolabs
    chem = (u() < 0.990) & ~nolabs
    for c in ("wbc_max", "hematocrit_min", "platelets_min"):
        m[c] = cbc & (u() < 0.998)
    for c in ("bun_max", "creatinine_max", "glucose_max", "sodium_min", "potassium_max",
              "bicarbonate_min", "aniongap_max"):
        m[c] = chem & (u() < 0.998)
    # Ca/Mg/Phos add-on, near-routine in the ICU
    m["calcium_min"] = chem & (u() < sigmoid(2.3 + 0.35 * sick + 0.8 * systemic))
    # coagulation: standard in every ICH
    m["inr_max"] = ~nolabs & (u() < sigmoid(2.9 + 0.3 * sick + 2.0 * (sub == 2) + 1.0 * liver))
    # hepatic panel: ordered as a block; admission screen in some, otherwise on suspicion
    lft = chem & (u() < sigmoid(-0.75 + 0.30 * sick + 1.0 * shock + 0.5 * infection
                                + 2.2 * liver + 0.8 * heme + 0.4 * (sub == 4)
                                + 0.3 * (sub == 2)))
    for c in ("ast_max", "alt_max", "bilirubin_max"):
        m[c] = lft & (u() < 0.985)
    m["albumin_min"] = (lft & (u() < 0.80)) | (chem & ~lft & (u() < sigmoid(-3.2 + 0.4 * frailty)))
    m["ldh_max"] = (lft & (u() < sigmoid(-1.3 + 0.5 * shock + 1.8 * heme + 0.2 * sick))) \
        | (chem & ~lft & (u() < 0.02))
    m["lipase_max"] = (lft & (u() < sigmoid(-1.2 + 0.4 * shock + 0.3 * sick))) \
        | (chem & ~lft & (u() < 0.015))
    # lactate: blood gas in intubated / unstable patients
    m["lactate_max"] = ~nolabs & (u() < sigmoid(-0.85 + 0.75 * sick + 1.8 * shock
                                               + 0.8 * infection + 0.5 * liver
                                               + 0.3 * (bicarb < 19)))

    return age.astype(int), male, labs, m, outcome


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    age, male, labs, m, outcome = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        lab_cols = COLS[2:-1]
        fmt = {c: "%." + str(DECIMALS[c]) + "f" for c in lab_cols}
        for i in range(n):
            row = [int(age[i]), int(male[i])]
            for c in lab_cols:
                row.append(fmt[c] % labs[c][i] if m[c][i] else "")
            row.append(int(outcome[i]))
            w.writerow(row)


if __name__ == "__main__":
    main()
