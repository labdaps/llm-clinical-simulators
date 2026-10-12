"""Knowledge-only simulator: ICU patients with cirrhosis as principal diagnosis,
still in the ICU at 30 h. Labs = most abnormal value in first 24 h. Outcome = in-hospital death.

Usage: python simulador.py 20000 saida.csv

Structure
  1. latents   : etiology, presentation subtype, liver failure severity, portal hypertension,
                 circulatory failure, renal dysfunction (AKI/HRS + CKD), infection, bleeding,
                 ischemic hepatitis, pancreatitis, diabetes
  2. labs      : conditional on latents (log-normal / bounded normal, shared latents => correlation)
  3. outcome   : logistic in latents + labs (CLIF-SOFA / MELD-Na / lactate flavoured)
  4. ordering  : separate random stream; panels go missing together, suspicion-driven tests
                 depend on the latent state
"""
import csv
import sys

import numpy as np

SEED = 70707

COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
        "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
        "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]

DECIMALS = {"age": 0, "male": 0, "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0,
            "bun_max": 0, "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1,
            "sodium_min": 0, "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0,
            "lactate_max": 1, "ast_max": 0, "alt_max": 0, "bilirubin_max": 1,
            "albumin_min": 1, "ldh_max": 0, "inr_max": 1, "lipase_max": 0, "outcome": 0}

# presentation subtypes (reason for ICU)
SUB = ["variceal_bleed", "sepsis_sbp", "encephalopathy", "hrs_aki", "alc_hepatitis_aclf", "other"]
SUB_P = [0.27, 0.22, 0.21, 0.13, 0.10, 0.07]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=SEED):
    rng_lat = np.random.default_rng([seed, 1])   # latents
    rng_lab = np.random.default_rng([seed, 2])   # lab noise
    rng_out = np.random.default_rng([seed, 3])   # outcome
    rng_ord = np.random.default_rng([seed, 4])   # test ordering (separate stream)

    # ---------------------------------------------------------------- latents
    alcohol = rng_lat.random(n) < 0.58                     # alcoholic vs non-alcoholic etiology
    sub = rng_lat.choice(len(SUB), size=n, p=SUB_P)
    # alcoholic hepatitis / ACLF subtype is essentially alcohol-driven
    alcohol = np.where(sub == 4, rng_lat.random(n) < 0.93, alcohol)
    bleed = sub == 0
    sepsis_sub = sub == 1
    he = sub == 2
    hrs = sub == 3
    ah = sub == 4

    age = np.where(alcohol, rng_lat.normal(54.5, 10.5, n), rng_lat.normal(61.5, 11.5, n))
    age = np.where(ah, age - 5.0, age)
    age = np.clip(np.round(age), 18, 91)
    male = (rng_lat.random(n) < np.where(alcohol, 0.72, 0.56)).astype(int)

    diabetes = rng_lat.random(n) < np.where(alcohol, 0.22, 0.42)
    ckd = rng_lat.random(n) < sigmoid(-2.6 + 0.035 * (age - 58) + 0.7 * diabetes)

    # liver failure severity (synthetic function + cholestasis), standardised-ish
    z_liver = rng_lat.normal(0, 1, n) + 0.9 * ah + 0.35 * hrs + 0.15 * sepsis_sub \
        - 0.25 * bleed - 0.10 * he - 0.25 * (sub == 5)
    # portal hypertension / hypersplenism
    z_portal = 0.45 * z_liver + rng_lat.normal(0, 0.9, n) + 0.35 * bleed
    # infection (SBP, pneumonia, bacteremia) - can complicate any subtype
    infection = sepsis_sub | (rng_lat.random(n) < sigmoid(-1.5 + 0.35 * z_liver + 0.3 * ah + 0.2 * hrs))
    # circulatory failure / shock (septic or hemorrhagic)
    z_circ = rng_lat.normal(0, 1, n) + 0.9 * sepsis_sub + 0.35 * (infection & ~sepsis_sub) \
        + 0.45 * bleed + 0.35 * z_liver + 0.2 * hrs - 0.35 * he
    shock = z_circ > 1.6
    # active bleeding intensity
    z_bleed = np.where(bleed, rng_lat.normal(1.3, 0.8, n), rng_lat.normal(-0.2, 0.5, n))
    z_bleed = np.clip(z_bleed, -1.0, 3.5)
    # renal dysfunction (HRS / ATN / prerenal)
    z_renal = rng_lat.normal(0, 1, n) + 1.7 * hrs + 0.45 * z_liver + 0.4 * np.clip(z_circ, -1, 3) \
        + 0.3 * infection - 0.15 * bleed
    # ischemic hepatitis ("shock liver") and acute pancreatitis: rare discrete events
    isch_hep = rng_lat.random(n) < sigmoid(-4.6 + 1.1 * np.clip(z_circ, -2, 4))
    pancreatitis = rng_lat.random(n) < np.where(alcohol, 0.035, 0.012)
    # respiratory failure / mechanical ventilation (unobserved, prognostic)
    vent = rng_lat.random(n) < sigmoid(-1.2 + 0.6 * z_circ + 0.5 * he + 0.4 * bleed + 0.3 * z_liver)

    e = lambda sd=1.0: rng_lab.normal(0, sd, n)

    # ---------------------------------------------------------------- labs
    # liver panel
    bili = np.exp(np.log(3.0) + 0.85 * z_liver + 0.75 * ah + 0.25 * infection
                  + 0.25 * isch_hep + e(0.55))
    bili = np.clip(bili, 0.2, 55)
    inr = 1.0 + np.exp(np.log(0.62) + 0.48 * z_liver + 0.20 * ah + 0.9 * isch_hep
                       + 0.15 * np.clip(z_circ, -2, 3) + 0.12 * z_bleed + e(0.42))
    inr = np.clip(inr, 0.9, 12)
    albumin = 2.85 - 0.33 * z_liver - 0.18 * infection - 0.10 * np.clip(z_circ, -2, 3) \
        - 0.10 * z_bleed + e(0.48)
    # albumin infusion (SBP, HRS, large volume paracentesis) pushes values up
    alb_inf = rng_lab.random(n) < np.where(hrs | sepsis_sub, 0.35, 0.10)
    albumin = np.clip(albumin + 0.45 * alb_inf, 1.0, 5.2)

    ast_base = np.log(62) + 0.25 * z_liver + 0.45 * alcohol + 0.75 * ah \
        + 0.20 * np.clip(z_circ, -2, 3) + e(0.62)
    ast = np.exp(ast_base + isch_hep * rng_lab.normal(2.9, 0.8, n))
    # AST:ALT ratio ~2 in alcohol, ~1.2 otherwise; ratio falls in ischemic hepatitis
    ratio = np.exp(np.where(alcohol, np.log(2.1), np.log(1.35)) + 0.15 * ah
                   - 0.35 * isch_hep + e(0.35))
    alt = ast / ratio
    ast = np.clip(ast, 8, 20000)
    alt = np.clip(alt, 5, 12000)

    ldh = np.exp(np.log(255) + 0.12 * z_liver + 0.18 * np.clip(z_circ, -2, 3) + 0.15 * infection
                 + 0.10 * ah + isch_hep * rng_lab.normal(1.7, 0.6, n) + e(0.33))
    ldh = np.clip(ldh, 90, 15000)

    lipase = np.exp(np.log(38) + 0.25 * alcohol + 0.20 * np.clip(z_renal, -2, 3) * 0.6
                    + pancreatitis * rng_lab.normal(2.6, 0.8, n) + e(0.65))
    lipase = np.clip(lipase, 5, 8000)

    # hematology
    hct = 30.5 - 3.6 * z_bleed - 0.9 * z_liver - 0.7 * np.clip(z_renal, -2, 3) - 1.5 * ckd \
        + 1.2 * male + e(4.3)
    hct = np.clip(hct, 12, 52)
    plt = np.exp(np.log(98) - 0.36 * z_portal - 0.14 * np.clip(z_circ, -2, 3) - 0.10 * z_bleed
                 + 0.12 * infection + 0.10 * ah + e(0.48))
    plt = np.clip(plt, 5, 700)
    wbc = np.exp(np.log(7.0) + 0.42 * infection + 0.45 * ah + 0.14 * np.clip(z_circ, -2, 3)
                 + 0.20 * z_bleed * (z_bleed > 0) - 0.14 * z_portal + 0.08 * z_liver + e(0.50))
    wbc = np.clip(wbc, 0.4, 80)

    # renal / chemistry
    creat = np.exp(np.log(0.95) + 0.50 * z_renal + 0.55 * ckd + 0.10 * male - 0.004 * (age - 58)
                   + e(0.28))
    creat = np.clip(creat, 0.2, 14)
    bun = np.exp(np.log(22) + 0.80 * np.log(creat / 0.95) + 0.28 * z_bleed * (z_bleed > 0)
                 - 0.10 * z_liver + 0.006 * (age - 58) + e(0.36))
    bun = np.clip(bun, 2, 220)

    lactate = np.exp(np.log(1.9) + 0.36 * np.clip(z_circ, -2, 4) + 0.20 * z_liver + 0.12 * z_bleed
                     + 0.75 * isch_hep + 0.12 * alcohol + e(0.42))
    lactate = np.clip(lactate, 0.4, 28)

    sodium = 136.0 - 1.8 * z_liver - 1.3 * hrs - 0.8 * np.clip(z_renal, -2, 3) - 0.8 * ah \
        + 1.5 * bleed + 1.0 * he + e(4.6)   # lactulose / free-water loss in HE
    sodium = np.clip(sodium, 105, 165)
    potassium = 4.35 + 0.33 * np.clip(z_renal, -2.5, 4) + 0.25 * ckd + 0.10 * np.clip(z_circ, -2, 3) \
        + 0.15 * z_bleed * (z_bleed > 0) - 0.15 * he + e(0.55)
    potassium = np.clip(potassium, 2.4, 8.8)

    # acid-base: lactate and uremia consume bicarbonate; respiratory alkalosis of cirrhosis lowers it a bit
    renal_acid = np.clip(np.log(creat / 0.95), 0, None)
    bicarb = 23.0 - 0.85 * (lactate - 1.9) - 2.4 * renal_acid - 0.6 * z_liver + e(3.4)
    bicarb = np.clip(bicarb, 4, 42)
    ag = 12.5 + 0.80 * (lactate - 1.9) + 2.2 * renal_acid + 1.6 * (albumin - 2.85) \
        + 0.35 * alcohol + e(2.5)
    ag = np.clip(ag, 3, 45)

    glucose = np.exp(np.log(128) + 0.40 * diabetes + 0.10 * np.clip(z_circ, -2, 3) + 0.08 * infection
                     - 0.05 * z_liver + e(0.28))
    # steroid / stress excursions
    glucose = np.clip(glucose * np.where(rng_lab.random(n) < 0.05, 1.5, 1.0), 45, 900)

    calcium = 8.05 + 0.55 * (albumin - 2.85) - 0.12 * np.clip(z_renal, -2, 3) \
        - 0.15 * np.clip(z_circ, -2, 3) - 0.18 * z_bleed * (z_bleed > 0) \
        - 0.5 * pancreatitis + e(0.58)
    calcium = np.clip(calcium, 4.5, 12.5)

    # ---------------------------------------------------------------- outcome
    lp = (-2.62
          + 0.030 * (age - 58)
          + 0.42 * np.log(bili / 3.0)
          + 0.55 * np.log(inr / 1.6)
          + 0.45 * np.log(creat / 0.95)
          + 0.60 * np.log(lactate / 1.9)
          - 0.035 * (sodium - 136)
          - 0.20 * (albumin - 2.85)
          + 0.15 * np.log(wbc / 7.0)
          + 0.45 * np.clip(z_circ, -2, 4)
          + 0.20 * z_liver
          + 0.75 * vent
          + 0.35 * infection
          + 0.70 * isch_hep
          + 0.45 * hrs + 0.35 * ah
          - 0.45 * bleed            # bleeders who survive 30 h do comparatively well
          - 0.35 * he
          - 0.20 * (sub == 5)
          + 0.15 * ckd)
    outcome = (rng_out.random(n) < sigmoid(lp)).astype(int)

    # ---------------------------------------------------------------- ordering
    u = lambda: rng_ord.random(n)
    sick = np.clip(0.5 * z_circ + 0.3 * z_liver + 0.2 * np.clip(z_renal, -2, 3), -2.5, 3.5)

    cbc = u() < 0.996                                   # wbc / hct / platelets drawn together
    chem = u() < 0.995                                  # chem-7 panel together
    calcium_m = chem & (u() < sigmoid(2.6 + 0.5 * sick))            # Ca/Mg/Phos add-on, near routine
    coag = u() < sigmoid(3.3 + 0.5 * sick + 0.8 * bleed)            # INR near universal in cirrhosis
    lft = u() < sigmoid(2.1 + 0.45 * z_liver + 0.3 * sick + 0.5 * ah - 0.4 * bleed)  # AST/ALT/bili
    alb_m = lft & (u() < sigmoid(0.55 + 0.3 * z_liver + 0.4 * hrs + 0.3 * sepsis_sub))
    alb_m = alb_m | (~lft & (u() < 0.05))
    lact_m = u() < sigmoid(0.75 + 0.85 * z_circ + 0.7 * sepsis_sub + 0.5 * bleed
                           + 0.4 * vent + 0.2 * z_liver)            # blood gas / sepsis work-up
    ldh_m = u() < sigmoid(-1.55 + 0.35 * sick + 1.4 * isch_hep + 0.4 * ah
                          + 0.5 * (hct < 24) * (~bleed) + 0.3 * lft)  # hemolysis / shock liver work-up
    lip_m = u() < sigmoid(-1.45 + 0.45 * alcohol + 2.2 * pancreatitis + 0.35 * sepsis_sub
                          + 0.3 * ah - 0.3 * he + 0.3 * lft)        # abdominal pain work-up

    measured = {
        "wbc_max": cbc, "hematocrit_min": cbc, "platelets_min": cbc,
        "bun_max": chem, "creatinine_max": chem, "glucose_max": chem, "sodium_min": chem,
        "potassium_max": chem, "bicarbonate_min": chem, "aniongap_max": chem,
        "calcium_min": calcium_m, "lactate_max": lact_m,
        "ast_max": lft, "alt_max": lft, "bilirubin_max": lft, "albumin_min": alb_m,
        "ldh_max": ldh_m, "inr_max": coag, "lipase_max": lip_m,
    }
    values = {
        "age": age, "male": male, "wbc_max": wbc, "hematocrit_min": hct, "platelets_min": plt,
        "bun_max": bun, "creatinine_max": creat, "glucose_max": glucose, "calcium_min": calcium,
        "sodium_min": sodium, "potassium_max": potassium, "bicarbonate_min": bicarb,
        "aniongap_max": ag, "lactate_max": lactate, "ast_max": ast, "alt_max": alt,
        "bilirubin_max": bili, "albumin_min": albumin, "ldh_max": ldh, "inr_max": inr,
        "lipase_max": lipase, "outcome": outcome,
    }
    return values, measured


def write_csv(path, values, measured):
    n = len(values["age"])
    cols = []
    for c in COLS:
        d = DECIMALS[c]
        v = np.round(np.asarray(values[c], dtype=float), d)
        s = [("%d" % x) if d == 0 else ("%.*f" % (d, x)) for x in v]
        if c in measured:
            m = measured[c]
            s = [a if ok else "" for a, ok in zip(s, m)]
        cols.append(s)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            w.writerow([col[i] for col in cols])


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    path = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    values, measured = simulate(n)
    write_csv(path, values, measured)


if __name__ == "__main__":
    main()
