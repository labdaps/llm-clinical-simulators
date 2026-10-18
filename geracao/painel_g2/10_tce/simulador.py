"""Knowledge-only simulator: adult ICU patients with traumatic intracranial injury
(still in ICU at 30 h). Labs = most abnormal value in first 24 h of ICU stay.

Usage: python simulador.py N saida.csv

Structure
  1. Latents: case-mix subtype (elderly low-energy fall / high-energy polytrauma /
     isolated moderate TBI in younger adults), age, sex, comorbidities (anticoagulation,
     CKD, diabetes, chronic alcohol use / cirrhosis, frailty), TBI severity,
     haemorrhagic shock burden, acute intoxication, rhabdomyolysis.
  2. Labs conditional on latents (log-normal / skewed, shared latents create correlations,
     clipped to physiological bounds).
  3. In-hospital death: logistic in latent state + labs.
  4. Test ordering (separate RNG stream): routine panels (CBC, BMP) drawn together,
     coag panel nearly routine in trauma, LFT/CMP, lactate, lipase, LDH by suspicion.
Only Python stdlib + numpy. Fixed seed -> deterministic.
"""
import sys
import csv
import numpy as np

SEED = 20261016

COLUMNS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
           "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
           "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
           "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def lognorm(rng, median, sd_log, shift, n):
    """log-normal with median * exp(shift)."""
    return median * np.exp(shift + sd_log * rng.standard_normal(n))


def simulate(n, seed=SEED):
    rng = np.random.default_rng(seed)           # patient / lab / outcome stream
    rng_ord = np.random.default_rng(seed + 7919)  # ordering stream (separate)

    # ------------------------------------------------------------------ 1. latents
    # subtype: 0 elderly low-energy fall (often isolated SDH), 1 high-energy polytrauma
    # (MVC, motorcycle, pedestrian, high fall), 2 isolated moderate TBI younger/middle age
    # (assault, ground-level fall while intoxicated, bicycle)
    sub = rng.choice(3, size=n, p=[0.46, 0.30, 0.24])
    s0, s1, s2 = (sub == 0), (sub == 1), (sub == 2)

    age = np.empty(n)
    age[s0] = rng.normal(78.0, 9.0, s0.sum())
    age[s1] = 18.0 + rng.gamma(2.0, 11.0, s1.sum())
    age[s2] = rng.normal(50.0, 16.0, s2.sum())
    age = np.clip(np.round(age), 18, 99)
    old = np.clip((age - 50.0) / 10.0, 0, None)  # decades above 50

    p_male = np.where(s0, 0.50, np.where(s1, 0.74, 0.76))
    male = (rng.random(n) < p_male).astype(int)

    # comorbid state
    anticoag = rng.random(n) < np.where(s0, 0.32, np.where(s1, 0.04, 0.10)) * np.clip(0.4 + 0.12 * old, 0.4, 1.3)
    warfarin = anticoag & (rng.random(n) < 0.40)  # rest DOAC (little INR effect)
    ckd = rng.random(n) < np.clip(0.02 + 0.035 * old, 0, 0.35)
    diabetes = rng.random(n) < np.clip(0.06 + 0.04 * old, 0, 0.30)
    alcohol = rng.random(n) < np.where(s2, 0.30, np.where(s1, 0.15, 0.08)) * np.where(male == 1, 1.2, 0.7)
    cirrhosis = alcohol & (rng.random(n) < np.clip(0.08 + 0.03 * old, 0, 0.35))
    intox = rng.random(n) < np.where(s2, 0.35, np.where(s1, 0.28, 0.05))
    frailty = 0.35 * old + 0.5 * ckd + 0.3 * diabetes + 0.6 * cirrhosis + rng.normal(0, 0.5, n)

    # TBI severity (standardised; ~ inverse GCS / Marshall-Rotterdam grade)
    sev = rng.normal(0, 1, n) + np.where(s1, 0.45, np.where(s2, -0.25, 0.0)) + 0.35 * anticoag
    # haemorrhagic shock / extracranial injury burden (>=0, heavy right tail in polytrauma)
    hem = np.where(s1, rng.gamma(1.3, 0.75, n), rng.gamma(0.6, 0.25, n))
    # rhabdomyolysis / prolonged down time (elderly long lie) / crush
    rhabdo = np.where(s0, rng.gamma(0.5, 0.5, n), 0.0) + np.where(s1, 0.4 * hem, 0.0) + rng.gamma(0.3, 0.3, n)
    # abdominal (liver / pancreas) injury, mostly polytrauma
    abd = (rng.random(n) < np.where(s1, 0.18 + 0.10 * np.minimum(hem, 2), 0.01)).astype(float)
    abd_mag = abd * rng.gamma(1.5, 1.0, n)
    # TBI-associated coagulopathy (tissue factor release) + consumption
    tic = np.clip(0.35 * sev + 0.45 * hem + rng.normal(0, 0.6, n), 0, None)

    # ------------------------------------------------------------------ 2. labs
    e = lambda: rng.standard_normal(n)

    # Haematology
    wbc = lognorm(rng, 10.5, 0.30, 0.13 * sev + 0.20 * hem + 0.05 * intox - 0.10 * cirrhosis, n)
    wbc = np.clip(wbc, 1.5, 60.0)

    hct_base = np.where(male == 1, 41.5, 37.5) - 0.6 * old - 3.0 * ckd - 2.0 * cirrhosis
    hct = hct_base - 1.5 - 4.5 * hem - 0.8 * np.clip(sev, 0, None) - 1.0 * abd + 3.0 * e()
    hct = np.clip(hct, 12.0, 58.0)

    plt_ = lognorm(rng, 235.0, 0.30, -0.05 * old - 0.22 * hem - 0.08 * tic - 0.75 * cirrhosis
                   - 0.12 * alcohol, n)
    plt_ = np.clip(plt_, 8.0, 900.0)

    # Renal
    renal = 0.55 * ckd + 0.12 * old + 0.15 * hem + 0.10 * rhabdo + 0.25 * rng.standard_normal(n)
    creat = np.where(male == 1, 0.85, 0.66) * np.exp(0.75 * np.clip(renal, -0.4, None) + 0.12 * e())
    creat = creat + ckd * rng.gamma(1.5, 0.5, n)
    creat = np.clip(creat, 0.2, 12.0)
    bun = 13.0 * np.exp(0.55 * np.clip(renal, -0.4, None) + 0.10 * old + 0.25 * e()) \
        + 3.5 * ckd * rng.gamma(2.0, 3.0, n) / 3.0
    bun = np.clip(bun, 3.0, 150.0)

    # Glucose: stress hyperglycaemia tracks TBI severity and shock; diabetes
    glu = lognorm(rng, 135.0, 0.20, 0.12 * sev + 0.12 * hem + 0.40 * diabetes + 0.03 * old, n)
    glu = np.clip(glu, 55.0, 900.0)

    # Lactate (shock, seizures/sympathetic surge, alcohol, liver dysfunction)
    lac = lognorm(rng, 1.6, 0.35, 0.45 * hem + 0.10 * sev + 0.15 * intox + 0.25 * cirrhosis, n)
    lac = np.clip(lac, 0.4, 20.0)

    # Albumin (lowest): age, frailty, dilution, cirrhosis
    alb = 3.75 - 0.10 * old - 0.30 * hem - 0.45 * cirrhosis - 0.15 * np.clip(frailty, 0, None) \
        - 0.05 * np.clip(sev, 0, None) + 0.35 * e()
    alb = np.clip(alb, 1.2, 5.3)

    # Calcium (lowest total): albumin-bound fraction + citrate/dilution from transfusion
    ca = 8.6 + 0.70 * (alb - 3.6) - 0.20 * hem - 0.15 * ckd + 0.30 * e()
    ca = np.clip(ca, 5.5, 11.5)

    # Sodium (lowest): hyponatraemia in elderly (thiazide/SIADH) and alcohol; hypertonic
    # therapy only raises later values, minimal effect on the min in first 24 h
    na = 138.5 - 0.35 * old - 2.0 * alcohol - 1.0 * cirrhosis - 0.3 * hem + 2.8 * e()
    na = na - (rng.random(n) < 0.04 + 0.03 * s0) * rng.gamma(2.0, 3.0, n)  # outlier tail
    na = np.clip(np.round(na), 110, 160)

    # Potassium (highest): CKD, rhabdo, acidosis, transfusion
    k = 4.15 + 0.45 * ckd + 0.15 * rhabdo + 0.12 * hem + 0.08 * (creat - 1.0) + 0.32 * e()
    k = np.clip(k, 2.6, 7.8)

    # Bicarbonate (lowest)
    bic = 24.0 - 1.1 * (lac - 1.6) - 1.5 * ckd - 0.35 * hem + 1.8 * e()
    bic = np.clip(np.round(bic), 6, 38)

    # Anion gap (highest)
    ag = 12.5 + 0.85 * (lac - 1.6) + 1.2 * ckd + 0.5 * (creat - 1.0) + 0.6 * intox \
        + 0.3 * (alb - 3.6) + 1.8 * e()
    ag = np.clip(np.round(ag), 3, 40)

    # Liver enzymes: hepatic injury, muscle injury (AST), shock liver, alcohol
    liver = 0.55 * hem + 0.25 * rhabdo + 0.9 * abd_mag + 0.35 * alcohol + 0.3 * cirrhosis
    ast = lognorm(rng, 30.0, 0.40, 0.75 * liver + 0.10 * sev, n)
    ast = np.clip(ast, 8.0, 15000.0)
    alt = np.exp(np.log(ast) * 0.85 + 0.35 + 0.30 * e()) * np.where(alcohol, 0.75, 1.0) \
        - np.where(s0, 3.0, 0.0)
    alt = np.clip(alt, 5.0, 12000.0)

    bili = lognorm(rng, 0.60, 0.40, 0.15 * hem + 0.8 * cirrhosis + 0.15 * alcohol + 0.1 * intox, n)
    bili = np.clip(bili, 0.1, 30.0)

    ldh = lognorm(rng, 250.0, 0.28, 0.35 * hem + 0.12 * sev + 0.15 * rhabdo + 0.3 * abd_mag + 0.05 * old, n)
    ldh = np.clip(ldh, 90.0, 6000.0)

    # INR (highest)
    inr = 1.05 * np.exp(0.07 * e() + 0.06 * tic + 0.25 * cirrhosis)
    inr = inr + warfarin * lognorm(rng, 1.25, 0.40, 0.0, n) + 0.08 * anticoag * ~warfarin
    inr = np.clip(inr, 0.8, 12.0)

    lipase = lognorm(rng, 32.0, 0.50, 0.15 * hem + 1.2 * abd * (rng.random(n) < 0.35)
                     + 0.25 * alcohol + 0.3 * ckd, n)
    lipase = np.clip(lipase, 3.0, 5000.0)

    # ------------------------------------------------------------------ 3. outcome
    # Driven mainly by TBI severity and age (IMPACT/CRASH logic), with withdrawal of
    # life-sustaining therapy more frequent in the old with severe injury; extracranial
    # shock, coagulopathy, hyperglycaemia, comorbidity add risk.
    lp = (-4.05
          + 1.25 * sev
          + 0.32 * old
          + 0.18 * np.clip(sev, 0, None) * old
          + 0.30 * hem
          + 0.35 * np.log(lac / 1.6)
          + 0.90 * np.log(inr)
          + 0.55 * np.log(glu / 135.0)
          + 0.20 * (plt_ < 100)
          - 0.004 * (plt_ - 235.0) * 0.5
          + 0.40 * cirrhosis
          + 0.25 * ckd
          + 0.15 * (na < 130)
          - 0.06 * (hct - 35.0) * 0.5
          + 0.20 * np.log(creat))
    death = (rng.random(n) < sigmoid(lp)).astype(int)

    # ------------------------------------------------------------------ 4. ordering
    # "apparent sickness" that clinicians see (noisy proxy of latents) - own stream
    susp = 0.5 * sev + 0.8 * hem + 0.3 * rng_ord.standard_normal(n)

    cbc = rng_ord.random(n) < 0.985
    bmp = rng_ord.random(n) < 0.985
    ca_in = bmp & (rng_ord.random(n) < 0.93)          # Ca on BMP, occasionally chem-7 only
    ag_in = bmp & (rng_ord.random(n) < 0.99)          # computed whenever chloride resulted
    # coag panel: near-routine for intracranial haemorrhage, certain if anticoagulated
    p_coag = sigmoid(1.6 + 0.6 * susp + 3.0 * anticoag + 0.6 * s1 + 0.6 * cirrhosis)
    coag = rng_ord.random(n) < p_coag
    # hepatic panel (AST/ALT/bilirubin together; albumin when full CMP)
    p_lft = sigmoid(-0.55 + 0.9 * susp + 1.0 * s1 + 0.9 * alcohol + 1.5 * cirrhosis + 0.4 * intox
                    + 0.5 * abd)
    lft = rng_ord.random(n) < p_lft
    alb_in = np.where(lft, rng_ord.random(n) < 0.80, rng_ord.random(n) < 0.08)
    bili_in = lft & (rng_ord.random(n) < 0.97)
    # lactate: trauma-bay / shock workup
    p_lac = sigmoid(-0.85 + 1.3 * susp + 1.1 * s1 + 0.5 * intox)
    lac_in = rng_ord.random(n) < p_lac
    # lipase: abdominal trauma or alcohol concern, mostly ordered with LFT
    p_lip = sigmoid(-2.6 + 1.6 * s1 + 1.0 * alcohol + 0.6 * intox + 0.4 * susp + 1.2 * abd + 1.2 * lft)
    lip_in = rng_ord.random(n) < p_lip
    # LDH: rarely ordered (haemolysis / tumour-lysis / transfusion workup)
    p_ldh = sigmoid(-2.9 + 0.5 * susp + 0.7 * s1 + 0.6 * lft)
    ldh_in = rng_ord.random(n) < p_ldh

    present = {
        "wbc_max": cbc, "hematocrit_min": cbc, "platelets_min": cbc,
        "bun_max": bmp, "creatinine_max": bmp, "glucose_max": bmp, "calcium_min": ca_in,
        "sodium_min": bmp, "potassium_max": bmp, "bicarbonate_min": bmp, "aniongap_max": ag_in,
        "lactate_max": lac_in, "ast_max": lft, "alt_max": lft, "bilirubin_max": bili_in,
        "albumin_min": alb_in, "ldh_max": ldh_in, "inr_max": coag, "lipase_max": lip_in,
    }
    values = {
        "wbc_max": (wbc, 1), "hematocrit_min": (hct, 1), "platelets_min": (plt_, 0),
        "bun_max": (bun, 0), "creatinine_max": (creat, 1), "glucose_max": (glu, 0),
        "calcium_min": (ca, 1), "sodium_min": (na, 0), "potassium_max": (k, 1),
        "bicarbonate_min": (bic, 0), "aniongap_max": (ag, 0), "lactate_max": (lac, 1),
        "ast_max": (ast, 0), "alt_max": (alt, 0), "bilirubin_max": (bili, 1),
        "albumin_min": (alb, 1), "ldh_max": (ldh, 0), "inr_max": (inr, 1),
        "lipase_max": (lipase, 0),
    }
    rows = []
    for i in range(n):
        r = [str(int(age[i])), str(int(male[i]))]
        for c in COLUMNS[2:-1]:
            if present[c][i]:
                v, d = values[c]
                r.append(f"{v[i]:.{d}f}")
            else:
                r.append("")
        r.append(str(int(death[i])))
        rows.append(r)
    return rows


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "sint.csv"
    rows = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)


if __name__ == "__main__":
    main()
