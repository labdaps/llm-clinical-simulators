"""Knowledge-only simulator: ICU patients with a principal diagnosis of pulmonary
embolism, still in the ICU 30 h after admission. Labs = most abnormal value in the
first 24 h; outcome = in-hospital death.

Structure
  1. Latents: demographics, comorbid state (cancer, CKD, liver disease, diabetes,
     cardiopulmonary disease, prior warfarin), PE context (post-operative/provoked),
     PE risk class (high-risk/massive, intermediate-high, intermediate-low/other),
     cardiac arrest, continuous shock/RV-failure severity, AKI, ischemic/congestive
     hepatopathy, infection, bleeding.
  2. Labs conditional on latents (lognormal / skewed, shared latent drivers induce
     correlations, clipped to physiological bounds).
  3. Outcome: logistic in latents + labs.
  4. Test ordering: separate RNG stream; panels go missing together; suspicion-driven
     tests ordered more often in sicker patients.

Usage: python simulador.py N saida.csv
Only stdlib + numpy. Fixed seeds -> deterministic output.
"""
import csv
import sys

import numpy as np

SEED_MAIN = 20261016
SEED_ORDER = 777013

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
    "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
    "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome",
]

# Intercept calibrated once (bisection on a 200k sample) so that in-hospital
# mortality is about 11% in this ICU-survivor-to-30h PE cohort.
OUTCOME_INTERCEPT = -4.52


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    return np.log(p / (1.0 - p))


def simulate(n, intercept=OUTCOME_INTERCEPT):
    rng = np.random.default_rng(SEED_MAIN)
    ro = np.random.default_rng(SEED_ORDER)  # ordering stream

    # ---------------- 1. latent factors ----------------
    age = 18.0 + 77.0 * rng.beta(4.0, 3.0, n)             # mean ~62
    male = (rng.random(n) < 0.48).astype(int)
    a = (age - 62.0) / 15.0

    cancer = rng.random(n) < sigmoid(logit(0.22) + 0.35 * a)
    postop = rng.random(n) < sigmoid(logit(0.17) - 0.15 * a)       # recent surgery/trauma
    ckd = rng.random(n) < sigmoid(logit(0.11) + 0.6 * a)
    liver = rng.random(n) < 0.035
    diabetes = rng.random(n) < sigmoid(logit(0.22) + 0.3 * a)
    cardiopulm = rng.random(n) < sigmoid(logit(0.24) + 0.6 * a)   # HF / COPD
    warfarin = rng.random(n) < sigmoid(logit(0.06) + 0.4 * a)     # PE despite / prior VKA

    # PE risk class: 0 = intermediate-low / other, 1 = intermediate-high, 2 = high-risk
    u = rng.random(n)
    p_high = sigmoid(logit(0.13) + 0.2 * cardiopulm)
    p_ih = 0.47 * np.ones(n)
    risk = np.where(u < p_high, 2, np.where(u < p_high + p_ih, 1, 0))
    massive = risk == 2
    submassive = risk == 1
    arrest = massive & (rng.random(n) < 0.22)

    # continuous shock / RV failure severity
    shock = np.where(massive, rng.normal(1.4, 0.7, n),
                     np.where(submassive, rng.normal(0.25, 0.5, n), rng.normal(-0.3, 0.4, n)))
    shock = shock + 0.9 * arrest + 0.15 * cardiopulm
    hypo = np.clip(shock, 0.0, None)                      # hypoperfusion intensity

    infection = rng.random(n) < sigmoid(logit(0.14) + 0.6 * cancer + 0.4 * postop + 0.3 * hypo)
    lysed = rng.random(n) < np.where(massive, 0.5, np.where(submassive, 0.12, 0.01))
    bleed = rng.random(n) < (0.025 + 0.12 * lysed + 0.04 * postop + 0.03 * warfarin)

    # acute kidney injury (relative rise in creatinine)
    aki = np.clip(rng.normal(-0.2, 0.25, n) + 0.35 * hypo + 0.6 * arrest
                  + 0.15 * infection + 0.1 * a, 0.0, None)
    # ischemic / congestive hepatopathy (log-scale multiplier of transaminases)
    hep = np.clip(rng.normal(-0.3, 0.4, n) + 0.55 * hypo + 1.6 * arrest, 0.0, None)

    # ---------------- 2. laboratory values ----------------
    z = lambda: rng.standard_normal(n)  # noqa: E731

    # WBC (max): stress leukocytosis, infection, a few chemo leukopenias
    wbc = np.exp(np.log(9.5) + 0.32 * z() + 0.18 * hypo + 0.35 * infection
                 + 0.25 * arrest + 0.08 * postop)
    neutropenic = cancer & (rng.random(n) < 0.06)
    wbc = np.where(neutropenic, np.exp(np.log(1.8) + 0.6 * z()), wbc)
    wbc = np.clip(wbc, 0.1, 120.0)

    # Hematocrit (min)
    hct = (36.0 + 3.0 * male - 3.0 * cancer - 3.5 * ckd - 4.0 * postop
           - 9.0 * bleed - 1.2 * hypo - 1.5 * liver - 1.5 * infection
           + 4.5 * z() * 1.0)
    hct = np.clip(hct, 14.0, 60.0)

    # Albumin (min) - needed early: calcium depends on it
    alb = (3.45 - 0.35 * cancer - 0.4 * infection - 0.7 * liver - 0.15 * ckd
           - 0.12 * hypo - 0.25 * postop - 0.08 * a - 0.15 * bleed + 0.42 * z())
    alb = np.clip(alb, 1.0, 5.2)

    # Platelets (min)
    plt_log = (np.log(205) + 0.38 * z() - 0.12 * hypo - 0.25 * infection
               - 0.6 * liver - 0.2 * bleed - 0.3 * arrest - 0.1 * postop)
    chemo_low = cancer & (rng.random(n) < 0.10)
    plt_log = plt_log - chemo_low * (0.9 + 0.4 * np.abs(z()))
    plats = np.clip(np.exp(plt_log), 4.0, 900.0)

    # Creatinine (max): sex-specific baseline, CKD, AKI
    base_cr = np.exp(np.where(male == 1, np.log(1.0), np.log(0.78)) + 0.18 * z() + 0.08 * a)
    base_cr = base_cr * np.where(ckd, np.exp(np.log(2.1) + 0.4 * z()), 1.0)
    cr = np.clip(base_cr * (1.0 + aki), 0.2, 15.0)

    # BUN (max): tracks creatinine, plus catabolism / GI bleed / HF
    bun = np.exp(np.log(15.0) + 0.85 * np.log(cr / 0.9) + 0.25 * z()
                 + 0.25 * bleed + 0.15 * cardiopulm + 0.08 * a)
    bun = np.clip(bun, 2.0, 220.0)

    # Lactate (max)
    lac = np.exp(np.log(1.4) + 0.38 * z() + 0.5 * hypo + 0.8 * arrest
                 + 0.12 * infection + 0.15 * liver)
    lac = np.clip(lac, 0.3, 25.0)

    # Bicarbonate (min): falls with lactate and AKI
    bic = (24.0 - 1.1 * (lac - 1.4) - 2.0 * aki + 1.2 * cardiopulm
           + 2.6 * z())
    bic = np.clip(bic, 4.0, 45.0)

    # Anion gap (max): lactate, uremia, low albumin lowers it
    ag = (12.0 + 1.1 * (lac - 1.4) + 1.8 * aki + 0.6 * ckd
          + 1.5 * (alb - 3.4) + 2.2 * z())
    ag = np.clip(np.round(ag), 3.0, 40.0)

    # Glucose (max): stress hyperglycemia, diabetes
    glu = np.exp(np.log(132.0) + 0.22 * z() + 0.35 * diabetes + 0.12 * hypo
                 + 0.25 * arrest + 0.05 * infection)
    glu = np.clip(glu, 40.0, 1200.0)

    # Sodium (min): left skew (hyponatremia in cancer / HF)
    na = (138.0 - 1.5 * cancer - 1.5 * cardiopulm - 0.8 * infection - 1.0 * liver
          + 3.0 * z() - 2.5 * rng.exponential(0.6, n))
    na = np.clip(np.round(na), 112.0, 160.0)

    # Potassium (max): AKI / CKD / acidosis, right-skewed
    k = (4.1 + 0.35 * aki + 0.35 * ckd + 0.04 * np.clip(24 - bic, 0, None)
         + 0.4 * z() + rng.exponential(0.18, n))
    k = np.clip(k, 2.5, 8.0)

    # Calcium (min): albumin-bound, CKD
    ca = (8.65 + 0.75 * (alb - 3.45) - 0.25 * ckd - 0.15 * hypo + 0.35 * z())
    ca = np.clip(ca, 5.0, 13.0)

    # Transaminases (max): shared hepatopathy latent + shared noise
    liv_noise = z()
    ast = np.exp(np.log(27.0) + 0.45 * liv_noise + 0.25 * z() + 1.4 * hep
                 + 0.7 * liver + 0.25 * cancer + 0.1 * postop)
    alt = np.exp(np.log(24.0) + 0.45 * liv_noise + 0.3 * z() + 1.2 * hep
                 + 0.5 * liver + 0.1 * cancer + 0.1 * postop)
    ast = np.clip(ast, 5.0, 15000.0)
    alt = np.clip(alt, 3.0, 12000.0)

    # Bilirubin (max): RV congestion, liver disease
    bili = np.exp(np.log(0.7) + 0.45 * z() + 0.35 * hypo + 0.25 * hep
                  + 0.9 * liver + 0.12 * cardiopulm + 0.1 * cancer)
    bili = np.clip(bili, 0.1, 40.0)

    # LDH (max): RV/hepatic ischemia, infarction, tumour, hemolysis
    ldh = np.exp(np.log(270.0) + 0.35 * z() + 0.3 * hypo + 0.55 * hep
                 + 0.35 * cancer + 0.1 * infection)
    ldh = np.clip(ldh, 80.0, 12000.0)

    # INR (max): VKA, liver, hepatic shock, consumption
    inr = np.exp(np.log(1.15) + 0.09 * z() + 0.12 * hep + 0.06 * hypo
                 + 0.45 * liver + 0.05 * infection)
    inr_vka = np.exp(np.log(2.3) + 0.35 * z())
    inr = np.where(warfarin, np.maximum(inr, inr_vka), inr)
    inr = np.clip(inr, 0.8, 12.0)

    # Lipase (max): mostly normal, ischemic/shock and renal elevations
    lip = np.exp(np.log(28.0) + 0.6 * z() + 0.3 * hypo + 0.25 * np.log1p(aki * 3)
                 + 0.3 * arrest)
    lip = np.clip(lip, 3.0, 5000.0)

    # ---------------- 3. outcome ----------------
    eta = (intercept
           + 0.40 * a
           + 0.55 * massive + 0.15 * submassive + 1.10 * arrest
           + 1.05 * cancer + 0.45 * infection + 0.60 * bleed
           + 0.20 * ckd + 0.30 * cardiopulm + 0.60 * liver - 0.35 * postop
           + 0.30 * hypo
           + 0.55 * np.log(lac / 1.4)
           + 0.35 * np.log(cr / 0.9)
           + 0.25 * np.log(bun / 15.0)
           - 0.45 * (alb - 3.45)
           + 0.30 * np.log(wbc / 9.5) + 0.6 * neutropenic
           - 0.25 * np.log(plats / 205.0)
           + 0.20 * np.log(bili / 0.7)
           + 0.30 * np.log(inr / 1.15) * (~warfarin)
           - 0.04 * (na - 138.0) * (na < 138)
           - 0.03 * (bic - 24.0) * (bic < 24)
           + 0.12 * np.log(glu / 132.0)
           + 0.12 * np.log(ast / 27.0)
           + 0.15 * np.log(ldh / 270.0))
    p_death = sigmoid(eta)
    outcome = (rng.random(n) < p_death).astype(int)

    # ---------------- 4. test-ordering model (separate stream) ----------------
    sev = hypo + 0.8 * arrest + 0.4 * infection          # clinician-perceived sickness

    m = {}
    cbc = ro.random(n) < 0.985
    m["wbc_max"] = cbc
    m["hematocrit_min"] = cbc
    m["platelets_min"] = cbc & (ro.random(n) < 0.995)

    bmp = ro.random(n) < 0.99
    for c in ["bun_max", "creatinine_max", "glucose_max", "sodium_min", "bicarbonate_min"]:
        m[c] = bmp
    m["potassium_max"] = bmp & (ro.random(n) < 0.995)     # hemolysed sample rejected
    m["aniongap_max"] = bmp & (ro.random(n) < 0.99)       # needs chloride too
    m["calcium_min"] = bmp & (ro.random(n) < sigmoid(logit(0.90) + 0.5 * sev))

    m["inr_max"] = ro.random(n) < sigmoid(logit(0.78) + 0.7 * sev + 3.0 * warfarin
                                           + 1.2 * liver + 1.0 * bleed + 0.5 * lysed)

    m["lactate_max"] = ro.random(n) < sigmoid(logit(0.40) + 1.4 * hypo + 1.5 * arrest
                                               + 0.8 * infection + 0.4 * massive)

    lft = ro.random(n) < sigmoid(logit(0.52) + 0.6 * sev + 1.5 * liver + 0.4 * cancer
                                 + 0.3 * massive)
    m["ast_max"] = lft
    m["alt_max"] = lft & (ro.random(n) < 0.995)
    m["bilirubin_max"] = lft & (ro.random(n) < 0.97)
    m["albumin_min"] = np.where(lft, ro.random(n) < 0.88, ro.random(n) < 0.08)

    m["ldh_max"] = ro.random(n) < sigmoid(logit(0.17) + 0.5 * sev + 0.6 * cancer
                                          + 0.8 * (hct < 30) + 0.6 * (plats < 100)
                                          + 0.7 * lft - 0.5)
    abn_lft = (ast > 80) | (alt > 80)
    m["lipase_max"] = ro.random(n) < sigmoid(logit(0.11) + 0.3 * sev + 0.7 * (lft & abn_lft)
                                             + 0.3 * lft - 0.2)

    vals = {
        "age": np.round(age).astype(int), "male": male,
        "wbc_max": np.round(wbc, 1), "hematocrit_min": np.round(hct, 1),
        "platelets_min": np.round(plats).astype(int), "bun_max": np.round(bun).astype(int),
        "creatinine_max": np.round(cr, 2), "glucose_max": np.round(glu).astype(int),
        "calcium_min": np.round(ca, 1), "sodium_min": na.astype(int),
        "potassium_max": np.round(k, 1), "bicarbonate_min": np.round(bic).astype(int),
        "aniongap_max": ag.astype(int), "lactate_max": np.round(lac, 1),
        "ast_max": np.round(ast).astype(int), "alt_max": np.round(alt).astype(int),
        "bilirubin_max": np.round(bili, 1), "albumin_min": np.round(alb, 1),
        "ldh_max": np.round(ldh).astype(int), "inr_max": np.round(inr, 1),
        "lipase_max": np.round(lip).astype(int), "outcome": outcome,
    }
    return vals, m, p_death


def write_csv(path, vals, m, n):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        cols = [vals[c].tolist() for c in COLUMNS]
        masks = [m.get(c) for c in COLUMNS]
        masks = [mk.tolist() if mk is not None else None for mk in masks]
        for i in range(n):
            row = []
            for j in range(len(COLUMNS)):
                if masks[j] is not None and not masks[j][i]:
                    row.append("")
                else:
                    row.append(cols[j][i])
            w.writerow(row)


def main():
    if len(sys.argv) != 3:
        print("usage: python simulador.py N saida.csv")
        sys.exit(1)
    n = int(sys.argv[1])
    vals, m, _ = simulate(n)
    write_csv(sys.argv[2], vals, m, n)


if __name__ == "__main__":
    main()
