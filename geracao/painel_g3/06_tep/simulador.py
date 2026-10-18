"""Knowledge-only simulator: adult ICU patients with principal diagnosis of
pulmonary embolism (PE), still in the ICU 30 h after admission.

Usage:  python simulador.py N saida.csv

Structure
  1. Latent state  : PE risk class (high-risk/massive, intermediate/submassive,
                     lower-risk), pre-ICU cardiac arrest, thrombolysis, context
                     (active cancer, post-operative, sepsis, CKD, cirrhosis,
                     diabetes, chronic warfarin) and continuous organ-dysfunction
                     factors (hypoperfusion, RV-failure hepatic congestion,
                     inflammation, renal injury, chronic illness/malnutrition).
  2. Labs          : conditional on the latents, log-normal for skewed labs,
                     shared factors + shared noise to induce correlations,
                     clipped to physiological bounds.
  3. Outcome       : in-hospital death, logistic in latents and (true) labs.
  4. Ordering      : separate RNG stream; routine panels (BMP, CBC) drawn
                     together, LFT panel together, INR/lactate/LDH/lipase on
                     indication/suspicion that grows with severity.
Only Python stdlib + numpy. Fixed seed -> deterministic output.
"""
import csv
import sys

import numpy as np

SEED = 20261016

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min",
    "potassium_max", "bicarbonate_min", "aniongap_max", "lactate_max",
    "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max",
    "inr_max", "lipase_max", "outcome",
]

DECIMALS = {
    "age": 0, "male": 0, "wbc_max": 1, "hematocrit_min": 1,
    "platelets_min": 0, "bun_max": 0, "creatinine_max": 1, "glucose_max": 0,
    "calcium_min": 1, "sodium_min": 0, "potassium_max": 1,
    "bicarbonate_min": 0, "aniongap_max": 0, "lactate_max": 1, "ast_max": 0,
    "alt_max": 0, "bilirubin_max": 1, "albumin_min": 1, "ldh_max": 0,
    "inr_max": 1, "lipase_max": 0, "outcome": 0,
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_lat, s_ord = ss.spawn(2)
    rng = np.random.default_rng(s_lat)      # latents, labs, outcome
    rng_o = np.random.default_rng(s_ord)    # test-ordering model only

    # ------------------------------------------------------------------
    # 1. Latent state
    # ------------------------------------------------------------------
    age = np.clip(rng.normal(63, 15.5, n), 18, 98)
    male = (rng.random(n) < 0.49).astype(int)

    # PE risk class among ICU patients alive at 30 h (early deaths already
    # removed, which thins the high-risk class).
    u = rng.random(n)
    massive = (u < 0.13).astype(float)                 # shock / high-risk
    submassive = ((u >= 0.13) & (u < 0.60)).astype(float)  # RV strain
    lowrisk = 1.0 - massive - submassive               # ICU for other reasons

    arrest = (rng.random(n) < 0.02 + 0.20 * massive + 0.03 * submassive).astype(float)
    lysis = (rng.random(n) < 0.03 + 0.45 * massive + 0.15 * submassive).astype(float)

    agez = (age - 63) / 15.5
    cancer = (rng.random(n) < sigmoid(-1.25 + 0.35 * agez)).astype(float)
    metastatic = cancer * (rng.random(n) < 0.45)
    postop = (rng.random(n) < 0.18).astype(float)
    sepsis = (rng.random(n) < 0.08 + 0.10 * lowrisk + 0.05 * cancer).astype(float)
    ckd = (rng.random(n) < sigmoid(-2.3 + 0.6 * agez)).astype(float)
    cirrhosis = (rng.random(n) < 0.025).astype(float)
    diabetes = (rng.random(n) < sigmoid(-1.3 + 0.3 * agez)).astype(float)
    warfarin = (rng.random(n) < 0.07 + 0.03 * (age > 70)).astype(float)
    chemo_marrow = cancer * (rng.random(n) < 0.15)     # cytopenic from chemo
    pancreatitis = (rng.random(n) < 0.008).astype(float)

    # Continuous organ-dysfunction factors
    hypo = (1.7 * massive + 0.55 * submassive + 1.3 * arrest + 0.8 * sepsis
            + rng.normal(0, 0.65, n))                     # hypoperfusion
    hypo_p = np.maximum(hypo, 0.0)
    hep = (1.1 * massive + 0.45 * submassive + 0.9 * arrest
           + 0.3 * sepsis + rng.normal(0, 0.6, n))       # RV congestion / ischemic liver
    hep_p = np.maximum(hep, 0.0)
    infl = (1.1 * sepsis + 0.35 * postop + 0.35 * massive + 0.5 * arrest
            + 0.2 * cancer + rng.normal(0, 0.6, n))
    aki = 0.55 * hypo_p + 0.25 * sepsis + rng.normal(0, 0.45, n)
    aki_p = np.maximum(aki, 0.0)
    chron = (0.8 * cancer + 0.5 * metastatic + 0.5 * sepsis + 0.6 * cirrhosis
             + 0.15 * agez + 0.2 * ckd + rng.normal(0, 0.55, n))
    unmeasured = rng.normal(0, 0.55, n)                 # frailty / goals of care

    # ------------------------------------------------------------------
    # 2. Laboratory values (true values; ordering decides visibility)
    # ------------------------------------------------------------------
    def lnorm(median, logshift, sd):
        return median * np.exp(logshift + rng.normal(0, sd, n))

    # Blood counts
    wbc = lnorm(10.0, 0.22 * infl + 0.12 * hypo_p + 0.25 * arrest
                - 0.9 * chemo_marrow, 0.30)
    wbc = np.clip(wbc, 0.2, 90)
    hct = (36.5 + 2.5 * male - 2.6 * chron - 2.5 * lysis - 1.8 * postop
           - 1.2 * ckd - 0.8 * hypo_p + rng.normal(0, 4.3, n))
    hct = np.clip(hct, 12, 62)
    plt_ = lnorm(205, -0.18 * infl - 0.12 * hypo_p - 0.65 * cirrhosis
                 - 0.9 * chemo_marrow - 0.1 * postop, 0.38)
    plt_ = np.clip(plt_, 3, 1100)

    # Renal
    creat_base = 0.82 * np.where(male == 1, 1.2, 1.0) * np.exp(
        1.0 * ckd + 0.05 * agez + rng.normal(0, 0.18, n))
    creat = creat_base * np.exp(0.45 * aki_p + rng.normal(0, 0.12, n))
    creat = np.clip(creat, 0.2, 16)
    bun = (15.5 * (creat / 0.95) ** 0.8 * np.exp(0.07 * agez + 0.08 * infl
           + rng.normal(0, 0.28, n)))
    bun = np.clip(bun, 3, 250)

    # Metabolic / perfusion
    lactate = lnorm(1.4, 0.48 * hypo_p + 0.25 * cirrhosis * hep_p, 0.38)
    lactate = np.clip(lactate, 0.3, 28)
    glucose = lnorm(128, 0.12 * hypo_p + 0.07 * infl + 0.3 * diabetes
                    + 0.08 * arrest, 0.24)
    glucose = np.clip(glucose, 40, 1300)
    egfr_term = np.log(creat / 0.9)
    bicarb = (24.0 - 3.5 * np.log(lactate) - 1.1 * np.maximum(egfr_term, 0)
              - 0.8 * sepsis + rng.normal(0, 2.4, n))
    bicarb = np.clip(bicarb, 4, 45)
    albumin = (3.45 - 0.33 * chron - 0.15 * infl - 0.12 * hypo_p
               + rng.normal(0, 0.40, n))
    albumin = np.clip(albumin, 0.9, 5.3)
    aniongap = (12.5 + 1.6 * (lactate - 1.4) + 1.2 * np.maximum(egfr_term, 0)
                + 0.6 * (albumin - 3.4) + rng.normal(0, 2.0, n))
    aniongap = np.clip(aniongap, 3, 45)
    sodium = (138.0 - 1.0 * chron - 0.6 * hypo_p - 0.8 * cirrhosis
              + rng.normal(0, 3.3, n))
    sodium = np.clip(sodium, 108, 168)
    potassium = (4.15 + 0.35 * np.maximum(egfr_term, 0) + 0.12 * hypo_p
                 + 0.1 * arrest + rng.normal(0, 0.42, n))
    potassium = np.clip(potassium, 2.4, 8.5)
    calcium = (8.45 + 0.75 * (albumin - 3.4) - 0.15 * hypo_p
               - 0.1 * np.maximum(egfr_term, 0) + rng.normal(0, 0.45, n))
    calcium = np.clip(calcium, 4.5, 13.5)

    # Liver (congestive / ischemic hepatopathy from RV failure)
    e_liv = rng.normal(0, 0.5, n)
    ast = 27 * np.exp(0.75 * hep_p + 0.55 * np.maximum(hep - 1.6, 0) * 2.0
                      + 0.5 * cirrhosis + 0.15 * cancer + e_liv
                      + rng.normal(0, 0.25, n))
    ast = np.clip(ast, 6, 15000)
    alt = 24 * np.exp(0.68 * hep_p + 0.50 * np.maximum(hep - 1.6, 0) * 2.0
                      + 0.1 * cirrhosis + 0.8 * e_liv + rng.normal(0, 0.35, n))
    alt = np.clip(alt, 4, 12000)
    bili = lnorm(0.65, 0.35 * hep_p + 1.1 * cirrhosis + 0.25 * sepsis
                 + 0.1 * lysis, 0.45)
    bili = np.clip(bili, 0.1, 40)
    ldh = 245 * np.exp(0.3 * hep_p + 0.22 * hypo_p + 0.25 * massive
                       + 0.12 * submassive + 0.3 * metastatic + 0.4 * e_liv
                       + rng.normal(0, 0.3, n))
    ldh = np.clip(ldh, 90, 20000)

    # Coagulation (heparin barely moves INR; warfarin and liver do)
    inr = 1.1 * np.exp(0.07 * hypo_p + 0.10 * hep_p + 0.45 * cirrhosis
                       + 0.08 * sepsis + rng.normal(0, 0.08, n))
    inr_w = 2.3 * np.exp(rng.normal(0, 0.35, n))
    inr = np.where(warfarin == 1, np.maximum(inr, inr_w), inr)
    inr = np.clip(inr, 0.8, 15)

    lipase = lnorm(32, 0.3 * np.maximum(egfr_term, 0) + 0.18 * hypo_p
                   + 2.4 * pancreatitis, 0.6)
    lipase = np.clip(lipase, 3, 6000)

    # ------------------------------------------------------------------
    # 3. Outcome: in-hospital death
    # ------------------------------------------------------------------
    logit = (
        -4.15
        + 0.40 * agez
        + 0.70 * massive + 0.25 * submassive
        + 1.00 * arrest
        + 0.55 * cancer + 0.70 * metastatic
        + 0.55 * sepsis + 0.55 * cirrhosis + 0.15 * ckd
        - 0.20 * postop
        + 0.60 * np.log(lactate / 1.4)
        + 0.40 * np.log(bun / 16)
        + 0.15 * np.log(creat / 0.9)
        + 0.35 * np.log(bili / 0.65)
        - 0.55 * (albumin - 3.4)
        - 0.04 * (bicarb - 24)
        + 0.30 * np.log(wbc / 10)
        - 0.25 * np.log(plt_ / 200)
        + 0.15 * np.log(ast / 27)
        + 0.30 * np.log(np.where(warfarin == 1, 1.1, inr) / 1.1)
        + 0.04 * np.maximum(134 - sodium, 0)
        - 0.02 * (hct - 35)
        + 0.10 * np.log(glucose / 128)
        + 0.15 * np.maximum(potassium - 5.0, 0)
        + unmeasured
    )
    outcome = (rng.random(n) < sigmoid(logit)).astype(int)

    # ------------------------------------------------------------------
    # 4. Test-ordering model (separate stream rng_o)
    # ------------------------------------------------------------------
    sick = hypo + 0.5 * hep + 0.4 * infl            # what the team perceives
    intensity = rng_o.normal(0, 0.5, n)             # per-patient ordering habit

    def draw(p):
        return rng_o.random(n) < np.clip(p, 0, 1)

    # Basic metabolic panel: BUN, creat, glucose, Na, K, HCO3, AG together.
    bmp = draw(sigmoid(4.0 + 0.5 * sick))
    calcium_m = bmp & draw(0.93 + 0.0 * sick)       # sometimes not added
    # CBC: WBC, Hct, Plt together.
    cbc = draw(sigmoid(4.2 + 0.5 * sick))
    # Coagulation: near routine on PE admission (anticoagulation work-up),
    # nearly certain with warfarin, lysis or severe illness.
    coag = draw(sigmoid(1.6 + 0.55 * sick + 2.5 * warfarin + 2.0 * lysis
                        + 0.8 * cirrhosis + 0.6 * intensity))
    # Lactate: on suspicion of hypoperfusion / sepsis.
    lact_m = draw(sigmoid(-0.55 + 0.95 * hypo + 0.9 * sepsis + 1.0 * massive
                          + 0.8 * arrest + 0.7 * intensity))
    # Hepatic panel: AST, ALT, bilirubin together; albumin often with it.
    lft = draw(sigmoid(-0.1 + 0.65 * sick + 0.9 * cirrhosis + 0.5 * cancer
                       + 0.4 * sepsis + 0.8 * intensity))
    ast_m = lft & draw(0.99)
    alt_m = lft & draw(0.99)
    bili_m = lft & draw(0.97)
    alb_m = (lft & draw(0.78)) | (~lft & draw(0.07))
    # LDH: on suspicion (hemolysis work-up, malignancy, PE risk, shock).
    ldh_m = draw(sigmoid(-2.3 + 0.45 * sick + 0.5 * cancer + 0.9 * lft
                         + 0.6 * intensity))
    # Lipase: abdominal complaints / unexplained shock; partly with LFTs.
    lip_m = draw(sigmoid(-3.0 + 0.35 * sick + 0.8 * lft + 3.0 * pancreatitis
                         + 0.5 * intensity))

    masks = {
        "wbc_max": cbc, "hematocrit_min": cbc, "platelets_min": cbc,
        "bun_max": bmp, "creatinine_max": bmp, "glucose_max": bmp,
        "calcium_min": calcium_m, "sodium_min": bmp, "potassium_max": bmp,
        "bicarbonate_min": bmp, "aniongap_max": bmp, "lactate_max": lact_m,
        "ast_max": ast_m, "alt_max": alt_m, "bilirubin_max": bili_m,
        "albumin_min": alb_m, "ldh_max": ldh_m, "inr_max": coag,
        "lipase_max": lip_m,
    }
    values = {
        "age": np.floor(age), "male": male, "wbc_max": wbc,
        "hematocrit_min": hct, "platelets_min": plt_, "bun_max": bun,
        "creatinine_max": creat, "glucose_max": glucose,
        "calcium_min": calcium, "sodium_min": sodium,
        "potassium_max": potassium, "bicarbonate_min": bicarb,
        "aniongap_max": aniongap, "lactate_max": lactate, "ast_max": ast,
        "alt_max": alt, "bilirubin_max": bili, "albumin_min": albumin,
        "ldh_max": ldh, "inr_max": inr, "lipase_max": lipase,
        "outcome": outcome,
    }
    return values, masks


def fmt(x, d):
    if d == 0:
        return str(int(round(float(x))))
    return f"{float(x):.{d}f}"


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python simulador.py N saida.csv")
    n = int(sys.argv[1])
    out = sys.argv[2]
    values, masks = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            row = []
            for c in COLUMNS:
                m = masks.get(c)
                if m is not None and not m[i]:
                    row.append("")
                else:
                    row.append(fmt(values[c][i], DECIMALS[c]))
            w.writerow(row)


if __name__ == "__main__":
    main()
