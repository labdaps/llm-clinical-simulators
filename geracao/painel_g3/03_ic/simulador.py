"""Knowledge-only simulator: adult ICU patients with principal discharge diagnosis of
heart failure, still in the ICU at 30 h. Labs summarise the first 24 h (most abnormal
value); outcome = in-hospital death.

Structure (generative / causal):
  1. Latent state: clinical phenotype (case mix), global severity, chronic comorbid
     state (CKD/ESRD, diabetes, anticoagulation, liver disease, frailty/malnutrition,
     cancer) and acute organ dysfunctions (hypoperfusion, hepatic congestion/ischaemia,
     AKI, inflammation/infection, haemodilution/bleeding).
  2. Labs conditional on latents, log-normal / skewed, shared noise to induce
     correlations, clipped to physiological bounds.
  3. Outcome: Bernoulli(logistic(latent + lab terms)).
  4. Test ordering: panel-level and test-level measurement probabilities as a function
     of latent state (clinical suspicion), drawn from a SEPARATE random stream.

Usage: python simulador.py N output.csv
Only stdlib + numpy. Deterministic (fixed seeds).
"""
import csv
import sys

import numpy as np

SEED_PATIENT = 20261016
SEED_ORDERING = 777001

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
    "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
    "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome",
]

# Phenotypes (case mix of HF patients in an ICU, after excluding <30 h stays)
#   0 ADHF, congestion-predominant ("warm-wet"), often with hypertension/volume
#   1 Low-output / cardiogenic shock ("cold-wet"), inotropes, MCS
#   2 ACS-related HF (ischaemic, troponin-positive)
#   3 Arrhythmia-precipitated HF (AF with RVR, VT)
#   4 HF with respiratory failure / infection precipitant (pneumonia, sepsis overlap)
#   5 Right-sided / biventricular congestion predominant (pulm. HTN, cardiorenal, hepatic)
PHENO_P = np.array([0.36, 0.12, 0.13, 0.13, 0.17, 0.09])
#                     sev   perf  infl  hepc  aki   isch
PHENO_SHIFT = np.array([
    [-0.30, -0.40, -0.20, 0.00, 0.00, 0.00],   # ADHF
    [ 1.10,  1.60,  0.20, 0.60, 0.80, 0.90],   # cardiogenic shock
    [ 0.20,  0.30,  0.00, 0.00, 0.10, 0.20],   # ACS
    [-0.10,  0.00, -0.10, 0.10, 0.00, 0.00],   # arrhythmia
    [ 0.50,  0.40,  1.40, 0.10, 0.30, 0.10],   # respiratory/infection
    [ 0.40,  0.20,  0.00, 1.20, 0.60, 0.20],   # right-sided congestion
])


def clip(x, lo, hi):
    return np.clip(x, lo, hi)


def simulate(n):
    rng = np.random.default_rng(SEED_PATIENT)

    # ---------------- 1. Latent state ----------------
    pheno = rng.choice(len(PHENO_P), size=n, p=PHENO_P)
    sh = PHENO_SHIFT[pheno]

    # Demographics. HF ICU: older, slight male excess; shock/ACS younger and more male.
    age = rng.normal(71.0, 13.0, n)
    age += np.where(pheno == 1, -6.0, 0.0) + np.where(pheno == 2, -2.0, 0.0)
    age += np.where(pheno == 3, 3.0, 0.0)
    age = clip(age, 18.0, 99.0)
    p_male = 0.55 + np.where(np.isin(pheno, [1, 2]), 0.10, 0.0)
    male = (rng.random(n) < p_male).astype(int)
    agez = (age - 70.0) / 13.0

    # Chronic comorbid state
    diabetes = rng.random(n) < 0.42
    esrd = rng.random(n) < 0.06                         # on chronic dialysis
    ckd_lat = rng.normal(0.0, 1.0, n) + 0.35 * agez + 0.35 * diabetes  # eGFR loss
    ckd_lat = np.where(esrd, 3.0 + rng.normal(0, 0.3, n), ckd_lat)
    p_af = clip(0.30 + 0.08 * agez + np.where(pheno == 3, 0.50, 0.0), 0.02, 0.95)
    af = rng.random(n) < p_af
    # oral anticoagulation with a VKA (warfarin) raises INR; DOAC modest
    vka = af & (rng.random(n) < 0.45)
    doac = af & ~vka & (rng.random(n) < 0.40)
    liver_dz = rng.random(n) < 0.04                      # cirrhosis (incl. cardiac)
    cancer = rng.random(n) < 0.08
    frail = rng.normal(0.0, 1.0, n) + 0.4 * agez + 0.4 * cancer + 0.3 * esrd  # malnutrition
    copd = rng.random(n) < 0.25

    # Global acute severity and organ-dysfunction latents (correlated through sev)
    sev = rng.normal(0.0, 1.0, n) + sh[:, 0] + 0.15 * agez
    perf = 0.45 * sev + rng.normal(0, 0.8, n) + sh[:, 1]          # hypoperfusion
    infl = 0.25 * sev + rng.normal(0, 0.9, n) + sh[:, 2]          # inflammation/infection
    hepc = 0.30 * sev + rng.normal(0, 0.9, n) + sh[:, 3]          # hepatic congestion
    isch = 0.6 * np.maximum(perf, 0) + rng.normal(0, 0.6, n) + sh[:, 5]  # ischaemic hepatitis
    isch = np.where(rng.random(n) < 0.04, isch + 2.0, isch)        # occasional shock liver
    aki = 0.30 * sev + 0.35 * perf + 0.25 * hepc + rng.normal(0, 0.8, n) + sh[:, 4]
    aki = np.where(esrd, 0.0, aki)
    hypona = 0.35 * hepc + 0.25 * sev + rng.normal(0, 0.9, n)      # neurohormonal
    bleed = rng.random(n) < (0.05 + 0.04 * (vka | doac) + 0.04 * (pheno == 2))

    # ---------------- 2. Labs ----------------
    z = lambda: rng.normal(0.0, 1.0, n)

    # Renal: creatinine from chronic + acute components
    cr_base = np.where(male == 1, 1.05, 0.85) * np.exp(0.38 * np.maximum(ckd_lat, -1.0))
    creat = cr_base * np.exp(0.22 * np.maximum(aki, -0.5) + 0.12 * z())
    creat = np.where(esrd, rng.lognormal(np.log(6.0), 0.3, n), creat)
    creat = clip(creat, 0.3, 16.0)
    # BUN: tracks creatinine; ratio raised by low output/diuresis, bleeding, age
    bun = 17.0 * (creat / 1.0) ** 0.80 * np.exp(0.10 * perf + 0.08 * hepc + 0.06 * agez
                                                + 0.35 * bleed + 0.22 * z())
    bun = np.where(esrd, rng.lognormal(np.log(45.0), 0.35, n), bun)
    bun = clip(bun, 3.0, 250.0)

    # Electrolytes / acid-base. Shared acidosis noise links bicarb, AG, lactate.
    acid_noise = z()
    lac = np.exp(np.log(1.4) + 0.45 * np.maximum(perf, -1.0) + 0.12 * infl
                 + 0.20 * isch * (isch > 1) + 0.25 * acid_noise + 0.25 * z())
    lac = clip(lac, 0.3, 25.0)
    egfr_term = np.log(creat)
    ag = (12.0 + 2.6 * np.log(lac / 1.4) + 0.35 * (lac - 1.4) + 1.6 * egfr_term + 1.0 * diabetes * (rng.random(n) < 0.05) * 8
          + 1.8 * z())
    ag = clip(np.round(ag), 3.0, 45.0)
    bicarb = (24.5 - 2.2 * np.log(lac / 1.4) - 0.30 * (lac - 1.4) - 1.6 * egfr_term + 2.0 * copd * (rng.random(n) < 0.5)
              + 1.0 * (sh[:, 0] < 0) - 0.6 * acid_noise + 2.6 * z())
    bicarb = clip(np.round(bicarb), 5.0, 45.0)
    sodium = 138.5 - 2.6 * np.maximum(hypona, 0) - 0.6 * hypona + 2.4 * z()
    sodium = clip(np.round(sodium), 108.0, 162.0)
    potassium = (4.35 + 0.28 * np.log(creat / 1.0) / 0.5 + 0.12 * perf + 0.30 * esrd
                 + 0.45 * np.abs(z()) * (rng.random(n) < 0.5) + 0.35 * z())
    potassium = clip(np.round(potassium, 1), 2.4, 8.5)
    glucose = np.exp(np.log(138.0) + 0.38 * diabetes + 0.06 * sev + 0.06 * perf
                     + 0.08 * infl + 0.25 * z())
    glucose = clip(np.round(glucose), 40.0, 1200.0)

    # Nutrition / albumin, calcium (correlated: total Ca tracks albumin)
    alb = (3.35 - 0.28 * frail - 0.12 * sev - 0.10 * infl - 0.15 * liver_dz
           - 0.15 * hepc + 0.30 * z())
    alb = clip(np.round(alb, 1), 1.0, 5.2)
    calcium = (8.6 + 0.55 * (alb - 3.35) - 0.12 * np.maximum(aki, 0) - 0.10 * esrd
               + 0.35 * z())
    calcium = clip(np.round(calcium, 1), 5.0, 13.0)

    # Haematology
    wbc = np.exp(np.log(9.2) + 0.30 * infl + 0.08 * sev + 0.10 * (pheno == 2)
                 + 0.30 * z())
    wbc = np.where(cancer & (rng.random(n) < 0.15), wbc * rng.lognormal(-0.8, 0.5, n), wbc)
    wbc = clip(np.round(wbc, 1), 0.2, 90.0)
    hct = (34.5 + 3.0 * (male - 0.5) - 1.6 * np.maximum(ckd_lat, 0) - 2.0 * esrd
           - 1.0 * frail - 4.5 * bleed - 0.6 * sev - 0.5 * cancer + 4.2 * z())
    hct = clip(np.round(hct, 1), 14.0, 58.0)
    plt = np.exp(np.log(205.0) - 0.10 * sev - 0.12 * infl * (infl > 1) - 0.12 * hepc
                 - 0.45 * liver_dz - 0.15 * (pheno == 1) + 0.36 * z())
    plt = clip(np.round(plt), 5.0, 900.0)

    # Liver
    shared_liv = z()
    ast = np.exp(np.log(30.0) + 0.55 * np.maximum(isch, 0) + 0.15 * hepc
                 + 0.35 * shared_liv + 0.30 * z())
    ast = np.where(isch > 2.0, ast * np.exp(0.8 * (isch - 2.0)), ast)
    ast = clip(np.round(ast), 6.0, 15000.0)
    alt = np.exp(np.log(ast) - 0.40 + 0.06 * np.log(ast / 30.0) + 0.40 * z()
                 + 0.15 * shared_liv)
    alt = clip(np.round(alt), 4.0, 12000.0)
    bili = np.exp(np.log(0.75) + 0.33 * hepc + 0.12 * np.maximum(isch, 0)
                  + 0.6 * liver_dz + 0.10 * sev + 0.40 * z())
    bili = clip(np.round(bili, 1), 0.1, 40.0)
    ldh = np.exp(np.log(270.0) + 0.30 * np.maximum(isch, 0) + 0.10 * sev
                 + 0.10 * hepc + 0.35 * (ast > 1000) + 0.10 * cancer + 0.30 * z())
    ldh = clip(np.round(ldh), 80.0, 12000.0)
    # Coagulation
    inr_base = np.exp(np.log(1.12) + 0.10 * hepc + 0.12 * np.maximum(isch, 0)
                      + 0.35 * liver_dz + 0.05 * sev + 0.10 * z())
    inr_vka = rng.lognormal(np.log(2.2), 0.35, n) * np.exp(0.10 * hepc)
    inr = np.where(vka, inr_vka, inr_base) * np.where(doac, 1.12, 1.0)
    inr = clip(np.round(inr, 1), 0.8, 15.0)
    # Lipase: mostly normal; raised by low perfusion/mesenteric ischaemia, renal failure
    lipase = np.exp(np.log(32.0) + 0.25 * np.maximum(perf, 0) + 0.30 * np.log(creat)
                    + 0.6 * z())
    lipase = np.where(rng.random(n) < 0.015, lipase * rng.lognormal(2.0, 0.6, n), lipase)
    lipase = clip(np.round(lipase), 3.0, 6000.0)

    # ---------------- 3. Outcome (in-hospital death) ----------------
    # Intercept tuned so that the marginal in-hospital mortality is about 15 %
    # (ICU HF patients surviving the first 30 h; cardiogenic-shock subset ~35-40 %).
    eta = (-3.10
           + 0.38 * sev                         # residual unmeasured severity
           + 0.25 * (pheno == 1) + 0.15 * (pheno == 4)
           + 0.030 * (age - 70.0)
           + 0.40 * cancer + 0.15 * liver_dz + 0.25 * np.maximum(frail, 0)
           + 0.45 * np.log(bun / 25.0)
           + 0.10 * np.log(creat / 1.2)
           + 0.06 * np.maximum(135.0 - sodium, 0)
           + 0.35 * np.log(lac / 1.5)
           + 0.035 * np.maximum(22.0 - bicarb, 0)
           + 0.03 * np.maximum(ag - 14.0, 0)
           + 0.20 * np.maximum(potassium - 5.0, 0)
           - 0.45 * (alb - 3.3)
           + 0.20 * np.log(bili / 0.8)
           + 0.12 * np.log(ast / 35.0)
           + 0.30 * np.log(inr_base / 1.1)       # non-anticoagulant coagulopathy
           + 0.25 * np.log(wbc / 9.0)
           - 0.25 * np.log(plt / 200.0)
           - 0.015 * (hct - 33.0)
           + 0.06 * np.log(glucose / 140.0)
           + 0.10 * np.log(ldh / 270.0))
    p_death = 1.0 / (1.0 + np.exp(-eta))
    outcome = (rng.random(n) < p_death).astype(int)

    labs = {
        "wbc_max": wbc, "hematocrit_min": hct, "platelets_min": plt, "bun_max": bun,
        "creatinine_max": np.round(creat, 1), "glucose_max": glucose,
        "calcium_min": calcium, "sodium_min": sodium, "potassium_max": potassium,
        "bicarbonate_min": bicarb, "aniongap_max": ag, "lactate_max": np.round(lac, 1),
        "ast_max": ast, "alt_max": alt, "bilirubin_max": bili, "albumin_min": alb,
        "ldh_max": ldh, "inr_max": inr, "lipase_max": lipase,
    }

    # ---------------- 4. Test ordering (separate stream) ----------------
    ro = np.random.default_rng(SEED_ORDERING)
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))
    u = lambda: ro.random(n)
    sick = sev + 0.5 * perf          # how sick the patient looks at the bedside
    shock_susp = perf + 0.6 * infl * (infl > 0.5) + 0.8 * (pheno == 1)
    liver_susp = hepc + 0.5 * isch + 0.6 * liver_dz + 0.3 * (pheno == 5)

    # Basic metabolic panel: drawn together, essentially universal in the ICU.
    bmp = u() < 0.985
    # Complete blood count: drawn together, essentially universal.
    cbc = u() < 0.98
    # Calcium: on the ICU "chem-10" with Mg/Phos most mornings; occasional omission.
    calc_m = bmp & (u() < sig(2.0 + 0.4 * sick))
    # Coagulation: routine on admission to many ICUs; near-certain if on warfarin,
    # in shock, before procedures (ACS/cath, lines) or if liver disease.
    inr_m = u() < sig(0.5 + 2.5 * vka + 0.6 * sick + 0.5 * (pheno == 2)
                      + 0.8 * (pheno == 1) + 0.6 * liver_dz + 0.3 * doac)
    # Lactate: ordered on suspicion of hypoperfusion / sepsis.
    lac_m = u() < sig(-0.9 + 1.1 * shock_susp + 0.3 * sev)
    # Hepatic function panel (AST, ALT, bilirubin) drawn together, on suspicion of
    # congestion/ischaemia, shock, or as part of an admission panel.
    lft = u() < sig(-0.2 + 0.6 * liver_susp + 0.5 * sick + 0.4 * (pheno == 1))
    ast_m = lft & (u() < 0.99)
    alt_m = lft & (u() < 0.99)
    bili_m = lft & (u() < 0.985)
    bili_m |= (~lft) & (u() < 0.03)
    # Albumin: often bundled with the LFT/comprehensive panel, rarely ordered alone.
    alb_m = np.where(lft, u() < 0.75, u() < 0.10)
    # LDH: on suspicion of haemolysis (MCS devices), shock liver, malignancy.
    ldh_m = u() < sig(-2.2 + 0.7 * lft + 0.6 * shock_susp + 0.8 * (pheno == 1)
                      + 0.5 * cancer + 0.4 * isch)
    # Lipase: ordered only on abdominal suspicion (pain, raised LFTs, shock).
    lip_m = u() < sig(-2.6 + 0.9 * lft + 0.35 * shock_susp + 0.3 * liver_susp)

    meas = {
        "wbc_max": cbc, "hematocrit_min": cbc, "platelets_min": cbc,
        "bun_max": bmp, "creatinine_max": bmp, "glucose_max": bmp,
        "calcium_min": calc_m, "sodium_min": bmp, "potassium_max": bmp,
        "bicarbonate_min": bmp, "aniongap_max": bmp, "lactate_max": lac_m,
        "ast_max": ast_m, "alt_max": alt_m, "bilirubin_max": bili_m,
        "albumin_min": alb_m, "ldh_max": ldh_m, "inr_max": inr_m, "lipase_max": lip_m,
    }
    return np.round(age).astype(int), male, labs, meas, outcome


def fmt(v):
    if float(v).is_integer():
        return str(int(v))
    return f"{v:.1f}"


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python simulador.py N output.csv")
    n = int(sys.argv[1])
    out = sys.argv[2]
    age, male, labs, meas, outcome = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for i in range(n):
            row = [str(age[i]), str(male[i])]
            for c in COLUMNS[2:-1]:
                row.append(fmt(labs[c][i]) if meas[c][i] else "")
            row.append(str(outcome[i]))
            w.writerow(row)


if __name__ == "__main__":
    main()
