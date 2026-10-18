"""Knowledge-only simulator: adult ICU survivors (ICU stay >= 30 h), labs from the
first 24 h of ICU, outcome = 30-day all-cause readmission to the same hospital.

Generative structure
  1. Latents: admission category (case mix), age, sex, chronic comorbidities
     (CKD, CHF, diabetes, cirrhosis, active malignancy, COPD, anticoagulation),
     frailty, acute severity, and organ-dysfunction latents (shock/hypoperfusion,
     inflammation, AKI, liver injury, coagulopathy, hemolysis/bleeding).
  2. Labs conditional on latents (log-normal / skewed, shared latents induce
     correlation, physiological clipping).
  3. Outcome: logistic in chronic burden, frailty, case mix and labs.
  4. Ordering model (independent random stream): panel-level draws (CBC, BMP,
     hepatic panel, coagulation, lactate/blood gas, LDH, lipase) whose
     probabilities depend on case mix and on clinician suspicion (severity).

Usage: python simulador.py N saida.csv
Only the standard library and numpy are used; output is deterministic.
"""
import csv
import sys

import numpy as np

SEED = 20261017

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min",
    "potassium_max", "bicarbonate_min", "aniongap_max", "lactate_max",
    "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max", "inr_max",
    "lipase_max", "outcome",
]

# Admission categories (case mix of a US tertiary academic ICU, survivors who
# stayed >= 30 h). Fields: name, prob, age mean, age sd, P(male), severity shift
GROUPS = [
    ("cardiac_surgery",   0.13, 66, 11, 0.70, -0.3),
    ("sepsis",            0.16, 65, 16, 0.52, 0.6),
    ("respiratory",       0.12, 64, 16, 0.50, 0.3),
    ("cardiac_medical",   0.12, 68, 14, 0.58, 0.0),
    ("neuro",             0.11, 62, 17, 0.52, -0.2),
    ("gi_bleed",          0.06, 62, 16, 0.58, 0.0),
    ("liver",             0.03, 55, 11, 0.62, 0.5),
    ("trauma",            0.07, 48, 20, 0.70, 0.0),
    ("general_surgery",   0.09, 63, 14, 0.52, -0.1),
    ("metabolic_tox",     0.06, 44, 17, 0.52, -0.2),
    ("pancreatitis",      0.02, 52, 16, 0.55, 0.3),
    ("renal_other",       0.03, 63, 16, 0.55, 0.2),
]
G = {g[0]: i for i, g in enumerate(GROUPS)}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def lognorm(rng, median, sigma, n):
    return median * np.exp(sigma * rng.standard_normal(n))


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_lat, s_lab, s_out, s_ord = ss.spawn(4)
    rl = np.random.default_rng(s_lat)   # latent state
    rb = np.random.default_rng(s_lab)   # lab noise
    ro = np.random.default_rng(s_out)   # outcome
    rm = np.random.default_rng(s_ord)   # ordering (missingness) model

    # ------------------------------------------------------------------ 1. latents
    probs = np.array([g[1] for g in GROUPS])
    probs = probs / probs.sum()
    grp = rl.choice(len(GROUPS), size=n, p=probs)
    is_ = {k: (grp == v) for k, v in G.items()}

    age_mu = np.array([g[2] for g in GROUPS])[grp]
    age_sd = np.array([g[3] for g in GROUPS])[grp]
    age = np.clip(np.round(age_mu + age_sd * rl.standard_normal(n)), 18, 91)
    male = (rl.random(n) < np.array([g[4] for g in GROUPS])[grp]).astype(int)
    a = (age - 62.0) / 15.0  # standardized age

    # frailty: age-related, partly shared with comorbidity burden
    frail = 0.45 * a + 0.9 * rl.standard_normal(n)

    def comorb(base_logit, extra):
        return rl.random(n) < sigmoid(base_logit + extra)

    ckd = comorb(-2.3 + 0.55 * a + 0.35 * frail,
                 0.8 * is_["renal_other"] + 0.4 * is_["cardiac_medical"] + 0.3 * is_["cardiac_surgery"])
    chf = comorb(-2.2 + 0.6 * a + 0.3 * frail + 0.7 * ckd,
                 1.6 * is_["cardiac_medical"] + 0.5 * is_["cardiac_surgery"] + 0.3 * is_["respiratory"])
    dm = comorb(-1.3 + 0.25 * a + 0.5 * ckd,
                2.5 * is_["metabolic_tox"] * (rl.random(n) < 0.45) + 0.4 * is_["cardiac_surgery"])
    cirr = comorb(-4.2 + 0.1 * a,
                  6.5 * is_["liver"] + 1.6 * is_["gi_bleed"] + 0.8 * is_["pancreatitis"] + 0.3 * is_["sepsis"])
    malig = comorb(-2.4 + 0.3 * a + 0.2 * frail,
                   0.8 * is_["sepsis"] + 0.6 * is_["general_surgery"] + 0.5 * is_["respiratory"]
                   + 0.4 * is_["gi_bleed"] + 0.3 * is_["neuro"] - 0.8 * is_["cardiac_surgery"])
    copd = comorb(-2.6 + 0.4 * a + 0.3 * frail, 1.5 * is_["respiratory"] + 0.2 * is_["cardiac_medical"])
    anticoag = comorb(-2.6 + 0.5 * a + 0.8 * chf,
                      0.8 * is_["cardiac_medical"] + 0.5 * is_["neuro"] + 0.4 * is_["gi_bleed"])
    dka = is_["metabolic_tox"] & dm & (rl.random(n) < 0.75)
    ckd_stage = np.where(ckd, rl.choice([3, 4, 5], size=n, p=[0.55, 0.28, 0.17]), 0)
    dialysis = ckd & (ckd_stage == 5) & (rl.random(n) < 0.8)

    # acute severity (already conditioned on survival -> moderate spread)
    sev_shift = np.array([g[5] for g in GROUPS])[grp]
    sev = sev_shift + 0.15 * a + 0.15 * frail + 0.85 * rl.standard_normal(n)

    # organ-dysfunction latents (continuous, >= 0 roughly)
    shock = np.maximum(0, 0.7 * sev + 0.6 * is_["sepsis"] + 0.4 * is_["cardiac_surgery"]
                       + 0.3 * is_["trauma"] + 0.6 * rl.standard_normal(n) - 0.3)
    infl = (0.5 * sev + 1.2 * is_["sepsis"] + 0.6 * is_["respiratory"] + 0.6 * is_["pancreatitis"]
            + 0.5 * is_["cardiac_surgery"] + 0.4 * is_["trauma"] + 0.6 * rl.standard_normal(n))
    aki = np.maximum(0, 0.6 * sev + 0.5 * shock + 0.4 * ckd + 0.6 * is_["renal_other"]
                     + 0.4 * dka + 0.7 * rl.standard_normal(n) - 0.6)
    liver_inj = np.maximum(0, 0.9 * shock - 0.5 + 0.5 * rl.standard_normal(n))  # ischemic hepatitis
    bleed = np.maximum(0, 1.3 * is_["gi_bleed"] + 0.9 * is_["trauma"] + 0.8 * is_["cardiac_surgery"]
                       + 0.4 * is_["general_surgery"] + 0.4 * rl.standard_normal(n))
    dic = np.maximum(0, 0.6 * shock + 0.3 * is_["sepsis"] + 0.5 * rl.standard_normal(n) - 0.5)
    hemolysis = np.maximum(0, 0.5 * is_["cardiac_surgery"] + 0.4 * dic + 0.5 * rl.standard_normal(n) - 0.3)

    # ------------------------------------------------------------------ 2. labs
    z = lambda: rb.standard_normal(n)

    # WBC: inflammation, stress; malignancy/chemo -> some leukopenia
    leukopenia = malig & (rb.random(n) < 0.12)
    wbc = 8.5 * np.exp(0.28 * infl + 0.08 * shock + 0.35 * z())
    wbc = np.where(leukopenia, wbc * np.exp(-1.2 + 0.4 * z()), wbc)
    wbc = np.clip(wbc, 0.1, 80)

    # hematocrit (min): bleeding, hemodilution, chronic anemia
    hct = (36.0 + 2.0 * male - 4.0 * bleed - 1.5 * shock - 3.0 * ckd - 2.5 * malig - 3.0 * cirr
           - 1.0 * frail - 2.5 * is_["cardiac_surgery"] + 3.8 * z())
    hct = np.clip(hct, 12, 58)

    # platelets (min): consumption, sequestration, bypass, marrow
    plt = 205 * np.exp(-0.30 * dic - 0.85 * cirr - 0.35 * is_["cardiac_surgery"] - 0.12 * shock
                       - 0.25 * (malig & (rb.random(n) < 0.3)) + 0.08 * infl * is_["respiratory"]
                       + 0.38 * z())
    plt = np.clip(plt, 3, 900)

    # creatinine (max): baseline from CKD stage and sex, times AKI factor
    base_cr = np.where(ckd_stage == 0, 0.75 + 0.2 * male, 0.0)
    base_cr = np.where(ckd_stage == 3, 1.7, base_cr)
    base_cr = np.where(ckd_stage == 4, 2.9, base_cr)
    base_cr = np.where(ckd_stage == 5, 5.5, base_cr)
    base_cr = np.where(dialysis, 6.5, base_cr)
    base_cr = base_cr * np.exp(0.18 * z()) * np.where(age > 75, 1.08, 1.0)
    cr = base_cr * np.exp(0.55 * aki + 0.12 * z())
    cr = np.clip(cr, 0.2, 18)

    # BUN (max): tracks creatinine; higher ratio with GI bleed, CHF, catabolism, age
    ratio = 15.5 * np.exp(0.45 * is_["gi_bleed"] + 0.15 * chf + 0.12 * a + 0.1 * sev
                          - 0.25 * cirr + 0.25 * z())
    bun = np.clip(cr * ratio * np.where(dialysis, 0.6, 1.0), 2, 250)

    # glucose (max): diabetes, stress hyperglycemia, DKA, cardiac-surgery insulin protocol
    glu = 135 * np.exp(0.38 * dm + 0.10 * sev + 0.06 * infl + 0.22 * z())
    glu = np.where(is_["cardiac_surgery"], glu * 1.15, glu)
    glu = np.where(dka, rb.lognormal(np.log(520), 0.3, n), glu)
    glu = np.clip(glu, 45, 1500)

    # albumin (min): inflammation, cirrhosis, malignancy, frailty, dilution
    alb = (3.30 - 0.22 * infl - 0.75 * cirr - 0.25 * malig - 0.10 * frail - 0.15 * shock
           - 0.15 * ckd + 0.38 * z())
    alb = np.clip(alb, 1.0, 5.2)

    # lactate (max): hypoperfusion, liver clearance, post-bypass, DKA/toxic
    lac = 1.3 * np.exp(0.55 * shock + 0.25 * cirr + 0.25 * is_["cardiac_surgery"] + 0.2 * dka
                       + 0.15 * is_["metabolic_tox"] + 0.35 * z())
    lac = np.clip(lac, 0.3, 20)

    # bicarbonate (min): lactic, uremic, ketoacidosis; COPD compensation
    bic = (24.5 - 1.6 * (lac - 1.3) - 1.0 * aki - 1.5 * (ckd_stage >= 4) - 11.0 * dka
           + 3.0 * copd * is_["respiratory"] - 0.8 * is_["cardiac_surgery"] + 2.3 * z())
    bic = np.clip(bic, 4, 45)

    # sodium (min): cirrhosis, CHF, diuretics/SIADH (neuro); hypernatremia rarely the min
    siadh = is_["neuro"] & (rb.random(n) < 0.3)  # SIADH / cerebral salt wasting
    na = (138.0 - 4.0 * cirr - 2.0 * chf - 1.0 * malig - 3.0 * siadh
          - 1.5 * dka + 0.6 * is_["neuro"] + 3.2 * z())
    na = np.clip(np.round(na), 110, 165)

    # potassium (max): renal failure, acidosis, DKA, hemolysis
    k = (4.15 + 0.35 * aki + 0.4 * (ckd_stage >= 4) + 0.5 * dka + 0.05 * (24 - bic) / 2
         + 0.15 * hemolysis + 0.45 * z())
    k = np.clip(k, 2.5, 8.5)

    # calcium (min, total): albumin-bound, sepsis, pancreatitis, CKD, transfusion
    ca = (8.45 + 0.75 * (alb - 3.4) - 0.15 * infl - 0.7 * is_["pancreatitis"] - 0.2 * aki
          - 0.2 * bleed + 0.4 * z())
    ca = np.clip(ca, 5.0, 12.5)

    # anion gap (max): lactate, ketones, uremia, minus albumin effect
    ag = (11.5 + 1.1 * (lac - 1.3) + 1.5 * aki + 1.5 * (ckd_stage >= 4) + 12.0 * dka
          + 2.5 * (alb - 3.4) + 2.0 * z())
    ag = np.clip(np.round(ag), 3, 45)

    # liver enzymes: ischemic hepatitis, cirrhosis, bypass, trauma (muscle AST)
    liver_shared = z()
    ast = 32 * np.exp(1.2 * liver_inj + 0.6 * cirr + 0.45 * is_["cardiac_surgery"] + 0.4 * is_["trauma"]
                      + 0.25 * hemolysis + 0.1 * infl + 0.55 * liver_shared + 0.3 * z())
    alt = 26 * np.exp(1.1 * liver_inj + 0.1 * cirr + 0.05 * is_["cardiac_surgery"] + 0.2 * is_["trauma"]
                      + 0.08 * infl + 0.55 * liver_shared + 0.3 * z())
    ast = np.clip(ast, 6, 15000)
    alt = np.clip(alt, 4, 10000)

    bili = 0.65 * np.exp(1.3 * cirr + 0.25 * infl * is_["sepsis"] + 0.35 * liver_inj + 0.3 * hemolysis
                         + 0.25 * is_["cardiac_surgery"] + 0.45 * z())
    bili = np.where(cirr & (rb.random(n) < 0.35), bili * rb.lognormal(0.7, 0.5, n), bili)
    bili = np.clip(bili, 0.1, 45)

    ldh = 230 * np.exp(0.6 * hemolysis + 0.55 * liver_inj + 0.3 * malig + 0.15 * shock
                       + 0.1 * infl + 0.3 * z())
    ldh = np.clip(ldh, 90, 12000)

    inr = 1.15 * np.exp(0.42 * cirr + 0.16 * dic + 0.18 * liver_inj + 0.12 * is_["cardiac_surgery"]
                        + 0.06 * sev + 0.10 * z())
    inr = np.where(anticoag & (rb.random(n) < 0.6), inr * rb.lognormal(np.log(1.9), 0.3, n), inr)
    inr = np.clip(inr, 0.8, 12)

    lip = 32 * np.exp(0.15 * aki + 0.15 * (ckd_stage >= 4) + 0.15 * dka + 0.5 * z())
    lip = np.where(is_["pancreatitis"], rb.lognormal(np.log(700), 0.9, n), lip)
    lip = np.clip(lip, 3, 15000)

    # ------------------------------------------------------------------ 3. outcome
    # 30-day all-cause readmission of ICU survivors: chronic disease burden and
    # frailty dominate; acute severity matters less once the patient survived.
    eta = (-2.35
           + 0.12 * a
           + 0.30 * frail
           + 0.45 * chf + 0.40 * ckd + 0.30 * dialysis + 0.65 * cirr + 0.70 * malig
           + 0.20 * copd + 0.15 * dm
           + 0.10 * sev
           - 0.55 * is_["cardiac_surgery"] - 0.45 * is_["trauma"] - 0.25 * is_["neuro"]
           + 0.20 * is_["gi_bleed"] + 0.30 * dka + 0.10 * is_["metabolic_tox"]
           + 0.15 * is_["liver"] - 0.15 * is_["general_surgery"]
           # labs (physiological reserve and chronic disease markers)
           - 0.035 * (hct - 31.0)
           - 0.25 * (alb - 3.2)
           - 0.035 * (np.minimum(na, 140) - 137.0)
           + 0.18 * np.log(bun / 20.0)
           + 0.20 * np.log(bili / 0.7) * (bili > 0.7)
           + 0.25 * np.log(inr / 1.2) * (inr > 1.2)
           + 0.10 * np.log(ldh / 250.0)
           + 0.06 * np.maximum(k - 4.5, 0)
           + 0.35 * ro.standard_normal(n))  # unmeasured social / discharge factors
    outcome = (ro.random(n) < sigmoid(eta)).astype(int)

    # ------------------------------------------------------------------ 4. ordering model
    u = lambda: rm.random(n)
    suspicion = sev + 0.5 * shock  # how sick the patient looks to the team

    # Routine daily panels in an ICU: CBC and BMP essentially always drawn
    cbc_obs = u() < 0.985
    bmp_obs = u() < 0.985
    # calcium is part of BMP in most US labs; occasionally only ionized Ca reported
    ca_obs = bmp_obs & (u() < 0.95)
    # glucose: also in BMP
    # hepatic panel (AST, ALT, bilirubin, albumin) - CMP vs BMP choice
    hep_logit = (-0.2 + 0.6 * suspicion
                 + np.select([is_["liver"], is_["pancreatitis"], is_["gi_bleed"], is_["sepsis"],
                              is_["metabolic_tox"], is_["cardiac_surgery"], is_["neuro"],
                              is_["trauma"], is_["respiratory"]],
                             [4.0, 3.0, 1.5, 1.2, 0.8, -0.9, -0.5, 0.2, 0.3], 0.0)
                 + 1.5 * cirr + 0.4 * malig)
    hep_obs = u() < sigmoid(hep_logit)
    ast_obs = hep_obs & (u() < 0.995)
    alt_obs = hep_obs & (u() < 0.995)
    bili_obs = hep_obs & (u() < 0.98)
    alb_obs = (hep_obs & (u() < 0.88)) | (~hep_obs & (u() < 0.06))
    # lactate: sepsis/shock suspicion; routine in blood gases after bypass
    lac_logit = (-0.6 + 1.0 * suspicion
                 + np.select([is_["sepsis"], is_["cardiac_surgery"], is_["trauma"], is_["liver"],
                              is_["metabolic_tox"], is_["neuro"], is_["cardiac_medical"]],
                             [2.2, 2.0, 0.9, 0.6, 0.6, -0.8, -0.2], 0.0))
    lac_obs = u() < sigmoid(lac_logit)
    # coagulation panel (PT/INR): surgery, bleeding, liver, anticoagulation, stroke work-up
    inr_logit = (0.1 + 0.5 * suspicion
                 + np.select([is_["cardiac_surgery"], is_["liver"], is_["gi_bleed"], is_["trauma"],
                              is_["neuro"], is_["sepsis"], is_["metabolic_tox"]],
                             [3.0, 3.5, 2.5, 1.6, 0.9, 0.5, -0.5], 0.0)
                 + 1.5 * anticoag + 1.5 * cirr)
    inr_obs = u() < sigmoid(inr_logit)
    # LDH: ordered on suspicion of hemolysis, malignancy, liver injury, TTP/DIC
    ldh_logit = (-1.9 + 0.4 * suspicion + 1.2 * malig + 0.9 * is_["liver"] + 0.6 * cirr
                 + 0.8 * (plt < 80) + 0.6 * (hct < 25) + 0.3 * is_["sepsis"]
                 - 0.6 * is_["cardiac_surgery"])
    ldh_obs = (u() < sigmoid(ldh_logit)) & (hep_obs | (u() < 0.25))
    # lipase: abdominal complaints, pancreatitis, DKA, ED work-up
    lip_logit = (-2.2 + 0.3 * suspicion
                 + np.select([is_["pancreatitis"], is_["liver"], is_["gi_bleed"], is_["metabolic_tox"],
                              is_["general_surgery"], is_["sepsis"], is_["cardiac_surgery"]],
                             [5.5, 1.3, 1.0, 1.4, 0.6, 0.6, -1.5], 0.0)
                 + 1.0 * dka)
    lip_obs = u() < sigmoid(lip_logit)

    labs = {
        "wbc_max": (wbc, cbc_obs, 1),
        "hematocrit_min": (hct, cbc_obs, 1),
        "platelets_min": (plt, cbc_obs, 0),
        "bun_max": (bun, bmp_obs, 0),
        "creatinine_max": (cr, bmp_obs, 1),
        "glucose_max": (glu, bmp_obs, 0),
        "calcium_min": (ca, ca_obs, 1),
        "sodium_min": (na, bmp_obs, 0),
        "potassium_max": (k, bmp_obs, 1),
        "bicarbonate_min": (bic, bmp_obs, 0),
        "aniongap_max": (ag, bmp_obs, 0),
        "lactate_max": (lac, lac_obs, 1),
        "ast_max": (ast, ast_obs, 0),
        "alt_max": (alt, alt_obs, 0),
        "bilirubin_max": (bili, bili_obs, 1),
        "albumin_min": (alb, alb_obs, 1),
        "ldh_max": (ldh, ldh_obs, 0),
        "inr_max": (inr, inr_obs, 1),
        "lipase_max": (lip, lip_obs, 0),
    }
    return age.astype(int), male, labs, outcome


def fmt(v, d):
    if d == 0:
        return str(int(round(float(v))))
    return f"{float(v):.{d}f}"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    age, male, labs, outcome = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            row = [str(age[i]), str(male[i])]
            for col in COLUMNS[2:-1]:
                vals, obs, d = labs[col]
                row.append(fmt(vals[i], d) if obs[i] else "")
            row.append(str(outcome[i]))
            w.writerow(row)


if __name__ == "__main__":
    main()
