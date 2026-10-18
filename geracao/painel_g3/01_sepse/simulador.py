"""Knowledge-only simulator of an adult ICU sepsis cohort (first 24 h labs, in-hospital death).

Usage:  python simulador.py N saida.csv

Structure (generative / causal):
  1. Latent state: age, sex, infection source (pulmonary, urinary, abdominal with biliary and
     pancreatic sub-types, skin/soft tissue, bloodstream/line, unknown), comorbidities (diabetes,
     CKD with an ESRD subset, heart failure, cirrhosis, solid / haematological malignancy with
     neutropenia, anticoagulation), a continuous sepsis severity, septic shock, and organ-level
     latents (renal injury, hepatocellular injury incl. ischaemic hepatitis, DIC, fluid dilution).
  2. Labs conditional on that state (log-normal / skewed, shared latents give the correlations,
     several labs are derived from others: BUN from creatinine, bicarbonate and anion gap from
     lactate and creatinine, potassium from creatinine and bicarbonate, calcium from albumin,
     ALT from AST), clipped to physiological bounds and rounded to reporting precision.
  3. Outcome (in-hospital death) as a logistic function of latents and of the true lab values.
  4. Test ordering: panels drawn together (chemistry, CBC, hepatic panel), suspicion-driven
     tests (lactate, INR, LDH, lipase, albumin), driven by severity, source and comorbidity,
     with its own random stream. Unmeasured tests are written as empty cells.
Only Python standard library and numpy. Fixed seed, deterministic output.
"""
import csv
import sys

import numpy as np

SEED = 20261016

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max", "creatinine_max",
    "glucose_max", "calcium_min", "sodium_min", "potassium_max", "bicarbonate_min",
    "aniongap_max", "lactate_max", "ast_max", "alt_max", "bilirubin_max", "albumin_min",
    "ldh_max", "inr_max", "lipase_max", "outcome",
]

# reporting precision (decimals) and physiological bounds
FORMAT = {
    "wbc_max": (1, 0.1, 200.0),
    "hematocrit_min": (1, 10.0, 62.0),
    "platelets_min": (0, 3.0, 1200.0),
    "bun_max": (0, 2.0, 250.0),
    "creatinine_max": (1, 0.2, 20.0),
    "glucose_max": (0, 40.0, 1500.0),
    "calcium_min": (1, 4.0, 13.5),
    "sodium_min": (0, 105.0, 175.0),
    "potassium_max": (1, 2.0, 9.5),
    "bicarbonate_min": (0, 4.0, 48.0),
    "aniongap_max": (0, 3.0, 45.0),
    "lactate_max": (1, 0.3, 28.0),
    "ast_max": (0, 6.0, 15000.0),
    "alt_max": (0, 4.0, 10000.0),
    "bilirubin_max": (1, 0.1, 45.0),
    "albumin_min": (1, 1.0, 5.2),
    "ldh_max": (0, 80.0, 15000.0),
    "inr_max": (1, 0.8, 15.0),
    "lipase_max": (0, 3.0, 12000.0),
}


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_main, s_order = ss.spawn(2)
    rng = np.random.default_rng(s_main)      # latent state, labs, outcome
    rng_o = np.random.default_rng(s_order)   # test-ordering model only

    def bern(p):
        return (rng.random(n) < p).astype(float)

    def N(sd=1.0):
        return rng.normal(0.0, sd, n)

    # ------------------------------------------------------------------ 1. latent state
    old = rng.random(n) < 0.85
    age = np.where(old, rng.normal(69, 13, n), rng.normal(46, 13, n))
    age = np.clip(np.round(age), 18, 95)
    a = (age - 65.0) / 10.0                  # age per decade, centred
    male = bern(0.54)

    # infection source: 0 pulm, 1 urinary, 2 abdominal, 3 skin/soft tissue, 4 bloodstream/line, 5 unknown
    src_logit = np.zeros((n, 6))
    src_logit[:, 0] = np.log(0.36) + 0.10 * a
    src_logit[:, 1] = np.log(0.22) + 0.15 * a - 0.55 * male
    src_logit[:, 2] = np.log(0.16)
    src_logit[:, 3] = np.log(0.08) - 0.10 * a
    src_logit[:, 4] = np.log(0.10)
    src_logit[:, 5] = np.log(0.08)
    pr = np.exp(src_logit)
    pr /= pr.sum(axis=1, keepdims=True)
    u = rng.random(n)
    source = (u[:, None] > np.cumsum(pr, axis=1)).sum(axis=1)
    pulm, urin, abdo, skin, bsi = [(source == k).astype(float) for k in range(5)]
    sub = rng.random(n)
    biliary = abdo * (sub < 0.30)                       # cholangitis / cholecystitis
    pancreatic = abdo * (sub >= 0.30) * (sub < 0.42)    # infected pancreatitis

    diabetes = bern(expit(-0.95 + 0.10 * a))
    ckd = bern(expit(-1.75 + 0.30 * a + 0.55 * diabetes))
    esrd = ckd * bern(0.18)
    chf = bern(expit(-1.65 + 0.40 * a))
    cirrhosis = bern(expit(-2.55 - 0.20 * a + 0.40 * male))
    malignancy = bern(expit(-1.75 + 0.08 * a))
    heme = malignancy * bern(0.28)
    neutropenic = heme * bern(0.40) + (malignancy - heme) * bern(0.07)
    anticoag = bern(expit(-2.6 + 0.35 * a + 0.5 * chf))

    # sepsis severity (latent, standard-normal-ish) and shock
    sev = (N(1.0) + 0.20 * pulm + 0.30 * abdo - 0.35 * urin - 0.10 * skin + 0.15 * bsi
           + 0.15 * malignancy + 0.25 * cirrhosis + 0.30 * neutropenic + 0.05 * a)
    shock = bern(expit(-0.05 + 1.25 * sev))
    frailty = N(1.0)                         # unmeasured reserve / goals-of-care, outcome only

    # organ-level latents
    renal = 0.65 * sev + 0.50 * shock + 0.25 * chf + 0.20 * diabetes + 0.15 * urin + N(0.75)
    hepat = 0.40 * sev + 0.35 * shock + 0.6 * cirrhosis + 0.5 * biliary + N(0.8)
    shock_liver = bern(expit(-4.5 + 1.0 * sev + 1.2 * shock + 0.6 * chf))
    dic = bern(expit(-2.9 + 1.1 * sev + 0.4 * shock + 0.5 * heme))
    hemolysis = bern(0.02 + 0.03 * heme)
    dilution = 0.5 * shock + 0.25 * sev + N(0.5)  # resuscitation volume

    # ------------------------------------------------------------------ 2. labs
    lab = {}

    # creatinine: chronic baseline x acute (AKI) multiplier
    base_cr = np.exp(np.log(np.where(male == 1, 1.0, 0.78)) - 0.04 * a + N(0.18))
    base_cr *= np.where(ckd == 1, np.exp(np.log(2.0) + N(0.30)), 1.0)
    base_cr = np.where(esrd == 1, np.exp(np.log(5.5) + N(0.35)), base_cr)
    aki = np.exp(0.42 * softplus(1.3 * renal - 0.2) + N(0.10))
    aki = np.where(esrd == 1, np.exp(0.12 * softplus(renal) + N(0.10)), aki)
    cr = base_cr * aki
    lab["creatinine_max"] = cr
    lcr = np.log(np.clip(cr, 0.2, None))

    # BUN tracks creatinine, higher ratio with age, heart failure and catabolism, lower in cirrhosis
    bun = np.exp(np.log(17.0) + 0.85 * lcr + 0.18 * sev + 0.08 * a + 0.20 * chf
                 - 0.20 * cirrhosis - 0.20 * esrd + N(0.30))
    lab["bun_max"] = bun

    # lactate: hypoperfusion, shock, impaired hepatic clearance, ischaemic liver
    lac = np.exp(np.log(1.7) + 0.33 * sev + 0.38 * shock + 0.30 * cirrhosis
                 + 0.70 * shock_liver + 0.10 * hemolysis + N(0.42))
    lab["lactate_max"] = lac

    # albumin (min): inflammation, cirrhosis, malignancy, age, dilution
    alb = (3.05 - 0.20 * sev - 0.55 * cirrhosis - 0.30 * malignancy - 0.07 * a
           - 0.15 * dilution - 0.10 * ckd + N(0.42))
    lab["albumin_min"] = alb
    alb_c = np.clip(alb, 1.0, 5.2)

    # bicarbonate (min): lactic acidosis, uraemic acidosis, hyperchloraemia, chronic hypercapnia
    copd_like = pulm * bern(0.18)
    bic = (25.0 - 1.15 * (lac - 1.0) - 2.2 * softplus(lcr - 0.2) - 0.6 * dilution
           + 4.5 * copd_like + N(2.6))

    # anion gap (max): lactate, uraemic anions, ketones in diabetics; lowered by hypoalbuminaemia
    ketoacid = diabetes * bern(0.04)
    ag = (13.5 + 0.95 * (lac - 1.0) + 2.0 * softplus(lcr - 0.2) + 2.3 * (alb_c - 3.0)
          + 8.0 * ketoacid + N(2.4))
    lab["aniongap_max"] = ag
    bic = bic - 5.0 * ketoacid
    lab["bicarbonate_min"] = bic

    # potassium (max): renal failure, acidosis
    k = (4.15 + 0.45 * softplus(lcr) + 0.035 * (24.0 - np.clip(bic, 4, 48)) + 0.15 * esrd
         + 0.15 * hemolysis + N(0.45))
    lab["potassium_max"] = k

    # sodium (min): hyponatraemia with cirrhosis/heart failure/pulmonary source, hypernatraemic
    # subset of dehydrated elderly
    hyper_na = bern(expit(-3.4 + 0.40 * a + 0.3 * urin))
    na = (137.5 - 2.5 * cirrhosis - 1.5 * chf - 0.8 * pulm - 0.4 * sev + 7.0 * hyper_na + N(4.0))
    lab["sodium_min"] = na

    # glucose (max): diabetes, stress hyperglycaemia, ketoacidosis
    glu = np.exp(np.log(138.0) + 0.38 * diabetes + 0.08 * sev + 0.06 * shock
                 + 0.6 * ketoacid + N(0.28))
    lab["glucose_max"] = glu

    # calcium (min, total): follows albumin, lower with severity and renal failure
    ca = 8.05 + 0.70 * (alb_c - 2.9) - 0.12 * sev - 0.15 * softplus(lcr - 0.5) - 0.2 * dilution + N(0.50)
    lab["calcium_min"] = ca

    # haematology
    wbc = np.exp(np.log(12.5) + 0.17 * sev + 0.10 * abdo + 0.10 * bsi - 0.25 * cirrhosis + N(0.45))
    overwhelming = bern(expit(-3.6 + 0.9 * sev))          # sepsis-induced leukopenia
    wbc = np.where(overwhelming == 1, wbc * np.exp(np.log(0.25) + N(0.4)), wbc)
    wbc = np.where(neutropenic == 1, np.exp(np.log(1.2) + N(0.9)), wbc)
    lab["wbc_max"] = wbc

    hct = (32.5 - 3.0 * (1 - male) - 0.7 * sev - 2.5 * ckd - 2.5 * malignancy - 2.0 * heme
           - 3.0 * cirrhosis - 1.8 * dilution - 3.0 * hemolysis - 0.3 * a + N(4.2))
    lab["hematocrit_min"] = hct

    plt = np.exp(np.log(195.0) - 0.22 * sev - 0.65 * cirrhosis - 0.9 * heme
                 - 0.55 * dic - 0.10 * dilution + 0.10 * pulm + N(0.45))
    lab["platelets_min"] = plt

    # hepatic panel
    ast = np.exp(np.log(30.0) + 0.45 * hepat + 0.30 * cirrhosis + 0.2 * hemolysis
                 + shock_liver * (np.log(20.0) + N(0.7)) + N(0.40))
    ratio = np.exp(np.log(0.80) - 0.40 * cirrhosis + 0.30 * biliary - 0.15 * shock + N(0.30))
    ratio = np.where(shock_liver == 1, ratio * 0.85, ratio)
    alt = ast * ratio
    lab["ast_max"] = ast
    lab["alt_max"] = alt

    bili = np.exp(np.log(0.75) + 0.22 * hepat + 0.95 * cirrhosis + 1.1 * biliary
                  + 0.20 * sev + 0.5 * hemolysis + 0.4 * shock_liver + N(0.50))
    lab["bilirubin_max"] = bili

    inr = np.exp(np.log(1.18) + 0.09 * sev + 0.06 * shock + 0.40 * cirrhosis + 0.18 * dic
                 + 0.75 * anticoag + 0.45 * shock_liver + N(0.12) + anticoag * N(0.25))
    lab["inr_max"] = inr

    ldh = np.exp(np.log(255.0) + 0.17 * sev + 0.12 * shock + 0.40 * heme + 0.12 * malignancy
                 + 0.25 * dic + 1.0 * shock_liver + 1.2 * hemolysis + 0.15 * hepat
                 + 0.1 * pulm + N(0.38))
    lab["ldh_max"] = ldh

    lip = np.exp(np.log(26.0) + 0.40 * softplus(lcr) + 0.08 * sev + 0.25 * abdo
                 + pancreatic * (np.log(12.0) + N(0.9)) + N(0.65))
    lab["lipase_max"] = lip

    # bound and round true values (outcome uses the bounded values)
    for c, (dec, lo, hi) in FORMAT.items():
        lab[c] = np.round(np.clip(lab[c], lo, hi), dec)

    # ------------------------------------------------------------------ 3. outcome
    L = lab
    lp = (-2.67
          + 0.30 * a + 0.42 * sev + 0.30 * shock + 0.60 * frailty
          + 0.55 * malignancy + 0.45 * heme + 0.65 * cirrhosis + 0.20 * chf + 0.10 * ckd
          - 0.45 * urin + 0.15 * pulm - 0.20 * skin + 0.05 * male
          + 0.45 * np.log(L["lactate_max"] / 2.0)
          + 0.22 * np.log(L["bilirubin_max"] / 0.8)
          + 0.35 * np.log(L["inr_max"] / 1.2)
          - 0.30 * (L["albumin_min"] - 2.8)
          + 0.25 * np.log(L["bun_max"] / 25.0)
          - 0.12 * np.log(L["platelets_min"] / 150.0)
          + 0.012 * np.maximum(L["wbc_max"] - 12.0, 0.0)
          + 0.45 * (L["wbc_max"] < 4.0)
          + 0.04 * np.maximum(L["sodium_min"] - 145.0, 0.0) + 0.03 * np.maximum(132.0 - L["sodium_min"], 0.0)
          - 0.02 * (L["bicarbonate_min"] - 22.0)
          + 0.10 * np.maximum(L["potassium_max"] - 5.0, 0.0)
          + 0.08 * np.log(L["ast_max"] / 40.0)
          + 0.08 * np.log(L["ldh_max"] / 300.0)
          - 0.02 * (L["hematocrit_min"] - 30.0)
          - 0.10 * (L["calcium_min"] - 7.9))
    outcome = (rng.random(n) < expit(lp)).astype(int)

    # ------------------------------------------------------------------ 4. test ordering
    # clinician-perceived acuity: latent severity, shock, plus perception noise; per-patient
    # work-up intensity shared by all optional tests (own random stream)
    acuity = sev + 0.8 * shock + rng_o.normal(0, 0.5, n)
    workup = rng_o.normal(0, 0.6, n)
    def obern(p):
        return rng_o.random(n) < p

    no_labs = obern(0.008)                                   # no blood drawn in ICU window
    chem = obern(expit(4.2 + 0.5 * acuity)) & ~no_labs       # basic metabolic panel
    cbc = (obern(expit(4.0 + 0.5 * acuity)) | (chem & obern(0.6))) & ~no_labs
    m = {}
    for c in ["sodium_min", "potassium_max", "bicarbonate_min", "bun_max", "creatinine_max"]:
        m[c] = chem & obern(0.998)
    m["glucose_max"] = chem & obern(0.995)
    m["aniongap_max"] = m["sodium_min"] & m["bicarbonate_min"] & obern(0.993)  # needs chloride
    m["calcium_min"] = chem & obern(expit(2.0 + 0.4 * acuity + 0.4 * workup + 0.5 * ckd))
    for c in ["wbc_max", "hematocrit_min", "platelets_min"]:
        m[c] = cbc & obern(0.996)

    # lactate: sepsis bundle, repeated in shock; also from blood gases
    m["lactate_max"] = obern(expit(0.75 + 0.75 * acuity + 0.6 * shock + 0.4 * workup + 0.4 * cirrhosis)) & ~no_labs

    # hepatic function panel (AST, ALT, bilirubin) drawn together
    lft = obern(expit(0.05 + 0.50 * acuity + 0.7 * workup + 1.8 * abdo + 1.6 * cirrhosis
                      + 0.5 * malignancy + 0.3 * bsi - 0.3 * urin)) & ~no_labs
    m["ast_max"] = lft & obern(0.995)
    m["alt_max"] = lft & obern(0.995)
    m["bilirubin_max"] = lft & obern(0.975)
    # albumin: usually with the hepatic panel, sometimes alone (nutrition / calcium correction)
    m["albumin_min"] = np.where(lft, obern(expit(1.1 + 0.3 * workup)),
                                obern(expit(-1.9 + 0.3 * acuity + 0.4 * workup))) & ~no_labs
    # INR: coagulation screen in the sick, on anticoagulation, liver disease, before procedures
    m["inr_max"] = obern(expit(0.9 + 0.65 * acuity + 0.5 * workup + 2.0 * cirrhosis + 2.2 * anticoag
                               + 0.6 * abdo + 0.4 * heme)) & ~no_labs
    # LDH: suspicion of haemolysis, malignancy/lysis, PCP, DIC work-up
    m["ldh_max"] = obern(expit(-1.9 + 0.35 * acuity + 0.6 * workup + 1.5 * heme + 0.5 * malignancy
                               + 0.6 * lft + 0.3 * pulm)) & ~no_labs
    # lipase: abdominal suspicion
    m["lipase_max"] = obern(expit(-2.4 + 2.3 * abdo + 0.3 * acuity + 0.5 * workup + 0.9 * lft
                                  + 0.6 * cirrhosis)) & ~no_labs

    return age, male, lab, m, outcome


def fmt(v, dec):
    if dec == 0:
        return str(int(round(v)))
    return f"{v:.{dec}f}"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    age, male, lab, m, outcome = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            row = [str(int(age[i])), str(int(male[i]))]
            for c in COLUMNS[2:-1]:
                dec = FORMAT[c][0]
                row.append(fmt(lab[c][i], dec) if m[c][i] else "")
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == "__main__":
    main()
