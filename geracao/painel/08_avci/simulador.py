"""Knowledge-only simulator: adult ICU patients with ischemic stroke (still in ICU at 30 h).

Usage: python simulador.py N saida.csv

Structure: latent state (subtype, neurological severity, systemic severity,
comorbidities, complications) -> labs (worst value in first 24 h) -> in-hospital
death; a separate random stream decides which tests were ordered.
No patient data were used; all parameters come from clinical knowledge.
"""
import csv
import sys

import numpy as np

SEED = 20260811
INTERCEPT = -3.10  # fixed; chosen for roughly 18% in-hospital mortality

COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
        "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
        "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]

DECIMALS = {"wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
            "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1, "sodium_min": 0,
            "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0, "lactate_max": 1,
            "ast_max": 0, "alt_max": 0, "bilirubin_max": 1, "albumin_min": 1,
            "ldh_max": 0, "inr_max": 1, "lipase_max": 0}


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=SEED):
    rng = np.random.default_rng(seed)        # clinical state, labs, outcome
    rord = np.random.default_rng(seed + 1)   # test-ordering model only

    def bern(p):
        return (rng.random(n) < p).astype(float)

    def logn(mu_log, sd):
        return np.exp(mu_log + sd * rng.standard_normal(n))

    # ---------------- 1. latent state ----------------
    # subtype: 0 mild/moderate, monitored after thrombolysis or thrombectomy
    #          1 large-vessel anterior circulation, moderate-severe deficit
    #          2 malignant hemispheric infarct / edema / hemorrhagic transformation
    #          3 posterior circulation / basilar
    #          4 stroke within systemic critical illness (sepsis, endocarditis,
    #            cardiac surgery, cancer-related, in-hospital stroke)
    sub = rng.choice(5, size=n, p=[0.30, 0.30, 0.10, 0.10, 0.20])
    is_ = [(sub == k).astype(float) for k in range(5)]

    age_mu = np.array([69.0, 73.0, 64.0, 67.0, 68.0])[sub]
    age = np.clip(np.round(age_mu + 14.5 * rng.standard_normal(n)), 18, 100)
    za = (age - 70.0) / 14.0
    male = bern(np.clip(0.54 - 0.06 * za, 0.2, 0.8))

    neuro = np.array([-0.9, 0.3, 1.3, 0.6, 0.2])[sub] + 0.8 * rng.standard_normal(n)
    syst = (np.array([-0.6, -0.25, 0.15, 0.0, 1.1])[sub] + 0.25 * neuro
            + 0.10 * za + 0.8 * rng.standard_normal(n))

    dm = bern(0.30 + 0.03 * is_[4])
    af = bern(sig(-0.75 + 0.7 * za + 0.4 * is_[1]))
    warf = af * bern(0.30) + (1 - af) * bern(0.03)
    warf = np.minimum(warf, 1.0)
    hf = bern(sig(-1.6 + 0.4 * za + 0.7 * af + 0.5 * is_[4]))
    ckd = bern(sig(-1.7 + 0.5 * za + 0.5 * dm + 0.4 * hf))
    esrd = ckd * bern(0.14)
    liver = bern(0.035 + 0.07 * is_[4])
    cancer = bern(0.07 + 0.13 * is_[4])

    inf = bern(sig(-1.7 + 0.6 * neuro + 0.9 * syst))            # aspiration / sepsis
    shock = bern(sig(-3.3 + 1.5 * syst))                        # hypoperfusion
    aki = (1 - esrd) * bern(sig(-2.3 + 1.0 * syst + 0.8 * ckd + 0.3 * za + 0.8 * shock))
    shliv = shock * bern(0.30)                                  # ischemic hepatitis
    pancr = bern(0.012 + 0.01 * shock)

    # ---------------- 2. labs given latents ----------------
    L = {}
    stress = 0.10 * neuro                       # sympathetic / stress response
    L["wbc_max"] = np.clip(
        logn(np.log(9.3) + stress + 0.14 * syst + 0.30 * inf - 0.10 * cancer, 0.33)
        * np.where(rng.random(n) < 0.02 * (1 + 3 * cancer), 0.35, 1.0), 0.2, 90)
    L["hematocrit_min"] = np.clip(
        36.5 + 2.5 * male - 1.6 * syst - 2.5 * ckd - 1.5 * esrd - 3.0 * is_[4]
        - 2.0 * cancer - 0.6 * za + 5.0 * rng.standard_normal(n), 14, 58)
    L["platelets_min"] = np.clip(
        logn(np.log(212) - 0.12 * syst - 0.40 * liver - 0.15 * is_[4]
             - 0.25 * shock + 0.08 * inf, 0.36), 5, 950)

    creat = logn(np.log(0.82 + 0.16 * male) + 0.05 * za, 0.22)
    creat = creat * np.where(ckd > 0, logn(np.log(1.9), 0.40), 1.0)
    creat = creat * np.where(aki > 0, logn(np.log(1.8), 0.40), 1.0)
    creat = np.where(esrd > 0, logn(np.log(6.0), 0.35), creat)
    L["creatinine_max"] = np.clip(creat, 0.2, 18)
    ratio = logn(np.log(18.5) + 0.12 * syst + 0.12 * za + 0.15 * hf
                 - 0.9 * esrd + 0.10 * aki, 0.32)
    L["bun_max"] = np.clip(creat * ratio, 2, 220)

    L["glucose_max"] = np.clip(
        logn(np.log(124) + 0.42 * dm + stress + 0.07 * syst + 0.10 * inf * dm, 0.27),
        45, 1000)
    alb = np.clip(3.75 - 0.33 * syst - 0.20 * inf - 0.50 * liver - 0.30 * cancer
                  - 0.10 * za + 0.42 * rng.standard_normal(n), 1.0, 5.3)
    L["albumin_min"] = alb
    L["calcium_min"] = np.clip(
        8.65 + 0.60 * (alb - 3.75) - 0.12 * syst - 0.25 * esrd
        + 0.50 * rng.standard_normal(n), 4.5, 13)
    na = 138.3 - 0.4 * syst - 0.5 * hf - 0.8 * liver + 3.2 * rng.standard_normal(n)
    na = na - np.where(rng.random(n) < 0.05, rng.exponential(6.0, n), 0.0)   # SIADH etc.
    na = na + is_[2] * np.where(rng.random(n) < 0.35, rng.exponential(4.0, n), 0.0)  # osmotherapy
    L["sodium_min"] = np.clip(na, 108, 168)
    L["potassium_max"] = np.clip(
        4.20 + 0.15 * syst + 0.25 * ckd + 0.30 * aki + 0.50 * esrd
        + 0.50 * rng.standard_normal(n) + np.where(rng.random(n) < 0.03, rng.exponential(0.7, n), 0),
        2.4, 9.0)
    lact = np.clip(logn(np.log(1.45) + 0.24 * syst + 0.75 * shock + 0.15 * inf
                        + 0.10 * dm + 0.25 * liver, 0.40), 0.3, 28)
    L["lactate_max"] = lact
    L["aniongap_max"] = np.clip(
        13.5 + 1.0 * (lact - 1.45) + 1.5 * aki + 3.0 * esrd + 0.6 * ckd + 0.4 * syst
        + 0.8 * (alb - 3.75) + 2.4 * rng.standard_normal(n), 3, 45)
    L["bicarbonate_min"] = np.clip(
        24.2 - 0.9 * (lact - 1.45) - 1.6 * aki - 2.0 * esrd - 0.8 * ckd - 0.5 * syst
        + 0.8 * hf + 2.8 * rng.standard_normal(n), 4, 46)

    hep = 0.6 * rng.standard_normal(n)          # shared hepatocellular residual
    L["ast_max"] = np.clip(np.exp(np.log(27) + 0.15 * syst + 0.08 * neuro + 0.55 * liver
                                  + 2.6 * shliv + 0.2 * shock + 0.8 * hep
                                  + 0.30 * rng.standard_normal(n)), 5, 20000)
    L["alt_max"] = np.clip(np.exp(np.log(22) + 0.10 * syst + 0.35 * liver + 2.3 * shliv
                                  - 0.10 * za + 0.8 * hep
                                  + 0.32 * rng.standard_normal(n)), 3, 15000)
    L["bilirubin_max"] = np.clip(logn(np.log(0.55) + 0.14 * syst + 0.95 * liver
                                      + 0.50 * shliv + 0.15 * hf + 0.2 * hep, 0.45), 0.1, 45)
    L["ldh_max"] = np.clip(np.exp(np.log(235) + 0.14 * syst + 0.10 * neuro + 0.35 * cancer
                                  + 0.90 * shliv + 0.15 * inf + 0.25 * hep
                                  + 0.30 * rng.standard_normal(n)), 80, 12000)
    inr = logn(np.log(1.12) + 0.04 * syst + 0.28 * liver + 0.35 * shliv
               + 0.10 * (3.75 - alb), 0.09)
    inr = inr * np.where(warf > 0, logn(np.log(1.75), 0.32), 1.0)
    L["inr_max"] = np.clip(inr, 0.8, 15)
    L["lipase_max"] = np.clip(logn(np.log(30) + 0.12 * syst + 0.30 * aki + 0.4 * esrd
                                   + 2.3 * pancr, 0.60), 3, 6000)

    # ---------------- 3. outcome ----------------
    lp = (INTERCEPT + 1.05 * neuro + 0.70 * syst + 0.55 * za
          + 0.55 * is_[2] + 0.35 * is_[3] + 0.20 * is_[4]
          + 0.60 * cancer + 0.60 * shock + 0.30 * inf + 0.30 * liver + 0.15 * hf
          + 0.35 * np.log(L["glucose_max"] / 124.0)
          + 0.25 * np.log(lact / 1.45)
          + 0.15 * np.log(np.minimum(L["creatinine_max"], 4.0) / 0.9)
          + 0.04 * np.abs(L["sodium_min"] - 139.0))
    outcome = (rng.random(n) < sig(lp)).astype(int)

    # ---------------- 4. test ordering (separate stream) ----------------
    def obern(p):
        return rord.random(n) < p

    routine = obern(0.985)                               # admission bloods drawn at all
    cbc = routine & obern(0.997)
    bmp = routine & obern(0.997)
    M = {}
    for c in ("wbc_max", "hematocrit_min", "platelets_min"):
        M[c] = cbc & obern(0.998)
    for c in ("bun_max", "creatinine_max", "glucose_max", "sodium_min",
              "potassium_max", "bicarbonate_min", "aniongap_max"):
        M[c] = bmp & obern(0.998)
    M["hematocrit_min"] = M["hematocrit_min"] | (~cbc & obern(0.3))   # blood gas analyser
    M["glucose_max"] = M["glucose_max"] | (~bmp & obern(0.3))
    # calcium: ICU electrolyte add-on (Ca/Mg/Phos), slightly more often when sicker
    M["calcium_min"] = bmp & obern(sig(2.2 + 0.5 * syst + 0.5 * ckd))
    # coagulation: near-routine in stroke (thrombolysis, thrombectomy, anticoagulation)
    M["inr_max"] = routine & obern(sig(1.5 + 0.35 * syst + 0.2 * neuro + 1.3 * warf
                                       + 0.8 * liver + 0.3 * is_[0]))
    # lactate: ordered on suspicion of hypoperfusion / sepsis, or with arterial gases
    vent = sig(-1.0 + 1.1 * neuro)                       # intubated -> gases with lactate
    M["lactate_max"] = obern(sig(-1.5 + 1.0 * syst + 1.4 * shock + 0.6 * inf
                                 + 0.5 * is_[4] + 1.2 * vent))
    # hepatic panel: AST/ALT/bilirubin move together; albumin usually rides along
    lft = obern(sig(-0.75 + 0.6 * syst + 1.3 * liver + 0.5 * is_[4] + 1.0 * shliv
                    + 0.3 * inf + 0.4 * warf))
    M["ast_max"] = lft & obern(0.99)
    M["alt_max"] = lft & obern(0.99)
    M["bilirubin_max"] = lft & obern(0.98)
    M["albumin_min"] = (lft & obern(0.72)) | (~lft & obern(sig(-3.0 + 0.5 * syst)))
    # LDH and lipase: ordered only on specific suspicion, mostly alongside an LFT panel
    M["ldh_max"] = obern(sig(-3.3 + 0.45 * syst + 1.1 * cancer + 1.2 * lft + 0.5 * shliv))
    M["lipase_max"] = obern(sig(-3.4 + 0.35 * syst + 1.5 * lft + 1.5 * pancr))

    return age.astype(int), male.astype(int), L, M, outcome


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    age, male, L, M, outcome = simulate(n)
    labs = COLS[2:-1]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            row = [age[i], male[i]]
            for c in labs:
                row.append(f"{L[c][i]:.{DECIMALS[c]}f}" if M[c][i] else "")
            row.append(outcome[i])
            w.writerow(row)


if __name__ == "__main__":
    main()
