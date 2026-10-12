"""Knowledge-only simulator: adults in ICU with principal diagnosis of heart failure,
still in ICU at 30 h. Labs = most abnormal value in first 24 h. Outcome = in-hospital death.

Usage: python simulador.py 20000 saida.csv

Structure
  1. latents: demographics, comorbid state, clinical subtype, severity, organ dysfunctions
  2. labs conditional on latents (log-normal, correlated through shared latents, bounded)
  3. outcome = Bernoulli(logistic(latents + labs))
  4. test ordering (separate random stream): panels go missing together,
     suspicion-driven tests depend on acuity
No patient data was used; every number below is a prior from clinical knowledge.
"""
import csv
import sys

import numpy as np

SEED_PATIENT = 20261011
SEED_ORDER = 77031

COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
        "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
        "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]

DECIMALS = {"age": 0, "male": 0, "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0,
            "bun_max": 0, "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1,
            "sodium_min": 0, "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0,
            "lactate_max": 1, "ast_max": 0, "alt_max": 0, "bilirubin_max": 1,
            "albumin_min": 1, "ldh_max": 0, "inr_max": 1, "lipase_max": 0, "outcome": 0}

SUBTYPES = ["congestive", "cardiorenal", "shock", "infection", "other"]
OUTCOME_INTERCEPT = -3.12  # calibrated once so that in-hospital mortality is about 12-13%


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def pos(x):
    return np.maximum(x, 0.0)


def simulate(n):
    rng = np.random.default_rng(SEED_PATIENT)     # patient state, labs, outcome
    rng_ord = np.random.default_rng(SEED_ORDER)   # test-ordering model only
    N = lambda m=0.0, s=1.0: rng.normal(m, s, n)

    # ---------------- 1. latents ----------------
    age = np.clip(np.where(rng.random(n) < 0.12, N(52, 11), N(74, 11.5)), 18, 99)
    male = (rng.random(n) < expit(0.35 - 0.022 * (age - 72))).astype(int)

    diabetes = rng.random(n) < expit(-0.35 - 0.010 * (age - 72))
    ckd = rng.random(n) < expit(-0.75 + 0.028 * (age - 72) + 0.55 * diabetes)
    esrd = ckd & (rng.random(n) < 0.13)                       # dialysis-dependent
    anticoag = rng.random(n) < expit(-0.95 + 0.030 * (age - 72))   # warfarin for AF / valves
    liver_dz = rng.random(n) < 0.04                           # chronic liver disease / cardiac cirrhosis
    frailty = 0.022 * (age - 72) + N(0, 1.0)                  # cachexia, poor reserve

    # clinical subtype (case mix)
    logits = np.zeros((n, 5))
    logits[:, 0] = 1.35                                       # congestive, warm-wet ADHF
    logits[:, 1] = -0.35 + 1.25 * ckd                         # cardiorenal
    logits[:, 2] = 0.00 - 0.012 * (age - 72)                  # low output / cardiogenic shock
    logits[:, 3] = 0.05 + 0.010 * (age - 72) + 0.2 * frailty  # HF precipitated by infection
    logits[:, 4] = -0.95                                      # arrhythmia / ischaemia / post-procedure
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    sub = (rng.random(n)[:, None] > np.cumsum(p, axis=1)).sum(axis=1).clip(0, 4)
    is_cr, is_shock, is_inf = sub == 1, sub == 2, sub == 3

    sev_mu = np.array([-0.30, 0.15, 1.10, 0.55, -0.25])[sub]
    sev = sev_mu + 0.15 * frailty + N(0, 1.0)                 # global acute severity

    perf = 0.65 * sev + 0.75 * is_shock + N(0, 0.70)          # hypoperfusion
    cong = 0.40 * sev + 0.30 * is_shock + 0.2 * is_cr + N(0, 0.90)   # venous congestion / RV failure
    aki = 0.50 * perf + 0.95 * is_cr + 0.30 * is_inf + 0.2 * cong + N(0, 0.80)
    infl = 1.30 * is_inf + 0.30 * sev + N(0, 0.80)            # systemic inflammation
    nutr = 0.50 * frailty + 0.40 * infl + 0.20 * cong + 0.5 * liver_dz + N(0, 0.70)
    shock_liver = rng.random(n) < expit(-4.6 + 1.25 * perf + 0.4 * cong)   # ischaemic hepatitis

    # ---------------- 2. labs ----------------
    L = {}
    base_cr = np.exp(N(np.log(0.88) + 0.17 * male + 0.003 * (age - 72), 0.22))
    base_cr = np.where(ckd, base_cr * np.exp(N(0.62, 0.33)), base_cr)
    creat = base_cr * np.exp(0.30 * pos(aki + 0.4) + N(0, 0.10))
    creat = np.where(esrd, np.exp(N(np.log(6.2), 0.35)), creat)
    L["creatinine_max"] = np.clip(creat, 0.3, 16)
    lcr = np.log(L["creatinine_max"])

    ratio = np.exp(N(np.log(21), 0.30) + 0.10 * cong + 0.08 * pos(perf) + 0.004 * (age - 72))
    ratio = np.where(esrd, np.exp(N(np.log(9.5), 0.35)), ratio)
    L["bun_max"] = np.clip(L["creatinine_max"] * ratio, 4, 230)

    L["lactate_max"] = np.clip(np.exp(np.log(1.45) + 0.32 * perf + 0.55 * shock_liver
                                      + 0.10 * infl + 0.25 * liver_dz + N(0, 0.33)), 0.4, 26)

    alk = N(0, 3.6)                                           # diuretic alkalosis / chronic CO2 retention
    L["bicarbonate_min"] = np.clip(25.5 - 1.5 * pos(perf) - 1.9 * lcr + 0.5 * cong
                                   - 0.9 * (L["lactate_max"] - 1.5).clip(0, 12) + alk, 5, 46)
    L["aniongap_max"] = np.clip(13.2 + 0.85 * (L["lactate_max"] - 1.5) + 1.9 * lcr
                                + 0.10 * (25 - L["bicarbonate_min"]) + N(0, 2.3), 4, 42)
    L["potassium_max"] = np.clip(4.35 + 0.38 * lcr + 0.12 * pos(perf)
                                 + 0.03 * (25 - L["bicarbonate_min"]) + N(0, 0.50), 2.7, 8.8)
    L["sodium_min"] = np.clip(138.3 - 1.5 * cong - 0.7 * pos(sev) - 1.2 * liver_dz
                              - 0.8 * rng.exponential(1.0, n) + N(0, 3.6), 108, 162)
    L["glucose_max"] = np.clip(np.exp(np.where(diabetes, np.log(205), np.log(136))
                                      + 0.07 * sev + 0.05 * infl
                                      + N(0, 1.0) * np.where(diabetes, 0.36, 0.24)), 55, 950)

    L["albumin_min"] = np.clip(3.35 - 0.33 * nutr + N(0, 0.33), 1.2, 5.2)
    L["calcium_min"] = np.clip(8.55 + 0.65 * (L["albumin_min"] - 3.35) - 0.14 * aki
                               - 0.10 * sev - 0.35 * esrd + N(0, 0.48), 5.0, 12.8)

    L["wbc_max"] = np.clip(np.exp(np.log(9.6) + 0.27 * infl + 0.07 * sev + N(0, 0.33)), 0.4, 85)
    L["hematocrit_min"] = np.clip(33.0 + 1.6 * male - 2.2 * ckd - 1.5 * esrd - 0.9 * frailty
                                  - 0.5 * infl - 0.6 * cong - 1.0 * liver_dz + N(0, 5.0), 14, 58)
    L["platelets_min"] = np.clip(np.exp(np.log(198) - 0.11 * sev - 0.55 * liver_dz - 0.07 * cong
                                        + 0.10 * infl - 0.25 * shock_liver + N(0, 0.40)), 6, 950)

    hep = N(0, 1.0)                                           # shared hepatocellular noise
    hit = N(0, 1.0)                                           # shared size of ischaemic hit
    L["ast_max"] = np.clip(np.exp(np.log(31) + 0.24 * cong + 0.20 * pos(perf) + 0.35 * liver_dz
                                  + 0.42 * hep + N(0, 0.28)
                                  + shock_liver * (3.1 + 0.9 * hit)), 6, 20000)
    L["alt_max"] = np.clip(np.exp(np.log(23) + 0.20 * cong + 0.12 * pos(perf) + 0.15 * liver_dz
                                  + 0.45 * hep + N(0, 0.30)
                                  + shock_liver * (2.7 + 0.9 * hit + N(0, 0.3))), 4, 15000)
    L["bilirubin_max"] = np.clip(np.exp(np.log(0.72) + 0.30 * cong + 0.75 * liver_dz
                                        + 0.45 * shock_liver + 0.08 * infl + N(0, 0.48)), 0.1, 45)
    L["ldh_max"] = np.clip(np.exp(np.log(265) + 0.13 * sev + 0.10 * infl + 0.08 * cong
                                  + N(0, 0.28) + shock_liver * (1.3 + 0.45 * hit)), 90, 18000)
    inr_free = np.exp(np.log(1.18) + 0.06 * cong + 0.05 * sev + 0.28 * liver_dz
                      + 0.30 * shock_liver + 0.04 * nutr + N(0, 0.11))
    inr_vka = np.exp(N(np.log(2.25), 0.40) + 0.10 * cong + 0.20 * shock_liver)
    L["inr_max"] = np.clip(np.where(anticoag, inr_vka, inr_free), 0.8, 16)
    L["lipase_max"] = np.clip(np.exp(np.log(31) + 0.28 * lcr + 0.08 * pos(perf) + N(0, 0.60)
                                     + (rng.random(n) < 0.02) * N(2.0, 0.6)), 3, 4000)

    # ---------------- 3. outcome ----------------
    lin = (OUTCOME_INTERCEPT
           + 0.040 * (age - 72)
           + 0.42 * sev + 0.30 * frailty + 0.25 * pos(perf) + 0.20 * infl
           + 0.65 * shock_liver + 0.55 * liver_dz + 0.15 * is_shock
           + 0.45 * np.log(L["lactate_max"] / 1.45)
           + 0.38 * np.log(L["bun_max"] / 30.0)
           - 0.45 * (L["albumin_min"] - 3.35)
           + 0.035 * (138 - L["sodium_min"]).clip(-4, 20)
           + 0.22 * np.log(L["bilirubin_max"] / 0.72)
           - 0.025 * (L["bicarbonate_min"] - 25).clip(-15, 5)
           - 0.0012 * (L["platelets_min"] - 198).clip(-190, 100)
           - 0.25 * esrd)       # ESRD: high BUN/creatinine carry less acute meaning
    outcome = (rng.random(n) < expit(lin)).astype(int)

    # ---------------- 4. test ordering (separate stream) ----------------
    U = lambda: rng_ord.random(n)
    acuity = sev + 0.5 * perf
    measured = {}

    cbc = U() < 0.988                                         # CBC: one tube, one panel
    for c in ("wbc_max", "hematocrit_min", "platelets_min"):
        measured[c] = cbc & (U() < 0.998)
    chem = U() < 0.992                                        # basic metabolic panel
    for c in ("bun_max", "creatinine_max", "glucose_max", "sodium_min", "potassium_max",
              "bicarbonate_min", "aniongap_max"):
        measured[c] = chem & (U() < 0.998)
    measured["aniongap_max"] &= measured["bicarbonate_min"] & measured["sodium_min"]
    # Ca/Mg/Phos add-on: common in ICU but not universal
    measured["calcium_min"] = chem & (U() < expit(2.2 + 0.40 * acuity + 0.5 * is_cr))
    # coagulation: anticoagulated, shock/procedures, sicker
    measured["inr_max"] = U() < expit(1.15 + 0.45 * acuity + 1.6 * anticoag + 0.8 * is_shock
                                      + 0.8 * liver_dz)
    # lactate: ordered on suspicion of hypoperfusion or sepsis, or with blood gases
    measured["lactate_max"] = U() < expit(-0.55 + 0.85 * perf + 0.8 * is_shock + 0.6 * is_inf
                                          + 0.5 * (L["bicarbonate_min"] < 20))
    # hepatic panel: AST, ALT, bilirubin drawn together
    lft = U() < expit(-0.85 + 0.45 * acuity + 0.40 * cong + 1.3 * liver_dz
                      + 1.3 * shock_liver + 0.35 * is_inf)
    measured["ast_max"] = lft
    measured["alt_max"] = lft
    measured["bilirubin_max"] = lft & (U() < 0.97)
    measured["albumin_min"] = np.where(lft, U() < expit(0.9 + 0.3 * nutr),
                                       U() < expit(-2.8 + 0.4 * nutr))
    # LDH and lipase: only on specific suspicion, mostly as add-ons to a hepatic work-up
    measured["ldh_max"] = U() < expit(-2.9 + 1.1 * lft + 0.35 * acuity + 0.3 * is_inf
                                      + 0.5 * shock_liver)
    measured["lipase_max"] = U() < expit(-3.5 + 1.4 * lft + 0.25 * acuity)

    cols = {"age": age, "male": male, "outcome": outcome}
    cols.update(L)
    return cols, measured


def fmt(v, d):
    return str(int(round(v))) if d == 0 else f"{v:.{d}f}"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    cols, measured = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            row = []
            for c in COLS:
                if c in measured and not measured[c][i]:
                    row.append("")
                else:
                    row.append(fmt(float(cols[c][i]), DECIMALS[c]))
            w.writerow(row)


if __name__ == "__main__":
    main()
