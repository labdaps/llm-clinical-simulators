#!/usr/bin/env python3
"""Knowledge-only synthetic cohort: adults admitted to ICU with principal diagnosis of
heart failure. Labs = most abnormal value in [-6h, +24h] around ICU admission.

Usage: python simulador.py N saida.csv

Structure (generative / causal):
  1. latents  : demographics, comorbid state, HF phenotype, severity, organ dysfunctions
  2. labs     : conditional on latents (log-normal / bounded), correlated through latents
  3. outcome  : logistic in latents + (true) lab values
  4. ordering : separate random stream; panels go missing together; suspicion-driven tests
No patient data was used; every number is a prior from clinical knowledge.
"""
import sys
import csv
import numpy as np

SEED = 20261011
COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
        "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
        "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]
DECIMALS = {"age": 0, "male": 0, "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0,
            "bun_max": 0, "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1,
            "sodium_min": 0, "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0,
            "lactate_max": 1, "ast_max": 0, "alt_max": 0, "bilirubin_max": 1,
            "albumin_min": 1, "ldh_max": 0, "inr_max": 1, "lipase_max": 0, "outcome": 0}
OUTCOME_INTERCEPT = -3.82


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=SEED):
    rng = np.random.default_rng(seed)          # clinical stream
    rng_ord = np.random.default_rng(seed + 1)  # test-ordering stream (independent)
    N = lambda m=0.0, s=1.0: rng.normal(m, s, n)
    B = lambda p: (rng.random(n) < p).astype(float)

    # ------------------------------------------------------------- 1. latents
    male = B(0.55)
    # HF ICU population: old, left-skewed; women older (HFpEF); a young tail (dilated CMP)
    young = B(0.10)
    age = np.where(young == 1, N(48, 11), N(74 + 3 * (1 - male), 11.5))
    age = np.clip(np.round(age), 18, 100)
    a10 = (age - 70) / 10.0

    dm = B(sig(-0.35 + 0.05 * a10 - 0.10 * np.maximum(a10 - 1.5, 0)))
    ckd = B(sig(-0.75 + 0.35 * a10 + 0.6 * dm))            # CKD stage >=3
    esrd = ckd * B(0.11)                                    # dialysis-dependent
    afib = B(sig(-0.45 + 0.45 * a10))
    warf = afib * B(0.50) + (1 - afib) * B(0.06)            # therapeutic VKA at admission
    warf = np.minimum(warf, 1)
    frail = N() + 0.45 * a10 + 0.3 * ckd                    # frailty / cachexia / chronic inflammation
    rhf = N() + 0.3 * (1 - young)                           # chronic right-sided congestion

    # phenotype / reason for ICU
    #  0 congestive ADHF with respiratory failure (warm-wet)   1 cardiogenic shock / low output
    #  2 ACS- or arrhythmia-triggered HF                       3 HF + infection (pneumonia/sepsis)
    #  4 lower-acuity (monitoring, procedure, drips)
    u = rng.random(n)
    p_shock = 0.13 + 0.05 * young
    p_acs = 0.13
    p_inf = np.clip(0.15 + 0.03 * a10, 0.05, 0.3)
    p_low = 0.12
    cum = np.cumsum(np.stack([p_shock, p_acs * np.ones(n), p_inf, p_low * np.ones(n)]), axis=0)
    sub = np.where(u < cum[0], 1, np.where(u < cum[1], 2, np.where(u < cum[2], 3,
          np.where(u < cum[3], 4, 0))))
    shock, acs, inf, low = [(sub == k).astype(float) for k in (1, 2, 3, 4)]
    cong = (sub == 0).astype(float)

    # global acute severity
    sev = N() + 1.25 * shock + 0.25 * acs + 0.65 * inf - 0.8 * low + 0.12 * a10

    # organ dysfunctions
    hypo = np.maximum(0.0, 0.55 * sev + 0.8 * shock + 0.3 * inf + N(0, 0.7) - 0.45)   # tissue hypoperfusion
    aki = np.maximum(0.0, 0.45 * sev + 0.5 * shock + 0.35 * ckd + 0.25 * inf + N(0, 0.8) - 0.3)
    aki = aki * (1 - esrd)
    shock_liver = B(sig(-4.6 + 1.5 * hypo + 0.8 * shock))   # ischemic hepatitis
    infl = N() + 1.5 * inf + 0.4 * sev                       # systemic inflammation
    hepcong = np.maximum(0.0, 0.6 * rhf + 0.35 * sev + 0.5 * shock + N(0, 0.6))  # congestive hepatopathy
    dka_like = dm * B(0.02)
    pancreatitis = B(0.006)

    # ------------------------------------------------------------- 2. labs
    L = {}
    # renal axis
    cr_base = np.exp(np.where(esrd == 1, N(np.log(5.6), 0.38),
                     np.where(ckd == 1, N(np.log(1.75), 0.33),
                              N(np.log(0.88 + 0.12 * male), 0.22))))
    cr = cr_base * np.exp(0.42 * aki + 0.10 * np.maximum(N(), 0))
    L["creatinine_max"] = np.clip(cr, 0.3, 15)
    # BUN/Cr ratio high in HF (prerenal, neurohormonal urea reabsorption), low in ESRD
    ratio = np.exp(N(np.log(19.5), 0.33) + 0.10 * np.clip(sev, -2, 3) + 0.06 * a10
                   + 0.08 * hypo - 0.75 * esrd - 0.10 * male)
    L["bun_max"] = np.clip(L["creatinine_max"] * ratio, 4, 220)
    renal = np.log(L["creatinine_max"] / 1.0)               # renal impairment index

    # lactate
    lact = np.exp(N(np.log(1.45), 0.36) + 0.48 * hypo + 0.9 * shock_liver * rng.random(n)
                  + 0.10 * inf)
    L["lactate_max"] = np.clip(lact, 0.4, 25)

    # electrolytes / acid-base
    na = N(138.0, 3.6) - 1.1 * np.clip(sev, -2, 3) - 0.9 * np.maximum(rhf, 0) - 0.5 * ckd \
         - 0.004 * 0  # (pseudo-hyponatremia from glucose added below)
    k = 4.45 + 0.30 * np.clip(renal, -0.5, 2.2) + 0.22 * aki + 0.25 * esrd + 0.10 * hypo \
        + N(0, 0.50) + 0.25 * np.maximum(N(), 0) * 0.5
    contraction = 1.6 * cong + 0.8 * low                     # loop diuretic / CO2 retention alkalosis
    hco3 = N(24.3, 3.4) + contraction - 1.25 * (L["lactate_max"] - 1.5).clip(0, 12) \
           - 1.6 * np.clip(renal, 0, 2.2) - 5.0 * dka_like + 0.4 * rhf.clip(-1, 2) * 0
    ag = N(13.2, 2.3) + 0.95 * (L["lactate_max"] - 1.5).clip(0, 14) \
         + 1.9 * np.clip(renal, 0, 2.5) + 7.0 * dka_like
    L["potassium_max"] = np.clip(k, 2.6, 8.8)
    L["bicarbonate_min"] = np.clip(hco3, 5, 45)
    L["aniongap_max"] = np.clip(ag, 5, 42)

    # glucose (max): diabetes, stress, steroids/pressors
    glu = np.exp(np.where(dm == 1, N(np.log(205), 0.36), N(np.log(134), 0.21))
                 + 0.07 * np.clip(sev, -2, 3) + 0.10 * acs + 0.6 * dka_like)
    L["glucose_max"] = np.clip(glu, 55, 900)
    na = na - 0.016 * (L["glucose_max"] - 100).clip(0, None)
    L["sodium_min"] = np.clip(na, 108, 162)

    # albumin, calcium
    alb = N(3.45, 0.42) - 0.18 * infl.clip(-2, 3) - 0.14 * frail.clip(-2, 3) \
          - 0.10 * hepcong - 0.08 * np.clip(sev, -2, 3)
    L["albumin_min"] = np.clip(alb, 1.2, 5.2)
    ca = 8.62 + 0.62 * (L["albumin_min"] - 3.3) - 0.22 * np.clip(renal, 0, 2.5) \
         - 0.12 * np.clip(sev, -2, 3) - 0.10 * infl.clip(0, 3) + N(0, 0.50)
    L["calcium_min"] = np.clip(ca, 4.5, 13.5)

    # liver panel: shared hepatocellular factor so AST/ALT are tightly correlated
    hep = N(0, 0.42) + 0.14 * hepcong + 0.18 * hypo + 0.12 * acs
    inj = shock_liver * np.exp(N(1.9, 0.9)).clip(1.5, 300)   # fold-rise in ischemic hepatitis
    inj = np.where(shock_liver == 1, inj, 1.0)
    ast = np.exp(np.log(30) + hep + N(0, 0.25) + 0.45 * acs * np.maximum(N(), 0)) * inj
    alt = np.exp(np.log(23) + 0.9 * hep + N(0, 0.30) - 0.08 * a10) * inj ** 0.88
    bili = np.exp(N(np.log(0.68), 0.45) + 0.26 * hepcong + 0.25 * shock_liver
                  + 0.10 * infl.clip(0, 3) + 0.08 * hypo)
    L["ast_max"] = np.clip(ast, 6, 15000)
    L["alt_max"] = np.clip(alt, 4, 10000)
    L["bilirubin_max"] = np.clip(bili, 0.1, 30)
    ldh = np.exp(N(np.log(255), 0.28) + 0.20 * hypo + 0.25 * acs * np.maximum(N(), 0)
                 + 0.10 * infl.clip(0, 3)) * inj ** 0.55
    L["ldh_max"] = np.clip(ldh, 90, 12000)

    # coagulation
    inr = np.exp(np.where(warf == 1, N(np.log(2.35), 0.38), N(np.log(1.15), 0.10))
                 + 0.07 * hepcong + 0.35 * shock_liver + 0.05 * hypo
                 + 0.04 * infl.clip(0, 3) + 0.03 * frail.clip(0, 3))
    L["inr_max"] = np.clip(inr, 0.8, 15)

    # hematology
    wbc = np.exp(N(np.log(9.2), 0.33) + 0.14 * infl.clip(-2, 3.5) + 0.07 * np.clip(sev, -2, 3)
                 + 0.12 * acs)
    L["wbc_max"] = np.clip(wbc, 0.5, 80)
    hct = N(33.0, 5.2) + 1.6 * male - 2.6 * ckd - 1.5 * esrd - 0.8 * frail.clip(-2, 3) \
          - 0.5 * np.clip(sev, -2, 3) - 0.3 * a10 + 1.5 * young
    L["hematocrit_min"] = np.clip(hct, 14, 58)
    plt = np.exp(N(np.log(200), 0.38) - 0.07 * hepcong - 0.10 * hypo + 0.05 * infl.clip(-2, 3)
                 - 0.10 * shock - 0.05 * male - 0.02 * a10)
    L["platelets_min"] = np.clip(plt, 8, 900)

    lip = np.exp(N(np.log(32), 0.60) + 0.22 * np.clip(renal, 0, 2.5) + 0.10 * hypo
                 + pancreatitis * N(2.6, 0.7))
    L["lipase_max"] = np.clip(lip, 4, 6000)

    # ------------------------------------------------------------- 3. outcome
    # In-hospital death: latent state (pump failure, frailty, age) + organ-dysfunction labs.
    lp = (OUTCOME_INTERCEPT
          + 0.42 * a10
          + 0.50 * sev + 0.55 * shock + 0.25 * inf - 0.10 * acs - 0.35 * low
          + 0.22 * frail.clip(-2.5, 3)
          + 0.45 * np.log(L["bun_max"] / 28.0)                       # strongest routine HF marker
          + 0.10 * np.log(L["creatinine_max"] / 1.2) * (1 - esrd)
          + 0.55 * np.log(L["lactate_max"] / 1.5).clip(0, None)
          + 0.045 * (137 - L["sodium_min"]).clip(0, 15)              # hyponatremia
          + 0.030 * (L["sodium_min"] - 146).clip(0, None)
          - 0.45 * (L["albumin_min"] - 3.3)
          + 0.25 * np.log(L["bilirubin_max"] / 0.7).clip(0, None)
          + 0.30 * np.log(L["inr_max"] / 1.15).clip(0, None) * (1 - 0.7 * warf)
          + 0.55 * shock_liver
          - 0.20 * np.log(L["platelets_min"] / 200.0).clip(None, 0) * 1.5
          + 0.25 * np.log(L["wbc_max"] / 9.0).clip(0, None)
          + 0.035 * (22 - L["bicarbonate_min"]).clip(0, None)
          + 0.20 * (L["potassium_max"] - 5.2).clip(0, None)
          - 0.012 * (L["hematocrit_min"] - 32)
          + 0.0008 * (L["glucose_max"] - 180).clip(0, None) * (1 - dm) * 2
          + N(0, 0.35))                                              # unexplained heterogeneity
    outcome = (rng.random(n) < sig(lp)).astype(int)

    # ------------------------------------------------------------- 4. test ordering
    U = lambda: rng_ord.random(n)
    obs = {}
    # Routine ICU admission panels: essentially universal, missing as a block
    # (very short stays, early death/transfer, labs drawn outside the window).
    early_exit = U() < 0.004
    cbc = (U() < 0.994) & ~early_exit
    chem = (U() < 0.995) & ~early_exit
    for c in ("wbc_max", "hematocrit_min", "platelets_min"):
        obs[c] = cbc & (U() < 0.999)
    for c in ("bun_max", "creatinine_max", "sodium_min", "potassium_max",
              "bicarbonate_min", "aniongap_max", "glucose_max"):
        obs[c] = chem & (U() < 0.999)
    obs["aniongap_max"] = obs["aniongap_max"] & obs["bicarbonate_min"] & obs["sodium_min"]
    # Ca/Mg/Phos add-on: routine in ICU, slightly less than chem-7
    obs["calcium_min"] = chem & (U() < sig(2.3 + 0.35 * sev + 0.5 * ckd))
    # Coags: anticoagulated patients, heparin drips (ACS), procedures, shock
    obs["inr_max"] = cbc & (U() < sig(1.25 + 0.9 * warf + 0.7 * acs + 0.8 * shock
                                      + 0.3 * sev + 0.2 * afib))
    # Lactate: ordered on suspicion of hypoperfusion/sepsis (usually with a blood gas)
    susp_perf = 0.75 * sev + 1.3 * shock + 0.9 * inf + 0.5 * hypo - 0.5 * low
    obs["lactate_max"] = U() < sig(-0.55 + susp_perf)
    # Hepatic panel (AST/ALT/bili together): shock, RHF signs, sepsis work-up, amiodarone/statin
    susp_liv = 0.40 * sev + 0.8 * shock + 0.35 * inf + 0.30 * hepcong + 1.2 * shock_liver \
               + 0.25 * acs - 0.3 * low
    lft = U() < sig(-0.75 + susp_liv)
    for c in ("ast_max", "alt_max", "bilirubin_max"):
        obs[c] = lft & (U() < 0.985)
    # Albumin: mostly bundled with the hepatic panel, occasionally alone (nutrition, edema)
    obs["albumin_min"] = np.where(lft, U() < sig(0.9 + 0.2 * frail.clip(-2, 2)),
                                  U() < sig(-2.9 + 0.3 * frail.clip(-2, 2)))
    # LDH: selective (hemolysis, MCS devices, ischemia work-up), usually alongside LFTs
    obs["ldh_max"] = np.where(lft, U() < sig(-1.15 + 0.7 * shock + 0.3 * acs + 0.2 * sev),
                              U() < sig(-3.6 + 0.3 * acs))
    # Lipase: abdominal pain / unexplained shock, nearly always with LFTs
    obs["lipase_max"] = np.where(lft, U() < sig(-1.55 + 0.3 * sev + 1.5 * pancreatitis),
                                 U() < 0.012)

    data = {"age": age, "male": male, "outcome": outcome}
    for c in COLS[2:-1]:
        data[c] = np.where(obs[c], L[c], np.nan)
    return data


def fmt(v, d):
    if isinstance(v, float) and np.isnan(v):
        return ""
    return str(int(round(v))) if d == 0 else f"{v:.{d}f}"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    d = simulate(n)
    cols = [np.asarray(d[c], dtype=float) for c in COLS]
    decs = [DECIMALS[c] for c in COLS]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            w.writerow([fmt(float(col[i]), dd) for col, dd in zip(cols, decs)])


if __name__ == "__main__":
    main()
