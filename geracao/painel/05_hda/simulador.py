#!/usr/bin/env python3
"""Knowledge-only simulator: adults admitted to ICU with gastrointestinal hemorrhage.

Usage: python simulador.py N saida.csv

Generative structure
  1. latents   : bleeding source, cirrhosis and its severity, comorbid state,
                 bleeding severity, hypoperfusion/shock, sepsis, AKI, ischemic hepatitis
  2. labs      : conditional on latents (log-normal / bounded, shared noise terms)
  3. outcome   : logistic in latents + true lab values (in-hospital death)
  4. ordering  : which labs were drawn in the window, separate random stream

No patient data were used; every number is a decision from clinical knowledge.
"""
import csv
import sys
import numpy as np

SEED = 20260511
COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
        "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
        "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]
DECIMALS = {"wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
            "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1, "sodium_min": 0,
            "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0, "lactate_max": 1,
            "ast_max": 0, "alt_max": 0, "bilirubin_max": 1, "albumin_min": 1,
            "ldh_max": 0, "inr_max": 1, "lipase_max": 0}
INTERCEPT = -3.70  # tuned once so that in-hospital mortality is about 11%


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_lat, s_lab, s_out, s_ord = ss.spawn(4)
    rl = np.random.default_rng(s_lat)   # latents
    rb = np.random.default_rng(s_lab)   # labs
    ro = np.random.default_rng(s_out)   # outcome
    rm = np.random.default_rng(s_ord)   # test ordering (separate stream)

    # ------------------------------------------------------------------ latents
    # bleeding source: 0 variceal/portal hypertensive, 1 non-variceal upper (ulcer,
    # erosive, Mallory-Weiss, Dieulafoy), 2 lower (diverticular, angiodysplasia,
    # ischemic colitis), 3 other/obscure/tumour bleeding
    src = rl.choice(4, size=n, p=[0.17, 0.43, 0.30, 0.10])
    age_mu = np.array([56.0, 66.0, 74.0, 67.0])[src]
    age_sd = np.array([11.0, 16.0, 12.0, 15.0])[src]
    age = np.clip(np.rint(rl.normal(age_mu, age_sd)), 18, 91)
    male = (rl.random(n) < np.array([0.70, 0.61, 0.52, 0.56])[src]).astype(int)
    a = (age - 65.0) / 10.0

    cirr = rl.random(n) < np.array([0.95, 0.09, 0.05, 0.10])[src]
    alcohol = rl.random(n) < np.where(cirr, 0.55, 0.12 + 0.05 * male)
    # decompensation severity (Child/MELD-like), only meaningful in cirrhosis
    liv = np.where(cirr, rl.normal(0.25 * (src == 0), 1.0, n), 0.0)
    livp = np.where(cirr, liv + 1.2, 0.0).clip(0)          # non-negative burden

    diabetes = rl.random(n) < sig(-1.15 + 0.12 * a)
    ckd = rl.random(n) < sig(-1.75 + 0.35 * a + 0.6 * diabetes)
    esrd = ckd & (rl.random(n) < 0.22)
    cardiac = rl.random(n) < sig(-1.3 + 0.55 * a)           # AF / CAD / heart failure
    warfarin = (~cirr) & (rl.random(n) < sig(-2.6 + 1.7 * cardiac + 0.2 * a))
    malig = rl.random(n) < np.array([0.07, 0.07, 0.07, 0.35])[src]
    frail = rl.normal(0, 1, n) + 0.35 * a

    # bleeding severity (volume lost / ongoing bleeding)
    zb = rl.normal(np.array([0.45, 0.10, -0.25, -0.10])[src], 1.0, n)
    sepsis = rl.random(n) < sig(-2.7 + 0.9 * cirr + 0.35 * livp * cirr * 0.5
                                + 0.5 * malig + 0.2 * frail)
    # hypoperfusion / shock, continuous >= 0, zero in the majority
    hyp = (-0.75 + 0.60 * zb + 0.85 * sepsis + 0.35 * livp + 0.25 * cardiac
           + 0.10 * a + rl.normal(0, 0.80, n)).clip(0)
    # acute kidney injury severity (prerenal, ATN, hepatorenal)
    aki = (-0.9 + 0.55 * hyp + 0.35 * livp + 0.4 * sepsis + 0.3 * ckd
           + rl.normal(0, 0.7, n)).clip(0)
    aki = np.where(esrd, 0.0, aki)
    # ischemic hepatitis ("shock liver"), rare, only with real hypoperfusion
    isch = rl.random(n) < sig(-5.2 + 1.5 * hyp + 0.5 * cardiac)
    isch_mag = np.where(isch, rl.lognormal(np.log(12.0), 0.9, n), 1.0)

    # --------------------------------------------------------------------- labs
    N = lambda sd=1.0: rb.normal(0, sd, n)
    e_liver = N()          # shared hepatocellular noise (AST/ALT/LDH)
    e_renal = N()          # shared renal noise (BUN/creatinine/K)
    e_acid = N()           # shared acid-base noise (bicarbonate/anion gap/lactate)

    wbc = np.exp(np.log(10.2) + 0.09 * zb + 0.45 * sepsis - 0.22 * cirr + 0.12 * hyp
                 + 0.08 * malig + N(0.40))
    hct = (26.5 - 3.0 * zb - 1.3 * ckd - 0.8 * cirr + 1.0 * male - 0.6 * malig
           - 0.5 * sepsis + N(3.6))
    plt_med = np.where(cirr, 105.0 * np.exp(-0.28 * liv), 205.0)
    plt = plt_med * np.exp(-0.08 * zb - 0.18 * sepsis - 0.10 * hyp + 0.10 * malig
                           + N(0.42))

    upper = (src <= 1)
    bun = np.exp(np.log(19.0) + 0.38 * upper + 0.14 * zb * upper + 0.55 * ckd
                 + 0.45 * esrd + 0.42 * aki + 0.10 * a + 0.30 * e_renal + N(0.38))
    cr_base = np.exp(np.log(0.82) + 0.16 * male + 0.03 * a - 0.08 * cirr
                     + 0.62 * (ckd & ~esrd) + 0.50 * aki + 0.25 * e_renal + N(0.22))
    cr_esrd = np.exp(np.log(5.6) + 0.15 * male + 0.20 * e_renal + N(0.35))
    cr = np.where(esrd, cr_esrd, cr_base)

    glu = np.exp(np.log(128.0) + 0.38 * diabetes + 0.07 * hyp + 0.08 * sepsis
                 - 0.06 * livp * 0.5 + N(0.27))
    alb = (3.35 - 0.45 * cirr - 0.30 * liv * cirr - 0.20 * zb - 0.35 * sepsis
           - 0.25 * malig - 0.12 * frail - 0.12 * hyp + N(0.45))
    alb = alb.clip(1.0, 5.2)
    ca = (8.15 + 0.65 * (alb - 3.0) - 0.14 * zb - 0.18 * hyp - 0.25 * esrd
          + 0.25 * malig * (rb.random(n) < 0.3) + N(0.50))
    na = (138.0 - 2.2 * livp - 1.0 * sepsis - 0.012 * (glu - 130).clip(0)
          - 0.5 * cardiac + 0.6 * upper * zb.clip(0) + N(3.6))
    k = (4.25 + 0.30 * ckd + 0.65 * esrd + 0.33 * aki + 0.12 * hyp + 0.10 * zb.clip(0)
         + 0.12 * e_renal + np.exp(N(0.5)) * 0.35 - 0.35 + N(0.38))

    lac = np.exp(np.log(1.55) + 0.42 * hyp + 0.12 * livp + 0.15 * sepsis
                 + 0.10 * zb + 0.25 * np.log(isch_mag) * 0.5 + 0.18 * e_acid + N(0.36))
    hco3 = (24.5 - 1.6 * hyp - 1.3 * aki - 1.2 * ckd - 1.0 * (np.log(lac / 1.55)).clip(0)
            - 0.9 * e_acid + N(2.9))
    ag = (12.6 + 1.9 * (lac - 1.5).clip(-1, 14) * 0.75 + 1.5 * aki + 1.2 * ckd
          + 3.0 * esrd - 0.9 * (3.5 - alb).clip(0) * 0.8 + 0.6 * e_acid + N(2.3))

    ast = np.exp(np.log(27.0) + 0.75 * cirr + 0.18 * liv * cirr + 0.40 * alcohol
                 + 0.15 * hyp + 0.30 * e_liver + N(0.42)) * isch_mag
    alt = np.exp(np.log(21.0) + 0.38 * cirr + 0.05 * liv * cirr + 0.08 * alcohol
                 + 0.10 * hyp - 0.05 * a + 0.30 * e_liver + N(0.45)) * isch_mag ** 0.85
    bili = np.exp(np.log(0.55) + 1.20 * cirr + 0.62 * liv * cirr + 0.12 * hyp
                  + 0.20 * sepsis + 0.25 * np.log(isch_mag) * 0.6 + 0.10 * zb.clip(0)
                  + N(0.50))
    ldh = np.exp(np.log(215.0) + 0.10 * hyp + 0.35 * malig * (rb.random(n) < 0.5)
                 + 0.12 * sepsis + 0.10 * cirr + 0.15 * e_liver + N(0.30)) * isch_mag ** 0.7
    inr_nat = np.exp(np.log(1.13) + 0.24 * cirr + 0.17 * liv * cirr + 0.035 * zb
                     + 0.05 * hyp + 0.07 * sepsis + 0.10 * np.log(isch_mag) + N(0.09))
    inr_war = np.exp(np.log(2.9) + 0.05 * zb + N(0.50))
    inr = np.where(warfarin, np.maximum(inr_war, inr_nat), inr_nat)
    pancr = rb.random(n) < (0.015 + 0.04 * alcohol)
    lip = np.exp(np.log(30.0) + 0.30 * ckd + 0.20 * esrd + 0.10 * hyp
                 + np.where(pancr, rb.normal(2.3, 0.8, n), 0.0) + N(0.60))

    labs = {
        "wbc_max": wbc.clip(0.3, 90), "hematocrit_min": hct.clip(9, 48),
        "platelets_min": plt.clip(5, 950), "bun_max": bun.clip(3, 220),
        "creatinine_max": cr.clip(0.3, 18), "glucose_max": glu.clip(50, 950),
        "calcium_min": ca.clip(4.5, 12.8), "sodium_min": na.clip(108, 160),
        "potassium_max": k.clip(2.8, 8.8), "bicarbonate_min": hco3.clip(4, 42),
        "aniongap_max": ag.clip(4, 42), "lactate_max": lac.clip(0.4, 26),
        "ast_max": ast.clip(6, 20000), "alt_max": alt.clip(4, 12000),
        "bilirubin_max": bili.clip(0.1, 48), "albumin_min": alb,
        "ldh_max": ldh.clip(80, 20000), "inr_max": inr.clip(0.8, 16),
        "lipase_max": lip.clip(3, 6000),
    }

    # ------------------------------------------------------------------ outcome
    L = labs
    lp = (INTERCEPT
          + 0.38 * a + 0.05 * male
          + 0.55 * hyp + 0.30 * aki + 0.55 * sepsis
          + 0.30 * cirr + 0.40 * livp * 0.6
          + 0.75 * malig + 0.25 * cardiac + 0.20 * (ckd & ~esrd) + 0.45 * esrd
          + 0.22 * frail + 0.15 * zb - 0.25 * (src == 2) + 0.45 * isch
          # direct lab terms (carry the measurement-level information)
          + 0.55 * np.log(L["lactate_max"] / 1.6)
          - 0.45 * (L["albumin_min"] - 3.2)
          + 0.22 * np.log(L["bilirubin_max"] / 0.6)
          + 0.30 * np.log(np.where(warfarin, 1.2, L["inr_max"]) / 1.15)
          + 0.20 * np.log(L["bun_max"] / 22.0)
          + 0.15 * np.log(L["wbc_max"] / 10.0)
          - 0.12 * np.log(L["platelets_min"] / 190.0)
          - 0.03 * (L["bicarbonate_min"] - 23.0)
          + 0.012 * np.abs(L["sodium_min"] - 139.0) ** 1.3)
    outcome = (ro.random(n) < sig(lp)).astype(int)

    # --------------------------------------------------------- ordering model
    U = lambda: rm.random(n)
    thor = rm.normal(0, 1, n)   # clinician/unit thoroughness, shared by add-on tests
    sick = hyp + 0.6 * sepsis + 0.4 * aki                     # visible acuity
    cbc = U() < 0.997
    bmp = U() < 0.992
    meas = {}
    meas["hematocrit_min"] = cbc | (U() < 0.7)                # serial Hct even w/o CBC
    meas["wbc_max"] = cbc
    meas["platelets_min"] = cbc & (U() < 0.999)
    for c in ("bun_max", "creatinine_max", "sodium_min", "potassium_max",
              "bicarbonate_min"):
        meas[c] = bmp
    meas["glucose_max"] = bmp & (U() < 0.995)
    meas["aniongap_max"] = bmp & (U() < 0.993)
    meas["potassium_max"] = bmp | (U() < 0.3)                 # blood-gas K
    # Ca/Mg/Phos add-on to the chemistry: near-routine in ICU, more when transfused
    meas["calcium_min"] = bmp & (U() < sig(2.1 + 0.5 * sick + 0.3 * zb + 0.5 * thor
                                           + 0.6 * ckd))
    meas["inr_max"] = U() < sig(2.5 + 0.9 * cirr + 1.5 * warfarin + 0.35 * zb
                                + 0.4 * sick + 0.3 * thor)
    # hepatic panel: on suspicion of liver disease / shock / sepsis, or admission habit
    lft = U() < sig(-0.35 + 2.0 * cirr + 0.5 * alcohol + 0.55 * sick + 0.25 * upper
                    + 0.3 * malig + 0.6 * thor)
    meas["ast_max"] = lft & (U() < 0.995)
    meas["alt_max"] = lft & (U() < 0.995)
    meas["bilirubin_max"] = lft & (U() < 0.99)
    meas["albumin_min"] = np.where(lft, U() < sig(0.9 + 0.5 * cirr + 0.3 * sick
                                                  + 0.4 * thor),
                                   U() < sig(-2.6 + 0.4 * sick + 0.4 * thor))
    # lactate: blood gas / suspicion of shock
    meas["lactate_max"] = U() < sig(-0.55 + 0.95 * sick + 0.45 * zb + 0.5 * cirr
                                    + 0.3 * thor)
    # LDH: hemolysis / tumour / ischemia work-up, rides on the hepatic panel
    meas["ldh_max"] = np.where(lft, U() < sig(-1.9 + 0.35 * sick + 0.6 * malig
                                              + 0.8 * isch + 0.5 * thor),
                               U() < 0.025)
    # lipase: abdominal pain / upper GI complaint, emergency department habit
    meas["lipase_max"] = U() < sig(-2.1 + 0.45 * upper + 0.5 * alcohol + 0.9 * lft
                                   + 0.8 * pancr + 0.5 * thor)

    out = {"age": age.astype(int), "male": male, "outcome": outcome}
    for c in DECIMALS:
        out[c] = np.where(meas[c], np.round(labs[c], DECIMALS[c]), np.nan)
    return out


def write_csv(out, path):
    n = len(out["age"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        cols = [out[c] for c in COLS]
        for i in range(n):
            row = []
            for c, v in zip(COLS, cols):
                x = v[i]
                if c in ("age", "male", "outcome"):
                    row.append(str(int(x)))
                elif np.isnan(x):
                    row.append("")
                elif DECIMALS[c] == 0:
                    row.append(str(int(x)))
                else:
                    row.append(f"{x:.{DECIMALS[c]}f}")
            w.writerow(row)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    path = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    write_csv(simulate(n), path)
