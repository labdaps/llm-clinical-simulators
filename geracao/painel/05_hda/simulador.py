"""Knowledge-only simulator: ICU admissions for gastrointestinal hemorrhage.

Usage: python simulador.py N saida.csv

Generative structure
  1. latents  : cirrhosis (+ severity), bleeding source, age/sex, comorbidities,
                bleed severity, infection, hypoperfusion, AKI, frailty
  2. labs     : worst value in first 24 h, conditional on the latents
  3. outcome  : in-hospital death, logistic in latents + labs
  4. ordering : which labs were drawn (separate random stream)
No patient data is used anywhere; every number is a clinical prior.
"""
import csv
import sys

import numpy as np

SEED_CLINICAL = 20260511
SEED_ORDERING = 77110593
INTERCEPT = -3.85

COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min",
        "potassium_max", "bicarbonate_min", "aniongap_max", "lactate_max",
        "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max",
        "inr_max", "lipase_max", "outcome"]
DECIMALS = {"wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
            "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1,
            "sodium_min": 0, "potassium_max": 1, "bicarbonate_min": 0,
            "aniongap_max": 0, "lactate_max": 1, "ast_max": 0, "alt_max": 0,
            "bilirubin_max": 1, "albumin_min": 1, "ldh_max": 0, "inr_max": 1,
            "lipase_max": 0}


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n):
    rng = np.random.default_rng(SEED_CLINICAL)
    ro = np.random.default_rng(SEED_ORDERING)
    N = lambda m=0.0, s=1.0: rng.normal(m, s, n)
    bern = lambda p: (rng.random(n) < p).astype(float)

    # ---------- 1. latent state ----------
    cirr = bern(0.22)
    liver = np.where(cirr == 1, np.exp(N(0.0, 0.5)), 0.0)   # ~1 = Child B
    lsev = cirr * (liver - 1.0)                            # centred severity

    # bleeding source: 0 variceal, 1 non-variceal upper, 2 lower, 3 other
    u = rng.random(n)
    cut_c = np.cumsum([0.55, 0.30, 0.10, 0.05])
    cut_n = np.cumsum([0.01, 0.50, 0.37, 0.12])
    src = np.where(cirr == 1, np.searchsorted(cut_c, u), np.searchsorted(cut_n, u))
    src = np.minimum(src, 3)
    varic, upper_nv, lower, other = [(src == k).astype(float) for k in range(4)]
    upper = varic + upper_nv

    age_mu = np.where(cirr == 1, 58.0, np.choose(src, [58.0, 67.0, 73.0, 68.0]))
    age_sd = np.where(cirr == 1, 11.0, np.choose(src, [11.0, 15.5, 13.0, 14.5]))
    age = np.clip(np.rint(age_mu + age_sd * N()), 18, 95)
    a10 = (age - 65.0) / 10.0

    male = bern(0.58 + 0.10 * cirr - 0.07 * lower)
    alcohol = bern(np.where(cirr == 1, 0.55, 0.10))
    ckd = bern(expit(-2.0 + 0.35 * a10))
    esrd = ckd * bern(0.25)
    diab = bern(expit(-1.0 + 0.10 * a10))
    warf = bern(expit(-1.7 + 0.35 * a10 - 1.2 * cirr))
    malig = bern(np.where(other == 1, 0.40, 0.09))
    frail = N()

    bleed = N() + 0.45 * varic + 0.15 * upper_nv - 0.10 * lower + 0.25 * warf
    sepsis = bern(expit(-2.7 + 0.8 * cirr + 0.5 * lsev + 0.5 * malig
                        + 0.15 * a10 + 0.25 * frail))
    hraw = (-0.75 + 0.55 * bleed + 0.35 * cirr + 0.45 * lsev + 0.8 * sepsis
            + N(0, 0.8))
    hypo = np.log1p(np.exp(hraw))                           # hypoperfusion >= 0
    aki = bern(expit(-2.3 + 0.75 * hypo + 0.6 * sepsis + 0.5 * cirr
                     + 0.6 * lsev + 0.6 * ckd + 0.15 * a10)) * (1 - esrd)
    shock_liver = bern(expit(-5.0 + 1.3 * hypo + 0.5 * cirr))

    # ---------- 2. laboratory values ----------
    L = {}
    L["hematocrit_min"] = np.clip(
        25.3 - 2.3 * bleed - 0.8 * cirr - 1.0 * ckd + 0.7 * male
        - 0.6 * malig + N(0, 3.6), 9, 48)
    L["wbc_max"] = np.clip(np.exp(
        np.log(10.3) + 0.11 * bleed + 0.45 * sepsis + 0.14 * hypo
        - 0.25 * cirr + 0.10 * malig + N(0, 0.42)), 0.3, 90)
    plt_mu = (np.log(195) - 0.55 * cirr - 0.30 * lsev - 0.09 * bleed
              - 0.22 * sepsis * hypo.clip(0, 2) - 0.25 * malig * bern(0.3)
              - 0.05 * a10)
    L["platelets_min"] = np.clip(np.exp(plt_mu + N(0, 0.42 + 0.08 * cirr)), 5, 950)

    L["creatinine_max"] = np.clip(np.exp(
        np.log(0.85) + 0.13 * male + 0.55 * ckd + 1.35 * esrd + 0.75 * aki
        + 0.08 * hypo + 0.03 * a10 + N(0, 0.27)), 0.3, 18)
    L["bun_max"] = np.clip(np.exp(
        np.log(21) + 0.38 * upper + 0.16 * bleed + 0.50 * ckd + 0.35 * esrd
        + 0.55 * aki + 0.07 * a10 + 0.08 * hypo + N(0, 0.42)), 3, 230)
    L["glucose_max"] = np.clip(np.exp(
        np.log(132) + 0.33 * diab + 0.07 * hypo + 0.08 * sepsis
        + N(0, 0.24 + 0.12 * diab)), 55, 900)
    # occasional hypoglycaemia of liver failure keeps the max low
    alb = np.clip(3.15 - 0.20 * bleed - 0.45 * cirr - 0.35 * lsev
                  - 0.35 * sepsis - 0.28 * malig - 0.18 * frail - 0.06 * a10
                  - 0.10 * hypo + N(0, 0.42), 1.0, 5.0)
    L["albumin_min"] = alb
    L["calcium_min"] = np.clip(
        8.15 + 0.55 * (alb - 3.0) - 0.22 * bleed.clip(-1, 3) - 0.20 * aki
        - 0.25 * esrd * bern(0.5) + 0.5 * malig * bern(0.08) + N(0, 0.50),
        4.5, 13.5)
    L["sodium_min"] = np.clip(
        138.3 - 2.3 * cirr - 2.0 * lsev - 1.0 * sepsis - 0.8 * ckd
        - 0.3 * a10 + 0.6 * upper_nv + N(0, 3.7), 108, 162)
    lact = np.clip(np.exp(
        np.log(1.55) + 0.42 * hypo + 0.20 * cirr + 0.22 * lsev + 0.22 * sepsis
        + 0.7 * shock_liver + 0.10 * alcohol + N(0, 0.40)), 0.4, 28)
    L["lactate_max"] = lact
    uremic = 0.9 * ckd + 2.2 * esrd + 2.3 * aki
    L["bicarbonate_min"] = np.clip(
        24.3 - 1.25 * (lact - 1.5).clip(0, 12) - 1.0 * uremic
        - 0.5 * lower + 0.6 * upper_nv * bern(0.3) + N(0, 3.1), 4, 44)
    L["aniongap_max"] = np.clip(
        13.3 + 0.95 * (lact - 1.5).clip(0, 14) + 1.1 * uremic
        + 1.0 * (alb - 3.0) + 0.6 * alcohol * bern(0.2) + N(0, 2.3), 3, 42)
    L["potassium_max"] = np.clip(
        4.25 + 0.50 * aki + 0.70 * esrd + 0.20 * ckd + 0.12 * bleed.clip(0, 3)
        + 0.10 * (lact - 1.5).clip(0, 8) - 0.10 * cirr
        + 0.48 * np.exp(N(0, 0.5)) - 0.54 + N(0, 0.30), 2.4, 9.0)

    hep = shock_liver * np.exp(N(np.log(12), 1.0))          # ischaemic hepatitis
    alc_hep = cirr * alcohol * bern(0.25)
    ast = np.exp(np.log(27) + 0.75 * cirr + 0.25 * lsev + 0.55 * alc_hep
                 + 0.12 * hypo + 0.10 * sepsis + N(0, 0.50)) * (1 + hep)
    alt = np.exp(np.log(22) + 0.72 * (np.log(ast) - np.log(27))
                 - 0.30 * cirr - 0.35 * alc_hep - 0.10 * a10 + N(0, 0.40))
    L["ast_max"] = np.clip(ast, 5, 20000)
    L["alt_max"] = np.clip(alt, 4, 12000)
    L["bilirubin_max"] = np.clip(np.exp(
        np.log(0.58) + 1.10 * cirr + 0.80 * lsev + 0.45 * alc_hep
        + 0.25 * sepsis + 0.55 * shock_liver + 0.10 * bleed.clip(0, 3)
        + N(0, 0.50 + 0.15 * cirr)), 0.1, 55)
    L["ldh_max"] = np.clip(np.exp(
        np.log(225) + 0.20 * hypo + 0.35 * malig + 0.15 * sepsis
        + 0.10 * cirr + 0.55 * np.log1p(hep) + N(0, 0.33)), 80, 15000)
    inr = np.exp(np.log(1.13) + N(0, 0.09)
                 + warf * np.abs(N(0.85, 0.45))
                 + 0.30 * cirr + 0.27 * lsev + 0.05 * bleed.clip(0, 3)
                 + 0.25 * shock_liver + 0.06 * sepsis + 0.04 * hypo)
    L["inr_max"] = np.clip(inr, 0.8, 16)
    panc = bern(0.02 + 0.05 * alcohol)
    L["lipase_max"] = np.clip(np.exp(
        np.log(33) + 0.30 * ckd + 0.25 * esrd + 0.10 * hypo
        + panc * np.abs(N(2.0, 0.9)) + N(0, 0.60)), 3, 6000)

    # ---------- 3. outcome ----------
    lp = (INTERCEPT + 0.42 * a10 + 0.35 * cirr + 0.45 * lsev + 0.50 * hypo
          + 0.65 * sepsis + 0.45 * aki + 0.25 * esrd + 0.85 * malig
          + 0.35 * frail + 0.30 * shock_liver - 0.15 * varic * (lsev < 0)
          + 0.30 * np.log(lact / 1.6)
          + 0.22 * np.log(L["bilirubin_max"] / 0.7)
          + 0.45 * np.log(inr / 1.2) * (1 - 0.7 * warf)
          - 0.40 * (alb - 3.0)
          + 0.18 * np.log(L["bun_max"] / 25)
          + 0.15 * np.log(L["wbc_max"] / 10)
          - 0.12 * np.log(L["platelets_min"] / 180)
          - 0.03 * (L["sodium_min"] - 138).clip(-15, 0))
    outcome = (rng.random(n) < expit(lp)).astype(int)

    # ---------- 4. test ordering (own random stream) ----------
    thor = ro.normal(0, 1, n)                 # unit / team thoroughness
    acu = hypo + sepsis + 0.5 * cirr          # how sick the patient looks
    drawn = lambda p: ro.random(n) < p
    M = {}
    cbc = drawn(0.997)                        # serial CBCs are the rule
    M["hematocrit_min"] = cbc | drawn(0.5)    # also from blood gas / spun hct
    M["wbc_max"] = cbc
    M["platelets_min"] = cbc
    bmp = drawn(0.992)
    for c in ("bun_max", "creatinine_max", "sodium_min", "potassium_max",
              "bicarbonate_min", "aniongap_max"):
        M[c] = bmp
    M["glucose_max"] = bmp & drawn(0.997)
    M["calcium_min"] = bmp & drawn(expit(2.1 + 0.5 * acu + 0.6 * thor
                                         + 0.4 * bleed.clip(0, 3)))
    M["inr_max"] = drawn(expit(2.5 + 0.9 * cirr + 1.2 * warf
                               + 0.4 * bleed.clip(-1, 3) + 0.4 * thor))
    lft = drawn(expit(-0.75 + 2.3 * cirr + 0.45 * hypo + 0.6 * sepsis
                      + 0.4 * alcohol + 0.3 * upper_nv + 0.3 * malig
                      + 0.7 * thor))
    M["ast_max"] = lft
    M["alt_max"] = lft
    M["bilirubin_max"] = lft & drawn(0.985)
    M["albumin_min"] = np.where(lft, drawn(0.80), drawn(0.04))
    M["ldh_max"] = drawn(expit(-3.0 + 1.1 * lft + 0.7 * malig + 0.35 * acu
                               + 0.6 * thor))
    M["lipase_max"] = drawn(expit(-3.1 + 1.5 * lft + 0.5 * alcohol
                                  + 0.4 * upper + 0.15 * acu + 0.6 * thor))
    M["lactate_max"] = drawn(expit(-0.75 + 1.0 * hypo + 1.0 * sepsis
                                   + 0.6 * cirr + 0.3 * aki + 0.5 * thor))

    return age.astype(int), male.astype(int), L, M, outcome


def write_csv(n, path):
    age, male, L, M, outcome = simulate(n)
    labs = COLS[2:-1]
    txt = {}
    for c in labs:
        d = DECIMALS[c]
        v = np.round(L[c], d)
        s = np.array([f"{x:.{d}f}" for x in v], dtype=object)
        s[~M[c]] = ""
        txt[c] = s
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            w.writerow([age[i], male[i]] + [txt[c][i] for c in labs]
                       + [outcome[i]])


if __name__ == "__main__":
    n_rows = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    write_csv(n_rows, out)
