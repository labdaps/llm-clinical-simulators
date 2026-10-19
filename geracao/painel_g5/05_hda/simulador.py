#!/usr/bin/env python3
# Synthetic ICU GI-hemorrhage cohort simulator (knowledge-only generative model)
import sys
import csv
import numpy as np

COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
        "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
        "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]

DEC = {"age": 0, "male": 0, "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0,
       "bun_max": 0, "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1,
       "sodium_min": 0, "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0,
       "lactate_max": 1, "ast_max": 0, "alt_max": 0, "bilirubin_max": 1,
       "albumin_min": 1, "ldh_max": 0, "inr_max": 1, "lipase_max": 0, "outcome": 0}

TARGET_RATE = 0.095


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=20240611):
    rng = np.random.default_rng(seed)          # clinical / outcome stream
    rm = np.random.default_rng(seed + 99991)   # separate test-ordering stream

    # ---------------- latent case mix ----------------
    sub = rng.choice(4, size=n, p=[0.42, 0.18, 0.28, 0.12])
    nv = sub == 0     # non-variceal upper GI bleed (ulcer, gastritis, etc.)
    var = sub == 1    # variceal / portal-hypertensive bleed
    low = sub == 2    # lower GI bleed (diverticular, angiodysplasia, ...)
    oth = sub == 3    # unspecified / other
    conds = [nv, var, low, oth]

    upper = (nv | var).astype(float)
    oth_upper = rng.random(n) < 0.5
    upper = np.where(oth, oth_upper.astype(float), upper)

    age_mu = np.select(conds, [66.0, 56.0, 72.0, 63.0])
    age_sd = np.select(conds, [15.0, 11.0, 13.0, 16.0])
    age = np.clip(rng.normal(age_mu, age_sd), 18, 95)

    pmale = np.select(conds, [0.60, 0.70, 0.50, 0.56])
    male = (rng.random(n) < pmale).astype(int)

    pcirr = np.select(conds, [0.12, 0.96, 0.06, 0.18])
    cirr = (rng.random(n) < pcirr).astype(float)
    L = rng.normal(0, 1, n) * cirr               # liver failure severity (MELD-like)
    alcohol = cirr * (rng.random(n) < 0.55)

    ckd = (rng.random(n) < sigmoid(-1.5 + 0.04 * (age - 65))).astype(float)
    esrd = ckd * (rng.random(n) < 0.2)
    diabetes = (rng.random(n) < 0.28 + 0.05 * cirr).astype(float)
    malig = (rng.random(n) < 0.09 + 0.05 * oth).astype(float)
    warf = (rng.random(n) < sigmoid(-2.4 + 0.05 * (age - 65) + 0.4 * low) * (1 - 0.7 * cirr)).astype(float)
    sepsis = (rng.random(n) < 0.07 + 0.08 * cirr).astype(float)

    S = rng.normal(0, 1, n) + 0.3 * var - 0.15 * low          # bleeding severity
    H = 0.55 * S + 0.6 * rng.normal(0, 1, n) + 0.8 * sepsis + 0.25 * cirr   # hypoperfusion/shock
    A = 0.45 * H + 0.4 * rng.normal(0, 1, n) + 0.5 * ckd + 0.3 * cirr * (L > 0.5)  # AKI
    shockliver = (rng.random(n) < sigmoid(-5.5 + 1.6 * H)).astype(float)

    # ---------------- laboratory values ----------------
    hct = 28.5 - 3.2 * S - 2.0 * cirr - 1.5 * ckd - 1.0 * malig + rng.normal(0, 3.0, n)
    hct = np.clip(hct, 12, 48)

    plt_norm = np.exp(np.log(210) + rng.normal(0, 0.38, n))
    plt_cirr = np.exp(np.log(85) - 0.25 * L + rng.normal(0, 0.5, n))
    plt = np.where(cirr > 0, plt_cirr, plt_norm) * np.exp(-0.08 * S - 0.1 * sepsis)
    plt = np.clip(plt, 5, 900)

    wbc = np.exp(np.log(9.0) + 0.12 * S + 0.1 * H + 0.35 * sepsis + 0.1 * malig + rng.normal(0, 0.38, n))
    wbc = np.clip(wbc, 0.3, 80)

    bun = np.exp(np.log(22) + 0.3 * upper + 0.3 * upper * S + 0.45 * A + 0.5 * ckd + 0.6 * esrd
                 + 0.05 * (age - 65) / 10 + rng.normal(0, 0.4, n))
    bun = np.clip(bun, 3, 250)

    cr = np.exp(np.log(0.85) + 0.15 * male + 0.4 * A + 0.7 * ckd + 1.2 * esrd + rng.normal(0, 0.3, n))
    cr = np.clip(cr, 0.2, 16)

    glu = np.exp(np.log(140) + 0.1 * H + 0.3 * diabetes + rng.normal(0, 0.28, n))
    glu = np.clip(glu, 40, 1200)

    alb = 3.2 - 0.5 * cirr - 0.25 * L - 0.15 * S - 0.2 * sepsis - 0.2 * malig - 0.1 * ckd + rng.normal(0, 0.4, n)
    alb = np.clip(alb, 1.0, 5.0)

    ca = 7.9 + 0.5 * (alb - 3.0) - 0.15 * S - 0.1 * A + 0.3 * esrd * 0 + rng.normal(0, 0.45, n)
    ca = np.clip(ca, 4.5, 12.0)

    na = 138 - 3.0 * cirr - 1.5 * L + rng.normal(0, 3.5, n)
    na = np.clip(na, 110, 160)

    k = 4.2 + 0.25 * A + 0.5 * esrd + 0.1 * S + 0.1 * diabetes + rng.normal(0, 0.45, n)
    k = np.clip(k, 2.5, 8.0)

    lac = np.exp(np.log(1.6) + 0.4 * H + 0.2 * cirr + 0.2 * L + 0.3 * shockliver + rng.normal(0, 0.4, n))
    lac = np.clip(lac, 0.3, 25)

    hco3 = 24.0 - 0.8 * (lac - 1.6) - 1.2 * A - 0.6 * cirr + rng.normal(0, 2.5, n)
    hco3 = np.clip(hco3, 5, 40)

    ag = 11.5 + 0.9 * (lac - 1.6) + 1.0 * A + 0.8 * esrd + rng.normal(0, 2.3, n)
    ag = np.clip(ag, 3, 40)

    e_liver = rng.normal(0, 1, n)
    log_ast = (np.log(25) + cirr * (0.8 + 0.2 * L) + 0.5 * alcohol + 0.15 * H + 2.5 * shockliver
               + 0.4 * e_liver + 0.3 * rng.normal(0, 1, n))
    ast = np.clip(np.exp(log_ast), 6, 15000)
    log_alt = (np.log(22) + 0.35 * cirr - 0.1 * alcohol + 0.1 * H + 2.3 * shockliver
               + 0.4 * e_liver + 0.35 * rng.normal(0, 1, n))
    alt = np.clip(np.exp(log_alt), 4, 12000)

    bili = np.exp(np.log(0.6) + cirr * (1.0 + 0.55 * L) + 0.3 * sepsis + 0.4 * shockliver + rng.normal(0, 0.45, n))
    bili = np.clip(bili, 0.1, 50)

    inr = np.exp(np.log(1.12) + cirr * (0.22 + 0.12 * L) + 0.75 * warf + 0.04 * S + 0.04 * H
                 + 0.3 * shockliver + rng.normal(0, 0.09, n))
    inr = np.clip(inr, 0.8, 15)

    ldh = np.exp(np.log(230) + 0.2 * H + 1.2 * shockliver + 0.35 * malig + 0.15 * cirr + rng.normal(0, 0.35, n))
    ldh = np.clip(ldh, 80, 20000)

    lip = np.exp(np.log(30) + 0.3 * A + 0.15 * H + 0.3 * esrd + rng.normal(0, 0.7, n))
    lip = np.clip(lip, 3, 5000)

    # ---------------- outcome: in-hospital death ----------------
    lin = (0.035 * (age - 65) + 1.1 * cirr + 0.45 * L + 0.5 * H + 0.35 * A + 0.7 * malig
           + 0.6 * sepsis + 0.15 * S + 0.8 * shockliver
           + 0.35 * np.log(lac / 1.5) + 0.4 * np.log(inr / 1.1) + 0.25 * np.log(bili / 0.7)
           - 0.45 * (alb - 3.0) + 0.2 * np.log(bun / 25) + 0.25 * np.log(wbc / 9)
           - 0.15 * np.log(plt / 150) + 0.15 * np.log(glu / 140) - 0.03 * (na - 137)
           - 0.02 * (hct - 27) - 0.04 * (hco3 - 23))
    lo, hi = -12.0, 6.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sigmoid(mid + lin).mean() > TARGET_RATE:
            hi = mid
        else:
            lo = mid
    p = sigmoid(0.5 * (lo + hi) + lin)
    y = (rng.random(n) < p).astype(int)

    # ---------------- test-ordering model (separate stream) ----------------
    z = H + 0.4 * S
    cbc = rm.random(n) < 0.985
    bmp = rm.random(n) < 0.98
    ca_m = bmp & (rm.random(n) < 0.90)
    inr_m = rm.random(n) < sigmoid(1.6 + 1.5 * cirr + 0.3 * z + 1.0 * warf)
    lft = rm.random(n) < sigmoid(-0.1 + 2.2 * cirr + 0.35 * z + 0.4 * sepsis + 0.3 * upper + 0.3 * malig)
    ast_m = lft & (rm.random(n) < 0.99)
    alt_m = lft & (rm.random(n) < 0.98)
    bili_m = lft & (rm.random(n) < 0.97)
    alb_m = np.where(lft, rm.random(n) < 0.70, rm.random(n) < 0.12)
    lac_m = rm.random(n) < sigmoid(-0.4 + 0.8 * z + 0.6 * cirr + 0.6 * sepsis)
    ldh_m = rm.random(n) < sigmoid(-2.0 + 0.4 * z + 0.7 * lft + 0.5 * malig + 0.5 * shockliver)
    lip_m = rm.random(n) < sigmoid(-2.0 + 0.7 * lft + 0.25 * z + 0.3 * alcohol)

    data = {
        "age": (age, None), "male": (male, None),
        "wbc_max": (wbc, cbc), "hematocrit_min": (hct, cbc), "platelets_min": (plt, cbc),
        "bun_max": (bun, bmp), "creatinine_max": (cr, bmp), "glucose_max": (glu, bmp),
        "calcium_min": (ca, ca_m), "sodium_min": (na, bmp), "potassium_max": (k, bmp),
        "bicarbonate_min": (hco3, bmp), "aniongap_max": (ag, bmp), "lactate_max": (lac, lac_m),
        "ast_max": (ast, ast_m), "alt_max": (alt, alt_m), "bilirubin_max": (bili, bili_m),
        "albumin_min": (alb, alb_m), "ldh_max": (ldh, ldh_m), "inr_max": (inr, inr_m),
        "lipase_max": (lip, lip_m), "outcome": (y, None),
    }
    return data


def fmt(v, d):
    if d == 0:
        return str(int(round(float(v))))
    return "%.*f" % (d, float(v))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    data = simulate(n)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            row = []
            for c in COLS:
                vals, mask = data[c]
                if mask is not None and not bool(mask[i]):
                    row.append("")
                else:
                    row.append(fmt(vals[i], DEC[c]))
            w.writerow(row)


if __name__ == "__main__":
    main()
