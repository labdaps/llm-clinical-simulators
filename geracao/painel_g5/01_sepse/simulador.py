#!/usr/bin/env python3
# Knowledge-only synthetic simulator: adult ICU sepsis cohort (still in ICU at 30 h).
# Labs = most abnormal value in first 24 h; outcome = in-hospital death.
import sys
import csv
import numpy as np

SEED = 20240611
TARGET_MORTALITY = 0.22

COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
        "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
        "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
        "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]

DEC = {"age": 0, "male": 0, "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0,
       "bun_max": 0, "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1,
       "sodium_min": 0, "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0,
       "lactate_max": 1, "ast_max": 0, "alt_max": 0, "bilirubin_max": 1,
       "albumin_min": 1, "ldh_max": 0, "inr_max": 1, "lipase_max": 0, "outcome": 0}


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def lognorm(rng, median, sdlog, n):
    return np.exp(np.log(median) + rng.normal(0.0, sdlog, n))


def simulate(n, rng, rm):
    # ---------------- demographics ----------------
    age = np.round(18 + 77 * rng.beta(3.2, 1.9, n))
    male = (rng.random(n) < 0.53).astype(int)
    agez = (age - 65.0) / 15.0

    # ---------------- infection source (case mix) ----------------
    p_src = np.array([0.38, 0.19, 0.16, 0.08, 0.19])  # pulm, urinary, abdominal, skin, other/bacteremia
    src = rng.choice(5, size=n, p=p_src)
    # urinary sepsis more frequent in women: move part of male urinary to other
    flip = (src == 1) & (male == 1) & (rng.random(n) < 0.30)
    src[flip] = 4
    pulm = src == 0
    uti = src == 1
    abd = src == 2
    sub = rng.random(n)
    biliary = abd & (sub < 0.30)
    pancreat = abd & (sub >= 0.30) & (sub < 0.42)

    # ---------------- comorbid state ----------------
    ckd = rng.random(n) < sig(-1.9 + 0.5 * agez)
    esrd = ckd & (rng.random(n) < 0.22)
    dm = rng.random(n) < 0.33
    cirr = rng.random(n) < 0.07 * np.where((age > 35) & (age < 75), 1.3, 0.6)
    malig = rng.random(n) < 0.17
    heme = malig & (rng.random(n) < 0.30)
    chf = rng.random(n) < sig(-1.7 + 0.6 * agez)
    anticoag = rng.random(n) < sig(-2.6 + 0.5 * agez)

    # ---------------- severity and organ dysfunction latents ----------------
    S = (rng.normal(0, 1, n) + 0.25 * abd + 0.2 * heme + 0.15 * cirr - 0.25 * uti + 0.1 * agez)
    shock = rng.random(n) < sig(-0.5 + 1.4 * S)
    R = 0.55 * S + 0.4 * shock + 0.3 * uti + 0.2 * chf + rng.normal(0, 0.75, n)   # renal
    H = 0.35 * S + 0.45 * shock + 0.9 * biliary + 0.6 * cirr + rng.normal(0, 0.8, n)  # hepatic
    C = 0.55 * S + 0.3 * shock + 0.6 * cirr + 0.5 * heme + rng.normal(0, 0.7, n)   # coagulation
    P = 0.45 * S + 0.9 * shock + 0.3 * cirr + rng.normal(0, 0.6, n)               # hypoperfusion
    Rp = np.maximum(R, 0.0)

    # ---------------- laboratory values ----------------
    wbc = lognorm(rng, 13.0, 0.45, n) * np.exp(0.12 * S)
    p_low = 0.04 + 0.35 * heme + 0.03 * (S > 1.5)
    low = rng.random(n) < p_low
    wbc = np.where(low, lognorm(rng, 2.2, 0.6, n), wbc)
    wbc = np.clip(wbc, 0.1, 150.0)

    hct = (32.5 - 2.5 * ckd - 3.0 * malig - 2.0 * heme - 3.0 * cirr - 1.0 * S
           + rng.normal(0, 5.0, n))
    hct = np.clip(hct, 12.0, 58.0)

    plt = lognorm(rng, 195.0, 0.5, n) * np.exp(-0.35 * C)
    plt = np.where(heme, plt * 0.35, plt)
    plt = np.where(cirr, plt * 0.55, plt)
    plt = np.clip(plt, 2.0, 1000.0)

    cr_base = lognorm(rng, 0.85, 0.22, n) * (1 + 0.15 * male)
    cr_base = np.where(ckd, cr_base * lognorm(rng, 2.0, 0.35, n), cr_base)
    cr = cr_base * np.exp(0.3 * R + 0.2 * Rp + rng.normal(0, 0.15, n))
    cr = np.where(esrd, lognorm(rng, 5.5, 0.35, n), cr)
    cr = np.clip(cr, 0.2, 20.0)

    bun = 17.0 * np.power(cr, 0.75) * np.exp(0.1 * agez + 0.1 * S + rng.normal(0, 0.3, n))
    bun = np.clip(bun, 2.0, 250.0)

    glu = lognorm(rng, 145.0, 0.28, n) * np.exp(0.06 * S)
    glu = np.where(dm, glu * lognorm(rng, 1.45, 0.2, n), glu)
    glu = np.clip(glu, 40.0, 1200.0)

    alb = 2.95 - 0.22 * S - 0.45 * cirr - 0.2 * malig - 0.1 * agez + rng.normal(0, 0.5, n)
    alb = np.clip(alb, 1.0, 5.0)

    ca = 7.95 + 0.6 * (alb - 2.95) - 0.15 * Rp - 0.1 * S + rng.normal(0, 0.5, n)
    ca = np.clip(ca, 4.5, 12.5)

    lac = np.exp(np.log(1.6) + 0.45 * P + rng.normal(0, 0.35, n))
    lac = np.clip(lac, 0.3, 30.0)

    bic = 23.5 - 1.3 * (lac - 1.5) - 1.5 * Rp - 1.5 * esrd + rng.normal(0, 2.5, n)
    bic = np.clip(bic, 3.0, 45.0)

    ag = 12.5 + 0.9 * (lac - 1.0) + 1.0 * Rp + 1.0 * esrd + rng.normal(0, 2.2, n)
    ag = np.clip(ag, 3.0, 45.0)

    na = 136.5 + 4.0 * rng.standard_t(5, n) - 1.5 * cirr - 0.7 * chf
    na = np.clip(na, 105.0, 170.0)

    k = (4.2 + 0.3 * Rp + 0.35 * ckd + 0.5 * esrd + 0.04 * (24.0 - bic)
         + rng.normal(0, 0.5, n))
    k = np.clip(k, 2.0, 9.0)

    ast = np.exp(np.log(35.0) + 0.45 * H + rng.normal(0, 0.6, n))
    shockliver = (P > 2.3) & (rng.random(n) < 0.35)
    ast = np.where(shockliver, ast * np.exp(rng.normal(2.0, 0.8, n)), ast)
    ast = np.clip(ast, 5.0, 20000.0)
    ratio = np.exp(rng.normal(np.log(0.8), 0.4, n))
    ratio = np.where(cirr, ratio * 0.6, ratio)
    alt = np.clip(ast * ratio, 3.0, 15000.0)

    bili = np.exp(np.log(0.8) + 0.45 * H + 0.6 * biliary + rng.normal(0, 0.55, n))
    bili = np.where(cirr, bili * 2.3, bili)
    bili = np.clip(bili, 0.1, 50.0)

    ldh = np.exp(np.log(270.0) + 0.2 * S + 0.2 * H + 0.5 * heme + 0.15 * pulm
                 + 0.2 * np.log(ast / 35.0) + rng.normal(0, 0.35, n))
    ldh = np.clip(ldh, 80.0, 10000.0)

    inr = 1.0 + 0.25 * np.exp(0.6 * C + rng.normal(0, 0.4, n))
    inr = np.where(cirr, inr + 0.4 * lognorm(rng, 1.0, 0.4, n), inr)
    inr = np.where(anticoag, np.maximum(inr, lognorm(rng, 2.4, 0.35, n)), inr)
    inr = np.clip(inr, 0.8, 15.0)

    lip = np.exp(np.log(28.0) + 0.2 * S + 0.25 * Rp + rng.normal(0, 0.7, n))
    lip = np.where(pancreat, lip * lognorm(rng, 15.0, 0.7, n), lip)
    lip = np.clip(lip, 3.0, 20000.0)

    # ---------------- outcome ----------------
    lp = (0.55 * S + 0.45 * shock + 0.42 * agez * 15.0 / 15.0 * 1.0
          + 0.40 * np.log(lac / 2.0) + 0.30 * np.log(bili) + 0.30 * np.log(bun / 25.0)
          + 0.10 * np.log(cr / 1.2) - 0.45 * (alb - 2.95) + 0.35 * np.log(inr / 1.3)
          - 0.25 * np.log(plt / 150.0) - 0.015 * (hct - 30.0) + 0.10 * np.log(wbc / 12.0)
          + 0.40 * low + 0.08 * (k - 4.3) - 0.03 * (bic - 22.0) + 0.03 * (ag - 14.0)
          + 0.08 * np.log(ast / 40.0) + 0.15 * np.log(ldh / 300.0)
          + 0.02 * np.abs(na - 138.0) - 0.08 * (ca - 8.0)
          + 0.70 * malig + 0.50 * heme + 0.70 * cirr + 0.20 * chf + 0.15 * ckd
          + 0.20 * pulm - 0.40 * uti)
    lo, hi = -12.0, 6.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sig(mid + lp).mean() > TARGET_MORTALITY:
            hi = mid
        else:
            lo = mid
    p_death = sig(0.5 * (lo + hi) + lp)
    outcome = (rng.random(n) < p_death).astype(int)

    # ---------------- test-ordering model (separate stream rm) ----------------
    sh = shock.astype(float)
    cbc = rm.random(n) < 0.985
    bmp = rm.random(n) < 0.985
    m = {}
    m["wbc_max"] = cbc & (rm.random(n) < 0.997)
    m["hematocrit_min"] = cbc & (rm.random(n) < 0.998)
    m["platelets_min"] = cbc & (rm.random(n) < 0.997)
    for c in ["bun_max", "creatinine_max", "glucose_max", "sodium_min", "potassium_max",
              "bicarbonate_min"]:
        m[c] = bmp & (rm.random(n) < 0.997)
    m["aniongap_max"] = m["sodium_min"] & m["bicarbonate_min"] & (rm.random(n) < 0.995)
    m["calcium_min"] = bmp & (rm.random(n) < sig(2.3 + 0.4 * S))
    m["lactate_max"] = rm.random(n) < sig(0.6 + 1.2 * sh + 0.5 * S + 0.4 * cirr)
    lft = rm.random(n) < sig(0.3 + 0.5 * S + 1.2 * abd + 1.5 * cirr + 0.4 * sh + 0.6 * malig)
    m["ast_max"] = lft & (rm.random(n) < 0.98)
    m["alt_max"] = m["ast_max"] & (rm.random(n) < 0.99)
    m["bilirubin_max"] = (lft & (rm.random(n) < 0.97)) | ((~lft) & (rm.random(n) < 0.05))
    m["albumin_min"] = np.where(lft, rm.random(n) < sig(1.2 + 0.3 * S),
                                rm.random(n) < sig(-1.0 + 0.3 * S))
    m["inr_max"] = rm.random(n) < sig(0.8 + 0.5 * S + 0.6 * sh + 2.0 * anticoag + 1.5 * cirr
                                       + 0.5 * abd + 0.5 * heme)
    m["ldh_max"] = rm.random(n) < sig(-1.3 + 1.5 * heme + 0.5 * malig + 0.4 * pulm + 0.3 * S
                                       + 0.5 * lft)
    m["lipase_max"] = rm.random(n) < sig(-1.9 + 2.0 * abd + 0.5 * lft + 0.2 * S + 0.5 * cirr)

    data = {"age": age, "male": male, "wbc_max": wbc, "hematocrit_min": hct,
            "platelets_min": plt, "bun_max": bun, "creatinine_max": cr,
            "glucose_max": glu, "calcium_min": ca, "sodium_min": na,
            "potassium_max": k, "bicarbonate_min": bic, "aniongap_max": ag,
            "lactate_max": lac, "ast_max": ast, "alt_max": alt, "bilirubin_max": bili,
            "albumin_min": alb, "ldh_max": ldh, "inr_max": inr, "lipase_max": lip,
            "outcome": outcome}
    return data, m


def fmt(v, d):
    if d == 0:
        return str(int(round(float(v))))
    return f"{float(v):.{d}f}"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    rng = np.random.default_rng(SEED)
    rm = np.random.default_rng(SEED + 7919)
    data, m = simulate(n, rng, rm)
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLS)
        for i in range(n):
            row = []
            for c in COLS:
                if c in m and not bool(m[c][i]):
                    row.append("")
                else:
                    row.append(fmt(data[c][i], DEC[c]))
            w.writerow(row)


if __name__ == "__main__":
    main()
