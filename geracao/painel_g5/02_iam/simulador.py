import sys
import csv
import numpy as np

COLS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max", "creatinine_max",
        "glucose_max", "calcium_min", "sodium_min", "potassium_max", "bicarbonate_min", "aniongap_max",
        "lactate_max", "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max", "inr_max",
        "lipase_max", "outcome"]

# decimals used when writing each column
DEC = {"age": 0, "male": 0, "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0, "bun_max": 0,
       "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1, "sodium_min": 0, "potassium_max": 1,
       "bicarbonate_min": 0, "aniongap_max": 0, "lactate_max": 1, "ast_max": 0, "alt_max": 0,
       "bilirubin_max": 1, "albumin_min": 1, "ldh_max": 0, "inr_max": 1, "lipase_max": 0, "outcome": 0}

TARGET_MORTALITY = 0.115


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    return np.log(p / (1.0 - p))


def simulate(n, seed=20240611, seed_miss=777001):
    rng = np.random.default_rng(seed)       # clinical stream
    rm = np.random.default_rng(seed_miss)   # test-ordering stream

    # ---------------- demographics ----------------
    male = (rng.random(n) < 0.64).astype(float)
    age = np.where(male == 1, rng.normal(65.5, 12.5, n), rng.normal(72.5, 12.5, n))
    age = np.clip(age, 18, 99)
    az = (age - 68.0) / 13.0

    # ---------------- subtype: 0 STEMI, 1 NSTEMI, 2 post-CABG (surgical) ----------------
    u = rng.random(n)
    p_stemi = np.clip(0.40 - 0.04 * az, 0.2, 0.6)
    p_cabg = np.clip(0.16 - 0.02 * np.abs(az), 0.05, 0.25)
    sub = np.where(u < p_stemi, 0, np.where(u < p_stemi + p_cabg, 2, 1))
    stemi = (sub == 0).astype(float)
    nstemi = (sub == 1).astype(float)
    cabg = (sub == 2).astype(float)

    # ---------------- comorbidities ----------------
    dm = (rng.random(n) < 0.36).astype(float)
    ckd = (rng.random(n) < np.clip(0.16 + 0.06 * az + 0.08 * dm, 0.02, 0.6)).astype(float)
    esrd = ckd * (rng.random(n) < 0.15)
    chf = (rng.random(n) < np.clip(0.18 + 0.06 * az + 0.05 * dm, 0.02, 0.6)).astype(float)
    liver = (rng.random(n) < 0.03).astype(float)
    warf = (rng.random(n) < np.clip(0.06 + 0.03 * az, 0.01, 0.2)).astype(float)

    # ---------------- infarct size ----------------
    z_size = rng.normal(0, 1, n)
    mu_size = np.where(sub == 0, 1.2, np.where(sub == 1, 0.0, 0.5))
    logsize = mu_size + 0.8 * z_size

    # ---------------- complications ----------------
    base_arrest = np.where(sub == 0, 0.08, np.where(sub == 1, 0.04, 0.015))
    arrest = (rng.random(n) < sig(logit(base_arrest) + 0.3 * z_size)).astype(float)
    anoxic = arrest * (rng.random(n) < 0.35)
    base_shock = np.where(sub == 0, 0.12, np.where(sub == 1, 0.07, 0.08))
    shock = (rng.random(n) < sig(logit(base_shock) + 0.7 * z_size + 0.25 * az + 0.4 * chf + 1.2 * arrest)).astype(float)
    infect = (rng.random(n) < sig(logit(0.07) + 0.8 * arrest + 0.3 * az + 0.4 * shock)).astype(float)
    bleed = (rng.random(n) < np.where(sub == 2, 0.10, 0.05)).astype(float)
    pancreat = (rng.random(n) < 0.005).astype(float)

    # continuous hypoperfusion index
    hypo = np.maximum(0.0, 0.9 * shock + 0.7 * arrest + 0.2 * infect + 0.25 * z_size + rng.normal(0, 0.35, n))

    # ---------------- labs ----------------
    lactate = np.exp(np.log(1.3) + 0.35 * cabg + 0.55 * hypo + 0.3 * arrest + 0.1 * liver + rng.normal(0, 0.3, n))
    lactate = np.clip(lactate, 0.4, 25.0)

    aki = np.maximum(0.0, 0.6 * hypo + 0.15 * ckd + 0.1 * cabg + rng.normal(0, 0.25, n))
    base_cr = np.where(male == 1, 1.0, 0.82) * np.exp(rng.normal(0, 0.18, n) + 0.05 * az)
    ckd_mult = np.where(ckd == 1, np.exp(rng.normal(0.7, 0.3, n)), 1.0)
    ckd_mult = np.where(esrd == 1, np.exp(rng.normal(1.85, 0.35, n)), ckd_mult)
    cr = np.clip(base_cr * ckd_mult * np.exp(0.6 * aki * (1 - esrd)), 0.2, 20.0)

    bun = 16.0 * cr ** 0.8 * np.exp(0.12 * az + 0.2 * chf + 0.15 * bleed + rng.normal(0, 0.25, n))
    bun = np.clip(bun, 2, 250)

    glucose = np.exp(np.log(135) + 0.38 * dm + 0.22 * hypo + 0.15 * arrest + 0.15 * cabg
                     + rng.normal(0, 0.25, n) + dm * rng.normal(0, 0.15, n))
    glucose = np.clip(glucose, 45, 1500)

    sodium = 138.0 - 1.5 * chf - 1.2 * hypo + 0.5 * cabg + rng.normal(0, 3.0, n)
    hypo_na = rng.random(n) < (0.04 + 0.04 * chf)
    sodium = np.where(hypo_na, sodium - np.abs(rng.normal(5, 3, n)), sodium)
    sodium = np.clip(sodium, 112, 165)

    potassium = 3.6 + np.exp(np.log(0.6) + 0.45 * np.log(cr) + 0.3 * hypo + 0.15 * arrest + 0.1 * dm + rng.normal(0, 0.35, n))
    potassium = np.clip(potassium, 2.5, 9.0)

    albumin = (3.6 - 0.25 * hypo - 0.4 * infect - 0.6 * liver - 0.35 * cabg - 0.12 * az - 0.1 * ckd
               + rng.normal(0, 0.4, n))
    albumin = np.clip(albumin, 1.0, 5.2)

    bicarb = 25.5 - 1.1 * (lactate - 1.0) - 1.8 * np.log(cr) - 0.5 * cabg + rng.normal(0, 2.3, n)
    bicarb = np.clip(bicarb, 5, 42)

    aniongap = (12.5 + 0.7 * (lactate - 1.0) + 1.2 * np.log(cr) + 2.0 * (albumin - 3.6) + 0.3 * dm
                + rng.normal(0, 2.2, n))
    aniongap = np.clip(aniongap, 3, 45)

    calcium = (8.7 + 0.5 * (albumin - 3.6) - 0.25 * hypo - 0.3 * cabg - 0.15 * ckd + 0.2 * esrd * 0
               + rng.normal(0, 0.4, n))
    calcium = np.clip(calcium, 5.0, 12.5)

    wbc = np.exp(np.log(9.0) + 0.15 * stemi + 0.3 * cabg + 0.12 * z_size + 0.3 * hypo + 0.2 * arrest
                 + 0.35 * infect + rng.normal(0, 0.3, n))
    wbc = np.clip(wbc, 0.5, 80)

    hct = (np.where(male == 1, 39.5, 36.0) - 2.5 * ckd - 3.0 * esrd - 8.0 * cabg - 6.0 * bleed - 1.5 * hypo
           - 1.0 * az + rng.normal(0, 4.0, n))
    hct = np.clip(hct, 14, 58)

    platelets = np.exp(np.log(225) - 0.05 * male - 0.45 * cabg - 0.12 * hypo - 0.6 * liver - 0.25 * infect
                       + rng.normal(0, 0.33, n))
    platelets = np.clip(platelets, 5, 1000)

    # hepatic injury: ischemic hepatitis in hypoperfused patients, congestion, chronic liver disease
    isch_hep = (rng.random(n) < sig(-3.0 + 2.0 * hypo)).astype(float)
    hep = np.where(isch_hep == 1, rng.normal(2.3, 0.8, n), 0.25 * hypo + 0.2 * chf + 0.5 * liver)
    hep = np.maximum(hep, -0.2)
    cardiac_ast = 15.0 * np.exp(logsize)
    ast = 20.0 * np.exp(rng.normal(0, 0.3, n) + hep) + cardiac_ast
    ast = np.clip(ast, 5, 15000)
    alt = 20.0 * np.exp(rng.normal(0, 0.4, n) + 0.15 * male + 0.85 * hep) + 0.08 * cardiac_ast
    alt = np.clip(alt, 3, 10000)

    bilirubin = np.exp(np.log(0.6) + 0.15 * hep + 0.2 * hypo + 0.25 * chf + 1.0 * liver + rng.normal(0, 0.4, n))
    bilirubin = np.clip(bilirubin, 0.1, 35)

    ldh = 190.0 * np.exp(rng.normal(0, 0.2, n)) + 60.0 * np.exp(logsize) + 190.0 * (np.exp(0.8 * hep) - 1.0)
    ldh = np.clip(ldh, 80, 20000)

    inr = np.exp(np.log(1.1) + 0.12 * cabg + 0.12 * hypo + 0.35 * liver + 0.25 * isch_hep + rng.normal(0, 0.08, n))
    inr = inr * np.where(warf == 1, np.exp(np.clip(rng.normal(0.7, 0.25, n), 0, 2)), 1.0)
    inr = np.clip(inr, 0.8, 12)

    lipase = np.exp(np.log(28) + 0.4 * np.log(cr) + 0.4 * hypo + 2.5 * pancreat + rng.normal(0, 0.6, n))
    lipase = np.clip(lipase, 3, 6000)

    # ---------------- outcome ----------------
    frailty = rng.normal(0, 0.5, n)
    lp = (0.047 * (age - 68) + 1.1 * shock + 0.8 * arrest + 2.0 * anoxic + 0.6 * infect + 0.5 * chf
          + 0.5 * liver - 0.5 * cabg + 0.2 * logsize
          + 0.45 * np.log(lactate / 1.3) + 0.45 * np.log(bun / 18) + 0.15 * np.log(cr)
          + 0.3 * np.log(wbc / 9) - 0.4 * (albumin - 3.6) + 0.04 * np.maximum(0, 22 - bicarb)
          + 0.2 * np.log(ast / 40) + 0.3 * np.log(inr / 1.1) + 0.05 * np.maximum(0, 135 - sodium)
          + 0.3 * np.log(glucose / 140) + 0.03 * np.maximum(0, 33 - hct)
          + 0.3 * np.maximum(0, np.log(150 / platelets)) + 0.3 * np.maximum(0, potassium - 5.0)
          + 0.15 * np.log(bilirubin / 0.6) + frailty)
    lo, hi = -15.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sig(lp + mid).mean() > TARGET_MORTALITY:
            hi = mid
        else:
            lo = mid
    p_death = sig(lp + 0.5 * (lo + hi))
    outcome = (rng.random(n) < p_death).astype(int)

    # ---------------- test-ordering model (separate stream) ----------------
    acuity = 0.9 * shock + 0.7 * arrest + 0.6 * infect + 0.4 * hypo
    cbc_m = rm.random(n) < 0.985
    plt_m = cbc_m & (rm.random(n) < 0.995)
    bmp_m = rm.random(n) < 0.985
    ag_m = bmp_m & (rm.random(n) < 0.995)
    ca_m = bmp_m & (rm.random(n) < np.where(cabg == 1, 0.97, sig(logit(0.82) + 0.6 * acuity)))
    lac_m = rm.random(n) < sig(-1.1 + 1.6 * acuity + 2.6 * cabg)
    lft_m = rm.random(n) < sig(-0.3 + 1.4 * acuity + 1.5 * liver + 0.4 * chf - 0.5 * cabg)
    bili_m = np.where(lft_m, rm.random(n) < 0.96, rm.random(n) < 0.03)
    alb_m = np.where(lft_m, rm.random(n) < sig(-0.1 + 0.7 * acuity + 0.6 * infect), rm.random(n) < 0.07)
    ldh_m = rm.random(n) < sig(-1.8 + 1.4 * lft_m + 0.6 * acuity + 0.5 * stemi)
    inr_m = rm.random(n) < sig(0.9 + 2.5 * cabg + 1.2 * acuity + 2.0 * warf + 1.5 * liver + 0.3 * stemi)
    lip_m = rm.random(n) < sig(-2.4 + 1.0 * lft_m + 0.5 * acuity + 1.0 * liver)

    data = {
        "age": (np.round(age), None), "male": (male, None),
        "wbc_max": (wbc, cbc_m), "hematocrit_min": (hct, cbc_m), "platelets_min": (platelets, plt_m),
        "bun_max": (bun, bmp_m), "creatinine_max": (cr, bmp_m), "glucose_max": (glucose, bmp_m),
        "calcium_min": (calcium, ca_m), "sodium_min": (sodium, bmp_m), "potassium_max": (potassium, bmp_m),
        "bicarbonate_min": (bicarb, bmp_m), "aniongap_max": (aniongap, ag_m), "lactate_max": (lactate, lac_m),
        "ast_max": (ast, lft_m), "alt_max": (alt, lft_m), "bilirubin_max": (bilirubin, bili_m),
        "albumin_min": (albumin, alb_m), "ldh_max": (ldh, ldh_m), "inr_max": (inr, inr_m),
        "lipase_max": (lipase, lip_m), "outcome": (outcome, None),
    }
    return data


def fmt(v, d):
    if d == 0:
        return str(int(round(float(v))))
    return ("%." + str(d) + "f") % float(v)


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
