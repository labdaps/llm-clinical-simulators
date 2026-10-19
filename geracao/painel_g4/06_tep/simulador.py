import sys
import csv
import numpy as np

COLUMNS = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
           "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
           "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
           "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]

DECIMALS = {"age": 0, "male": 0, "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0,
            "bun_max": 0, "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1,
            "sodium_min": 0, "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0,
            "lactate_max": 1, "ast_max": 0, "alt_max": 0, "bilirubin_max": 1,
            "albumin_min": 1, "ldh_max": 0, "inr_max": 1, "lipase_max": 0, "outcome": 0}

TARGET_MORTALITY = 0.12


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.log1p(np.exp(x))


def simulate(n, seed=20240611, seed_miss=777013):
    rng = np.random.default_rng(seed)
    rm = np.random.default_rng(seed_miss)  # separate stream for test ordering

    # ---------------- latent factors ----------------
    age = np.clip(rng.normal(62.0, 15.5, n), 18, 96)
    age = np.round(age)
    male = (rng.random(n) < 0.48).astype(int)
    agec = (age - 62.0)
    cancer = rng.random(n) < sig(-1.35 + 0.02 * agec)
    postop = rng.random(n) < sig(-1.5 - 0.01 * agec)
    ckd = rng.random(n) < sig(-2.4 + 0.045 * agec)
    liver = rng.random(n) < 0.04
    infection = rng.random(n) < 0.16
    diabetes = rng.random(n) < sig(-1.2 + 0.015 * agec)
    warfarin = rng.random(n) < 0.07
    neutropenic = cancer & (rng.random(n) < 0.08)
    frailty = rng.normal(0, 1, n) + 0.025 * agec + 0.4 * cancer

    # PE risk class: 0 low, 1 intermediate (submassive), 2 high (massive / shock)
    u = rng.random(n)
    risk_class = np.where(u < 0.17, 2, np.where(u < 0.70, 1, 0))
    s = np.array([-0.7, 0.25, 1.5])[risk_class] + rng.normal(0, 0.6, n) + 0.3 * infection
    sp = np.maximum(s, 0.0)

    # renal hypoperfusion / AKI latent
    aki_lat = 0.55 * s + 0.3 * infection + 0.01 * agec + rng.normal(0, 0.7, n)
    aki = softplus(aki_lat)
    # hepatic congestion / ischemic hepatitis latent
    hep = 0.5 * sp + 0.5 * np.maximum(s - 1.2, 0) ** 2 + 0.7 * liver + rng.normal(0, 0.5, n)

    # ---------------- labs ----------------
    log_wbc = np.log(9.5) + 0.18 * s + 0.35 * infection + 0.1 * postop + rng.normal(0, 0.33, n)
    wbc = np.exp(log_wbc)
    wbc = np.where(neutropenic, wbc * rng.uniform(0.1, 0.5, n), wbc)
    wbc = np.clip(wbc, 0.2, 80)

    hct = (36.0 + 1.8 * male - 2.5 * cancer - 3.5 * postop - 2.0 * ckd - 1.5 * liver
           - 0.8 * sp - 0.8 * infection + rng.normal(0, 4.8, n))
    hct = np.clip(hct, 15, 60)

    log_plt = (np.log(215) - 0.12 * s - 0.45 * liver - 0.2 * infection - 0.15 * postop
               + rng.normal(0, 0.38, n))
    plt = np.exp(log_plt)
    plt = np.where(neutropenic, plt * rng.uniform(0.2, 0.6, n), plt)
    plt = np.clip(plt, 5, 950)

    log_cr = (np.log(0.82) + 0.15 * male + 0.6 * ckd + 0.45 * aki - 0.3
              + rng.normal(0, 0.18, n))
    cr = np.clip(np.exp(log_cr), 0.3, 12)

    log_bun = (np.log(15.0) + 0.75 * (log_cr - np.log(0.9)) + 0.15 * agec / 15.0
               + 0.2 * infection + 0.1 * sp + rng.normal(0, 0.25, n))
    bun = np.clip(np.exp(log_bun), 2, 200)

    log_glu = (np.log(128) + 0.12 * s + 0.32 * diabetes + 0.05 * infection
               + rng.normal(0, 0.24, n))
    glu = np.clip(np.exp(log_glu), 40, 1200)

    log_lac = (np.log(1.4) + 0.42 * s + 0.15 * np.maximum(s - 1.0, 0) ** 2
               + 0.25 * infection + 0.3 * liver + rng.normal(0, 0.33, n))
    lac = np.clip(np.exp(log_lac), 0.3, 25)

    alb = (3.4 - 0.3 * cancer - 0.25 * infection - 0.5 * liver - 0.15 * sp - 0.2 * postop
           - 0.1 * frailty + rng.normal(0, 0.42, n))
    alb = np.clip(alb, 1.0, 5.2)

    bic = 23.5 - 1.5 * (lac - 1.2) - 1.3 * (aki - 0.7) - 1.5 * ckd + rng.normal(0, 2.4, n)
    bic = np.clip(bic, 5, 45)

    ag = (12.0 + 1.0 * (lac - 1.2) + 0.8 * np.minimum(cr - 1.0, 6) - 2.0 * (3.4 - alb)
          + rng.normal(0, 2.3, n))
    ag = np.clip(ag, 3, 45)

    na = 138.0 - 0.6 * sp - 1.5 * cancer - 1.5 * liver - 0.5 * infection + rng.normal(0, 3.4, n)
    na = np.clip(na, 112, 162)

    k = 4.1 + 0.22 * np.minimum(cr - 1.0, 5) + 0.15 * sp + rng.normal(0, 0.45, n)
    k = np.clip(k, 2.5, 8.0)

    ca = 8.1 + 0.6 * (alb - 3.4) - 0.12 * (aki - 0.7) + rng.normal(0, 0.42, n)
    ca = np.clip(ca, 5.0, 12.5)

    log_ast = np.log(27) + 0.75 * hep + 0.15 * infection + rng.normal(0, 0.45, n)
    ast = np.clip(np.exp(log_ast), 6, 15000)
    alt = np.clip(ast * np.exp(rng.normal(-0.15, 0.35, n)), 4, 12000)

    log_bili = (np.log(0.7) + 0.3 * sp + 0.9 * liver + 0.2 * infection + 0.15 * hep
                + rng.normal(0, 0.42, n))
    bili = np.clip(np.exp(log_bili), 0.1, 40)

    log_inr = (np.log(1.12) + 0.07 * s + 0.35 * liver + 0.06 * infection + 0.05 * hep
               + rng.normal(0, 0.09, n))
    inr = np.exp(log_inr)
    inr = np.where(warfarin, inr * rng.uniform(1.5, 2.9, n), inr)
    inr = np.clip(inr, 0.8, 12)

    log_ldh = (np.log(270) + 0.3 * s + 0.3 * cancer + 0.35 * hep + rng.normal(0, 0.35, n))
    ldh = np.clip(np.exp(log_ldh), 90, 9000)

    log_lip = np.log(28) + 0.3 * aki + 0.2 * sp + rng.normal(0, 0.65, n)
    lip = np.clip(np.exp(log_lip), 3, 3000)

    # ---------------- outcome ----------------
    lp = (0.032 * agec + 0.85 * cancer - 0.35 * postop + 0.55 * s + 0.35 * ckd
          + 0.45 * infection + 0.5 * liver + 0.3 * frailty
          + 0.45 * np.log(lac / 1.5) + 0.3 * np.log(cr / 1.0) + 0.35 * np.log(bun / 18.0)
          - 0.55 * (alb - 3.3) + 0.5 * np.log(inr / 1.15) + 0.25 * np.log(bili / 0.7)
          + 0.25 * np.log(wbc / 10.0) + 0.35 * neutropenic - 0.25 * np.log(plt / 200.0)
          - 0.03 * (hct - 34.0) + 0.04 * np.maximum(0, 135.0 - na)
          - 0.03 * (bic - 23.0) + 0.1 * np.log(glu / 130.0))
    lo, hi = -12.0, 6.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sig(mid + lp).mean() > TARGET_MORTALITY:
            hi = mid
        else:
            lo = mid
    p_death = sig(0.5 * (lo + hi) + lp)
    outcome = (rng.random(n) < p_death).astype(int)

    # ---------------- test-ordering model (separate stream) ----------------
    cbc = rm.random(n) < 0.985
    bmp = rm.random(n) < 0.985
    glu_m = bmp & (rm.random(n) < 0.99)
    ca_m = bmp & (rm.random(n) < 0.92)
    lac_m = rm.random(n) < sig(-0.2 + 1.2 * s + 0.8 * infection)
    lft = rm.random(n) < sig(0.0 + 0.7 * s + 1.0 * liver + 0.5 * infection + 0.3 * cancer)
    alt_m = lft & (rm.random(n) < 0.98)
    bili_m = lft & (rm.random(n) < 0.96)
    alb_m = rm.random(n) < np.where(lft, sig(0.3 + 0.3 * s + 0.5 * cancer), 0.08)
    inr_m = rm.random(n) < sig(1.3 + 0.5 * s + 0.8 * liver + 1.0 * warfarin)
    ldh_m = rm.random(n) < sig(-1.9 + 0.45 * s + 0.5 * cancer + 0.8 * lft)
    lip_m = rm.random(n) < sig(-2.6 + 0.3 * s + 0.9 * lft + 0.3 * infection)

    def mask(x, m):
        x = x.astype(float).copy()
        x[~m] = np.nan
        return x

    data = {
        "age": age, "male": male.astype(float),
        "wbc_max": mask(wbc, cbc), "hematocrit_min": mask(hct, cbc), "platelets_min": mask(plt, cbc),
        "bun_max": mask(bun, bmp), "creatinine_max": mask(cr, bmp), "glucose_max": mask(glu, glu_m),
        "calcium_min": mask(ca, ca_m), "sodium_min": mask(na, bmp), "potassium_max": mask(k, bmp),
        "bicarbonate_min": mask(bic, bmp), "aniongap_max": mask(ag, bmp),
        "lactate_max": mask(lac, lac_m), "ast_max": mask(ast, lft), "alt_max": mask(alt, alt_m),
        "bilirubin_max": mask(bili, bili_m), "albumin_min": mask(alb, alb_m),
        "ldh_max": mask(ldh, ldh_m), "inr_max": mask(inr, inr_m), "lipase_max": mask(lip, lip_m),
        "outcome": outcome.astype(float),
    }
    return data


def fmt(v, d):
    if np.isnan(v):
        return ""
    if d == 0:
        return str(int(round(v)))
    return ("%." + str(d) + "f") % v


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    data = simulate(n)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        cols = [data[c] for c in COLUMNS]
        decs = [DECIMALS[c] for c in COLUMNS]
        for i in range(n):
            w.writerow([fmt(cols[j][i], decs[j]) for j in range(len(COLUMNS))])


if __name__ == "__main__":
    main()
