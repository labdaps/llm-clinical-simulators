import sys
import csv
import numpy as np

SEED = 20240611
TARGET_MORTALITY = 0.24

HEADER = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max", "creatinine_max",
          "glucose_max", "calcium_min", "sodium_min", "potassium_max", "bicarbonate_min", "aniongap_max",
          "lactate_max", "ast_max", "alt_max", "bilirubin_max", "albumin_min", "ldh_max", "inr_max",
          "lipase_max", "outcome"]


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    rng = np.random.default_rng(SEED)
    rng_o = np.random.default_rng(SEED + 7919)

    # ---------------- latent factors ----------------
    age = rng.normal(68.0, 13.5, n)
    young = rng.random(n) < 0.08  # secondary ICH (AVM, sympathomimetic, etc.)
    age[young] = rng.normal(42.0, 12.0, int(young.sum()))
    age = np.round(np.clip(age, 18, 99)).astype(int)
    agec = (age - 67.0)
    male = (rng.random(n) < 0.54).astype(int)

    anticoag = rng.random(n) < sig(-2.4 + 0.05 * agec)
    warf = anticoag & (rng.random(n) < 0.5)
    doac = anticoag & ~warf
    ckd = (rng.random(n) < sig(-2.2 + 0.04 * agec)).astype(float)
    dm = (rng.random(n) < 0.28).astype(float)
    liver = (rng.random(n) < (0.03 + 0.03 * male + 0.03 * (age < 60))).astype(float)

    # hemorrhage severity (volume, IVH, GCS) ; anticoagulation -> expansion
    s = rng.normal(0, 1, n) + 0.45 * anticoag + 0.25 * liver
    s = (s - s.mean()) / s.std()
    z_st = 0.55 * s + np.sqrt(1 - 0.55 ** 2) * rng.normal(0, 1, n)  # systemic stress
    inf = (rng.random(n) < sig(-2.3 + 0.8 * s)).astype(float)  # aspiration/infection
    dh = rng.normal(0, 1, n)  # dehydration / prerenal
    hd = rng.normal(0, 1, n)  # hemodilution after fluids
    pan = (rng.random(n) < 0.01).astype(float)

    # ---------------- labs ----------------
    wbc = np.exp(np.log(9.0) + 0.20 * z_st + 0.30 * inf - 0.2 * liver + 0.25 * rng.normal(0, 1, n))
    wbc = np.clip(wbc, 1.5, 60)

    hct = np.where(male == 1, 41.0, 37.5) - 0.04 * agec - 3.0 * ckd - 4.0 * liver - 1.5 * hd \
        - 0.4 * s + rng.normal(0, 3.3, n)
    hct = np.clip(hct, 15, 58)

    plt = np.exp(np.log(225) - 0.004 * agec - 0.8 * liver - 0.1 * ckd - 0.07 * hd - 0.04 * s
                 + 0.30 * rng.normal(0, 1, n))
    plt = np.clip(plt, 5, 900)

    crbase = np.where(male == 1, 0.95, 0.75)
    logcr = np.log(crbase) + 0.004 * agec + ckd * rng.normal(0.9, 0.35, n) + 0.08 * dh \
        + 0.06 * z_st + 0.18 * rng.normal(0, 1, n)
    cr = np.clip(np.exp(logcr), 0.3, 15)
    bun = np.exp(np.log(15) + 0.006 * agec + 0.8 * (logcr - np.log(crbase)) + 0.15 * dh
                 + 0.22 * rng.normal(0, 1, n))
    bun = np.clip(bun, 3, 200)

    glu = np.exp(np.log(128) + 0.13 * z_st + dm * rng.normal(0.38, 0.2, n) + 0.16 * rng.normal(0, 1, n))
    glu = np.clip(glu, 50, 900)

    alb = 3.8 - 0.01 * agec - 0.7 * liver - 0.2 * ckd - 0.15 * hd - 0.08 * s - 0.15 * inf \
        + rng.normal(0, 0.38, n)
    alb = np.clip(alb, 1.2, 5.2)
    ca = 8.9 + 0.5 * (alb - 3.7) - 0.1 * hd - 0.2 * ckd + rng.normal(0, 0.33, n)
    ca = np.clip(ca, 5.5, 12)

    na = 138.5 - 1.8 * liver - 0.008 * (glu - 128) + 0.5 * s + rng.normal(0, 3.0, n)
    na = np.clip(na, 115, 160)

    k = 4.1 + 0.5 * ckd + 0.15 * np.log(cr / crbase) - 0.12 * z_st + rng.normal(0, 0.4, n)
    k = np.clip(k, 2.5, 7.5)

    lac = np.exp(np.log(1.5) + 0.23 * z_st + 0.15 * s + 0.3 * liver + 0.15 * inf + 0.25 * rng.normal(0, 1, n))
    lac = np.clip(lac, 0.4, 20)

    hco3 = 24.0 - 1.2 * (lac - 1.5) - 2.0 * ckd - 0.5 * dh + rng.normal(0, 2.2, n)
    hco3 = np.clip(hco3, 5, 40)
    ag = 13.0 + 0.9 * (lac - 1.5) + 1.5 * ckd + 0.5 * (cr - 1.0) + rng.normal(0, 2.2, n)
    ag = np.clip(ag, 3, 40)

    logast = np.log(26) + 0.10 * z_st + liver * rng.normal(0.9, 0.4, n) + 0.33 * rng.normal(0, 1, n)
    ast = np.clip(np.exp(logast), 6, 5000)
    alt = np.exp(np.log(22) + 0.75 * (logast - np.log(26)) - 0.35 * liver + 0.30 * rng.normal(0, 1, n))
    alt = np.clip(alt, 4, 5000)
    bili = np.exp(np.log(0.6) + liver * rng.normal(1.0, 0.5, n) + 0.05 * z_st + 0.32 * rng.normal(0, 1, n))
    bili = np.clip(bili, 0.1, 30)
    ldh = np.exp(np.log(230) + 0.12 * z_st + 0.3 * liver + 0.2 * (logast - np.log(26))
                 + 0.22 * rng.normal(0, 1, n))
    ldh = np.clip(ldh, 80, 5000)

    inr = 1.05 * np.exp(0.06 * rng.normal(0, 1, n))
    inr = np.where(warf, 2.4 * np.exp(0.4 * rng.normal(0, 1, n)), inr)
    inr = np.where(doac, 1.15 * np.exp(0.1 * rng.normal(0, 1, n)), inr)
    inr = inr * np.exp(liver * (0.3 + 0.15 * rng.normal(0, 1, n)))
    inr = np.clip(inr, 0.8, 12)

    lip = np.exp(np.log(30) + 0.5 * ckd + 0.1 * z_st + 0.4 * rng.normal(0, 1, n) + pan * 2.3)
    lip = np.clip(lip, 3, 5000)

    # ---------------- outcome ----------------
    lp = (1.35 * s + 0.045 * agec + 0.5 * warf + 0.3 * doac + 0.7 * liver + 0.2 * ckd
          + 0.6 * (np.log(glu) - np.log(128)) + 0.5 * (np.log(wbc) - np.log(9.0))
          + 0.4 * (np.log(lac) - np.log(1.5)) + 0.3 * (logcr - np.log(crbase))
          - 0.05 * (hct - 39.0) + 0.07 * np.maximum(0, 135 - na) + 0.05 * np.maximum(0, na - 145)
          - 0.3 * (alb - 3.7) + 0.3 * (plt < 100) + 0.4 * np.log(inr) - 0.04 * (hco3 - 24.0)
          + 0.2 * inf)
    lo, hi = -10.0, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.mean(sig(mid + lp)) > TARGET_MORTALITY:
            hi = mid
        else:
            lo = mid
    p = sig(0.5 * (lo + hi) + lp)
    outcome = (rng.random(n) < p).astype(int)

    # ---------------- ordering model (separate stream) ----------------
    u = lambda: rng_o.random(n)
    cbc = u() < 0.985
    bmp = u() < 0.985
    m = {}
    m["wbc"] = cbc & (u() < 0.997)
    m["hct"] = cbc & (u() < 0.997)
    m["plt"] = cbc & (u() < 0.995)
    for key in ["bun", "cr", "glu", "na", "k", "hco3"]:
        m[key] = bmp & (u() < 0.996)
    m["ca"] = bmp & (u() < 0.95)
    m["ag"] = m["na"] & m["hco3"] & (u() < 0.99)
    p_inr = np.clip(0.88 + 0.1 * anticoag + 0.05 * liver, 0, 0.995)
    m["inr"] = u() < p_inr
    p_lft = sig(-0.35 + 0.35 * z_st + 1.5 * liver + 0.3 * anticoag + 0.3 * (age < 50) + 0.3 * inf)
    lft = u() < p_lft
    m["ast"] = lft & (u() < 0.97)
    m["alt"] = lft & (u() < 0.97)
    m["bili"] = lft & (u() < 0.94)
    p_alb = np.clip(np.where(lft, 0.65, 0.08) + 0.1 * liver, 0, 1)
    m["alb"] = u() < p_alb
    m["lac"] = u() < sig(-0.7 + 0.5 * z_st + 0.6 * inf + 0.8 * liver)
    m["ldh"] = u() < sig(-2.4 + 0.8 * lft + 0.3 * z_st + 1.0 * liver)
    m["lip"] = u() < sig(-2.9 + 0.9 * lft + 0.6 * liver + 0.3 * z_st)

    cols = [("wbc", wbc, 1), ("hct", hct, 1), ("plt", plt, 0), ("bun", bun, 0), ("cr", cr, 2),
            ("glu", glu, 0), ("ca", ca, 1), ("na", na, 0), ("k", k, 1), ("hco3", hco3, 0),
            ("ag", ag, 0), ("lac", lac, 1), ("ast", ast, 0), ("alt", alt, 0), ("bili", bili, 1),
            ("alb", alb, 1), ("ldh", ldh, 0), ("inr", inr, 2), ("lip", lip, 0)]

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for i in range(n):
            row = [str(int(age[i])), str(int(male[i]))]
            for key, arr, dec in cols:
                if m[key][i]:
                    if dec == 0:
                        row.append(str(int(round(float(arr[i])))))
                    else:
                        row.append(f"{float(arr[i]):.{dec}f}")
                else:
                    row.append("")
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == "__main__":
    main()
