import sys
import csv
import numpy as np

HEADER = ['age','male','wbc_max','hematocrit_min','platelets_min','bun_max','creatinine_max','glucose_max','calcium_min','sodium_min','potassium_max','bicarbonate_min','aniongap_max','lactate_max','ast_max','alt_max','bilirubin_max','albumin_min','ldh_max','inr_max','lipase_max','outcome']

TARGET_RATE = 0.10


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20240611)
    rng_out = np.random.default_rng(424242)
    r = np.random.default_rng(777)

    # ---------------- latent case mix ----------------
    u = rng.random(n)
    sub = np.where(u < 0.22, 0, np.where(u < 0.65, 1, 2))  # 0 variceal/cirrhotic, 1 upper nonvariceal, 2 lower GI
    var = sub == 0
    upp = sub == 1
    low = sub == 2
    age = np.where(var, rng.normal(56, 11, n), np.where(upp, rng.normal(67, 15, n), rng.normal(73, 12, n)))
    age = np.clip(np.round(age), 18, 95)
    agez = (age - 65.0) / 15.0
    male = rng.random(n) < np.where(var, 0.68, np.where(upp, 0.58, 0.50))
    cirr = var | (rng.random(n) < 0.05)
    alcohol = np.where(var, rng.random(n) < 0.55, rng.random(n) < 0.08)
    ckd = rng.random(n) < np.clip(0.13 + 0.06 * agez, 0.02, 0.5)
    esrd = ckd & (rng.random(n) < 0.25)
    diab = rng.random(n) < 0.27
    cancer = rng.random(n) < 0.10
    anticoag = rng.random(n) < np.where(var, 0.04, np.clip(0.16 + 0.06 * agez, 0.02, 0.5))
    sepsis = rng.random(n) < np.where(cirr, 0.20, 0.10)
    Lsev = rng.normal(0, 1, n)
    L = np.where(cirr, np.clip(1.0 + 0.5 * Lsev, 0, None), 0.0)
    bleed = rng.normal(0, 1, n) + 0.3 * var + 0.2 * anticoag
    sick = 0.5 * bleed + 0.4 * L + 0.7 * sepsis + 0.3 * agez + rng.normal(0, 0.8, n)
    shock = 0.6 * bleed + 0.4 * sick + 0.6 * sepsis + rng.normal(0, 0.7, n)
    isch = (rng.random(n) < sig(1.5 * (shock - 2.8))) * rng.uniform(1.5, 4.0, n)

    # ---------------- labs ----------------
    wbc = 9.0 * np.exp(0.12 * bleed + 0.4 * sepsis + 0.06 * shock + 0.33 * rng.normal(0, 1, n))
    wbc = np.where(cancer & (rng.random(n) < 0.10), wbc * 0.3, wbc)
    wbc = np.clip(wbc, 0.2, 90)

    hct_base = np.where(male, 40.0, 36.0) - 2.0 * ckd - 2.0 * cancer
    hct = hct_base - 12.0 - 3.0 * bleed + rng.normal(0, 3.0, n)
    hct = np.clip(hct, 12, 50)

    plt = np.where(cirr, 80.0 * np.exp(-0.15 * Lsev + 0.45 * rng.normal(0, 1, n)), 225.0 * np.exp(0.35 * rng.normal(0, 1, n)))
    plt = plt * np.exp(-0.08 * bleed - 0.2 * sepsis)
    plt = np.clip(plt, 5, 900)

    cr_base = np.where(male, 1.0, 0.8) * np.exp(0.1 * agez)
    creat = cr_base * np.exp(0.22 * shock + 0.15 * L + 0.25 * rng.normal(0, 1, n))
    creat = creat * np.where(ckd, 2.2, 1.0) * np.where(esrd, 3.0, 1.0)
    creat = np.clip(creat, 0.3, 15)

    bun = 16.0 * creat ** 0.75 * np.exp(np.where(low, 0.0, 0.45 + 0.15 * bleed) + 0.3 * rng.normal(0, 1, n))
    bun = np.clip(bun, 3, 250)

    glu = 125.0 * np.exp(0.25 * rng.normal(0, 1, n) + 0.08 * shock + 0.35 * diab + 0.05 * agez)
    glu = np.clip(glu, 45, 1100)

    alb = 3.4 - 0.55 * L - 0.12 * sick - 0.3 * cancer - 0.1 * bleed - 0.05 * agez + rng.normal(0, 0.4, n)
    alb = np.clip(alb, 1.0, 5.0)

    ca = 8.3 + 0.55 * (alb - 3.4) - 0.12 * bleed - 0.15 * esrd + rng.normal(0, 0.4, n)
    ca = np.clip(ca, 5.0, 11.5)

    na = 139.0 - 3.0 * L - 0.5 * sick + rng.normal(0, 3.0, n)
    na = np.clip(na, 112, 158)

    k = 4.1 + 0.45 * np.log(creat) + 0.1 * shock + 0.4 * esrd + rng.normal(0, 0.45, n)
    k = np.clip(k, 2.6, 7.8)

    lact = 1.5 * np.exp(0.38 * shock + 0.2 * L + 0.3 * rng.normal(0, 1, n))
    lact = np.clip(lact, 0.4, 25)

    bic = 24.0 - 1.1 * (lact - 1.5) - 1.2 * np.log(creat) + rng.normal(0, 2.3, n)
    bic = np.clip(bic, 5, 38)

    ag = 12.5 + 0.9 * (lact - 1.5) + 1.3 * np.log(creat) + 1.2 * (alb - 3.4) + rng.normal(0, 2.2, n)
    ag = np.clip(ag, 3, 40)

    h = rng.normal(0, 1, n)
    ast_med = np.where(cirr, 70.0, 24.0) * np.where(alcohol & ~cirr, 1.3, 1.0)
    ast = ast_med * np.exp(0.55 * h + 0.3 * rng.normal(0, 1, n) + isch)
    ast = np.clip(ast, 5, 15000)
    alt_med = np.where(cirr, 35.0, 20.0)
    alt = alt_med * np.exp(0.55 * h + 0.3 * rng.normal(0, 1, n) + 0.85 * isch)
    alt = np.clip(alt, 3, 10000)

    bili = np.where(cirr, 2.2 * np.exp(0.7 * Lsev + 0.4 * rng.normal(0, 1, n)), 0.6 * np.exp(0.45 * rng.normal(0, 1, n) + 0.3 * sepsis))
    bili = bili * np.exp(0.3 * isch)
    bili = np.clip(bili, 0.1, 45)

    inr = np.where(cirr, 1.45 * np.exp(0.18 * Lsev + 0.1 * rng.normal(0, 1, n)), 1.12 * np.exp(0.07 * rng.normal(0, 1, n) + 0.03 * shock))
    inr_ac = 2.4 * np.exp(0.35 * rng.normal(0, 1, n))
    inr = np.where(anticoag, np.maximum(inr, inr_ac), inr)
    inr = inr * np.exp(0.15 * isch)
    inr = np.clip(inr, 0.8, 12)

    ldh = 210.0 * np.exp(0.1 * shock + 0.3 * cancer + 0.3 * rng.normal(0, 1, n) + 0.6 * isch)
    ldh = np.clip(ldh, 80, 15000)

    lip = 28.0 * np.exp(0.55 * rng.normal(0, 1, n) + 0.3 * np.log(creat))
    panc = rng.random(n) < 0.03 * (1 + 2 * alcohol)
    lip = np.where(panc, lip * np.exp(rng.uniform(1.5, 3.5, n)), lip)
    lip = np.clip(lip, 3, 6000)

    # ---------------- outcome ----------------
    lo = (0.035 * (age - 65) + 0.6 * cirr + 0.25 * L + 0.9 * cancer + 0.5 * sepsis + 0.25 * shock
          + 0.5 * np.log(lact / 1.5) + 0.35 * np.log(bili / 0.8) + 0.7 * np.log(inr / 1.1)
          - 0.5 * (alb - 3.2) + 0.25 * np.log(creat) + 0.2 * np.log(bun / 25.0)
          + 0.25 * np.log(wbc / 10.0) - 0.25 * np.log(plt / 150.0)
          + 0.03 * np.clip(136 - na, 0, None) - 0.03 * (bic - 22) + 0.15 * np.log(ast / 40.0)
          + 0.1 * (k - 4.2) + 0.1 * np.log(glu / 130.0) - 0.15 * (ca - 8.2)
          + 0.02 * (ag - 13) - 0.02 * (hct - 26) + 0.08 * np.log(ldh / 250.0))
    a_lo, a_hi = -20.0, 10.0
    for _ in range(80):
        mid = 0.5 * (a_lo + a_hi)
        if sig(lo + mid).mean() > TARGET_RATE:
            a_hi = mid
        else:
            a_lo = mid
    p = sig(lo + 0.5 * (a_lo + a_hi))
    outcome = (rng_out.random(n) < p).astype(int)

    # ---------------- test ordering (separate stream) ----------------
    cbc = r.random(n) < 0.995
    bmp = r.random(n) < 0.985
    glu_m = bmp & (r.random(n) < 0.99)
    ag_m = bmp & (r.random(n) < 0.995)
    ca_m = bmp & (r.random(n) < np.clip(0.86 + 0.04 * sick, 0, 0.98))
    inr_m = r.random(n) < sig(2.0 + 1.5 * cirr + 1.0 * anticoag + 0.3 * bleed)
    lft = r.random(n) < sig(0.2 + 2.5 * cirr + 0.4 * sick + 0.6 * alcohol)
    astalt_m = lft & (r.random(n) < 0.98)
    bili_m = (lft & (r.random(n) < 0.97)) | (r.random(n) < 0.03)
    alb_m = np.where(lft, r.random(n) < 0.70, r.random(n) < 0.12)
    lact_m = r.random(n) < sig(-0.4 + 0.9 * shock + 0.8 * cirr + 0.6 * sepsis)
    ldh_m = r.random(n) < sig(-1.8 + 0.4 * sick + 0.6 * cancer + 0.6 * lft + 1.0 * (plt < 100))
    lip_m = r.random(n) < sig(-1.8 + 0.8 * alcohol + 0.3 * upp + 0.4 * cirr + 0.8 * lft)

    cols = [
        (wbc, cbc, 1), (hct, cbc, 1), (plt, cbc, 0), (bun, bmp, 0), (creat, bmp, 1),
        (glu, glu_m, 0), (ca, ca_m, 1), (na, bmp, 0), (k, bmp, 1), (bic, bmp, 0),
        (ag, ag_m, 0), (lact, lact_m, 1), (ast, astalt_m, 0), (alt, astalt_m, 0),
        (bili, bili_m, 1), (alb, alb_m, 1), (ldh, ldh_m, 0), (inr, inr_m, 2), (lip, lip_m, 0)]

    def fmt(v, d):
        if d == 0:
            return str(int(round(float(v))))
        return ('%.' + str(d) + 'f') % float(v)

    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for i in range(n):
            row = [str(int(age[i])), str(int(male[i]))]
            for arr, m, d in cols:
                row.append(fmt(arr[i], d) if m[i] else '')
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == '__main__':
    main()
