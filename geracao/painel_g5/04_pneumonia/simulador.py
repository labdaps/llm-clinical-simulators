import sys
import csv
import numpy as np

COLS = ['age','male','wbc_max','hematocrit_min','platelets_min','bun_max','creatinine_max','glucose_max','calcium_min','sodium_min','potassium_max','bicarbonate_min','aniongap_max','lactate_max','ast_max','alt_max','bilirubin_max','albumin_min','ldh_max','inr_max','lipase_max','outcome']

DEC = {'age':0,'male':0,'wbc_max':1,'hematocrit_min':1,'platelets_min':0,'bun_max':0,'creatinine_max':2,'glucose_max':0,'calcium_min':1,'sodium_min':0,'potassium_max':1,'bicarbonate_min':0,'aniongap_max':0,'lactate_max':1,'ast_max':0,'alt_max':0,'bilirubin_max':1,'albumin_min':1,'ldh_max':0,'inr_max':2,'lipase_max':0,'outcome':0}

TARGET_MORTALITY = 0.22


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=20240611):
    rng = np.random.default_rng(seed)
    rm = np.random.default_rng(seed + 100003)  # separate stream for test ordering

    # ---------------- demographics ----------------
    age = rng.normal(67.0, 14.5, n)
    young = rng.random(n) < 0.12
    age[young] = rng.normal(43.0, 12.0, int(young.sum()))
    age = np.clip(np.round(age), 18, 99)
    male = (rng.random(n) < 0.54).astype(int)
    a = (age - 65.0) / 15.0

    # ---------------- subtype: 0 bacterial CAP, 1 viral, 2 HCAP/HAP/resistant, 3 immunocompromised ----
    sub = rng.choice(4, size=n, p=[0.42, 0.18, 0.25, 0.15])
    s0 = (sub == 0).astype(float)
    s1 = (sub == 1).astype(float)
    s2 = (sub == 2).astype(float)
    s3 = (sub == 3).astype(float)

    # ---------------- chronic state ----------------
    frail = rng.normal(0.0, 1.0, n) + 0.35 * a
    ckd = rng.random(n) < sig(-1.7 + 0.5 * a + 0.4 * s2 + 0.3 * frail)
    esrd = ckd & (rng.random(n) < 0.2)
    liver = rng.random(n) < sig(-3.0 + 0.4 * s2 + 0.3 * frail)
    dm = rng.random(n) < sig(-0.9 + 0.2 * a)
    chf = rng.random(n) < sig(-1.7 + 0.6 * a + 0.2 * frail)
    copd = rng.random(n) < sig(-1.1 + 0.3 * a - 0.4 * s3)
    malig = np.where(sub == 3, rng.random(n) < 0.65, rng.random(n) < 0.07)
    anticoag = rng.random(n) < sig(-2.3 + 0.5 * a + 0.9 * chf)

    # ---------------- acute severity and organ dysfunction ----------------
    sev = rng.normal(0.0, 1.0, n) + 0.12 * a + 0.25 * s2 + 0.3 * s3 - 0.1 * s1 + 0.15 * frail
    shock = rng.random(n) < sig(-1.2 + 1.3 * sev + 0.25 * s0)
    aki = rng.random(n) < sig(-1.3 + 0.9 * sev + 0.8 * shock + 0.8 * ckd + 0.3 * chf)
    aki = aki & (~esrd)
    shockliver = shock & (rng.random(n) < sig(-2.3 + 0.6 * sev))
    dic = rng.random(n) < sig(-3.2 + 1.0 * sev + 0.8 * shock)
    pancreatitis = rng.random(n) < 0.01

    # ---------------- labs ----------------
    wbc_med = np.select([sub == 0, sub == 1, sub == 2, sub == 3], [14.0, 9.0, 13.0, 6.5])
    lwbc = np.log(wbc_med) + 0.15 * sev + rng.normal(0, 0.45, n)
    wbc = np.exp(lwbc)
    leukopenia = rng.random(n) < sig(-3.2 + 0.8 * sev + 1.3 * s3 + 0.4 * s1)
    wbc = np.where(leukopenia, wbc * rng.uniform(0.08, 0.35, n), wbc)
    wbc = np.clip(wbc, 0.1, 150.0)

    hct = 33.0 - 1.5 * sev - 2.0 * ckd - 2.5 * malig - 1.5 * liver + 1.5 * male + 1.0 * copd - 1.0 * shock + rng.normal(0, 4.5, n)
    hct = np.clip(hct, 12.0, 60.0)

    lplt = np.log(215.0) - 0.18 * sev - 0.35 * liver - 0.6 * (malig & (sub == 3)) - 0.8 * dic - 0.1 * shock + rng.normal(0, 0.42, n)
    plt = np.clip(np.exp(lplt), 3.0, 1200.0)

    lcr = np.log(0.85) + 0.15 * male + 0.6 * ckd + 1.2 * esrd + aki * rng.uniform(0.3, 1.2, n) + 0.08 * sev + rng.normal(0, 0.25, n)
    cr = np.clip(np.exp(lcr), 0.2, 15.0)

    lbun = np.log(16.0) + 0.75 * (np.log(cr) - np.log(0.9)) + 0.12 * a + 0.12 * sev + 0.12 * chf + rng.normal(0, 0.3, n)
    bun = np.clip(np.exp(lbun), 2.0, 250.0)

    lglu = np.log(128.0) + 0.35 * dm + 0.07 * sev + 0.1 * shock + rng.normal(0, 0.24, n)
    glu = np.exp(lglu)
    glu = np.where(dm & (rng.random(n) < 0.05), glu * rng.uniform(1.5, 3.0, n), glu)
    glu = np.clip(glu, 40.0, 1500.0)

    na = 137.5 - 1.2 * chf - 1.5 * liver - 0.8 * s0 + 0.3 * sev * (rng.random(n) < 0.3) + rng.normal(0, 4.0, n)
    hyper = rng.random(n) < sig(-3.5 + 0.5 * a + 0.3 * sev)
    na = np.where(hyper, na + rng.uniform(4, 14, n), na)
    na = np.clip(na, 110.0, 170.0)

    lac = np.exp(np.log(1.4) + 0.32 * sev + 0.6 * shock + 0.3 * liver + 0.5 * shockliver + rng.normal(0, 0.38, n))
    lac = np.clip(lac, 0.3, 25.0)

    alb = 3.2 - 0.25 * sev - 0.35 * liver - 0.3 * malig - 0.15 * frail - 0.1 * shock + rng.normal(0, 0.45, n)
    alb = np.clip(alb, 1.0, 5.2)

    k = 4.0 + 0.35 * np.log(cr / 0.9) + 0.25 * aki + 0.3 * esrd + 0.1 * shock + 0.1 * dm + rng.gamma(2.0, 0.22, n) - 0.44 + rng.normal(0, 0.3, n)
    k = np.clip(k, 2.2, 8.5)

    ag = 10.5 + 0.9 * (lac - 1.4) + 2.0 * np.log(cr / 0.9) + 1.25 * (alb - 3.2) + rng.normal(0, 2.3, n)
    ag = np.where(dm & (rng.random(n) < 0.02), ag + rng.uniform(6, 15, n), ag)
    ag = np.clip(ag, 3.0, 45.0)

    hco3 = 25.0 - 0.7 * (ag - 11.0) - 1.5 * aki - 1.0 * shock - 1.0 * esrd + 3.5 * copd + rng.normal(0, 3.0, n)
    hco3 = np.clip(hco3, 5.0, 45.0)

    ca = 8.5 + 0.6 * (alb - 3.2) - 0.2 * sev - 0.2 * aki - 0.1 * shock + rng.normal(0, 0.45, n)
    ca = np.clip(ca, 5.0, 12.5)

    last = np.log(30.0) + 0.25 * sev + 0.6 * liver + 0.3 * s1 + 0.2 * shock + shockliver * rng.uniform(1.5, 3.5, n) + rng.normal(0, 0.55, n)
    ast = np.clip(np.exp(last), 6.0, 15000.0)
    lalt = np.log(24.0) + 0.75 * (last - np.log(30.0)) - 0.15 * liver + rng.normal(0, 0.4, n)
    alt = np.clip(np.exp(lalt), 4.0, 12000.0)

    lbili = np.log(0.6) + 0.18 * sev + 1.0 * liver + 0.3 * shock + 0.3 * shockliver + rng.normal(0, 0.5, n)
    bili = np.clip(np.exp(lbili), 0.1, 40.0)

    lldh = np.log(260.0) + 0.22 * sev + 0.35 * s1 + 0.5 * s3 + 0.35 * (last - np.log(30.0)) + rng.normal(0, 0.35, n)
    ldh = np.clip(np.exp(lldh), 90.0, 15000.0)

    linr = np.log(1.15) + 0.07 * sev + 0.35 * liver + 0.6 * anticoag + 0.25 * dic + 0.3 * shockliver + rng.normal(0, 0.11, n)
    inr = np.clip(np.exp(linr), 0.8, 12.0)

    llip = np.log(28.0) + 0.15 * sev + 0.35 * shock + 0.3 * aki + 0.4 * esrd + pancreatitis * rng.uniform(2.0, 4.0, n) + rng.normal(0, 0.7, n)
    lip = np.clip(np.exp(llip), 3.0, 8000.0)

    # ---------------- outcome ----------------
    goc = rng.normal(0, 0.5, n)  # goals of care / unmeasured factors
    lp = (0.45 * a + 0.5 * sev + 0.45 * shock + 0.3 * aki + 0.75 * malig + 0.6 * liver + 0.2 * chf
          + 0.25 * frail + 0.3 * s2 - 0.1 * s1 + 0.15 * s3
          + 0.35 * np.log(lac / 1.5) + 0.35 * np.log(bun / 20.0) - 0.4 * (alb - 3.0)
          + 0.35 * (plt < 100) + 0.15 * np.log(bili / 0.7) + 0.4 * np.log(inr / 1.15)
          + 0.25 * (wbc < 4) + 0.15 * np.log(np.maximum(wbc, 4.0) / 12.0)
          + 0.03 * np.abs(na - 138.0) + 0.1 * np.log(glu / 130.0) - 0.15 * (hct - 32.0) / 5.0
          + 0.08 * np.log(ast / 35.0) + 0.1 * np.log(ldh / 280.0) + 0.1 * (k > 5.5)
          - 0.03 * (hco3 - 23.0) + goc)
    lo, hi = -15.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.mean(sig(mid + lp)) > TARGET_MORTALITY:
            hi = mid
        else:
            lo = mid
    p = sig(0.5 * (lo + hi) + lp)
    outcome = (rng.random(n) < p).astype(int)

    # ---------------- test ordering (separate stream) ----------------
    cbc = rm.random(n) < 0.985
    bmp = rm.random(n) < 0.985
    glu_m = bmp & (rm.random(n) < 0.995)
    ag_m = bmp & (rm.random(n) < 0.99)
    ca_m = bmp & (rm.random(n) < sig(1.6 + 0.4 * sev + 0.5 * aki))
    lac_m = rm.random(n) < sig(-0.1 + 0.9 * sev + 1.2 * shock + 0.3 * s0)
    lft = rm.random(n) < sig(0.1 + 0.6 * sev + 1.2 * liver + 0.5 * shock + 0.3 * s3 + 0.2 * s1)
    ast_m = lft & (rm.random(n) < 0.98)
    alt_m = lft & (rm.random(n) < 0.97)
    bili_m = lft & (rm.random(n) < 0.97)
    alb_m = np.where(lft, rm.random(n) < 0.75, rm.random(n) < 0.15)
    ldh_m = rm.random(n) < sig(-1.5 + 1.1 * s1 + 1.4 * s3 + 0.4 * sev + 0.4 * lft)
    inr_m = rm.random(n) < sig(0.2 + 0.5 * sev + 2.0 * anticoag + 1.2 * liver + 0.5 * shock + 0.3 * dic)
    lip_m = rm.random(n) < sig(-2.4 + 0.3 * sev + 0.9 * (ast > 100) + 2.5 * pancreatitis + 0.4 * liver)

    def mask(v, m):
        v = v.astype(float).copy()
        v[~m] = np.nan
        return v

    data = {
        'age': age, 'male': male,
        'wbc_max': mask(wbc, cbc), 'hematocrit_min': mask(hct, cbc), 'platelets_min': mask(plt, cbc),
        'bun_max': mask(bun, bmp), 'creatinine_max': mask(cr, bmp), 'glucose_max': mask(glu, glu_m),
        'calcium_min': mask(ca, ca_m), 'sodium_min': mask(na, bmp), 'potassium_max': mask(k, bmp),
        'bicarbonate_min': mask(hco3, bmp), 'aniongap_max': mask(ag, ag_m), 'lactate_max': mask(lac, lac_m),
        'ast_max': mask(ast, ast_m), 'alt_max': mask(alt, alt_m), 'bilirubin_max': mask(bili, bili_m),
        'albumin_min': mask(alb, alb_m), 'ldh_max': mask(ldh, ldh_m), 'inr_max': mask(inr, inr_m),
        'lipase_max': mask(lip, lip_m), 'outcome': outcome,
    }
    return data


def fmt(v, d):
    v = float(v)
    if np.isnan(v):
        return ''
    if d == 0:
        return str(int(round(v)))
    return ('%.' + str(d) + 'f') % v


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    data = simulate(n)
    with open(out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        for i in range(n):
            w.writerow([fmt(data[c][i], DEC[c]) for c in COLS])


if __name__ == '__main__':
    main()
