import sys
import csv
import numpy as np

COLS = ['age','male','wbc_max','hematocrit_min','platelets_min','bun_max','creatinine_max','glucose_max','calcium_min','sodium_min','potassium_max','bicarbonate_min','aniongap_max','lactate_max','ast_max','alt_max','bilirubin_max','albumin_min','ldh_max','inr_max','lipase_max','outcome']

DEC = {'wbc_max':1,'hematocrit_min':1,'platelets_min':0,'bun_max':0,'creatinine_max':1,'glucose_max':0,'calcium_min':1,'sodium_min':0,'potassium_max':1,'bicarbonate_min':0,'aniongap_max':0,'lactate_max':1,'ast_max':0,'alt_max':0,'bilirubin_max':1,'albumin_min':1,'ldh_max':0,'inr_max':1,'lipase_max':0}

TARGET_RATE = 0.14


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20240611)
    rngm = np.random.default_rng(97531)

    # ---------------- latent case mix ----------------
    # 0 = elderly ground-level fall, 1 = young high-energy (MVC, motorcycle), 2 = middle-aged assault/fall/alcohol
    sub = rng.choice(3, size=n, p=[0.45, 0.30, 0.25])
    a0 = 60.0 + rng.gamma(3.0, 5.5, n)
    a1 = 18.0 + rng.gamma(2.2, 9.5, n)
    a2 = 25.0 + rng.gamma(4.0, 7.0, n)
    age = np.where(sub == 0, a0, np.where(sub == 1, a1, a2))
    age = np.clip(np.round(age), 18, 99)
    pmale = np.where(sub == 0, 0.50, np.where(sub == 1, 0.75, 0.72))
    male = (rng.random(n) < pmale).astype(int)
    fem = 1 - male

    comorb = rng.normal(0, 1, n) + 0.03 * (age - 55)
    ckd = (rng.random(n) < sig(-3.0 + 0.8 * comorb)).astype(float)
    diab = (rng.random(n) < sig(-1.9 + 0.5 * comorb)).astype(float)
    pac = np.where(sub == 0, 0.22, 0.02 + 0.002 * np.clip(age - 40, 0, None))
    anticoag = (rng.random(n) < pac).astype(float)
    palc = np.where(sub == 2, 0.35, np.where(sub == 1, 0.20, 0.07))
    alcohol = (rng.random(n) < palc).astype(float)
    liver = ((alcohol > 0) & (rng.random(n) < 0.2)) | (rng.random(n) < 0.02)
    liver = liver.astype(float)

    # brain injury severity (higher = worse)
    sev = rng.normal(0, 1, n) + np.where(sub == 1, 0.4, 0.0) + 0.4 * anticoag
    # extracranial injury burden
    poly = rng.normal(0, 1, n) + np.where(sub == 1, 1.0, np.where(sub == 2, 0.0, -0.6))
    polyp = np.maximum(poly, 0)
    abdo = ((rng.random(n) < sig(-2.0 + 1.2 * poly))).astype(float)
    shock = np.maximum(0, 0.7 * poly + 0.3 * sev + rng.normal(0, 0.7, n) - 0.8)
    coag = np.maximum(0, 0.5 * sev + 0.4 * shock + rng.normal(0, 0.6, n) - 0.5)
    stress = 0.5 * sev + 0.4 * shock + rng.normal(0, 0.6, n)
    aki = np.maximum(0, 0.6 * shock + 0.3 * comorb + rng.normal(0, 0.6, n) - 0.8)
    hts = ((sev > 0.8) & (rng.random(n) < 0.5)).astype(float)
    siadh = (rng.random(n) < sig(-2.8 + 0.4 * sev + 0.02 * (age - 55))).astype(float)

    # ---------------- labs ----------------
    lactate = np.exp(np.log(1.3) + 0.45 * shock + 0.12 * sev + 0.15 * alcohol + 0.35 * rng.normal(0, 1, n))
    lactate = np.clip(lactate, 0.4, 25)
    wbc = np.exp(np.log(10.5) + 0.15 * stress + 0.1 * shock - 0.003 * (age - 55) + 0.3 * rng.normal(0, 1, n))
    wbc = np.clip(wbc, 1.5, 60)
    hct = 37.5 - 3.5 * shock - 1.2 * polyp - 3.0 * fem - 0.04 * (age - 55) - 2.0 * ckd - 1.0 * liver + rng.normal(0, 3.5, n)
    hct = np.clip(hct, 15, 55)
    plt = np.exp(np.log(215) - 0.12 * shock - 0.15 * coag - 0.45 * liver - 0.15 * alcohol - 0.003 * (age - 55) + 0.3 * rng.normal(0, 1, n))
    plt = np.clip(plt, 5, 900)
    zr = rng.normal(0, 1, n)
    cr = np.exp(np.log(0.85) + 0.18 * male + 0.65 * ckd + 0.5 * aki + 0.004 * (age - 55) + 0.18 * zr + 0.1 * rng.normal(0, 1, n))
    cr = np.clip(cr, 0.2, 15)
    bun = np.exp(np.log(15) + 0.008 * (age - 55) + 0.55 * ckd + 0.4 * aki + 0.2 * zr + 0.22 * rng.normal(0, 1, n))
    bun = np.clip(bun, 2, 200)
    glu = np.exp(np.log(135) + 0.12 * stress + 0.35 * diab + 0.002 * (age - 55) + 0.22 * rng.normal(0, 1, n))
    glu = np.clip(glu, 50, 1200)
    alb = 3.75 - 0.012 * (age - 55) - 0.25 * shock - 0.12 * polyp - 0.35 * liver - 0.1 * comorb + 0.4 * rng.normal(0, 1, n)
    alb = np.clip(alb, 1.0, 5.5)
    ca = 8.7 + 0.7 * (alb - 3.6) - 0.2 * shock - 0.1 * ckd + 0.35 * rng.normal(0, 1, n)
    ca = np.clip(ca, 5.0, 12.0)
    na = 138.5 + 2.5 * hts - 5.0 * siadh - 0.03 * (age - 55) + 2.3 * rng.normal(0, 1, n)
    na = np.clip(na, 115, 165)
    k = 4.1 + 0.35 * ckd + 0.3 * aki + 0.15 * shock + 0.35 * np.abs(rng.normal(0, 1, n)) + 0.2 * rng.normal(0, 1, n)
    k = np.clip(k, 2.6, 8.0)
    lex = np.clip(lactate - 1.3, -1, 12)
    hco3 = 23.8 - 1.1 * lex - 1.5 * ckd - 1.2 * aki - 0.5 * shock + 2.0 * rng.normal(0, 1, n)
    hco3 = np.clip(hco3, 5, 40)
    ag = 12.5 + 0.9 * lex + 1.0 * aki + 0.8 * ckd + 0.3 * alcohol + 2.0 * rng.normal(0, 1, n)
    ag = np.clip(ag, 3, 40)
    ast = np.exp(np.log(32) + 0.45 * polyp + 0.35 * shock + 0.6 * alcohol + 0.4 * liver + 0.1 * sev + 0.5 * rng.normal(0, 1, n))
    ast = np.clip(ast, 8, 10000)
    alt = np.exp(np.log(26) + 0.7 * (np.log(ast) - np.log(32)) - 0.3 * alcohol - 0.004 * (age - 55) + 0.35 * rng.normal(0, 1, n))
    alt = np.clip(alt, 5, 8000)
    bili = np.exp(np.log(0.6) + 0.6 * liver + 0.15 * shock + 0.12 * male + 0.4 * rng.normal(0, 1, n))
    bili = np.clip(bili, 0.1, 30)
    ldh = np.exp(np.log(240) + 0.3 * polyp + 0.25 * shock + 0.12 * sev + 0.3 * rng.normal(0, 1, n))
    ldh = np.clip(ldh, 80, 5000)
    inr = np.exp(np.log(1.08) + 0.08 * coag + 0.05 * shock + 0.25 * liver + 0.04 * rng.normal(0, 1, n))
    inr = inr * np.where(anticoag > 0, np.exp(rng.normal(np.log(2.0), 0.35, n)), 1.0)
    inr = np.clip(inr, 0.8, 12)
    lip = np.exp(np.log(30) + 0.45 * alcohol + 0.8 * abdo * polyp + 0.4 * ckd + 0.12 * sev + 0.6 * rng.normal(0, 1, n))
    lip = np.clip(lip, 3, 5000)

    # ---------------- outcome ----------------
    lp = (1.4 * sev + 0.045 * (age - 60) + 0.35 * shock + 0.4 * coag + 0.3 * anticoag + 0.2 * comorb
          + 0.4 * np.log(glu / 135) + 0.25 * np.log(lactate / 1.3)
          + 0.4 * np.clip(inr - 1.1, 0, 3) - 0.25 * np.log(plt / 215)
          + 0.25 * np.log(cr / 0.9) - 0.25 * (alb - 3.6) - 0.02 * (hct - 35)
          + 0.04 * np.abs(na - 139) + 0.2 * hts)
    lo, hi = -20.0, 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if np.mean(sig(mid + lp)) > TARGET_RATE:
            hi = mid
        else:
            lo = mid
    p = sig(0.5 * (lo + hi) + lp)
    outcome = (rng.random(n) < p).astype(int)

    # ---------------- test ordering (separate stream) ----------------
    u = lambda: rngm.random(n)
    cbc = u() < 0.985
    bmp = u() < 0.985
    m = {}
    m['wbc_max'] = cbc & (u() < 0.995)
    m['hematocrit_min'] = cbc | (u() < 0.3)
    m['platelets_min'] = cbc & (u() < 0.995)
    for c in ['bun_max', 'creatinine_max', 'glucose_max', 'sodium_min', 'potassium_max', 'bicarbonate_min']:
        m[c] = bmp & (u() < 0.997)
    m['aniongap_max'] = bmp & (u() < 0.99)
    m['calcium_min'] = bmp & (u() < sig(2.2 + 0.4 * sev + 0.4 * shock))
    m['inr_max'] = u() < sig(1.8 + 1.5 * anticoag + 0.5 * sev + 0.5 * shock + 0.3 * polyp)
    m['lactate_max'] = u() < sig(-0.6 + 0.9 * shock + 0.5 * poly + 0.4 * sev + 0.5 * (sub == 1))
    lft = u() < sig(-0.3 + 0.6 * poly + 0.5 * shock + 0.8 * alcohol + 0.6 * liver + 0.2 * sev)
    m['ast_max'] = lft & (u() < 0.995)
    m['alt_max'] = lft & (u() < 0.995)
    m['bilirubin_max'] = lft & (u() < 0.97)
    m['albumin_min'] = np.where(lft, u() < 0.7, u() < 0.12)
    m['ldh_max'] = u() < sig(-2.2 + 0.3 * sev + 0.4 * shock + 0.6 * lft)
    m['lipase_max'] = u() < sig(-2.0 + 0.5 * poly + 0.8 * alcohol + 0.3 * shock + 0.9 * lft)

    vals = {'wbc_max': wbc, 'hematocrit_min': hct, 'platelets_min': plt, 'bun_max': bun, 'creatinine_max': cr,
            'glucose_max': glu, 'calcium_min': ca, 'sodium_min': na, 'potassium_max': k, 'bicarbonate_min': hco3,
            'aniongap_max': ag, 'lactate_max': lactate, 'ast_max': ast, 'alt_max': alt, 'bilirubin_max': bili,
            'albumin_min': alb, 'ldh_max': ldh, 'inr_max': inr, 'lipase_max': lip}

    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            row = [str(int(age[i])), str(int(male[i]))]
            for c in COLS[2:-1]:
                if m[c][i]:
                    d = DEC[c]
                    v = float(vals[c][i])
                    row.append(str(int(round(v))) if d == 0 else ('%.' + str(d) + 'f') % v)
                else:
                    row.append('')
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == '__main__':
    main()
