import sys
import csv
import numpy as np

SEED = 20240611
SEED_ORD = 977531
TARGET_MORT = 0.12

COLS = ['age','male','wbc_max','hematocrit_min','platelets_min','bun_max','creatinine_max','glucose_max','calcium_min','sodium_min','potassium_max','bicarbonate_min','aniongap_max','lactate_max','ast_max','alt_max','bilirubin_max','albumin_min','ldh_max','inr_max','lipase_max','outcome']

DEC = {'wbc_max':1,'hematocrit_min':1,'platelets_min':0,'bun_max':0,'creatinine_max':2,'glucose_max':0,'calcium_min':1,'sodium_min':0,'potassium_max':1,'bicarbonate_min':0,'aniongap_max':0,'lactate_max':1,'ast_max':0,'alt_max':0,'bilirubin_max':1,'albumin_min':1,'ldh_max':0,'inr_max':2,'lipase_max':0}


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def calibrate(lp, target):
    lo, hi = -20.0, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.mean(sig(lp + mid)) > target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(SEED)
    ro = np.random.default_rng(SEED_ORD)

    # ---------- latent case mix ----------
    # 0 = elderly low-energy fall (SDH, anticoagulation), 1 = high-energy polytrauma, 2 = isolated TBI in younger adults (fall/assault)
    sub = rng.choice(3, size=n, p=[0.48, 0.27, 0.25])
    k0 = sub == 0
    k1 = sub == 1
    k2 = sub == 2
    age = np.empty(n)
    age[k0] = rng.normal(76, 10, k0.sum())
    age[k1] = 18 + rng.gamma(2.0, 13.0, k1.sum())
    age[k2] = 18 + rng.gamma(2.3, 14.0, k2.sum())
    age = np.round(np.clip(age, 18, 99))
    pm = np.where(k0, 0.52, np.where(k1, 0.74, 0.70))
    male = (rng.random(n) < pm).astype(int)
    fem = 1 - male

    # TBI severity (higher = worse; patients dying before 30 h are excluded, so upper tail truncated)
    mu_s = np.where(k0, -0.1, np.where(k1, 0.4, -0.2))
    s = np.clip(rng.normal(mu_s, 1.0), -2.5, 2.8)
    spos = np.maximum(s, 0.0)
    # extracranial injury burden
    pt = np.where(k1, rng.gamma(2.0, 0.6, n), rng.gamma(0.6, 0.25, n))
    abd = (rng.random(n) < np.clip(0.08 + 0.25 * pt, 0, 0.8)).astype(float)
    # hemorrhagic shock / hypoperfusion
    shock = np.maximum(0.0, 0.7 * pt + 0.25 * s + rng.normal(0, 0.5, n) - 0.6)
    # comorbidity burden
    cm = rng.normal(0, 1, n) + 0.03 * (age - 60)
    ckd = (rng.random(n) < np.clip(0.01 + 0.003 * (age - 35) + 0.03 * cm, 0.01, 0.35)).astype(float)
    dm = (rng.random(n) < np.clip(0.05 + 0.004 * (age - 35) + 0.03 * cm, 0.03, 0.35)).astype(float)
    anticoag_b = rng.random(n) < np.where(k0, 0.22, np.where(age > 60, 0.10, 0.015))
    warf_b = anticoag_b & (rng.random(n) < 0.45)
    anticoag = anticoag_b.astype(float)
    warf = warf_b.astype(float)
    alc_b = rng.random(n) < np.where(k0, 0.10, 0.25)
    cirr = (alc_b & (rng.random(n) < 0.15)).astype(float)
    alc = alc_b.astype(float)

    # ---------- laboratory values ----------
    wbc = np.clip(np.exp(np.log(9.5) + 0.15 * s + 0.22 * pt + 0.10 * shock - 0.002 * (age - 50) + rng.normal(0, 0.3, n)), 1.5, 60)
    hct = np.clip(41.5 - 3.5 * fem - 0.04 * np.maximum(age - 50, 0) - 3.5 * pt - 2.0 * shock - 0.8 * spos - 2.0 * cirr - 2.5 * ckd + rng.normal(0, 3.5, n), 15, 58)
    plt = np.clip(np.exp(np.log(235) - 0.08 * spos - 0.22 * pt - 0.15 * shock - 0.0025 * (age - 50) - 0.55 * cirr - 0.08 * alc + rng.normal(0, 0.3, n)), 8, 900)
    crb = np.where(male == 1, 1.0, 0.78) * np.exp(0.004 * (age - 50))
    cr = np.clip(crb * np.exp(ckd * rng.normal(0.8, 0.45, n) + 0.22 * shock + rng.normal(0, 0.15, n)), 0.2, 15)
    bun = np.clip(np.exp(np.log(13) + 0.008 * (age - 50) + 0.85 * np.log(cr / crb) + 0.1 * pt + rng.normal(0, 0.28, n)), 3, 200)
    glu = np.clip(np.exp(np.log(122) + 0.12 * s + 0.10 * pt + 0.10 * shock + 0.003 * (age - 50) + dm * rng.normal(0.4, 0.25, n) + rng.normal(0, 0.18, n)), 55, 1200)
    alb = np.clip(3.95 - 0.008 * np.maximum(age - 40, 0) - 0.25 * pt - 0.08 * s - 0.5 * cirr - 0.2 * shock - 0.1 * ckd + rng.normal(0, 0.33, n), 1.2, 5.3)
    ca = np.clip(8.65 + 0.55 * (alb - 3.7) - 0.3 * shock - 0.1 * pt + rng.normal(0, 0.38, n), 5.0, 11.8)
    siadh = (rng.random(n) < np.clip(0.03 + 0.0012 * (age - 40), 0.02, 0.10)).astype(float)
    na = np.clip(138.5 + 0.6 * spos - 0.025 * np.maximum(age - 50, 0) - 2.0 * cirr - siadh * rng.gamma(2.0, 3.0, n) + rng.normal(0, 2.6, n), 112, 162)
    k = np.clip(4.05 + 0.45 * ckd + 0.08 * np.clip(cr - 1, 0, 6) + 0.15 * shock - 0.1 * spos + rng.normal(0, 0.38, n), 2.6, 8.0)
    lac = np.clip(np.exp(np.log(1.4) + 0.25 * pt + 0.45 * shock + 0.06 * s + 0.15 * alc + rng.normal(0, 0.35, n)), 0.3, 25)
    hco3 = np.clip(24.5 - 0.9 * (lac - 1.4) - 1.5 * ckd - 0.25 * np.clip(cr - 1, 0, 10) - 0.5 * pt + rng.normal(0, 2.0, n), 5, 40)
    agap = np.clip(12.5 + 0.75 * (lac - 1.4) + 0.45 * np.clip(cr - 1, 0, 10) + 0.5 * (alb - 3.7) + rng.normal(0, 2.0, n), 3, 40)
    ast = np.clip(np.exp(np.log(28) + 0.55 * pt + 0.3 * shock + 0.1 * spos + 0.5 * alc + 0.4 * cirr + rng.normal(0, 0.45, n)), 8, 12000)
    alt = np.clip(np.exp(0.82 * np.log(ast) + 0.25 - 0.25 * alc + rng.normal(0, 0.33, n)), 4, 9000)
    bili = np.clip(np.exp(np.log(0.6) + 0.15 * pt + 0.9 * cirr + 0.12 * shock + 0.15 * male + rng.normal(0, 0.4, n)), 0.1, 30)
    ldh = np.clip(np.exp(np.log(235) + 0.35 * pt + 0.25 * shock + 0.12 * spos + 0.002 * (age - 50) + rng.normal(0, 0.3, n)), 90, 6000)
    inr = (1.05 + 0.06 * spos + 0.12 * pt + 0.18 * shock + 0.6 * cirr + 0.001 * (age - 50)) * np.exp(rng.normal(0, 0.06, n))
    inr = np.clip(inr + warf * rng.gamma(4.0, 0.35, n), 0.8, 12)
    lip = np.clip(np.exp(np.log(28) + 0.6 * abd + 0.1 * pt + 0.25 * alc + 0.35 * np.log(cr / crb) + rng.normal(0, 0.5, n)), 3, 6000)

    # ---------- outcome ----------
    lp = (1.4 * s + 0.045 * (age - 60) + 0.012 * (age - 60) * spos + 0.4 * pt + 0.6 * shock
          + 0.25 * cm + 0.35 * warf + 0.4 * cirr + 0.5 * np.log(glu / 130.0)
          + 0.5 * np.clip(inr - 1.1, 0, 4) + 0.3 * np.log(lac / 1.4) - 0.35 * (alb - 3.7)
          - 0.35 * np.log(plt / 220.0) + 0.3 * np.log(bun / 15.0) + 0.15 * np.log(wbc / 10.0)
          + 0.03 * np.abs(na - 139.0))
    b0 = calibrate(lp, TARGET_MORT)
    prob = sig(lp + b0)
    y = (rng.random(n) < prob).astype(int)

    # ---------- test ordering model (separate stream) ----------
    a = 0.6 * s + 0.8 * pt + shock
    u = lambda: ro.random(n)
    any_lab = u() < 0.985
    chem = any_lab & (u() < 0.975)
    cbc = any_lab & (u() < np.clip(0.97 + 0.01 * a, 0, 0.995))
    cam = chem & (u() < sig(1.8 + 0.5 * a))
    agm = chem & (u() < 0.99)
    km = chem & (u() < 0.99)
    coag = any_lab & (u() < sig(1.3 + 0.6 * a + 1.5 * anticoag + 1.0 * cirr))
    lacm = any_lab & (u() < sig(-0.7 + 1.0 * a + 0.7 * k1))
    lft = any_lab & (u() < sig(-1.0 + 0.8 * a + 0.8 * alc + 1.0 * cirr + 0.4 * k1))
    astm = lft & (u() < 0.99)
    altm = lft & (u() < 0.99)
    bilm = lft & (u() < 0.96)
    albm = any_lab & (u() < np.where(lft, 0.65, 0.10))
    lipm = any_lab & (u() < np.where(lft, sig(-1.0 + 0.8 * abd + 0.5 * alc), 0.04))
    ldhm = any_lab & (u() < sig(-2.7 + 0.5 * a + 0.6 * lft))

    labs = {
        'wbc_max': (wbc, cbc), 'hematocrit_min': (hct, cbc), 'platelets_min': (plt, cbc),
        'bun_max': (bun, chem), 'creatinine_max': (cr, chem), 'glucose_max': (glu, chem),
        'calcium_min': (ca, cam), 'sodium_min': (na, chem), 'potassium_max': (k, km),
        'bicarbonate_min': (hco3, chem), 'aniongap_max': (agap, agm), 'lactate_max': (lac, lacm),
        'ast_max': (ast, astm), 'alt_max': (alt, altm), 'bilirubin_max': (bili, bilm),
        'albumin_min': (alb, albm), 'ldh_max': (ldh, ldhm), 'inr_max': (inr, coag), 'lipase_max': (lip, lipm)
    }

    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            row = [str(int(age[i])), str(int(male[i]))]
            for c in COLS[2:-1]:
                v, m = labs[c]
                if m[i]:
                    d = DEC[c]
                    row.append(f'{v[i]:.{d}f}')
                else:
                    row.append('')
            row.append(str(int(y[i])))
            w.writerow(row)


if __name__ == '__main__':
    main()
