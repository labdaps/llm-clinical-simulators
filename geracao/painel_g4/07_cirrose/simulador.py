import sys
import numpy as np

COLS = ['age','male','wbc_max','hematocrit_min','platelets_min','bun_max','creatinine_max','glucose_max','calcium_min','sodium_min','potassium_max','bicarbonate_min','aniongap_max','lactate_max','ast_max','alt_max','bilirubin_max','albumin_min','ldh_max','inr_max','lipase_max','outcome']
DEC = {'age':0,'male':0,'wbc_max':1,'hematocrit_min':1,'platelets_min':0,'bun_max':0,'creatinine_max':2,'glucose_max':0,'calcium_min':1,'sodium_min':0,'potassium_max':1,'bicarbonate_min':0,'aniongap_max':0,'lactate_max':1,'ast_max':0,'alt_max':0,'bilirubin_max':1,'albumin_min':1,'ldh_max':0,'inr_max':2,'lipase_max':0,'outcome':0}
TARGET_RATE = 0.27

def sig(x):
    return 1.0 / (1.0 + np.exp(-x))

def lg(p):
    return np.log(p / (1.0 - p))

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20240611)
    rm = np.random.default_rng(97531)
    def z():
        return rng.standard_normal(n)

    # ---------- latent case mix ----------
    male = (rng.random(n) < 0.64).astype(int)
    alc = rng.random(n) < 0.58
    age = np.where(alc, rng.normal(54, 10, n), rng.normal(62, 11, n))
    age = np.clip(np.round(age), 18, 95)
    # reasons: 0 variceal/GI bleed, 1 sepsis/SBP, 2 hepatic encephalopathy, 3 AKI/HRS, 4 alcoholic hepatitis, 5 other
    pa = np.array([0.30, 0.22, 0.20, 0.08, 0.12, 0.08]); pa = pa / pa.sum()
    pn = np.array([0.30, 0.28, 0.23, 0.10, 0.0, 0.09]); pn = pn / pn.sum()
    ca = np.cumsum(pa); cn = np.cumsum(pn)
    u = rng.random(n)
    ra = np.clip(np.searchsorted(ca, u, side='right'), 0, 5)
    rn = np.clip(np.searchsorted(cn, u, side='right'), 0, 5)
    reason = np.where(alc, ra, rn)
    bleed = (reason == 0).astype(float)
    sep = (reason == 1).astype(float)
    he = (reason == 2).astype(float)
    aki = (reason == 3).astype(float)
    ah = (reason == 4).astype(float)
    infect = np.maximum(sep, (rng.random(n) < 0.15).astype(float))
    diab = rng.random(n) < np.where(alc, 0.20, 0.45)
    panc = alc & (rng.random(n) < 0.04)
    frail = z() + 0.03 * (age - 57)

    liver = z() + 0.9 * ah + 0.3 * he + 0.4 * aki + 0.2 * sep
    shock = 0.8 * z() + 0.9 * sep + 0.5 * bleed + 0.2 * liver - 0.3 * he + 0.3 * infect * (1 - sep)
    renal = 0.8 * z() + 0.45 * liver + 1.4 * aki + 0.35 * shock + 0.2 * sep - 0.2

    # ---------- labs ----------
    bili = np.clip(np.exp(np.log(2.5) + 0.85 * liver + 0.5 * ah + 0.3 * z()), 0.2, 60)
    inr = np.clip(1.0 + np.exp(np.log(0.5) + 0.45 * liver + 0.1 * bleed + 0.3 * z()), 0.9, 10)
    albumin = np.clip(2.9 - 0.3 * liver - 0.2 * sep - 0.1 * shock + 0.4 * z(), 1.0, 4.8)
    plt = np.clip(np.exp(np.log(90) - 0.2 * liver - 0.15 * bleed - 0.1 * sep + 0.25 * ah + 0.5 * z()), 5, 600)
    hct = np.clip(30 - 5.5 * bleed - 1.0 * liver - 0.5 * sep + 4 * z(), 12, 55)
    wbc = np.clip(np.exp(np.log(7.5) + 0.45 * infect + 0.5 * ah + 0.15 * shock + 0.1 * bleed + 0.45 * z()), 0.5, 80)
    creat = np.exp(np.log(1.0) + 0.55 * renal + 0.35 * z())
    creat = np.clip(creat * np.where(male == 1, 1.0, 0.82), 0.2, 15)
    bun = np.clip(np.exp(np.log(22) + 0.65 * np.log(creat) + 0.5 * bleed + 0.3 * z()), 3, 250)
    sodium = np.clip(np.round(135 - 2.2 * liver - 0.7 * renal - 1.0 * ah + 4.5 * z()), 110, 160)
    potassium = np.clip(4.2 + 0.35 * renal + 0.15 * shock + 0.5 * z(), 2.5, 8.0)
    lactate = np.exp(np.log(1.9) + 0.35 * shock + 0.15 * liver + 0.45 * z())
    lactate = np.clip(lactate, 0.4, 25)
    bicarb = np.clip(np.round(23 - 0.9 * np.minimum(lactate - 1.5, 12) - 1.2 * renal + 2.8 * z()), 5, 40)
    ag = np.clip(np.round(13 + 0.8 * (lactate - 1.5) + 1.0 * np.maximum(renal, 0) + 2.0 * (albumin - 2.9) + 2.5 * z()), 3, 40)
    glucose = np.exp(np.log(135) + 0.1 * shock + 0.25 * diab + 0.3 * z())
    glucose = np.clip(glucose, 40, 1200)
    calcium = np.clip(8.2 + 0.5 * (albumin - 2.9) - 0.15 * renal - 0.1 * shock + 0.5 * z(), 5.0, 11.5)
    ast = np.exp(np.log(70) + 0.6 * ah + 0.35 * shock + 0.25 * liver + 0.7 * z())
    sl = (shock > 1.5) & (rng.random(n) < 0.25)
    ast = np.where(sl, ast * np.exp(rng.uniform(1.5, 3.5, n)), ast)
    ast = np.clip(ast, 8, 15000)
    ratio = np.exp(np.log(np.where(alc, 2.0, 1.4)) + 0.3 * z())
    ratio = np.where(sl, ratio * 0.7, ratio)
    alt = np.clip(ast / ratio, 4, 10000)
    ldh = np.clip(np.exp(np.log(260) + 0.3 * shock + 0.4 * np.log(ast / 70.0) + 0.35 * z()), 80, 10000)
    lipase = np.exp(np.log(45) + 0.3 * alc + 0.2 * renal + 0.8 * z())
    lipase = np.where(panc, lipase * 8, lipase)
    lipase = np.clip(lipase, 3, 5000)

    # ---------- outcome ----------
    b_ = np.maximum(bili, 1.0); i_ = np.maximum(inr, 1.0); c_ = np.clip(creat, 1.0, 4.0)
    meld = 3.78 * np.log(b_) + 11.2 * np.log(i_) + 9.57 * np.log(c_) + 6.43
    na_ = np.clip(sodium, 125, 137)
    meldna = meld + 1.32 * (137 - na_) - 0.033 * meld * (137 - na_)
    lin = (0.10 * (meldna - 20) + 0.40 * np.log(lactate / 2.0) + 0.03 * (age - 57)
           + 0.30 * np.log(wbc / 8.0) - 0.40 * (albumin - 2.8) - 0.12 * np.log(plt / 90.0)
           - 0.015 * (hct - 28) + 0.10 * np.log(bun / 25.0)
           + 0.45 * shock + 0.20 * frail + 0.30 * sep - 0.35 * bleed + 0.30 * aki + 0.30 * ah
           + 0.15 * (bicarb < 18))
    lo, hi = -12.0, 12.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sig(mid + lin).mean() > TARGET_RATE:
            hi = mid
        else:
            lo = mid
    p = sig(0.5 * (lo + hi) + lin)
    outcome = (rng.random(n) < p).astype(int)

    # ---------- test-ordering model (separate stream) ----------
    s = shock + 0.5 * liver
    cbc = rm.random(n) < 0.985
    bmp = rm.random(n) < 0.99
    calc_m = bmp & (rm.random(n) < 0.93)
    lft = rm.random(n) < sig(lg(0.85) + 0.3 * s + 1.0 * ah)
    ast_m = lft & (rm.random(n) < 0.98)
    alt_m = ast_m & (rm.random(n) < 0.99)
    bili_m = lft & (rm.random(n) < 0.98)
    alb_m = np.where(lft, rm.random(n) < 0.85, rm.random(n) < 0.2)
    inr_m = rm.random(n) < sig(lg(0.88) + 0.4 * liver + 0.8 * bleed)
    lac_m = rm.random(n) < sig(lg(0.6) + 0.8 * shock + 0.6 * sep + 0.5 * bleed)
    ldh_m = rm.random(n) < sig(lg(0.3) + 0.4 * s + 0.6 * lft - 0.6)
    lip_m = rm.random(n) < sig(lg(0.25) + 0.5 * alc + 0.3 * ah + 2.5 * panc)

    data = {'age': age, 'male': male.astype(float), 'wbc_max': wbc, 'hematocrit_min': hct, 'platelets_min': plt,
            'bun_max': bun, 'creatinine_max': creat, 'glucose_max': glucose, 'calcium_min': calcium,
            'sodium_min': sodium, 'potassium_max': potassium, 'bicarbonate_min': bicarb, 'aniongap_max': ag,
            'lactate_max': lactate, 'ast_max': ast, 'alt_max': alt, 'bilirubin_max': bili, 'albumin_min': albumin,
            'ldh_max': ldh, 'inr_max': inr, 'lipase_max': lipase, 'outcome': outcome.astype(float)}
    ones = np.ones(n, dtype=bool)
    mask = {'age': ones, 'male': ones, 'outcome': ones,
            'wbc_max': cbc, 'hematocrit_min': cbc, 'platelets_min': cbc,
            'bun_max': bmp, 'creatinine_max': bmp, 'glucose_max': bmp, 'sodium_min': bmp, 'potassium_max': bmp,
            'bicarbonate_min': bmp, 'aniongap_max': bmp, 'calcium_min': calc_m,
            'lactate_max': lac_m, 'ast_max': ast_m, 'alt_max': alt_m, 'bilirubin_max': bili_m, 'albumin_min': alb_m,
            'ldh_max': ldh_m, 'inr_max': inr_m, 'lipase_max': lip_m}

    with open(out, 'w', newline='') as f:
        f.write(','.join(COLS) + '\n')
        for i in range(n):
            row = []
            for c in COLS:
                if not mask[c][i]:
                    row.append('')
                else:
                    d = DEC[c]
                    v = float(data[c][i])
                    if d == 0:
                        row.append(str(int(round(v))))
                    else:
                        row.append(('%.' + str(d) + 'f') % v)
            f.write(','.join(row) + '\n')

if __name__ == '__main__':
    main()
