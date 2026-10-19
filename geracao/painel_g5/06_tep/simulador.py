import sys
import numpy as np

COLS = ['age','male','wbc_max','hematocrit_min','platelets_min','bun_max','creatinine_max','glucose_max','calcium_min','sodium_min','potassium_max','bicarbonate_min','aniongap_max','lactate_max','ast_max','alt_max','bilirubin_max','albumin_min','ldh_max','inr_max','lipase_max','outcome']
DEC = {'age':0,'male':0,'wbc_max':1,'hematocrit_min':1,'platelets_min':0,'bun_max':0,'creatinine_max':1,'glucose_max':0,'calcium_min':1,'sodium_min':0,'potassium_max':1,'bicarbonate_min':0,'aniongap_max':0,'lactate_max':1,'ast_max':0,'alt_max':0,'bilirubin_max':1,'albumin_min':1,'ldh_max':0,'inr_max':1,'lipase_max':0,'outcome':0}

def sig(x):
    return 1.0/(1.0+np.exp(-x))

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20240611)
    rmiss = np.random.default_rng(777)
    N = lambda s: rng.normal(0.0, s, n)
    U = lambda: rng.random(n)

    # ---- demographics and comorbid state ----
    age = np.clip(rng.normal(63, 15, n), 18, 95)
    male = (U() < 0.49).astype(float)
    a10 = (age - 60.0)/10.0
    cancer = (U() < np.clip(0.12 + 0.025*(age-40)/10.0, 0.05, 0.35)).astype(float)
    postop = (U() < 0.15).astype(float)
    ckd = (U() < np.clip(0.06 + 0.02*a10, 0.02, 0.25)).astype(float)
    hf = (U() < np.clip(0.06 + 0.02*a10, 0.02, 0.25)).astype(float)
    diabetes = (U() < 0.22).astype(float)
    liver = (U() < 0.04).astype(float)
    infection = (U() < 0.11 + 0.08*cancer).astype(float)
    warfarin = (U() < 0.08).astype(float)
    frailty = rng.normal(0, 1, n)

    # ---- PE severity: low / intermediate / high-risk (survivors of first 30h) ----
    u = U()
    cls = np.where(u < 0.30, 0, np.where(u < 0.86, 1, 2))
    base = np.array([-0.8, 0.2, 1.2])
    rv = base[cls] + N(0.5)
    hypo = np.maximum(0.0, rv - 0.3 + 0.4*infection + N(0.4))
    lysis = (((cls == 2) & (U() < 0.5)) | ((cls == 1) & (U() < 0.10))).astype(float)
    bleed = (U() < 0.03 + 0.08*lysis + 0.03*postop).astype(float)
    aki = np.maximum(0.0, 0.5*hypo + 0.3*hf + 0.3*infection + N(0.3) - 0.2)
    hep = np.maximum(0.0, 0.7*hypo + 0.3*hf + 0.15*rv + N(0.3) - 0.3)

    # ---- labs ----
    wbc = np.exp(np.log(8.5) + 0.15*rv + 0.2*hypo + 0.45*infection + 0.15*postop - 0.1*cancer + N(0.33))
    neut = (U() < 0.10*cancer)
    wbc = np.where(neut, wbc*0.35, wbc)
    wbc = np.clip(wbc, 0.2, 80)
    hct = 36.0 + 2.5*male - 2.5*cancer - 3.0*postop - 2.0*ckd - 7.0*bleed - 1.0*infection - 0.4*a10 + N(4.5)
    hct = np.clip(hct, 15, 60)
    plt = np.exp(np.log(215) - 0.15*cancer - 0.3*infection - 0.5*liver - 0.15*hypo - 0.1*postop - 0.1*lysis + N(0.38))
    plt = np.clip(plt, 5, 1000)
    crb = np.where(male > 0, 1.0, 0.8)*np.exp(0.03*a10)
    ckdf = np.where(ckd > 0, np.exp(0.8 + 0.3*rng.normal(0, 1, n)), 1.0)
    cr = np.clip(crb*ckdf*np.exp(0.8*aki + N(0.22)), 0.2, 15)
    bun = np.clip(15.0*np.exp(0.85*np.log(cr/0.9) + 0.06*a10 + 0.15*hf + 0.25*bleed + N(0.28)), 2, 200)
    glu = np.clip(np.exp(np.log(125) + 0.3*diabetes + 0.12*hypo + 0.08*rv + N(0.25)), 40, 1200)
    alb = np.clip(3.4 - 0.35*cancer - 0.35*infection - 0.5*liver - 0.15*hypo - 0.2*postop - 0.05*a10 - 0.08*frailty + N(0.42), 1.0, 5.2)
    ca = 8.5 + 0.55*(alb - 3.4) - 0.15*aki + N(0.45)
    ca = np.where(U() < 0.05*cancer, ca + 1.5, ca)
    ca = np.clip(ca, 5, 14)
    na = np.clip(138.0 - 1.2*cancer - 1.5*hf - 1.0*infection - 0.8*hypo - 1.0*liver + N(3.5), 110, 165)
    lac = np.clip(np.exp(np.log(1.5) + 0.55*hypo + 0.2*liver + 0.1*infection + N(0.35)), 0.3, 25)
    hco3 = np.clip(24.5 - 1.3*(lac - 1.5) - 2.5*aki - 1.5*ckd + N(2.5), 5, 45)
    ag = np.clip(12.5 + 0.9*(lac - 1.5) + 2.0*aki + 1.0*ckd + 1.5*(alb - 3.4) + N(2.2), 3, 40)
    k = np.clip(4.1 + 0.35*aki + 0.3*ckd + 0.04*(24.0 - hco3) + N(0.4), 2.5, 8.0)
    ast = np.clip(np.exp(np.log(30) + 1.3*hep + 0.6*liver + 0.1*postop + N(0.5)), 5, 15000)
    alt = np.clip(np.exp(np.log(25) + 0.85*(np.log(ast) - np.log(30)) + N(0.35)), 3, 10000)
    bili = np.clip(np.exp(np.log(0.7) + 0.35*hep + 0.25*rv + 1.0*liver + 0.15*bleed + N(0.45)), 0.1, 40)
    ldh = np.clip(np.exp(np.log(260) + 0.2*rv + 0.5*hep + 0.3*cancer + 0.15*infection + 0.2*bleed + N(0.3)), 80, 20000)
    inr = np.exp(np.log(1.12) + 0.1*hypo + 0.4*liver + 0.15*hep + N(0.1)) + warfarin*np.exp(np.log(1.2) + N(0.4))
    inr = np.clip(inr, 0.8, 15)
    lip = np.exp(np.log(28) + 0.25*hypo + 0.3*aki + N(0.6))
    lip = np.where(U() < 0.01, lip*5.0, lip)
    lip = np.clip(lip, 3, 5000)

    # ---- outcome ----
    lp = (0.35*a10 + 0.9*cancer + 0.9*hypo + 0.3*rv + 0.5*infection + 0.4*hf + 0.6*liver + 0.4*bleed + 0.3*aki + 0.4*frailty
          + 0.35*np.log(lac/1.5) + 0.3*np.log(bun/15.0) + 0.35*(3.4 - alb) + 0.25*np.log(wbc/8.5)
          + 0.3*np.maximum(0.0, np.log(150.0/plt)) + 0.02*(138.0 - na) + 0.2*np.log(bili/0.7)
          + 0.15*np.log(inr/1.1) + 0.03*(24.0 - hco3) + 0.15*np.log(ast/30.0) + 0.05*np.maximum(0.0, 30.0 - hct)/5.0)
    target = 0.11
    lo, hi = -15.0, 10.0
    for _ in range(100):
        mid = 0.5*(lo + hi)
        if sig(lp + mid).mean() > target:
            hi = mid
        else:
            lo = mid
    p = sig(lp + 0.5*(lo + hi))
    y = (rng.random(n) < p).astype(float)

    # ---- test ordering model (separate stream) ----
    M = lambda: rmiss.random(n)
    cbc = M() < 0.985
    bmp = M() < 0.985
    m = {}
    m['wbc_max'] = cbc & (M() < 0.998)
    m['hematocrit_min'] = cbc.copy()
    m['platelets_min'] = cbc & (M() < 0.998)
    for c in ['bun_max','creatinine_max','sodium_min','potassium_max','bicarbonate_min','aniongap_max']:
        m[c] = bmp.copy()
    m['glucose_max'] = bmp & (M() < 0.995)
    m['calcium_min'] = bmp & (M() < 0.86 + 0.05*(hypo > 0.5))
    m['lactate_max'] = M() < sig(-0.8 + 1.5*hypo + 0.6*infection + 0.4*rv)
    lft = M() < sig(0.0 + 0.8*hypo + 0.3*rv + 0.8*liver + 0.4*cancer + 0.3*infection)
    m['ast_max'] = lft & (M() < 0.98)
    m['alt_max'] = lft & (M() < 0.98)
    m['bilirubin_max'] = lft & (M() < 0.97)
    m['albumin_min'] = (lft & (M() < 0.75)) | ((~lft) & (M() < 0.10))
    m['ldh_max'] = M() < sig(-1.5 + 0.6*cancer + 0.5*hypo + 0.5*bleed + 0.5*lft)
    m['inr_max'] = M() < sig(1.6 + 0.5*hypo + 2.0*warfarin + 1.0*liver + 0.5*lysis)
    m['lipase_max'] = M() < sig(-2.2 + 0.5*hypo + 0.4*lft)

    vals = {'age':age,'male':male,'wbc_max':wbc,'hematocrit_min':hct,'platelets_min':plt,'bun_max':bun,'creatinine_max':cr,'glucose_max':glu,'calcium_min':ca,'sodium_min':na,'potassium_max':k,'bicarbonate_min':hco3,'aniongap_max':ag,'lactate_max':lac,'ast_max':ast,'alt_max':alt,'bilirubin_max':bili,'albumin_min':alb,'ldh_max':ldh,'inr_max':inr,'lipase_max':lip,'outcome':y}

    with open(out, 'w', newline='') as f:
        f.write(','.join(COLS) + '\n')
        for i in range(n):
            row = []
            for c in COLS:
                if c in m and not m[c][i]:
                    row.append('')
                    continue
                v = float(vals[c][i])
                d = DEC[c]
                if d == 0:
                    row.append(str(int(round(v))))
                else:
                    row.append(('%.' + str(d) + 'f') % v)
            f.write(','.join(row) + '\n')

if __name__ == '__main__':
    main()
