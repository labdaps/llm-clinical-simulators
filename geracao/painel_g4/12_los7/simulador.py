import sys
import numpy as np

HEADER = ['age','male','wbc_max','hematocrit_min','platelets_min','bun_max','creatinine_max','glucose_max','calcium_min','sodium_min','potassium_max','bicarbonate_min','aniongap_max','lactate_max','ast_max','alt_max','bilirubin_max','albumin_min','ldh_max','inr_max','lipase_max','outcome']

CATS = ['sepsis','resp','cardmed','cardsurg','gensurg','trauma','neuro','gibleed','liver','dka','overdose','pancreatitis','othermed']
P_CAT = [0.17,0.12,0.11,0.08,0.10,0.07,0.11,0.06,0.04,0.04,0.04,0.02,0.04]
TARGET_RATE = 0.22


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=20240611, miss_seed=13579):
    rng = np.random.default_rng(seed)
    rm = np.random.default_rng(miss_seed)
    p = np.array(P_CAT, dtype=float)
    p = p / p.sum()
    cat = rng.choice(len(CATS), size=n, p=p)

    def per(vals):
        return np.asarray(vals, dtype=float)[cat]

    I = {c: (cat == i).astype(float) for i, c in enumerate(CATS)}

    def N(sd=1.0):
        return rng.normal(0.0, sd, n)

    def U():
        return rng.uniform(size=n)

    # demographics
    age = rng.normal(per([67,66,70,67,63,48,64,63,55,40,38,52,62]), per([15,15,13,11,15,20,16,15,11,15,14,15,17]))
    low = age < 18
    age[low] = 18 + rng.uniform(0, 12, int(low.sum()))
    age = np.clip(np.round(age), 18, 95)
    male = (U() < per([0.54,0.52,0.58,0.70,0.55,0.70,0.50,0.60,0.64,0.50,0.55,0.58,0.52])).astype(int)

    # comorbid state
    ckd = (U() < np.clip(0.06 + 0.003*(age-50) + 0.08*(I['cardmed']+I['othermed']) + 0.04*I['cardsurg'], 0.01, 0.6)).astype(float)
    esrd = ckd * (U() < 0.2).astype(float)
    diab = (U() < np.clip(0.12 + 0.004*(age-40) + 0.10*(I['cardmed']+I['cardsurg']) + 0.1*ckd, 0.02, 0.7)).astype(float)
    diab = np.maximum(diab, I['dka'])
    cirr = (U() < per([0.04,0.03,0.02,0.02,0.04,0.02,0.02,0.30,0.85,0.02,0.05,0.10,0.05])).astype(float)
    anticoag = (U() < np.clip(per([0.07,0.07,0.20,0.0,0.06,0.04,0.08,0.10,0.02,0.02,0.03,0.04,0.08]) + 0.002*(age-60), 0, 0.5)).astype(float)

    # severity and organ dysfunction latents
    sev = per([0.6,0.4,0.0,-0.2,0.0,0.2,-0.1,0.0,0.6,-0.3,-0.3,0.3,0.0]) + 0.012*(age-60) + 0.25*ckd + 0.3*cirr + N(1.0)
    vent = (U() < sig(per([-0.3,1.2,-1.5,0.0,-0.5,0.5,0.3,-1.5,-0.5,-2.5,0.3,-0.8,-1.5]) + 0.9*sev)).astype(float)
    shock = per([0.8,-0.2,0.0,0.3,0.0,0.3,-0.8,0.2,0.3,0.0,-0.2,0.3,-0.3]) - 0.5 + 0.8*sev + N(0.8)
    shp = np.maximum(shock, 0.0)
    aki = per([0.6,0.0,0.3,0.2,0.1,0.0,-0.5,0.3,0.6,0.8,0.1,0.4,0.8]) - 0.5 + 0.6*sev + 0.5*shp + N(0.8)
    akp = np.maximum(aki, 0.0)
    liv = per([0.3,0.0,0.2,0.1,0.0,0.0,0.0,0.1,1.5,0.0,0.4,0.6,0.0]) - 0.5 + 0.3*sev + 0.4*shp + 1.2*cirr + N(0.7)
    lvp = np.maximum(liv, 0.0)
    infl = per([1.0,0.4,0.0,0.6,0.5,0.6,0.0,0.0,0.2,0.7,0.0,0.8,0.0]) + 0.4*sev + N(0.8)
    anem = per([1.0,0.5,0.5,4.0,1.5,2.0,0.3,3.0,1.5,-1.5,0.0,0.5,1.5]) + 0.5*cirr + N(1.0)

    # labs
    wbc = np.exp(np.log(8.5) + 0.3*infl - 0.2*cirr + N(0.3))
    leuk = (I['sepsis'] > 0) & (U() < 0.07)
    wbc = np.where(leuk, np.exp(rng.normal(np.log(2.5), 0.5, n)), wbc)
    wbc = np.clip(wbc, 0.1, 150)

    hct = 37.5 - 2.0*anem - 0.8*sev - 1.5*ckd - 1.5*(1-male) + N(3.5)
    hct = np.clip(hct, 12, 60)

    plt = np.exp(np.log(220) - 0.2*sev - 0.5*cirr - 0.25*lvp - 0.1*shp + per([-0.15,0,0,-0.45,-0.05,-0.2,0,-0.1,0,0.1,0,0,0]) + N(0.4))
    plt = np.clip(plt, 3, 1200)

    cbase = np.where(male == 1, 0.95, 0.75) * np.exp(-0.003*(age-60))
    logc = np.log(cbase) + ckd*np.log(2.0) + 0.55*akp + N(0.2)
    logc = np.where(esrd > 0, rng.normal(np.log(6.0), 0.35, n), logc)
    creat = np.clip(np.exp(logc), 0.2, 20)

    ratio = np.exp(rng.normal(np.log(16), 0.3, n)) * (1 + 0.6*I['gibleed']) * np.exp(0.04*(age-60)/10 - 0.25*I['liver'])
    ratio = np.where(esrd > 0, ratio*0.55, ratio)
    bun = np.clip(creat*ratio, 2, 250)

    logg = np.log(135) + 0.28*diab + 0.07*sev + 0.05*shp + 0.1*I['cardsurg'] + N(0.25)
    logg = np.where(I['dka'] > 0, rng.normal(np.log(480), 0.35, n), logg)
    glu = np.clip(np.exp(logg), 40, 1800)

    na = 138 + per([-0.5,0.5,-1.0,0.0,0.0,0.5,0.5,0.0,-4.0,-3.0,0.0,-0.5,-1.0]) - 0.3*akp + N(3.5)
    hypo = U() < 0.03
    na = np.where(hypo, na - 10, na)
    na = np.clip(na, 100, 175)

    k = 4.2 + 0.4*akp + 0.8*esrd + 0.8*I['dka'] + 0.15*shp + 0.2*I['cardsurg'] + N(0.45)
    k = np.clip(k, 2.3, 9.0)

    loglac = np.log(1.4) + per([0.1,0,0,0.4,0.05,0.3,0,0.1,0.2,0.3,0.2,0.1,0]) + 0.45*shp + 0.15*lvp + N(0.35)
    lac = np.clip(np.exp(loglac), 0.3, 30)

    bic = 24.5 - 1.6*shp - 1.2*akp - 1.5*esrd + per([0,2.0,0,-1.5,0,-0.5,0.5,0,-0.5,-12.0,-1.0,-1.0,-0.5]) - 0.9*np.maximum(lac-2, 0) + N(2.5)
    bic = np.clip(bic, 3, 48)

    alb = 3.5 - 0.25*sev - 0.25*lvp - 0.6*cirr - 0.15*infl + per([-0.2,0,0,-0.3,-0.1,-0.2,0.1,-0.1,0,0.2,0.1,-0.1,0]) + N(0.4)
    alb = np.clip(alb, 1.0, 5.5)

    ag = 12 + 0.9*np.maximum(lac-1.5, 0) + 1.2*akp + 2.0*esrd + 10.0*I['dka'] + 0.8*(alb-3.5) + N(2.2)
    ag = np.clip(ag, 3, 50)

    ca = 8.2 + 0.6*(alb-3.2) - 0.2*akp - 0.4*I['pancreatitis'] - 0.1*shp + N(0.45)
    ca = np.clip(ca, 4.5, 13.5)

    e1 = N(0.55)
    shockliver = ((shp > 1.5) & (U() < 0.15)).astype(float)
    ast = np.exp(np.log(28) + 0.55*lvp + 0.5*shp + 0.3*cirr + per([0.1,0,0.1,0.4,0.1,0.5,0,0,0.4,0,0.3,0.3,0]) + e1 + 2.5*shockliver)
    ast = np.clip(ast, 5, 20000)
    alt = np.exp(np.log(24) + 0.5*lvp + 0.4*shp + per([0,0,0,0,0,0.2,0,0,0,0,0.3,0.3,0]) + 0.8*e1 + 2.3*shockliver + N(0.35))
    alt = np.clip(alt, 4, 15000)

    bili = np.exp(np.log(0.6) + 0.6*lvp + 0.8*cirr + 0.1*sev + per([0.15,0,0.05,0.1,0.05,0.05,0,0,0,0,0,0.3,0]) + N(0.45))
    bili = np.clip(bili, 0.1, 60)

    ldh = np.exp(np.log(240) + 0.35*shp + 0.25*lvp + 0.1*akp + per([0.2,0.15,0.1,0.5,0.1,0.3,0,0,0.1,0,0.1,0.3,0]) + 0.4*e1 + 1.5*shockliver + N(0.3))
    ldh = np.clip(ldh, 80, 30000)

    loginr = np.log(1.1) + 0.18*lvp + 0.35*cirr + 0.06*sev + 0.1*shp + per([0.03,0,0,0.15,0.02,0.05,0,0.02,0.1,0,0.03,0.02,0]) + N(0.08)
    loginr = np.where(anticoag > 0, loginr + rng.normal(np.log(2.1), 0.3, n), loginr)
    inr = np.clip(np.exp(loginr), 0.8, 15)

    loglip = np.log(28) + 0.2*akp + 0.6*I['dka'] + N(0.7)
    loglip = np.where(I['pancreatitis'] > 0, rng.normal(np.log(800), 1.0, n), loglip)
    lip = np.clip(np.exp(loglip), 3, 30000)

    # outcome: ICU LOS > 7 days
    outc = per([0.3,0.4,-0.4,-0.6,0.1,0.5,0.4,-0.6,0.1,-1.3,-0.8,0.6,-0.3])
    lin = (1.5*vent + 0.45*sev + outc + 0.25*akp + 0.15*shp + 0.25*np.log(lac/1.5) + 0.2*np.log(bili/0.7)
           - 0.35*(alb-3.2) + 0.15*np.log(wbc/9.0) - 0.15*np.log(plt/200.0) + 0.005*(age-60)
           - 0.02*(hct-32) + 0.15*np.log(bun/20.0) + 0.1*np.log(inr/1.1))
    pdeath = sig(-4.2 + 0.9*sev + 0.5*shp + 0.02*(age-65))

    lo, hi = -15.0, 10.0
    for _ in range(80):
        mid = 0.5*(lo+hi)
        m = np.mean(sig(mid + lin)*(1-pdeath))
        if m < TARGET_RATE:
            lo = mid
        else:
            hi = mid
    b0 = 0.5*(lo+hi)
    plong = sig(b0 + lin)
    died = U() < pdeath
    outcome = ((U() < plong) & (~died)).astype(int)

    # test ordering model (separate stream rm)
    def RU():
        return rm.uniform(size=n)

    cbc = RU() < 0.985
    bmp = RU() < 0.985
    cam = bmp & (RU() < np.clip(0.88 + 0.06*(I['cardsurg']+I['trauma']+I['pancreatitis']), 0, 0.98))
    lac_p = sig(-0.6 + 0.9*shock + 1.0*I['sepsis'] + 0.7*vent + 1.0*I['cardsurg'] + 0.7*I['trauma'] + 0.5*I['dka'] + 0.5*I['gibleed'] - 0.6*I['neuro'])
    lacm = RU() < lac_p
    lft_p = sig(-0.4 + 0.5*sev + 2.5*I['liver'] + 1.0*I['sepsis'] + 2.0*I['pancreatitis'] + 0.6*I['gibleed'] + 0.6*I['overdose'] - 0.8*I['cardsurg'] - 0.5*I['neuro'] + 0.6*lvp)
    lft = RU() < lft_p
    bilm = (lft & (RU() < 0.96)) | ((~lft) & (RU() < 0.05))
    albm = RU() < np.clip(np.where(lft, 0.6, 0.12) + 0.2*I['liver'], 0, 0.95)
    inr_p = sig(0.4 + 0.4*sev + 2.0*I['liver'] + 1.5*I['cardsurg'] + 1.5*I['gibleed'] + 0.8*I['neuro'] + 1.0*I['trauma'] + 2.0*anticoag + 0.5*I['sepsis'] + 0.8*lvp - 0.5*I['dka'] - 0.3*I['overdose'])
    inrm = RU() < inr_p
    ldh_p = sig(-2.2 + 0.4*sev + 0.8*I['liver'] + 0.6*I['pancreatitis'] + 0.3*I['sepsis'] + 0.8*lft.astype(float) + 0.4*I['resp'])
    ldhm = RU() < ldh_p
    lip_p = sig(-2.6 + 4.5*I['pancreatitis'] + 1.0*I['liver'] + 0.8*I['gibleed'] + 1.2*I['dka'] + 0.5*I['sepsis'] + 0.8*lft.astype(float) + 0.4*I['gensurg'])
    lipm = RU() < lip_p

    def mask(x, m):
        y = x.astype(float).copy()
        y[~m] = np.nan
        return y

    cols = [
        (age, 0), (male.astype(float), 0),
        (mask(wbc, cbc), 1), (mask(hct, cbc), 1), (mask(plt, cbc), 0),
        (mask(bun, bmp), 0), (mask(creat, bmp), 2), (mask(glu, bmp), 0),
        (mask(ca, cam), 1), (mask(na, bmp), 0), (mask(k, bmp), 1),
        (mask(bic, bmp), 0), (mask(ag, bmp), 0), (mask(lac, lacm), 1),
        (mask(ast, lft), 0), (mask(alt, lft), 0), (mask(bili, bilm), 1),
        (mask(alb, albm), 1), (mask(ldh, ldhm), 0), (mask(inr, inrm), 2),
        (mask(lip, lipm), 0), (outcome.astype(float), 0),
    ]
    return cols


def fmt(v, d):
    if v != v:
        return ''
    if d == 0:
        return str(int(round(v)))
    return ('{:.' + str(d) + 'f}').format(v)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    cols = simulate(n)
    with open(out, 'w', newline='') as f:
        f.write(','.join(HEADER) + '\n')
        for i in range(n):
            f.write(','.join(fmt(float(c[0][i]), c[1]) for c in cols) + '\n')
    rate = float(np.mean(cols[-1][0]))
    sys.stderr.write('wrote %d rows, outcome rate %.3f\n' % (n, rate))


if __name__ == '__main__':
    main()
