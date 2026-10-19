import sys
import csv
import numpy as np

HEADER = ['age','male','wbc_max','hematocrit_min','platelets_min','bun_max','creatinine_max','glucose_max','calcium_min','sodium_min','potassium_max','bicarbonate_min','aniongap_max','lactate_max','ast_max','alt_max','bilirubin_max','albumin_min','ldh_max','inr_max','lipase_max','outcome']
LABS = HEADER[2:-1]
DEC = {'wbc_max':1,'hematocrit_min':1,'platelets_min':0,'bun_max':0,'creatinine_max':2,'glucose_max':0,'calcium_min':1,'sodium_min':0,'potassium_max':1,'bicarbonate_min':0,'aniongap_max':0,'lactate_max':1,'ast_max':0,'alt_max':0,'bilirubin_max':1,'albumin_min':1,'ldh_max':0,'inr_max':2,'lipase_max':0}

CATS = ['sepsis','cardsurg','cardmed','resp','neuro','gibleed','liver','trauma','gensurg','metab','panc']
PCAT = [0.16,0.14,0.12,0.11,0.12,0.06,0.04,0.07,0.09,0.06,0.03]


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=20240607, seed_miss=99173, target=0.11):
    rng = np.random.default_rng(seed)
    rm = np.random.default_rng(seed_miss)
    cat = rng.choice(len(CATS), size=n, p=PCAT)
    I = {c: (cat == i).astype(float) for i, c in enumerate(CATS)}

    def bycat(d, default=0.0):
        v = np.full(n, float(default))
        for k, val in d.items():
            v[cat == CATS.index(k)] = val
        return v

    def N(sd=1.0):
        return rng.normal(0.0, sd, n)

    # ---------------- demographics ----------------
    age = rng.normal(bycat({'sepsis':68,'cardsurg':67,'cardmed':70,'resp':66,'neuro':65,'gibleed':64,'liver':56,'trauma':47,'gensurg':64,'metab':45,'panc':54}),
                     bycat({'sepsis':15,'cardsurg':10,'cardmed':14,'resp':15,'neuro':16,'gibleed':16,'liver':11,'trauma':20,'gensurg':14,'metab':17,'panc':15}))
    age = np.where(age < 18, 18 + rng.uniform(0, 12, n), age)
    age = np.where(age > 97, 85 + rng.uniform(0, 12, n), age)
    age = np.round(age)
    male = (rng.random(n) < bycat({'cardsurg':0.70,'trauma':0.72,'liver':0.64,'metab':0.50}, 0.55)).astype(int)

    # ---------------- subtypes and comorbidities ----------------
    dka = I['metab'] * (rng.random(n) < 0.45)
    tox = I['metab'] - dka
    ckd = (rng.random(n) < np.clip(0.04 + 0.0035 * np.maximum(age - 40, 0) + 0.08 * I['cardmed'], 0, 0.5)).astype(float)
    esrd = ckd * (rng.random(n) < 0.25)
    cirrh = (rng.random(n) < bycat({'liver':0.80,'gibleed':0.25}, 0.03)).astype(float)
    diab = np.maximum((rng.random(n) < 0.27).astype(float), dka)
    chf = (rng.random(n) < bycat({'cardmed':0.50,'cardsurg':0.30,'resp':0.25}, 0.14)).astype(float)
    malig = (rng.random(n) < bycat({'sepsis':0.20,'resp':0.20,'gensurg':0.22,'neuro':0.10,'gibleed':0.12}, 0.07)).astype(float)
    heme = malig * (rng.random(n) < 0.2)
    anticoag = (rng.random(n) < 0.07 + 0.12 * I['cardmed'] + 0.06 * I['neuro'] + 0.04 * I['cardsurg']).astype(float)
    copd = (rng.random(n) < bycat({'resp':0.40}, 0.10)).astype(float)

    # ---------------- latent severity and organ dysfunction ----------------
    sev_mu = bycat({'sepsis':0.6,'cardsurg':-0.6,'cardmed':0.1,'resp':0.5,'neuro':0.2,'gibleed':0.0,'liver':0.7,'trauma':0.1,'gensurg':-0.2,'metab':-0.3,'panc':0.3})
    S = sev_mu + N(0.9) + 0.012 * (age - 65) + 0.3 * malig + 0.2 * chf + 0.2 * cirrh

    shock = 0.7 * S + bycat({'sepsis':0.6,'cardsurg':0.3,'gibleed':0.4,'trauma':0.3,'cardmed':0.2,'neuro':-0.5,'metab':-0.2}) + N(0.7)
    shock_pos = np.maximum(shock, 0)
    renal = 0.55 * S + bycat({'sepsis':0.5,'cardmed':0.3,'liver':0.5,'metab':0.3,'cardsurg':0.1,'panc':0.3}) + 0.3 * shock_pos + 1.3 * ckd + 2.0 * esrd + 0.3 * dka + N(0.8)
    renal_pos = np.maximum(renal, 0)
    hepatic = 0.35 * S + bycat({'liver':1.5,'sepsis':0.2,'panc':0.4,'gibleed':0.3}) + 1.0 * cirrh + N(0.8)
    hep_inj = 0.4 * shock_pos + bycat({'liver':0.8,'panc':0.6,'trauma':0.5,'metab':0.3}) + N(0.7)
    coag = 0.45 * S + 0.5 * hepatic + 0.3 * shock_pos + N(0.7)
    inflam = 0.5 * S + bycat({'sepsis':1.0,'panc':0.6,'cardsurg':0.5,'trauma':0.5,'gensurg':0.4,'resp':0.4}) + N(0.8)
    bleed = bycat({'gibleed':2.0,'trauma':1.0,'cardsurg':1.8,'gensurg':0.7,'liver':0.6}) + 0.3 * S + N(0.8)

    # ---------------- laboratory values ----------------
    wbc = 9.0 * np.exp(0.28 * inflam + N(0.3))
    neut = (malig > 0) & (rng.random(n) < 0.12)
    wbc = np.where(neut, wbc * 0.15, wbc)
    wbc = np.clip(wbc, 0.1, 150)

    hct = 34 - 2.8 * bleed - 0.8 * S - 3.0 * ckd - 1.0 * (1 - male) - 2.0 * heme + N(4.0)
    hct = np.clip(hct, 12, 58)

    plt = 210 * np.exp(-0.22 * coag - 0.5 * cirrh - 0.25 * I['cardsurg'] + N(0.38))
    plt = np.where(heme > 0, plt * 0.35, plt)
    plt = np.clip(plt, 5, 900)

    creat = 0.9 * np.where(male == 1, 1.15, 1.0) * np.exp(0.45 * renal + N(0.15))
    creat = np.clip(creat, 0.2, 15)

    bun = 16 * creat ** 0.75 * np.exp(0.1 * S + 0.004 * (age - 65) + 0.35 * I['gibleed'] + N(0.3))
    bun = np.clip(bun, 2, 250)

    glu = 125 * np.exp(0.1 * S + 0.3 * diab + 0.1 * I['cardsurg'] + 0.1 * shock_pos + N(0.25))
    glu = np.where(dka > 0, 480 * np.exp(N(0.35)), glu)
    glu = np.clip(glu, 40, 1800)

    alb = 3.3 - 0.2 * S - 0.6 * cirrh - 0.12 * inflam - 0.2 * malig + N(0.4)
    alb = np.clip(alb, 1.0, 5.0)

    ca = 8.4 + 0.6 * (alb - 3.3) - 0.15 * shock_pos - 0.8 * I['panc'] - 0.3 * esrd - 0.2 * I['cardsurg'] + N(0.45)
    ca = np.clip(ca, 4.5, 13)

    na = 138.5 + N(3.5) - 3.0 * cirrh - 1.0 * chf - 5.0 * dka
    hypo = (tox > 0) & (rng.random(n) < 0.25)
    na = np.where(hypo, na - rng.uniform(8, 22, n), na)
    neuro_dys = (I['neuro'] > 0) & (rng.random(n) < 0.15)
    na = np.where(neuro_dys, na + rng.normal(0, 8, n), na)
    na = np.clip(na, 105, 165)

    k = 4.2 + 0.22 * renal_pos + 0.6 * esrd + 0.8 * dka + 0.15 * shock_pos + 0.2 * I['cardsurg'] + N(0.4)
    k = np.clip(k, 2.5, 9.0)

    lac = 1.3 * np.exp(0.42 * shock + 0.35 * I['cardsurg'] + 0.3 * cirrh + 0.3 * dka + N(0.35))
    lac = np.clip(lac, 0.3, 25)

    ag = 12 + 0.9 * (lac - 1.3) + 0.9 * renal_pos + 2.0 * esrd + dka * rng.normal(12, 4, n) + 0.5 * tox + N(2.2)
    ag = np.clip(ag, 4, 45)

    hco3 = 25 - 0.75 * (ag - 12) - 0.4 * shock_pos - 1.0 * renal_pos + 4.0 * copd * I['resp'] - 0.8 * I['cardsurg'] + N(2.5)
    hco3 = np.clip(hco3, 3, 48)

    ast = 28 * np.exp(0.5 * hep_inj + 0.4 * shock_pos + 0.3 * cirrh + N(0.45))
    sliver = (shock > 1.8) & (rng.random(n) < 0.2)
    ast = np.where(sliver, ast * np.exp(rng.normal(2.5, 0.8, n)), ast)
    ast = np.clip(ast, 6, 25000)
    alt = ast * np.exp(rng.normal(-0.2, 0.35, n) - 0.5 * cirrh)
    alt = np.clip(alt, 4, 15000)

    bili = 0.65 * np.exp(0.55 * hepatic + N(0.4))
    bili = np.clip(bili, 0.1, 45)

    ldh = 230 * np.exp(0.2 * S + 0.35 * np.log(ast / 28.0) + 0.3 * malig + 0.4 * heme + 0.2 * I['trauma'] + N(0.3))
    ldh = np.clip(ldh, 80, 15000)

    inr = 1.1 * np.exp(0.1 * coag + 0.3 * cirrh + 0.12 * I['cardsurg'] + N(0.08))
    inr = np.where(anticoag > 0, inr * np.exp(rng.normal(0.7, 0.3, n)), inr)
    inr = np.clip(inr, 0.8, 12)

    lip = 28 * np.exp(N(0.7) + 0.2 * renal_pos)
    lip = np.where(I['panc'] > 0, 28 * np.exp(rng.normal(3.0, 1.0, n)), lip)
    lip = np.clip(lip, 3, 15000)

    # ---------------- outcome ----------------
    lin = (1.0 * S + 0.025 * (age - 65)
           + 0.45 * np.log(lac / 1.5) + 0.25 * np.log(creat) + 0.3 * np.log(bun / 20.0)
           + 0.3 * np.log(bili / 0.8) - 0.4 * (alb - 3.2) + 0.35 * np.log(inr / 1.2)
           - 0.25 * np.log(plt / 200.0) + 0.15 * np.log(wbc / 10.0) - 0.02 * (hct - 30)
           + 0.12 * (k - 4.3) - 0.04 * (hco3 - 24) + 0.03 * (ag - 12)
           + 0.1 * np.log(ast / 30.0) + 0.15 * np.log(ldh / 250.0) + 0.15 * np.log(glu / 140.0)
           - 0.1 * (ca - 8.4) + 0.03 * np.abs(na - 139)
           + bycat({'cardsurg':-1.2,'neuro':0.5,'metab':-1.0,'trauma':-0.2,'gensurg':-0.3,'liver':0.4})
           + 0.5 * malig)
    lo, hi = -15.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.mean(sig(mid + lin)) > target:
            hi = mid
        else:
            lo = mid
    p = sig(0.5 * (lo + hi) + lin)
    outcome = (rng.random(n) < p).astype(int)

    # ---------------- test-ordering model (separate stream) ----------------
    U = lambda: rm.random(n)
    bmp = U() < 0.985
    cbc = U() < 0.98
    m = {}
    m['bun_max'] = bmp
    m['creatinine_max'] = bmp
    m['sodium_min'] = bmp
    m['potassium_max'] = bmp
    m['bicarbonate_min'] = bmp
    m['glucose_max'] = bmp & (U() < 0.99)
    m['aniongap_max'] = bmp & (U() < 0.99)
    m['wbc_max'] = cbc
    m['platelets_min'] = cbc
    m['hematocrit_min'] = cbc | (U() < 0.3)
    m['calcium_min'] = bmp & (U() < sig(2.0 + 0.5 * S + 0.8 * I['panc'] + 0.5 * esrd))
    m['lactate_max'] = U() < sig(-0.6 + 1.2 * S + 1.6 * I['sepsis'] + 2.2 * I['cardsurg'] + 0.8 * I['gibleed'] + 1.0 * I['trauma'] + 0.8 * I['liver'] + 0.8 * dka + 0.5 * I['gensurg'] - 0.5 * I['neuro'])
    lft = U() < sig(-0.5 + 0.8 * S + 3.0 * I['liver'] + 2.5 * I['panc'] + 0.9 * I['sepsis'] + 0.8 * I['gibleed'] + 0.5 * I['metab'] + 0.6 * I['trauma'] - 1.2 * I['cardsurg'] - 0.3 * I['neuro'] + 0.4 * hepatic + 0.5 * cirrh)
    m['ast_max'] = lft
    m['alt_max'] = lft & (U() < 0.99)
    m['bilirubin_max'] = lft | (U() < 0.03)
    m['albumin_min'] = np.where(lft, U() < sig(0.0 + 0.4 * S + 1.0 * I['liver'] + 0.5 * cirrh), U() < sig(-2.5 + 0.3 * S))
    m['ldh_max'] = np.where(lft, U() < sig(-1.0 + 0.3 * S + 0.8 * malig + 1.0 * heme + 0.5 * I['trauma']), U() < 0.04)
    m['inr_max'] = U() < sig(0.2 + 0.8 * S + 3.0 * I['cardsurg'] + 3.0 * I['liver'] + 2.0 * I['gibleed'] + 1.5 * I['trauma'] + 1.0 * I['neuro'] + 2.0 * anticoag + 0.5 * I['sepsis'] + 0.3 * I['gensurg'] + 1.0 * cirrh)
    m['lipase_max'] = U() < sig(-2.8 + 0.3 * S + 5.5 * I['panc'] + 1.2 * I['gibleed'] + 1.2 * I['liver'] + 1.0 * dka + 0.8 * lft + 0.5 * I['metab'])

    vals = {'wbc_max':wbc,'hematocrit_min':hct,'platelets_min':plt,'bun_max':bun,'creatinine_max':creat,'glucose_max':glu,'calcium_min':ca,'sodium_min':na,'potassium_max':k,'bicarbonate_min':hco3,'aniongap_max':ag,'lactate_max':lac,'ast_max':ast,'alt_max':alt,'bilirubin_max':bili,'albumin_min':alb,'ldh_max':ldh,'inr_max':inr,'lipase_max':lip}
    for c in LABS:
        vals[c] = np.where(np.asarray(m[c], dtype=bool), vals[c], np.nan)
    return age.astype(int), male, vals, outcome


def fmt(x, d):
    if np.isnan(x):
        return ''
    if d == 0:
        return str(int(round(float(x))))
    return f'{float(x):.{d}f}'


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    age, male, vals, outcome = simulate(n)
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for i in range(n):
            row = [str(int(age[i])), str(int(male[i]))]
            for c in LABS:
                row.append(fmt(vals[c][i], DEC[c]))
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == '__main__':
    main()
