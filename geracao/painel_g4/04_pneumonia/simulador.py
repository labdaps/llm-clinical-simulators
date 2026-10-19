#!/usr/bin/env python3
# Synthetic ICU pneumonia cohort simulator (knowledge-only generative model)
import sys
import numpy as np

COLS = ['age', 'male', 'wbc_max', 'hematocrit_min', 'platelets_min', 'bun_max',
        'creatinine_max', 'glucose_max', 'calcium_min', 'sodium_min', 'potassium_max',
        'bicarbonate_min', 'aniongap_max', 'lactate_max', 'ast_max', 'alt_max',
        'bilirubin_max', 'albumin_min', 'ldh_max', 'inr_max', 'lipase_max', 'outcome']
DEC = {'wbc_max': 1, 'hematocrit_min': 1, 'platelets_min': 0, 'bun_max': 0,
       'creatinine_max': 2, 'glucose_max': 0, 'calcium_min': 1, 'sodium_min': 0,
       'potassium_max': 1, 'bicarbonate_min': 0, 'aniongap_max': 0, 'lactate_max': 1,
       'ast_max': 0, 'alt_max': 0, 'bilirubin_max': 1, 'albumin_min': 1, 'ldh_max': 0,
       'inr_max': 1, 'lipase_max': 0}
TARGET_RATE = 0.22


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n):
    rng = np.random.default_rng(20240611)   # clinical/latent stream
    rm = np.random.default_rng(99173)       # test-ordering stream

    def nrm(m, s):
        return rng.normal(m, s, n)

    def unif():
        return rng.random(n)

    # ---------------- demographics ----------------
    young = unif() < 0.15
    age = np.where(young, nrm(45.0, 13.0), nrm(69.0, 12.5))
    age = np.clip(np.round(age), 18, 95)
    az = (age - 65.0) / 15.0
    male = (unif() < 0.56).astype(int)

    # ---------------- case-mix subtype ----------------
    # 0 bacterial CAP, 1 viral, 2 hospital/healthcare-associated, 3 immunocompromised host
    cum = np.array([0.45, 0.65, 0.85, 1.0])
    sub = np.minimum(np.searchsorted(cum, unif(), side='right'), 3)
    viral = sub == 1
    hap = sub == 2
    immuno = sub == 3

    # ---------------- comorbidities ----------------
    copd = unif() < sig(-1.0 + 0.4 * az)
    chf = unif() < sig(-1.9 + 0.7 * az)
    esrd = unif() < 0.035
    ckd = (unif() < sig(-1.8 + 0.6 * az + 0.3 * hap)) | esrd
    dm = unif() < sig(-0.9 + 0.2 * az)
    alcohol = unif() < sig(-2.4 + 0.7 * male - 0.4 * az)
    cirrh = unif() < sig(-3.2 + 1.5 * alcohol)
    malig = unif() < np.where(immuno, 0.55, 0.07)
    warf = unif() < sig(-2.7 + 0.6 * az)
    hypercap = copd & (unif() < 0.35)
    frail = nrm(0.0, 1.0) + 0.4 * az

    # ---------------- acute severity ----------------
    S = nrm(0.0, 1.0) + 0.2 * az + 0.25 * hap + 0.3 * immuno + 0.1 * viral + 0.15 * frail
    shock = unif() < sig(-1.1 + 1.3 * S)
    vent = unif() < sig(0.2 + 1.0 * S + 0.4 * viral + 0.3 * copd)

    # ---------------- renal ----------------
    aki = 0.55 * S + 0.7 * shock + 0.25 * az + 0.3 * chf + 0.2 * ckd + nrm(0.0, 0.7) - 0.6
    base0 = np.where(male == 1, 0.95, 0.75)
    base_cr = base0 * np.exp(nrm(0.0, 0.18))
    base_cr = np.where(ckd, base_cr * np.exp(nrm(np.log(2.0), 0.35)), base_cr)
    cr = base_cr * (1.0 + 1.3 * np.maximum(aki, 0.0) ** 1.3) * np.exp(nrm(0.0, 0.08))
    cr = np.where(esrd, np.exp(nrm(np.log(6.5), 0.35)), cr)
    cr = np.clip(cr, 0.2, 15.0)
    ratio = np.exp(nrm(np.log(17.0), 0.3)) * (1 + 0.08 * np.clip(az, -2, 2)) * (1 + 0.15 * shock)
    ratio = np.where(esrd, ratio * 0.5, ratio)
    bun = np.clip(cr * ratio, 3.0, 250.0)

    # ---------------- hematology ----------------
    mu = np.log(np.array([13.5, 8.5, 13.0, 7.0]))[sub]
    sd = np.array([0.45, 0.5, 0.5, 0.85])[sub]
    wbc = np.exp(rng.normal(mu, sd)) * np.exp(0.08 * S)
    leuk = unif() < sig(-3.2 + 0.7 * S + 0.8 * alcohol)
    wbc = np.clip(np.where(leuk, wbc * 0.3, wbc), 0.1, 120.0)

    hct = nrm(0.0, 4.8) + np.where(male == 1, 38.5, 35.5)
    hct = hct - 2.5 * ckd - 2.0 * esrd - 3.0 * malig - 2.5 * cirrh - 1.0 * S
    hct = np.clip(hct, 15.0, 58.0)

    plt = np.exp(nrm(np.log(230.0), 0.42)) * np.exp(-0.22 * S - 0.25 * shock)
    plt = plt * np.where(cirrh, 0.45, 1.0) * np.where(viral, 0.85, 1.0) * np.where(alcohol, 0.85, 1.0)
    plt = plt * np.where(immuno, np.exp(nrm(np.log(0.6), 0.6)), 1.0)
    plt = np.clip(plt, 2.0, 1200.0)

    # ---------------- chemistry ----------------
    glu = np.exp(nrm(np.log(135.0), 0.28)) * np.where(dm, np.exp(nrm(np.log(1.55), 0.3)), 1.0)
    glu = np.clip(glu * np.exp(0.07 * S + 0.05 * shock), 25.0, 1500.0)

    alb = nrm(3.3, 0.5) - 0.2 * S - 0.45 * cirrh - 0.25 * malig - 0.1 * az - 0.15 * hap - 0.1 * ckd
    alb = np.clip(alb, 1.0, 5.2)
    ca = 9.2 - 0.8 * (4.0 - alb) + nrm(0.0, 0.45) - 0.12 * S - 0.15 * shock - 0.2 * esrd
    ca = np.clip(ca, 4.5, 13.5)

    na = nrm(137.5, 4.0) - 1.5 * chf - 2.5 * cirrh - 0.6 * alcohol
    hyper = unif() < sig(-3.3 + 0.5 * az + 0.4 * S)
    na = na + hyper * rng.uniform(5.0, 14.0, n)
    na = np.clip(na, 108.0, 170.0)

    lac = np.exp(nrm(np.log(1.4), 0.38)) * np.exp(0.3 * S + 0.55 * shock)
    lac = lac * np.where(cirrh, 1.35, 1.0) * np.where(alcohol, 1.1, 1.0)
    lac = np.clip(lac, 0.3, 25.0)

    renal_rise = np.log(np.maximum(cr / 0.9, 1.0))
    hco3 = 24.5 - 0.9 * (lac - 1.4) - 3.0 * renal_rise - 0.8 * S + 3.5 * hypercap + nrm(0.0, 2.8)
    hco3 = np.clip(hco3, 5.0, 45.0)
    dka = dm & (glu > 350) & (unif() < 0.3)
    ag = 11.5 + 0.9 * (lac - 1.4) + 2.0 * renal_rise + 0.3 * S + 2.5 * (alb - 3.5) + 4.0 * dka + nrm(0.0, 2.3)
    ag = np.clip(ag, 3.0, 45.0)
    hco3 = np.clip(hco3 - 3.0 * dka, 5.0, 45.0)

    k = 4.0 + 0.5 * np.log(cr / 0.9) + 0.04 * (24.0 - hco3) + 0.1 * S + rng.gamma(2.0, 0.18, n) - 0.36 + nrm(0.0, 0.3)
    k = np.clip(k, 2.3, 8.5)

    # ---------------- hepatic / other ----------------
    hep = 0.45 * S + 0.9 * shock + 1.0 * cirrh + 0.3 * alcohol + 0.25 * viral + nrm(0.0, 0.8) - 0.8
    hp = np.maximum(hep, 0.0)
    ast = np.exp(nrm(np.log(32.0), 0.45)) * np.exp(0.9 * hp ** 1.6)
    ast = np.clip(ast, 5.0, 15000.0)
    alt = ast * np.exp(nrm(np.log(0.8), 0.35)) * np.where(cirrh | alcohol, 0.6, 1.0)
    alt = np.clip(alt, 3.0, 10000.0)
    bili = np.exp(nrm(np.log(0.65), 0.5)) * np.exp(0.2 * S + 0.25 * shock + 0.3 * hp)
    bili = bili * np.where(cirrh, np.exp(nrm(np.log(3.0), 0.6)), 1.0)
    bili = np.clip(bili, 0.1, 45.0)
    inr = 1.1 * np.exp(nrm(0.0, 0.09)) * np.exp(0.06 * S + 0.12 * shock + 0.1 * hp) * np.where(cirrh, 1.45, 1.0)
    inr = np.where(warf, inr * np.exp(nrm(np.log(2.1), 0.3)), inr)
    inr = np.clip(inr, 0.8, 15.0)
    ldh = np.exp(nrm(np.log(270.0), 0.38)) * np.exp(0.18 * S + 0.25 * hp)
    ldh = ldh * np.where(viral, 1.35, 1.0) * np.where(immuno, 1.3, 1.0) * np.where(malig, 1.15, 1.0)
    ldh = np.clip(ldh, 90.0, 10000.0)
    lip = np.exp(nrm(np.log(28.0), 0.7)) * (1.0 + 0.4 * renal_rise) * np.exp(0.1 * S + 0.3 * shock)
    lip = np.clip(lip * np.where(alcohol, 1.3, 1.0), 3.0, 5000.0)

    # ---------------- outcome ----------------
    lp = (0.035 * (age - 65.0) + 0.10 * male + 0.55 * S + 0.45 * shock + 0.25 * vent
          + 0.45 * immuno + 0.25 * hap - 0.1 * viral + 0.55 * malig + 0.5 * cirrh
          + 0.25 * chf + 0.15 * copd + 0.2 * frail
          + 0.35 * np.log(bun / 20.0) + 0.1 * np.log(cr) + 0.35 * np.log(lac / 1.5)
          + 0.2 * np.log(bili / 0.7) - 0.35 * (alb - 3.0) + 0.3 * np.log(inr / 1.15)
          - 0.25 * np.log(plt / 200.0) + 0.03 * (ag - 14.0) - 0.02 * (hco3 - 23.0)
          + 0.6 * (wbc < 4.0) + 0.25 * np.log(np.maximum(wbc, 12.0) / 12.0)
          - 0.02 * (hct - 33.0) + 0.1 * np.log(glu / 140.0)
          + 0.05 * np.maximum(132.0 - na, 0.0) + 0.08 * np.maximum(na - 146.0, 0.0)
          + 0.15 * (k - 4.3) - 0.1 * (ca - 8.3) + 0.08 * np.log(ast / 35.0)
          + 0.03 * np.log(alt / 30.0) + 0.25 * np.log(ldh / 280.0))
    lo, hi = -15.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sig(mid + lp).mean() > TARGET_RATE:
            hi = mid
        else:
            lo = mid
    p = sig(0.5 * (lo + hi) + lp)
    y = (unif() < p).astype(int)

    # ---------------- test-ordering model (separate stream) ----------------
    cbc = rm.random(n) < 0.985
    bmp = rm.random(n) < 0.985
    lft = rm.random(n) < sig(-0.2 + 0.45 * S + 0.6 * shock + 1.3 * cirrh + 0.6 * alcohol + 0.3 * immuno + 0.2 * hap)
    meas = {}
    meas['wbc_max'] = cbc
    meas['hematocrit_min'] = cbc
    meas['platelets_min'] = cbc & (rm.random(n) < 0.995)
    for c in ['bun_max', 'creatinine_max', 'glucose_max', 'sodium_min', 'potassium_max', 'bicarbonate_min']:
        meas[c] = bmp
    meas['aniongap_max'] = bmp & (rm.random(n) < 0.99)
    meas['calcium_min'] = bmp & (rm.random(n) < 0.92)
    meas['lactate_max'] = rm.random(n) < sig(0.3 + 0.6 * S + 1.0 * shock + 0.6 * vent)
    meas['ast_max'] = lft & (rm.random(n) < 0.985)
    meas['alt_max'] = lft & (rm.random(n) < 0.985)
    meas['bilirubin_max'] = lft & (rm.random(n) < 0.97)
    r_alb_a = rm.random(n)
    meas['albumin_min'] = np.where(lft, r_alb_a < 0.75, r_alb_a < 0.12)
    meas['inr_max'] = rm.random(n) < sig(0.2 + 0.45 * S + 0.6 * shock + 1.2 * cirrh + 1.5 * warf + 0.4 * lft)
    meas['ldh_max'] = rm.random(n) < sig(-1.8 + 0.3 * S + 1.0 * viral + 1.1 * immuno + 0.4 * lft)
    meas['lipase_max'] = rm.random(n) < sig(-2.3 + 0.2 * S + 0.6 * cirrh + 0.6 * alcohol + 0.5 * lft)

    vals = {'wbc_max': wbc, 'hematocrit_min': hct, 'platelets_min': plt, 'bun_max': bun,
            'creatinine_max': cr, 'glucose_max': glu, 'calcium_min': ca, 'sodium_min': na,
            'potassium_max': k, 'bicarbonate_min': hco3, 'aniongap_max': ag, 'lactate_max': lac,
            'ast_max': ast, 'alt_max': alt, 'bilirubin_max': bili, 'albumin_min': alb,
            'ldh_max': ldh, 'inr_max': inr, 'lipase_max': lip}
    for c in vals:
        v = vals[c].astype(float).copy()
        v[~meas[c]] = np.nan
        vals[c] = v
    vals['age'] = age.astype(int)
    vals['male'] = male
    vals['outcome'] = y
    return vals


def fmt(v, d):
    if np.isnan(v):
        return ''
    if d == 0:
        return str(int(round(v)))
    return f'{v:.{d}f}'


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    path = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    vals = simulate(n)
    lines = [','.join(COLS)]
    for i in range(n):
        row = []
        for c in COLS:
            if c in ('age', 'male', 'outcome'):
                row.append(str(int(vals[c][i])))
            else:
                row.append(fmt(float(vals[c][i]), DEC[c]))
        lines.append(','.join(row))
    with open(path, 'w', newline='') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
