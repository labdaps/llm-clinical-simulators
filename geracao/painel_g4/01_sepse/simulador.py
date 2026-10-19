#!/usr/bin/env python3
# Synthetic sepsis ICU cohort simulator built from clinical knowledge only.
# Usage: python simulador.py N output.csv
import sys
import numpy as np

COLS = ['age', 'male', 'wbc_max', 'hematocrit_min', 'platelets_min', 'bun_max',
        'creatinine_max', 'glucose_max', 'calcium_min', 'sodium_min', 'potassium_max',
        'bicarbonate_min', 'aniongap_max', 'lactate_max', 'ast_max', 'alt_max',
        'bilirubin_max', 'albumin_min', 'ldh_max', 'inr_max', 'lipase_max', 'outcome']
DEC = {'age': 0, 'male': 0, 'wbc_max': 1, 'hematocrit_min': 1, 'platelets_min': 0,
       'bun_max': 0, 'creatinine_max': 1, 'glucose_max': 0, 'calcium_min': 1,
       'sodium_min': 0, 'potassium_max': 1, 'bicarbonate_min': 0, 'aniongap_max': 0,
       'lactate_max': 1, 'ast_max': 0, 'alt_max': 0, 'bilirubin_max': 1,
       'albumin_min': 1, 'ldh_max': 0, 'inr_max': 1, 'lipase_max': 0, 'outcome': 0}
TARGET_MORTALITY = 0.22
SEED = 20240611


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=SEED):
    rng = np.random.default_rng(seed)            # latent state and labs
    rmiss = np.random.default_rng(seed + 7919)   # test-ordering model
    rout = np.random.default_rng(seed + 104729)  # outcome stream

    def z():
        return rng.standard_normal(n)

    def bern(p):
        return rng.random(n) < p

    # ---------------- demographics ----------------
    age = np.round(np.clip(66.0 + 15.5 * z(), 18, 95))
    male = bern(0.54).astype(float)
    az = (age - 65.0) / 15.0

    # ---------------- comorbidities ----------------
    ckd_b = bern(sig(-1.9 + 0.45 * az))
    esrd_b = ckd_b & bern(0.25)
    cirr_b = bern(np.where(age < 70, 0.10, 0.05))
    malig_b = bern(0.17)
    heme_b = malig_b & bern(0.28)
    neutro_b = (heme_b & bern(0.35)) | (malig_b & (~heme_b) & bern(0.06))
    dm = bern(0.32).astype(float)
    chf = bern(sig(-1.6 + 0.5 * az)).astype(float)
    warf = bern(sig(-2.6 + 0.4 * az + 0.8 * chf)).astype(float)
    ckd = ckd_b.astype(float)
    esrd = esrd_b.astype(float)
    cirr = cirr_b.astype(float)
    malig = malig_b.astype(float)
    heme = heme_b.astype(float)

    # ---------------- infection source ----------------
    cum = np.array([0.35, 0.57, 0.74, 0.82, 1.0])
    src = np.searchsorted(cum, rng.random(n), side='right')
    src = np.minimum(src, 4)
    pulm = (src == 0).astype(float)
    uri = (src == 1).astype(float)
    abd_b = src == 2
    abd = abd_b.astype(float)
    skin = (src == 3).astype(float)
    sub = rng.random(n)
    biliary = (abd_b & (sub < 0.30)).astype(float)
    panc = (abd_b & (sub >= 0.30) & (sub < 0.42)).astype(float)

    # ---------------- severity and organ dysfunction latents ----------------
    S = z() + 0.25 * pulm + 0.30 * abd - 0.35 * uri - 0.10 * skin + 0.20 * malig + 0.25 * cirr + 0.10 * az
    shock = ((S + 0.8 * z()) > 0.4).astype(float)
    R = 0.60 * S + 0.50 * z() + 0.40 * chf + 0.30 * uri + 0.20 * dm + 0.30 * shock
    H = 0.40 * S + 0.70 * z() + 1.50 * cirr + 1.00 * biliary + 0.3 * shock
    C = 0.55 * S + 0.60 * z() + 0.80 * cirr + 0.50 * heme
    P = 0.70 * S + 0.50 * z() + 0.80 * shock
    I = 0.50 * z() + 0.30 * S

    # ---------------- laboratory values ----------------
    # WBC
    wbc = np.exp(np.log(12.5) + 0.35 * I + 0.10 * S + 0.42 * z())
    leuko = bern(sig(-3.2 + 0.8 * S))
    wbc = np.where(leuko, np.exp(np.log(3.0) + 0.4 * z()), wbc)
    wbc = np.where(neutro_b, np.exp(np.log(0.9) + 0.8 * z()), wbc)
    wbc = np.clip(wbc, 0.1, 150.0)

    # hematocrit (min)
    hct = 30.5 - 1.4 * S - 3.0 * ckd - 2.5 * malig - 1.5 * cirr + 1.8 * male + 4.3 * z()
    hct = np.clip(hct, 12.0, 60.0)

    # platelets (min)
    plt = np.exp(np.log(190.0) - 0.25 * C - 0.50 * cirr - 0.70 * heme + 0.42 * z())
    plt = np.clip(plt, 2.0, 1200.0)

    # creatinine / BUN
    base = np.where(male > 0.5, 1.0, 0.8) * np.exp(0.15 * z())
    base_ckd = np.exp(np.log(2.2) + 0.35 * z())
    base_esrd = np.exp(np.log(5.5) + 0.35 * z())
    base = np.where(esrd_b, base_esrd, np.where(ckd_b, base_ckd, base))
    aki = np.exp(0.20 + 0.40 * R + 0.25 * z())
    aki = np.where(esrd_b, np.exp(0.10 * z()), aki)
    cr = np.clip(base * aki, 0.2, 18.0)
    bun = 18.0 * cr ** 0.7 * np.exp(0.10 * az + 0.20 * chf + 0.12 * S + 0.30 * z())
    bun = np.clip(bun, 2.0, 250.0)

    # glucose (max)
    glu = np.exp(np.log(140.0) + 0.35 * dm + 0.08 * S + 0.28 * z())
    dka = (dm > 0.5) & bern(0.03)
    glu = np.where(dka, glu * np.exp(0.6 + 0.3 * np.abs(z())), glu)
    glu = np.clip(glu, 40.0, 1500.0)

    # albumin (min)
    alb = 3.0 - 0.25 * S - 0.40 * cirr - 0.20 * malig + 0.48 * z()
    alb = np.clip(alb, 1.0, 5.0)

    # calcium (min)
    ca = 8.3 - 0.15 * S + 0.55 * (alb - 3.0) - 0.40 * panc - 0.20 * ckd + 0.50 * z()
    ca = np.clip(ca, 4.5, 13.0)

    # sodium (min)
    na = 137.5 - 1.5 * cirr - 0.8 * chf + 4.2 * z()
    hyper = bern(0.04 + 0.03 * (age > 80))
    na = np.where(hyper, na + rng.uniform(6.0, 15.0, n), na)
    na = np.clip(na, 110.0, 175.0)

    # lactate (max)
    lac = np.exp(np.log(1.7) + 0.38 * P + 0.25 * cirr + 0.30 * z())
    lac = np.clip(lac, 0.3, 30.0)

    # bicarbonate (min)
    hco3 = 24.0 - 0.85 * np.minimum(lac, 15.0) - 2.0 * np.log(np.maximum(cr, 1.0)) + 2.4 * z()
    hco3 = np.clip(hco3, 3.0, 45.0)

    # potassium (max)
    k = 4.1 + 0.45 * np.log(cr) + 0.05 * (24.0 - hco3) + 0.20 * ckd + 0.42 * z()
    k = np.clip(k, 2.0, 9.0)

    # anion gap (max), lowered by hypoalbuminemia
    ag = 13.0 + 0.8 * (lac - 1.0) + 1.5 * np.log(np.maximum(cr, 1.0)) + 1.8 * (alb - 3.0) + 2.0 * z()
    ag = np.clip(ag, 3.0, 45.0)

    # liver enzymes
    ast = np.exp(np.log(32.0) + 0.40 * H + 0.20 * P + 0.60 * z())
    shock_liver = bern(sig(-4.2 + 1.2 * P))
    ast = np.where(shock_liver, ast * np.exp(2.3 + 0.7 * z()), ast)
    ast = np.clip(ast, 5.0, 20000.0)
    alt = ast * np.exp(np.log(0.75) - 0.25 * cirr + 0.35 * z())
    alt = np.clip(alt, 3.0, 15000.0)

    # bilirubin (max)
    bili = np.exp(np.log(0.7) + 0.50 * H + 0.15 * S + 0.50 * z())
    bili = np.clip(bili, 0.1, 50.0)

    # INR (max)
    inr = np.exp(np.log(1.2) + 0.10 * C + 0.18 * cirr + 0.05 * H + 0.10 * z())
    inr = np.where(warf > 0.5, inr * rng.uniform(1.4, 3.2, n), inr)
    inr = np.clip(inr, 0.8, 15.0)

    # LDH (max)
    ldh = np.exp(np.log(260.0) + 0.25 * P + 0.25 * H + 0.50 * heme + 0.20 * pulm + 0.40 * z())
    ldh = np.clip(ldh, 80.0, 20000.0)

    # lipase (max)
    lip = np.exp(np.log(30.0) + 0.30 * R + 0.20 * abd + 0.80 * z())
    lip = np.where(panc > 0.5, lip * np.exp(np.log(12.0) + 0.6 * z()), lip)
    lip = np.clip(lip, 3.0, 20000.0)

    # ---------------- outcome ----------------
    na_dev = np.abs(na - 139.0)
    lp = (0.028 * (age - 65.0) + 0.45 * S + 0.45 * np.log(lac / 2.0)
          + 0.30 * np.log(bili / 0.8) + 0.60 * np.log(inr / 1.2)
          + 0.35 * np.log(bun / 25.0) - 0.45 * (alb - 3.0)
          - 0.25 * np.log(plt / 150.0) + 0.30 * (wbc < 4.0)
          + 0.20 * np.log(np.maximum(wbc, 12.0) / 12.0)
          + 0.03 * np.maximum(na_dev - 4.0, 0.0) + 0.15 * np.maximum(k - 5.0, 0.0)
          + 0.10 * np.log(glu / 140.0) + 0.10 * np.log(ldh / 250.0)
          + 0.55 * malig + 0.40 * heme + 0.60 * cirr - 0.35 * uri + 0.15 * chf
          + 0.25 * shock + 0.6 * rout.standard_normal(n))
    lo, hi = -12.0, 6.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.mean(sig(lp + mid)) > TARGET_MORTALITY:
            hi = mid
        else:
            lo = mid
    p_death = sig(lp + 0.5 * (lo + hi))
    y = (rout.random(n) < p_death).astype(float)

    # ---------------- test-ordering model (separate stream) ----------------
    def mb(p):
        return rmiss.random(n) < p

    pres = {}
    cbc = mb(0.985)
    pres['wbc_max'] = cbc & mb(0.997)
    pres['hematocrit_min'] = cbc & mb(0.997)
    pres['platelets_min'] = cbc & mb(0.993)
    bmp = mb(0.985)
    for c in ['bun_max', 'creatinine_max', 'glucose_max', 'sodium_min', 'potassium_max', 'bicarbonate_min']:
        pres[c] = bmp & mb(0.997)
    pres['aniongap_max'] = pres['sodium_min'] & pres['bicarbonate_min'] & mb(0.985)
    pres['calcium_min'] = np.where(bmp, mb(sig(2.3 + 0.3 * S)), mb(0.05))
    pres['lactate_max'] = mb(sig(0.9 + 0.9 * shock + 0.4 * S + 0.3 * cirr))
    lft = mb(sig(0.3 + 0.45 * S + 1.6 * abd + 1.5 * cirr + 0.5 * malig + 0.4 * shock + 0.6 * (H > 1.2)))
    pres['ast_max'] = lft & mb(0.985)
    pres['alt_max'] = lft & mb(0.985)
    pres['bilirubin_max'] = lft & mb(0.97)
    pres['albumin_min'] = mb(np.where(lft, sig(0.9 + 0.3 * S), sig(-1.6 + 0.3 * S)))
    pres['inr_max'] = mb(sig(0.7 + 0.45 * S + 1.5 * cirr + 1.5 * warf + 0.4 * shock + 0.5 * abd + 0.5 * lft))
    pres['ldh_max'] = mb(sig(-1.6 + 0.3 * S + 1.3 * heme + 0.4 * malig + 0.3 * pulm + 0.5 * lft + 0.3 * (plt < 100.0)))
    pres['lipase_max'] = mb(sig(-2.2 + 2.0 * abd + 0.3 * S + 0.6 * lft + 0.4 * (ast > 200.0)))

    vals = {'age': age, 'male': male, 'wbc_max': wbc, 'hematocrit_min': hct,
            'platelets_min': plt, 'bun_max': bun, 'creatinine_max': cr,
            'glucose_max': glu, 'calcium_min': ca, 'sodium_min': na,
            'potassium_max': k, 'bicarbonate_min': hco3, 'aniongap_max': ag,
            'lactate_max': lac, 'ast_max': ast, 'alt_max': alt,
            'bilirubin_max': bili, 'albumin_min': alb, 'ldh_max': ldh,
            'inr_max': inr, 'lipase_max': lip, 'outcome': y}
    allp = np.ones(n, dtype=bool)
    pres['age'] = allp
    pres['male'] = allp
    pres['outcome'] = allp
    return vals, pres


def fmt(v, d):
    if d == 0:
        return str(int(round(float(v))))
    return f'{float(v):.{d}f}'


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    vals, pres = simulate(n)
    with open(out, 'w', newline='') as f:
        f.write(','.join(COLS) + '\n')
        for i in range(n):
            row = []
            for c in COLS:
                if pres[c][i]:
                    row.append(fmt(vals[c][i], DEC[c]))
                else:
                    row.append('')
            f.write(','.join(row) + '\n')


if __name__ == '__main__':
    main()
