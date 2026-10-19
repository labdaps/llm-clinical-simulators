import sys
import numpy as np

SEED = 20240917
COLS = ['age', 'male', 'wbc_max', 'hematocrit_min', 'platelets_min', 'bun_max', 'creatinine_max', 'glucose_max', 'calcium_min', 'sodium_min', 'potassium_max', 'bicarbonate_min', 'aniongap_max', 'lactate_max', 'ast_max', 'alt_max', 'bilirubin_max', 'albumin_min', 'ldh_max', 'inr_max', 'lipase_max', 'outcome']

# case-mix groups (admission reason)
GROUPS = ['cardsurg', 'sepsis', 'cardmed', 'resp', 'gibleed', 'liver', 'neuro', 'trauma', 'gensurg', 'metab_tox', 'renal', 'pancreatitis']
GP = [0.17, 0.15, 0.12, 0.10, 0.06, 0.04, 0.11, 0.07, 0.09, 0.05, 0.02, 0.02]
TARGET_RATE = 0.15


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def lgt(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def simulate(n):
    rng = np.random.default_rng(SEED)
    rngm = np.random.default_rng(SEED + 7919)  # separate stream for test ordering
    k = len(GROUPS)
    gp = np.array(GP, dtype=float)
    g = rng.choice(k, size=n, p=gp / gp.sum())

    def by(v):
        return np.asarray(v, dtype=float)[g]

    G = {name: (g == i) for i, name in enumerate(GROUPS)}
    nliv = ~G['liver']

    # demographics
    age = np.clip(rng.normal(by([67, 66, 70, 66, 63, 56, 64, 48, 63, 42, 63, 52]), by([11, 16, 13, 15, 15, 11, 17, 20, 15, 16, 16, 15])), 18, 95)
    male = (rng.random(n) < by([0.70, 0.52, 0.58, 0.50, 0.60, 0.65, 0.52, 0.70, 0.55, 0.55, 0.52, 0.58])).astype(int)
    a10 = (age - 65.0) / 10.0

    # latent severity and frailty
    sev = rng.normal(by([-0.2, 0.6, 0.2, 0.4, 0.2, 0.7, -0.2, 0.2, 0.1, 0.2, 0.4, 0.5]), 1.0, n) + 0.08 * a10
    u = rng.normal(0.0, 1.0, n)

    def comorb(base, slope):
        return rng.random(n) < sig(lgt(base) + slope * a10 + 0.3 * u)

    ckd = comorb(by([0.15, 0.18, 0.28, 0.15, 0.15, 0.15, 0.12, 0.05, 0.14, 0.10, 0.50, 0.08]), 0.35)
    esrd = ckd & (rng.random(n) < by([0.06, 0.12, 0.10, 0.08, 0.12, 0.08, 0.06, 0.05, 0.08, 0.10, 0.35, 0.05]))
    chf = comorb(by([0.25, 0.18, 0.45, 0.22, 0.15, 0.10, 0.12, 0.04, 0.12, 0.06, 0.25, 0.06]), 0.35)
    diab = comorb(by([0.35, 0.30, 0.35, 0.28, 0.25, 0.30, 0.25, 0.12, 0.28, 0.30, 0.35, 0.20]), 0.10)
    dka = G['metab_tox'] & (rng.random(n) < 0.45)
    diab = diab | dka
    cancer = comorb(by([0.05, 0.18, 0.08, 0.16, 0.14, 0.10, 0.12, 0.04, 0.25, 0.05, 0.12, 0.10]), 0.20)
    cirr = comorb(by([0.02, 0.06, 0.03, 0.03, 0.30, 0.85, 0.02, 0.03, 0.04, 0.04, 0.05, 0.10]), 0.0)
    copd = comorb(by([0.12, 0.15, 0.15, 0.40, 0.10, 0.08, 0.08, 0.05, 0.12, 0.08, 0.10, 0.08]), 0.25)
    alc = comorb(by([0.03, 0.07, 0.04, 0.07, 0.15, 0.55, 0.08, 0.20, 0.06, 0.25, 0.05, 0.40]), -0.30)
    anticoag = comorb(by([0.15, 0.10, 0.25, 0.10, 0.15, 0.03, 0.12, 0.05, 0.08, 0.03, 0.10, 0.04]), 0.40)
    shock = (sev > 1.6) & (rng.random(n) < 0.25)

    # renal
    base_cr = np.where(male == 1, 0.95, 0.75)
    lcr = np.log(base_cr) + 0.7 * ckd + 1.2 * esrd + 0.25 * np.maximum(sev, 0) + 0.3 * shock + by([0.15, 0.35, 0.25, 0.15, 0.20, 0.30, 0.0, 0.0, 0.05, 0.30, 0.90, 0.30]) + rng.normal(0, 0.28, n)
    cr = np.clip(np.exp(lcr), 0.2, 15.0)
    lcr = np.log(cr)
    lbun = np.log(16.0) + 0.8 * (lcr - np.log(0.85)) + 0.35 * G['gibleed'] + 0.06 * a10 + 0.10 * chf + rng.normal(0, 0.25, n)
    bun = np.clip(np.exp(lbun), 2, 200)

    # nutrition / liver synthetic
    alb = by([3.1, 2.7, 3.3, 3.1, 2.9, 2.6, 3.6, 3.4, 3.0, 3.6, 3.2, 3.0]) - 0.25 * cancer - 0.3 * (cirr & nliv) - 0.15 * sev - 0.12 * u - 0.05 * a10 + rng.normal(0, 0.4, n)
    alb = np.clip(alb, 1.0, 5.2)

    # hematology
    hct = by([28, 30, 33, 31, 25, 27, 35, 31, 30, 35, 29, 33]) + 2.5 * male - 2.5 * ckd - 2.0 * esrd - 2.0 * cancer - 1.0 * sev - 0.5 * u + rng.normal(0, 4.0, n)
    hct = np.clip(hct, 12, 58)
    lw = np.log(by([13, 15, 10.5, 12, 10, 9, 11, 13, 12, 12, 10, 14])) + 0.12 * sev + rng.normal(0, 0.35, n)
    lw = np.where(G['sepsis'] & (rng.random(n) < 0.08), np.log(rng.uniform(0.5, 3.5, n)), lw)
    lw = np.where(cancer & (rng.random(n) < 0.07), np.log(rng.uniform(0.2, 3.0, n)), lw)
    wbc = np.clip(np.exp(lw), 0.1, 150)
    lp = np.log(by([135, 170, 210, 210, 190, 80, 220, 190, 200, 220, 200, 210])) - 0.12 * sev - 0.6 * (cirr & nliv) - 0.15 * alc - 0.2 * cancer + rng.normal(0, 0.4, n)
    plt = np.clip(np.exp(lp), 5, 1000)

    # glucose
    lg = np.log(by([165, 150, 145, 150, 140, 140, 140, 150, 150, 140, 135, 170])) + 0.3 * diab + 0.06 * sev + rng.normal(0, 0.25, n)
    lg = np.where(dka, rng.normal(np.log(450), 0.35, n), lg)
    glu = np.clip(np.exp(lg), 40, 1500)

    # perfusion / acid-base
    ll = np.log(by([2.4, 2.0, 1.5, 1.5, 1.7, 2.2, 1.4, 2.0, 1.7, 1.9, 1.4, 1.8])) + 0.3 * sev + 0.5 * shock + 0.3 * dka + rng.normal(0, 0.45, n)
    lac = np.clip(np.exp(ll), 0.3, 25)
    ag = 12.0 + 0.8 * (lac - 1.5) + 2.0 * (lcr - np.log(0.9)) - 1.5 * (3.5 - alb) + dka * rng.normal(12, 4, n) + rng.normal(0, 2.0, n)
    ag = np.clip(ag, 3, 50)
    hco3 = 26.0 - 0.65 * (ag - 12.0) - 0.6 * sev + 2.5 * copd + 2.0 * (copd & G['resp']) - 1.5 * G['cardsurg'] + rng.normal(0, 2.8, n)
    hco3 = np.clip(hco3, 3, 48)

    # electrolytes
    na = 138.0 + by([0, -0.5, -0.5, 0, 0, -3, 1, 0.5, 0, -1.5, -1, -0.5]) - 2.0 * chf - 3.0 * (cirr & nliv) - 0.5 * sev - 0.016 * (glu - 140) + rng.normal(0, 3.5, n)
    na = na - (rng.random(n) < 0.04) * rng.exponential(8.0, n)
    na = np.clip(na, 100, 175)
    kk = 4.2 + 0.45 * (lcr - np.log(0.9)) + 0.6 * dka + 0.12 * sev + 0.15 * G['cardsurg'] + rng.normal(0, 0.4, n) + rng.exponential(0.15, n)
    kk = np.clip(kk, 2.2, 9.0)
    ca = 8.9 - 0.8 * (4.0 - alb) - 0.1 * sev - 0.6 * G['pancreatitis'] - 0.25 * esrd + rng.normal(0, 0.45, n)
    ca = np.clip(ca, 4.0, 14.0)

    # liver enzymes, LDH, coagulation, lipase
    la = np.log(by([45, 40, 30, 30, 28, 90, 25, 50, 30, 35, 28, 60])) + 0.35 * np.maximum(sev, 0) + 0.3 * alc + 2.0 * shock + rng.normal(0, 0.6, n)
    ast = np.clip(np.exp(la), 5, 15000)
    la = np.log(ast)
    alt = np.clip(np.exp(la - 0.15 - 0.5 * alc + rng.normal(0, 0.4, n)), 3, 15000)
    lb = np.log(by([0.8, 0.8, 0.7, 0.6, 0.7, 2.5, 0.6, 0.7, 0.7, 0.6, 0.6, 1.2])) + 1.0 * (cirr & nliv) + 0.15 * sev + rng.normal(0, 0.55, n)
    bili = np.clip(np.exp(lb), 0.1, 45)
    ldh = np.clip(np.exp(np.log(240) + 0.45 * (la - np.log(30)) + 0.3 * cancer + 0.15 * G['cardsurg'] + 0.1 * sev + rng.normal(0, 0.35, n)), 80, 10000)
    li = np.log(by([1.3, 1.25, 1.15, 1.15, 1.2, 1.7, 1.1, 1.2, 1.15, 1.1, 1.15, 1.2])) + 0.3 * (cirr & nliv) + 0.55 * anticoag + 0.04 * sev + 0.3 * shock + rng.normal(0, 0.1, n)
    inr = np.clip(np.exp(li), 0.8, 12)
    llp = np.log(30) + by([0, 0.1, 0, 0, 0.1, 0.3, 0, 0.2, 0.1, 0.2, 0.3, 0]) + 0.4 * (lcr - np.log(0.9)) + 0.2 * alc + rng.normal(0, 0.6, n)
    llp = np.where(G['pancreatitis'], rng.normal(np.log(30) + 2.8, 1.0, n), llp)
    lip = np.clip(np.exp(llp), 3, 20000)

    # outcome: 30-day readmission
    lin = (0.05 * a10 + 0.35 * ckd + 0.35 * esrd + 0.45 * chf + 0.65 * cancer + 0.55 * cirr + 0.15 * diab + 0.30 * copd + 0.15 * alc + 0.10 * anticoag
           + by([-0.55, 0.10, 0.15, 0.10, 0.25, 0.30, -0.15, -0.35, 0.05, 0.15, 0.20, 0.20])
           + 0.35 * u + 0.10 * sev
           - 0.03 * (hct - 30) - 0.30 * (alb - 3.1) + 0.25 * (np.log(bun) - np.log(20))
           - 0.025 * (na - 137) + 0.12 * (np.log(bili) - np.log(0.8)) + 0.25 * (np.log(inr) - np.log(1.2))
           + 0.10 * (np.log(ldh) - np.log(250)) - 0.05 * (plt - 200) / 100.0)
    lo_b, hi_b = -10.0, 5.0
    for _ in range(80):
        mid = 0.5 * (lo_b + hi_b)
        if sig(mid + lin).mean() > TARGET_RATE:
            hi_b = mid
        else:
            lo_b = mid
    p = sig(0.5 * (lo_b + hi_b) + lin)
    outcome = (rng.random(n) < p).astype(int)

    # test-ordering model (separate stream)
    def pm(base, extra):
        return rngm.random(n) < sig(lgt(base) + extra)

    chem = pm(0.985, 0.3 * sev)
    cbc = pm(0.985, 0.3 * sev)
    plt_m = cbc & pm(0.995, 0.0)
    ca_m = chem & pm(0.90, 0.3 * sev + 0.8 * G['pancreatitis'] + 0.5 * G['cardsurg'])
    ag_m = chem & pm(0.99, 0.0)
    lac_m = pm(by([0.85, 0.85, 0.45, 0.55, 0.55, 0.70, 0.30, 0.70, 0.60, 0.65, 0.45, 0.70]), 0.6 * sev + 0.8 * shock)
    lft = pm(by([0.30, 0.65, 0.40, 0.45, 0.60, 0.97, 0.25, 0.45, 0.45, 0.45, 0.45, 0.95]), 0.45 * sev + 1.2 * cirr + 0.4 * cancer + 0.4 * alc)
    ast_m = lft & pm(0.99, 0.0)
    alt_m = lft & pm(0.99, 0.0)
    bili_m = lft & pm(0.97, 0.0)
    alb_m = np.where(lft, pm(0.70, 0.3 * sev + 0.5 * G['liver']), pm(0.10, 0.3 * sev))
    ldh_m = np.where(lft, pm(0.30, 0.6 * cancer + 0.3 * sev), pm(0.04, 0.5 * cancer))
    inr_m = pm(by([0.95, 0.75, 0.75, 0.60, 0.92, 0.97, 0.75, 0.88, 0.70, 0.55, 0.60, 0.80]), 0.4 * sev + 1.0 * anticoag + 0.8 * cirr)
    lip_m = pm(by([0.04, 0.15, 0.07, 0.07, 0.25, 0.40, 0.05, 0.12, 0.15, 0.25, 0.12, 0.97]), 0.6 * lft.astype(float) + 0.2 * sev)

    cols = [
        (age, np.ones(n, bool), 0), (male, np.ones(n, bool), 0),
        (wbc, cbc, 1), (hct, cbc, 1), (plt, plt_m, 0),
        (bun, chem, 0), (cr, chem, 1), (glu, chem, 0), (ca, ca_m, 1),
        (na, chem, 0), (kk, chem, 1), (hco3, chem, 0), (ag, ag_m, 0),
        (lac, lac_m, 1), (ast, ast_m, 0), (alt, alt_m, 0), (bili, bili_m, 1),
        (alb, alb_m, 1), (ldh, ldh_m, 0), (inr, inr_m, 1), (lip, lip_m, 0),
        (outcome, np.ones(n, bool), 0),
    ]
    return cols


def fmt(v, d):
    if d == 0:
        return str(int(round(float(v))))
    return f'{float(v):.{d}f}'


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    cols = simulate(n)
    with open(out, 'w', newline='') as f:
        f.write(','.join(COLS) + '\n')
        for i in range(n):
            parts = []
            for arr, mask, d in cols:
                parts.append(fmt(arr[i], d) if mask[i] else '')
            f.write(','.join(parts) + '\n')


if __name__ == '__main__':
    main()
