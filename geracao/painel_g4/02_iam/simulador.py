import sys
import csv
import numpy as np

SEED = 7310
TARGET_MORT = 0.13

COLS = ['age', 'male', 'wbc_max', 'hematocrit_min', 'platelets_min', 'bun_max', 'creatinine_max', 'glucose_max', 'calcium_min', 'sodium_min', 'potassium_max', 'bicarbonate_min', 'aniongap_max', 'lactate_max', 'ast_max', 'alt_max', 'bilirubin_max', 'albumin_min', 'ldh_max', 'inr_max', 'lipase_max', 'outcome']
DEC = {'age': 0, 'male': 0, 'wbc_max': 1, 'hematocrit_min': 1, 'platelets_min': 0, 'bun_max': 0, 'creatinine_max': 2, 'glucose_max': 0, 'calcium_min': 1, 'sodium_min': 0, 'potassium_max': 1, 'bicarbonate_min': 0, 'aniongap_max': 0, 'lactate_max': 1, 'ast_max': 0, 'alt_max': 0, 'bilirubin_max': 1, 'albumin_min': 1, 'ldh_max': 0, 'inr_max': 2, 'lipase_max': 0, 'outcome': 0}


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def bern(rng, p, n):
    p = np.broadcast_to(np.asarray(p, dtype=float), (n,))
    return (rng.random(n) < p).astype(float)


def sample_latent(rng, n):
    male = bern(rng, 0.62, n)
    age = np.where(male == 1, rng.normal(66.5, 12.5, n), rng.normal(73.0, 12.5, n))
    age = np.clip(age, 18, 99)
    a10 = (age - 70.0) / 10.0
    diabetes = bern(rng, sig(-0.75 + 0.10 * a10), n)
    ckd = bern(rng, sig(-1.4 + 0.45 * a10 + 0.5 * diabetes), n)
    esrd = ckd * bern(rng, 0.12, n)
    chf = bern(rng, sig(-1.5 + 0.35 * a10 + 0.4 * diabetes), n)
    liver = bern(rng, 0.03, n)
    warf = bern(rng, sig(-2.7 + 0.3 * a10), n)
    postop = bern(rng, sig(-1.4 - 0.15 * a10), n)
    stemi = bern(rng, sig(-0.3 - 0.2 * a10), n)
    arrest = bern(rng, sig(-3.1 + 0.8 * stemi), n)
    shock = bern(rng, sig(-2.7 + 0.9 * stemi + 0.25 * a10 + 1.6 * arrest + 0.5 * chf - 0.3 * postop), n)
    zinf = rng.normal(0, 1, n) + 0.8 * stemi + 0.5 * shock - 0.4
    hf = bern(rng, sig(-1.3 + 0.7 * zinf + 0.9 * chf + 1.0 * shock + 0.2 * a10), n)
    infection = bern(rng, sig(-2.4 + 1.2 * arrest + 0.5 * shock + 0.2 * a10), n)
    bleed = bern(rng, sig(-2.7 + 0.8 * postop + 0.7 * warf + 0.3 * ckd), n)
    aki = bern(rng, sig(-2.2 + 1.6 * shock + 0.7 * ckd + 0.8 * arrest + 0.5 * hf + 0.2 * a10 + 0.3 * postop), n)
    shliver = np.maximum(shock, arrest) * bern(rng, 0.28, n)
    abd = bern(rng, 0.04, n)
    frail = rng.normal(0, 1, n)
    sev = (0.6 * rng.normal(0, 1, n) + 1.1 * shock + 1.0 * arrest + 0.4 * hf + 0.25 * ckd + 0.5 * infection
           + 0.3 * bleed + 0.15 * a10 + 0.25 * zinf + 0.3 * aki + 0.2 * frail)
    return {'age': age, 'male': male, 'a10': a10, 'diabetes': diabetes, 'ckd': ckd, 'esrd': esrd, 'chf': chf,
            'liver': liver, 'warf': warf, 'postop': postop, 'stemi': stemi, 'arrest': arrest, 'shock': shock,
            'zinf': zinf, 'hf': hf, 'infection': infection, 'bleed': bleed, 'aki': aki, 'shliver': shliver,
            'abd': abd, 'frail': frail, 'sev': sev}


def select_cohort(rng, n):
    parts = []
    total = 0
    while total < n:
        m = max(3 * n, 2000)
        L = sample_latent(rng, m)
        p_die_early = sig(-4.3 + 1.7 * L['shock'] + 2.2 * L['arrest'] + 0.3 * L['a10'] + 0.5 * L['shliver'])
        p_leave_early = sig(0.2 - 1.0 * L['sev'])
        keep = rng.random(m) < (1 - p_die_early) * (1 - p_leave_early)
        parts.append({k: v[keep] for k, v in L.items()})
        total += int(keep.sum())
    return {k: np.concatenate([p[k] for p in parts])[:n] for k in parts[0]}


def sample_labs(rng, L):
    n = L['age'].shape[0]

    def N():
        return rng.normal(0, 1, n)

    male = L['male']; a10 = L['a10']; diabetes = L['diabetes']; ckd = L['ckd']; esrd = L['esrd']
    liver = L['liver']; warf = L['warf']; postop = L['postop']; arrest = L['arrest']; shock = L['shock']
    zinf = L['zinf']; hf = L['hf']; infection = L['infection']; bleed = L['bleed']; aki = L['aki']
    shliver = L['shliver']; abd = L['abd']; sev = L['sev']

    wbc = np.exp(np.log(9.3) + 0.10 * zinf + 0.15 * shock + 0.25 * arrest + 0.35 * infection + 0.25 * postop + 0.06 * diabetes + 0.28 * N())
    wbc = np.clip(wbc, 1.0, 80.0)
    hct = np.where(male == 1, 40.5, 36.5) - 2.5 * ckd - 0.6 * a10 - 9.0 * postop - 6.0 * bleed - 1.0 * shock - 1.5 * esrd + 3.6 * N()
    hct = np.clip(hct, 14.0, 60.0)
    plt = np.exp(np.log(220.0) - 0.35 * postop - 0.15 * shock - 0.6 * liver + 0.08 * infection - 0.05 * a10 + 0.32 * N())
    plt = np.clip(plt, 5.0, 900.0)
    cr_base = np.where(male == 1, 0.98, 0.78)
    cr = np.exp(np.log(cr_base) + 0.05 * a10 + 0.65 * ckd + aki * rng.uniform(0.3, 1.2, n) + 0.18 * N())
    cr = np.where(esrd == 1, np.exp(np.log(6.0) + 0.35 * N()), cr)
    cr = np.clip(cr, 0.2, 20.0)
    bun = np.exp(np.log(17.0) + 0.8 * np.log(cr / 0.95) + 0.15 * hf + 0.35 * bleed * (1 - postop) + 0.06 * a10 + 0.25 * N())
    bun = np.clip(bun, 2.0, 250.0)
    glu = np.exp(np.log(132.0) + 0.38 * diabetes + 0.08 * sev + 0.15 * shock + 0.25 * arrest + 0.12 * postop + 0.25 * N())
    glu = np.clip(glu, 40.0, 1500.0)
    alb = 3.6 - 0.08 * a10 - 0.2 * sev - 0.3 * infection - 0.5 * liver - 0.35 * postop - 0.2 * ckd + 0.38 * N()
    alb = np.clip(alb, 1.0, 5.3)
    ca = 8.6 + 0.6 * (alb - 3.4) - 0.2 * shock - 0.3 * esrd + 0.4 * N()
    ca = np.clip(ca, 4.5, 13.0)
    na = 138.0 - 1.5 * hf - 1.0 * shock - 0.8 * liver - 0.3 * diabetes + 2.8 * N() - 6.0 * bern(rng, 0.05, n)
    na = np.clip(na, 110.0, 165.0)
    lac = np.exp(np.log(1.5) + 0.65 * shock + 0.9 * arrest + 0.30 * postop + 0.10 * sev + 0.3 * shliver + 0.40 * N())
    lac = np.clip(lac, 0.3, 25.0)
    k = 4.25 + 0.45 * np.log(cr) + 0.2 * shock + 0.35 * arrest + 0.1 * diabetes + 0.15 * postop + 0.42 * N()
    k = np.clip(k, 2.5, 8.5)
    hco3 = 24.5 - 2.6 * np.log(lac / 1.2) - 1.2 * np.log(cr) - 1.5 * esrd + 2.3 * N()
    hco3 = np.clip(hco3, 5.0, 45.0)
    ag = 13.0 + 0.9 * (lac - 1.5) + 1.6 * np.log(cr) + 2.0 * (alb - 3.5) + 2.0 * N()
    ag = np.clip(ag, 3.0, 40.0)
    ast = np.exp(np.log(42.0) + 0.6 * zinf + 0.3 * postop + shliver * rng.uniform(2.0, 4.2, n) + 0.5 * liver + 0.55 * N())
    ast = np.clip(ast, 6.0, 25000.0)
    alt = np.exp(np.log(26.0) + 0.2 * zinf + shliver * rng.uniform(1.5, 3.8, n) + 0.5 * liver + 0.08 * male - 0.05 * a10 + 0.45 * N())
    alt = np.clip(alt, 3.0, 15000.0)
    bili = np.exp(np.log(0.6) + 0.25 * hf + 0.5 * shliver + 0.9 * liver + 0.2 * postop + 0.1 * male + 0.45 * N())
    bili = np.clip(bili, 0.1, 40.0)
    ldh = np.exp(np.log(270.0) + 0.45 * zinf + 0.9 * shliver + 0.25 * postop + 0.15 * shock + 0.35 * N())
    ldh = np.clip(ldh, 80.0, 25000.0)
    inr = np.exp(np.log(1.12) + 0.05 * sev + 0.35 * shliver + 0.35 * liver + 0.15 * postop + 0.08 * N())
    inr = np.where(warf == 1, np.exp(np.log(2.1) + 0.3 * N()), inr)
    inr = np.clip(inr, 0.8, 15.0)
    panc = abd * bern(rng, 0.3, n)
    lip = np.exp(np.log(30.0) + 0.35 * np.log(cr) + 0.4 * shock + 0.3 * arrest + 0.6 * N() + np.log(8.0) * panc)
    lip = np.clip(lip, 3.0, 8000.0)
    return {'wbc_max': wbc, 'hematocrit_min': hct, 'platelets_min': plt, 'bun_max': bun, 'creatinine_max': cr,
            'glucose_max': glu, 'calcium_min': ca, 'sodium_min': na, 'potassium_max': k, 'bicarbonate_min': hco3,
            'aniongap_max': ag, 'lactate_max': lac, 'ast_max': ast, 'alt_max': alt, 'bilirubin_max': bili,
            'albumin_min': alb, 'ldh_max': ldh, 'inr_max': inr, 'lipase_max': lip}


def sample_outcome(rng, L, X):
    lp = (0.38 * L['a10'] + 1.1 * L['shock'] + 1.5 * L['arrest'] + 0.45 * L['hf'] + 0.3 * L['ckd']
          + 0.5 * L['infection'] + 0.3 * L['bleed'] - 0.9 * L['postop'] + 0.5 * L['shliver'] + 0.25 * L['zinf']
          + 0.3 * L['liver'] + 0.45 * L['frail']
          + 0.45 * np.log(X['lactate_max'] / 1.5) + 0.4 * np.log(X['bun_max'] / 18.0)
          + 0.3 * np.log(X['wbc_max'] / 10.0) - 0.03 * (X['hematocrit_min'] - 35.0)
          + 0.3 * np.log(X['glucose_max'] / 140.0) - 0.03 * (X['bicarbonate_min'] - 24.0)
          + 0.04 * (X['aniongap_max'] - 13.0) - 0.35 * (X['albumin_min'] - 3.5)
          + 0.2 * np.log(X['bilirubin_max'] / 0.6) + 0.4 * np.log(X['inr_max'] / 1.1)
          - 0.2 * np.log(X['platelets_min'] / 200.0) + 0.06 * np.maximum(0.0, 135.0 - X['sodium_min'])
          + 0.3 * np.maximum(0.0, X['potassium_max'] - 5.0) + 0.1 * np.log(X['ast_max'] / 40.0))
    lo, hi = -12.0, 6.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sig(mid + lp).mean() > TARGET_MORT:
            hi = mid
        else:
            lo = mid
    p = sig(0.5 * (lo + hi) + lp)
    return (rng.random(lp.shape[0]) < p).astype(int)


def apply_missingness(rm, L, X):
    n = L['age'].shape[0]
    sev = L['sev']; postop = L['postop']; shock = L['shock']; arrest = L['arrest']
    infection = L['infection']; liver = L['liver']; warf = L['warf']; stemi = L['stemi']
    abd = L['abd']; zinf = L['zinf']
    drawn = 1.0 - bern(rm, 0.01, n)
    cbc = drawn * bern(rm, 0.985 + 0.014 * postop, n)
    chem = drawn * bern(rm, 0.99, n)
    ca_m = chem * bern(rm, sig(1.9 + 0.5 * sev + 1.0 * postop), n)
    inr_m = drawn * bern(rm, sig(1.3 + 0.5 * sev + 1.8 * postop + 2.0 * warf + 0.4 * stemi + 0.8 * liver), n)
    lac_m = drawn * bern(rm, sig(-1.2 + 0.8 * sev + 1.8 * shock + 2.5 * arrest + 2.8 * postop + 0.7 * infection), n)
    lft = drawn * bern(rm, sig(-0.5 + 0.6 * sev + 0.9 * shock + 1.2 * liver + 0.4 * infection + 0.4 * abd), n)
    ast_m = lft * bern(rm, 0.98, n)
    alt_m = lft * bern(rm, 0.97, n)
    bili_m = np.maximum(lft * bern(rm, 0.94, n), drawn * bern(rm, 0.03, n))
    alb_m = drawn * bern(rm, sig(-1.6 + 1.3 * lft + 0.5 * sev + 0.5 * infection + 0.4 * liver), n)
    ldh_m = drawn * bern(rm, sig(-2.0 + 1.4 * lft + 0.3 * zinf + 0.3 * sev), n)
    lip_m = drawn * bern(rm, sig(-3.0 + 1.3 * lft + 0.3 * sev + 2.5 * abd), n)
    masks = {'wbc_max': cbc, 'hematocrit_min': cbc, 'platelets_min': cbc,
             'bun_max': chem, 'creatinine_max': chem, 'glucose_max': chem, 'sodium_min': chem,
             'potassium_max': chem, 'bicarbonate_min': chem, 'aniongap_max': chem,
             'calcium_min': ca_m, 'lactate_max': lac_m, 'ast_max': ast_m, 'alt_max': alt_m,
             'bilirubin_max': bili_m, 'albumin_min': alb_m, 'ldh_max': ldh_m, 'inr_max': inr_m,
             'lipase_max': lip_m}
    out = {}
    for c, v in X.items():
        out[c] = np.where(masks[c] == 1, v, np.nan)
    return out


def fmt(v, d):
    v = float(v)
    if not np.isfinite(v):
        return ''
    if d == 0:
        return str(int(round(v)))
    return f'{v:.{d}f}'


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out_path = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(SEED)
    rm = np.random.default_rng(SEED + 99991)
    L = select_cohort(rng, n)
    X = sample_labs(rng, L)
    y = sample_outcome(rng, L, X)
    Xm = apply_missingness(rm, L, X)
    data = dict(Xm)
    data['age'] = L['age']
    data['male'] = L['male']
    data['outcome'] = y
    with open(out_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            w.writerow([fmt(data[c][i], DEC[c]) for c in COLS])


if __name__ == '__main__':
    main()
