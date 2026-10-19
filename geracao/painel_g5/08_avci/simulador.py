import sys
import csv
import numpy as np

COLS = ['age','male','wbc_max','hematocrit_min','platelets_min','bun_max','creatinine_max','glucose_max','calcium_min','sodium_min','potassium_max','bicarbonate_min','aniongap_max','lactate_max','ast_max','alt_max','bilirubin_max','albumin_min','ldh_max','inr_max','lipase_max','outcome']

DEC = {'wbc_max':1,'hematocrit_min':1,'platelets_min':0,'bun_max':0,'creatinine_max':2,'glucose_max':0,'calcium_min':1,'sodium_min':0,'potassium_max':1,'bicarbonate_min':0,'aniongap_max':0,'lactate_max':1,'ast_max':0,'alt_max':0,'bilirubin_max':1,'albumin_min':1,'ldh_max':0,'inr_max':2,'lipase_max':0}

TARGET_RATE = 0.15


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n, seed=20240611):
    rng = np.random.default_rng(seed)
    rmiss = np.random.default_rng(seed + 7919)

    # ---------------- demographics ----------------
    age = np.clip(np.rint(rng.normal(68.0, 14.5, n)), 18, 99)
    agec = age - 68.0
    male = (rng.random(n) < sigmoid(0.15 - 0.02 * agec)).astype(int)

    # ---------------- latent case mix ----------------
    # 0 minor/moderate stroke (post-thrombolysis monitoring), 1 large-vessel / large hemispheric,
    # 2 posterior circulation / brainstem, 3 stroke complicated by medical illness
    sub = rng.choice(4, size=n, p=[0.38, 0.34, 0.13, 0.15])
    neuro_mu = np.array([-0.9, 0.5, 0.4, 0.3])[sub]
    z_neuro = rng.normal(neuro_mu, 0.7) + 0.008 * agec
    sys_mu = np.array([-0.5, 0.0, 0.0, 1.0])[sub]
    z_sys = rng.normal(sys_mu, 0.7) + 0.25 * z_neuro + 0.006 * agec

    frail = rng.normal(0.0, 1.0, n) + 0.02 * agec
    diabetes = (rng.random(n) < 0.32).astype(float)
    ckd = (rng.random(n) < sigmoid(-2.1 + 0.04 * agec)).astype(float)
    af = (rng.random(n) < sigmoid(-1.3 + 0.05 * agec)).astype(float)
    warf = af * (rng.random(n) < 0.25)
    liver = (rng.random(n) < 0.04).astype(float)
    infection = (rng.random(n) < sigmoid(-2.0 + 0.8 * z_neuro + 0.3 * frail + 1.5 * (sub == 3))).astype(float)
    shock = (rng.random(n) < sigmoid(-3.6 + 1.2 * z_sys + 1.0 * (sub == 3) + 0.8 * infection)).astype(float)

    def N(s):
        return rng.normal(0.0, s, n)

    # ---------------- labs ----------------
    wbc = np.exp(np.log(8.5) + 0.12 * z_neuro + 0.15 * z_sys + 0.35 * infection + 0.1 * shock + N(0.28))
    wbc = np.clip(wbc, 1.0, 60.0)

    hct = 39.0 + 2.2 * male - 0.06 * agec - 3.5 * ckd - 1.0 * z_sys - 1.0 * frail - 1.5 * liver + N(4.0)
    hct = np.clip(hct, 15.0, 58.0)

    plt = np.exp(np.log(215.0) - 0.12 * z_sys - 0.5 * liver - 0.004 * agec - 0.15 * shock + N(0.32))
    plt = np.clip(plt, 8.0, 900.0)

    cr = np.exp(np.log(0.8) + 0.2 * male + 0.004 * agec + 0.9 * ckd + 0.25 * shock + 0.1 * z_sys + N(0.22))
    cr = np.clip(cr, 0.2, 15.0)
    lcr = np.log(cr / 0.9)

    bun = np.exp(np.log(15.0) + 0.65 * lcr + 0.008 * agec + 0.1 * z_sys + 0.1 * frail + N(0.28))
    bun = np.clip(bun, 2.0, 200.0)

    glu = np.exp(np.log(118.0) + 0.38 * diabetes + 0.07 * z_neuro + 0.08 * z_sys + 0.1 * shock + rng.normal(0.0, 1.0, n) * (0.2 + 0.12 * diabetes))
    glu = np.clip(glu, 40.0, 1200.0)

    alb = 3.7 - 0.22 * z_sys - 0.2 * frail - 0.35 * liver - 0.25 * infection - 0.2 * ckd + N(0.38)
    alb = np.clip(alb, 1.0, 5.2)

    ca = 8.9 + 0.8 * (alb - 3.7) - 0.15 * shock + 0.1 * ckd * 0 + N(0.35)
    ca = np.clip(ca, 5.0, 12.0)

    na = 138.5 - 0.6 * z_sys - 1.2 * infection - 0.5 * diabetes * (glu > 250) + N(3.0)
    hypo = rng.random(n) < 0.05
    na = np.where(hypo, na - np.abs(rng.normal(5.0, 3.0, n)), na)
    na = np.clip(na, 110.0, 160.0)

    lac = np.exp(np.log(1.5) + 0.25 * z_sys + 0.6 * shock + 0.1 * z_neuro + N(0.35))
    lac = np.clip(lac, 0.3, 25.0)
    llac = np.log(lac / 1.5)

    k = 4.2 + 0.45 * lcr + 0.15 * shock + 0.1 * diabetes + N(0.42)
    k = np.clip(k, 2.5, 8.0)

    hco3 = 24.5 - 2.5 * llac - 1.6 * lcr - 0.3 * z_sys + N(2.3)
    hco3 = np.clip(hco3, 5.0, 45.0)

    ag = 13.0 + 2.2 * llac + 1.5 * lcr + 0.6 * (alb - 3.7) + 0.4 * (24.5 - hco3) / 2.0 + N(2.0)
    ag = np.clip(ag, 3.0, 40.0)

    ast = np.exp(np.log(24.0) + 0.9 * shock + 0.15 * z_sys + 0.9 * liver + N(0.45))
    ast = np.clip(ast, 5.0, 10000.0)
    last = np.log(ast / 24.0)
    alt = np.exp(np.log(20.0) + 0.75 * last + 0.12 * male + N(0.35))
    alt = np.clip(alt, 4.0, 8000.0)

    bili = np.exp(np.log(0.6) + 0.7 * liver + 0.25 * shock + 0.1 * z_sys + N(0.4))
    bili = np.clip(bili, 0.1, 40.0)

    ldh = np.exp(np.log(220.0) + 0.35 * last + 0.15 * z_sys + 0.1 * z_neuro + N(0.25))
    ldh = np.clip(ldh, 80.0, 10000.0)

    inr_base = np.exp(np.log(1.05) + 0.25 * liver + 0.08 * shock + 0.03 * z_sys + N(0.06))
    inr_warf = np.exp(np.log(2.0) + N(0.35))
    inr = np.where(warf > 0, inr_warf, inr_base)
    inr = np.clip(inr, 0.8, 12.0)

    lip = np.exp(np.log(30.0) + 0.3 * lcr + 0.1 * shock + N(0.6))
    lip = np.clip(lip, 3.0, 5000.0)

    # ---------------- outcome ----------------
    lp = (1.05 * z_neuro + 0.035 * agec + 0.45 * z_sys + 0.5 * infection + 0.7 * shock
          + 0.35 * (sub == 2) + 0.35 * ((age >= 80) & (z_neuro > 0.5))
          + 0.45 * np.log(bun / 15.0) + 0.2 * lcr + 0.45 * np.log(glu / 118.0)
          + 0.35 * np.log(wbc / 8.5) + 0.3 * llac - 0.35 * (alb - 3.7)
          + 0.45 * (inr > 1.5) + 0.04 * np.maximum(0.0, 135.0 - na)
          + 0.03 * np.maximum(0.0, 22.0 - hco3) - 0.02 * (hct - 39.0)
          + 0.15 * frail + 0.1 * np.log(ast / 24.0))
    lo, hi = -12.0, 6.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sigmoid(lp + mid).mean() > TARGET_RATE:
            hi = mid
        else:
            lo = mid
    p = sigmoid(lp + 0.5 * (lo + hi))
    outcome = (rng.random(n) < p).astype(int)

    # ---------------- test ordering model (separate stream) ----------------
    sick = 0.6 * z_sys + 0.4 * z_neuro + 0.8 * shock + 0.5 * infection
    u = lambda: rmiss.random(n)
    cbc = u() < 0.985
    bmp = u() < 0.985
    m = {}
    m['wbc_max'] = cbc & (u() < 0.998)
    m['hematocrit_min'] = cbc & (u() < 0.999)
    m['platelets_min'] = cbc & (u() < 0.993)
    for c in ['bun_max', 'creatinine_max', 'sodium_min', 'potassium_max', 'bicarbonate_min']:
        m[c] = bmp & (u() < 0.998)
    m['aniongap_max'] = m['sodium_min'] & m['bicarbonate_min'] & (u() < 0.995)
    m['glucose_max'] = bmp & (u() < 0.995)
    m['calcium_min'] = bmp & (u() < sigmoid(1.9 + 0.5 * sick + 0.5 * ckd))
    m['inr_max'] = u() < sigmoid(0.6 + 0.5 * sick + 1.8 * warf + 0.8 * liver + 0.6 * (sub == 1))
    m['lactate_max'] = u() < sigmoid(-0.9 + 0.9 * sick + 1.5 * shock + 0.6 * infection)
    lft = u() < sigmoid(-0.5 + 0.6 * sick + 1.5 * liver + 0.5 * shock)
    m['ast_max'] = lft & (u() < 0.99)
    m['alt_max'] = lft & (u() < 0.99)
    m['bilirubin_max'] = lft & (u() < 0.95)
    m['albumin_min'] = np.where(lft, u() < 0.75, u() < sigmoid(-2.2 + 0.5 * sick))
    m['ldh_max'] = u() < sigmoid(-2.7 + 0.6 * sick + 0.9 * lft)
    m['lipase_max'] = u() < sigmoid(-2.9 + 0.5 * sick + 0.8 * lft)

    vals = {'wbc_max': wbc, 'hematocrit_min': hct, 'platelets_min': plt, 'bun_max': bun,
            'creatinine_max': cr, 'glucose_max': glu, 'calcium_min': ca, 'sodium_min': na,
            'potassium_max': k, 'bicarbonate_min': hco3, 'aniongap_max': ag, 'lactate_max': lac,
            'ast_max': ast, 'alt_max': alt, 'bilirubin_max': bili, 'albumin_min': alb,
            'ldh_max': ldh, 'inr_max': inr, 'lipase_max': lip}
    return age, male, vals, m, outcome


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    age, male, vals, m, outcome = simulate(n)
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            row = [str(int(age[i])), str(int(male[i]))]
            for c in COLS[2:-1]:
                if m[c][i]:
                    row.append(('{:.' + str(DEC[c]) + 'f}').format(float(vals[c][i])))
                else:
                    row.append('')
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == '__main__':
    main()
