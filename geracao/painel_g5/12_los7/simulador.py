#!/usr/bin/env python3
# Synthetic ICU cohort simulator (knowledge-only). Usage: python simulador.py N out.csv
import sys
import numpy as np

COLS = ['age','male','wbc_max','hematocrit_min','platelets_min','bun_max','creatinine_max','glucose_max','calcium_min','sodium_min','potassium_max','bicarbonate_min','aniongap_max','lactate_max','ast_max','alt_max','bilirubin_max','albumin_min','ldh_max','inr_max','lipase_max','outcome']


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.logaddexp(0.0, x)


def fmt(v, d):
    if d == 0:
        return str(int(round(float(v))))
    return '%.*f' % (d, float(v))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    path = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20240611)
    rngm = np.random.default_rng(99173)

    cats = ['sepsis','cardsurg','cardmed','resp','neuro','gibleed','trauma','postop','liver','dka','pancreat','tox','other']
    K = len(cats)
    A = lambda v: np.array(v, dtype=float)
    prob = A([0.17,0.13,0.12,0.10,0.12,0.07,0.07,0.08,0.03,0.03,0.02,0.03,0.03]); prob = prob / prob.sum()
    age_mu = A([68,67,70,65,63,63,48,62,56,40,54,38,62])
    age_sd = A([15,10,13,14,17,16,21,15,11,15,16,14,17])
    male_p = A([0.52,0.70,0.58,0.50,0.52,0.60,0.70,0.52,0.64,0.50,0.58,0.55,0.50])
    sev_mu = A([0.6,-0.4,0.0,0.4,0.0,-0.2,0.1,-0.1,0.7,-0.4,0.3,-0.4,0.0])
    vent_b = A([-0.3,-1.6,-1.5,1.4,-0.2,-1.8,0.0,-1.0,-0.7,-3.0,-1.0,0.3,-1.2])
    los_off = A([0.4,-0.5,-0.3,0.7,0.5,-0.6,0.6,0.1,0.3,-1.0,0.6,-0.8,0.0])
    shock_o = A([0.6,0.3,0.3,0.0,-0.6,0.3,0.2,0.0,0.3,0.2,0.3,0.0,0.0])
    aki_o = A([0.4,0.1,0.3,0.0,-0.4,0.2,-0.2,0.0,0.5,0.7,0.3,0.2,0.0])
    liv_o = A([0.3,0.0,0.2,0.0,-0.3,0.3,0.2,0.0,2.3,0.0,0.8,0.5,0.0])
    infl_o = A([1.0,0.5,0.1,0.4,0.0,0.1,0.6,0.4,0.3,0.7,0.8,0.1,0.2])
    bleed_o = A([0.0,5.0,0.5,0.0,0.0,7.0,4.0,2.0,3.0,-4.0,0.5,-2.5,0.0])
    alc_p = A([0.05,0.03,0.04,0.05,0.08,0.20,0.20,0.05,0.60,0.05,0.40,0.20,0.05])
    inr_m = A([1.2,3.5,0.8,0.6,0.8,2.5,2.0,0.6,3.5,-0.5,0.8,0.3,0.2])
    lac_m = A([2.2,2.0,-0.3,0.6,-0.6,0.2,1.0,0.3,1.0,0.5,0.8,0.2,-0.3])
    lft_m = A([0.9,-1.5,-0.4,-0.3,-0.9,0.6,0.0,-0.6,3.5,-0.2,3.0,1.2,-0.2])

    c = rng.choice(K, size=n, p=prob)
    def is_(name):
        return c == cats.index(name)
    sep = is_('sepsis'); csurg = is_('cardsurg'); cmed = is_('cardmed'); resp = is_('resp')
    neuro = is_('neuro'); gib = is_('gibleed'); trauma = is_('trauma'); liver = is_('liver')
    dka = is_('dka'); pancreat = is_('pancreat'); tox = is_('tox')
    N = lambda sd: rng.normal(0.0, sd, n)
    R = lambda: rng.random(n)

    # demographics, severity, comorbidity
    age = np.clip(rng.normal(age_mu[c], age_sd[c]), 18, 97).round()
    male = (R() < male_p[c]).astype(int)
    s = sev_mu[c] + N(1.0) + 0.01 * (age - 62)
    ckd = R() < sig(-2.4 + 0.035 * (age - 62) + 0.6 * cmed)
    esrd = ckd & (R() < 0.15)
    diab = (R() < sig(-1.1 + 0.015 * (age - 62))) | dka
    cirr = R() < np.where(liver, 0.85, np.where(gib, 0.22, 0.02))
    chf = R() < sig(-2.4 + 0.04 * (age - 62) + 1.6 * cmed)
    malig = R() < 0.11
    warf = R() < sig(-2.8 + 0.03 * (age - 62) + 0.8 * cmed)
    alc = R() < alc_p[c]
    copd = R() < np.where(resp, 0.35, 0.08)

    # organ dysfunction latents
    shock = softplus(0.8 * s + shock_o[c] - 0.8 + N(0.7))
    aki = softplus(0.55 * s + 0.45 * shock + aki_o[c] - 1.3 + 0.012 * (age - 62) + 0.4 * chf + N(0.7))
    liv = softplus(0.3 * s + 0.4 * shock + liv_o[c] + 0.9 * cirr + 0.4 * alc - 1.8 + N(0.7))
    coag = softplus(0.5 * s + 0.6 * liv + 0.4 * sep - 1.2 + N(0.6))
    infl = 0.45 * s + infl_o[c] + N(0.8)
    vent = R() < sig(vent_b[c] + 0.8 * s + 0.5 * copd)

    # labs
    wbc = np.exp(np.log(9.0) + 0.28 * infl + 0.1 * s + N(0.33))
    wbc = np.where(sep & (R() < 0.07), wbc * 0.2, wbc)
    wbc = np.where(cirr, wbc * 0.75, wbc)
    chemo = malig & (R() < 0.15)
    wbc = np.where(chemo, wbc * 0.15, wbc)
    wbc = np.clip(wbc, 0.1, 150)

    hct = 33.5 - bleed_o[c] - 1.0 * s - 3.0 * ckd - 2.0 * cirr - 1.5 * malig + 1.0 * male + N(4.0)
    hct = np.clip(hct, 12, 60)

    plt = np.exp(np.log(225) - 0.35 * coag - 0.9 * cirr - 0.3 * csurg + 0.08 * infl - 0.6 * chemo + N(0.42))
    plt = np.clip(plt, 5, 1200)

    ref_cr = np.where(male == 1, 0.95, 0.75)
    base_cr = ref_cr * np.exp(N(0.18))
    base_cr = np.where(ckd, base_cr * np.exp(rng.normal(0.8, 0.3, n)), base_cr)
    cr = base_cr * np.exp(0.5 * aki)
    cr = np.where(esrd, np.exp(rng.normal(np.log(6.0), 0.35, n)) * np.exp(0.1 * aki), cr)
    cr = np.clip(cr, 0.2, 20)
    bun = 15 * (cr / ref_cr) ** 0.7 * np.exp(0.006 * (age - 62) + 0.45 * gib + 0.2 * chf + 0.15 * s + N(0.3))
    bun = np.clip(bun, 2, 250)

    glu = np.exp(np.log(132) + 0.12 * s + 0.35 * diab + 0.1 * csurg + 0.1 * shock + N(0.25))
    glu = np.where(dka, np.exp(rng.normal(np.log(480), 0.35, n)), glu)
    glu = np.clip(glu, 40, 1800)

    alb = 3.35 - 0.22 * s - 0.6 * cirr - 0.25 * sep - 0.2 * malig - 0.12 * infl + 0.3 * dka - 0.15 * csurg + N(0.42)
    alb = np.clip(alb, 1.0, 5.2)

    lac = np.exp(np.log(1.3) + 0.5 * shock + 0.25 * liv + 0.5 * dka + 0.3 * tox + 0.3 * csurg + N(0.35))
    lac = np.clip(lac, 0.3, 30)

    ag = 11.5 + 0.9 * (lac - 1.3) + 1.5 * aki + dka * rng.normal(12, 4, n) + 2.0 * tox + N(2.3)
    ag = np.clip(ag, 3, 50)
    retain = copd & (R() < 0.5)
    hco3 = 25.0 - 0.75 * (ag - 11.5) - 0.8 * aki - 0.6 * s + 5.0 * retain + N(2.5)
    hco3 = np.clip(hco3, 3, 48)

    siadh = neuro & (R() < 0.10)
    na = 138.0 - 3.0 * cirr - 1.5 * chf - 1.6 * dka * (glu - 100) / 100 - 8.0 * siadh + 1.5 * neuro + N(3.5)
    na = np.clip(na, 105, 175)

    k = 4.1 + 0.35 * aki + 0.3 * ckd + 0.6 * esrd + 1.0 * dka + 0.15 * shock + 0.2 * csurg + N(0.4) + rng.exponential(0.15, n)
    k = np.clip(k, 2.3, 9.0)

    ca = 8.5 + 0.75 * (alb - 3.35) - 0.15 * s - 0.7 * pancreat - 0.15 * aki - 0.2 * csurg + N(0.45)
    ca = np.where(malig & (R() < 0.08), ca + 2.0, ca)
    ca = np.clip(ca, 4.5, 14.5)

    ast = np.exp(np.log(30) + 0.9 * liv + 0.2 * shock + 0.5 * trauma + 0.3 * csurg + N(0.55))
    isch = (shock > 2.0) & (R() < 0.3)
    ast = np.where(isch, ast * np.exp(rng.normal(2.3, 0.7, n)), ast)
    apap = tox & (R() < 0.15)
    ast = np.where(apap, ast * np.exp(rng.normal(3.0, 1.0, n)), ast)
    alt = ast * np.exp(rng.normal(-0.15, 0.35, n) - 0.6 * alc - 0.4 * isch)
    ast = np.clip(ast, 5, 20000)
    alt = np.clip(alt, 3, 15000)

    bili = np.exp(np.log(0.6) + 0.9 * cirr + 0.5 * liv + 0.12 * s + 0.2 * sep + N(0.45))
    bili = np.clip(bili, 0.1, 50)
    ldh = np.exp(np.log(230) + 0.3 * liv + 0.25 * shock + 0.15 * s + 0.3 * malig + 0.12 * np.log(ast / 30) + N(0.35))
    ldh = np.clip(ldh, 80, 15000)
    inr = np.exp(np.log(1.12) + 0.2 * coag + 0.3 * cirr + 0.15 * csurg + N(0.09))
    inr = np.where(warf, inr * np.exp(rng.normal(0.7, 0.3, n)), inr)
    inr = np.clip(inr, 0.8, 15)
    lip = np.exp(np.log(28) + 0.35 * aki + 0.3 * dka + N(0.6))
    lip = np.where(pancreat, lip * np.exp(rng.normal(2.8, 0.8, n)), lip)
    lip = np.clip(lip, 3, 20000)

    # outcome: ICU LOS > 7 days
    lp = (los_off[c] + 0.5 * s + 1.1 * vent + 0.25 * aki + 0.25 * shock + 0.004 * (age - 62)
          + 0.3 * (3.35 - alb) + 0.25 * np.log(wbc / 9.0) + 0.03 * (32 - hct) - 0.15 * np.log(plt / 220)
          + 0.15 * np.log(bun / 16) + 0.06 * (24 - hco3) + 0.2 * np.log(lac / 1.3) + 0.03 * (ag - 12)
          + 0.2 * np.log(inr / 1.1) + 0.15 * np.log(bili / 0.6) + 0.1 * np.log(ast / 30)
          + 0.15 * np.log(ldh / 230) + 0.08 * np.log(lip / 28) + 0.08 * np.log(glu / 130)
          + 0.12 * (8.5 - ca) + 0.1 * (k - 4.3) + 0.1 * np.log(cr / 0.9) + 0.03 * np.abs(na - 139)
          + N(0.6))
    pdie = sig(-4.3 + 0.8 * s + 0.3 * shock + 0.02 * (age - 62))
    target = 0.23
    lo, hi = -12.0, 12.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.mean(sig(mid + lp) * (1 - pdie)) > target:
            hi = mid
        else:
            lo = mid
    b0 = 0.5 * (lo + hi)
    die = R() < pdie
    y = ((R() < sig(b0 + lp)) & (~die)).astype(int)

    # test-ordering model (separate stream)
    U = lambda: rngm.random(n)
    bmp = U() < 0.985
    cbc = U() < 0.98
    m_bun = bmp & (U() < 0.997); m_cr = m_bun & (U() < 0.999)
    m_glu = bmp & (U() < 0.997); m_na = bmp & (U() < 0.998); m_k = bmp & (U() < 0.998)
    m_hco3 = bmp & (U() < 0.997); m_ag = m_hco3 & m_na & (U() < 0.99)
    m_ca = bmp & (U() < sig(2.2 + 0.4 * s))
    m_hct = (cbc & (U() < 0.998)) | ((~cbc) & (U() < 0.35))
    m_wbc = cbc & (U() < 0.997); m_plt = cbc & (U() < 0.995)
    m_inr = U() < sig(inr_m[c] + 0.5 * s + 2.0 * warf + 1.5 * cirr + 0.5 * vent)
    m_lac = U() < sig(lac_m[c] + 0.7 * s + 0.6 * shock + 0.5 * vent - 0.5)
    lft = U() < sig(lft_m[c] + 0.5 * s + 1.5 * cirr + 0.3 * shock - 0.3)
    m_ast = lft & (U() < 0.985); m_alt = lft & (U() < 0.99)
    m_bili = (lft & (U() < 0.97)) | ((~lft) & (U() < 0.05))
    m_alb = U() < np.where(lft, 0.72, 0.12 + 0.2 * cirr)
    m_ldh = U() < sig(-2.7 + 0.4 * s + 1.2 * lft + 1.0 * liver + 0.8 * malig + 0.5 * pancreat + 0.4 * sep)
    m_lip = U() < sig(-3.2 + 1.3 * lft + 5.0 * pancreat + 1.0 * liver + 0.8 * gib + 1.0 * dka + 0.2 * s + 0.5 * alc)

    allm = np.ones(n, dtype=bool)
    spec = [(age, allm, 0), (male, allm, 0), (wbc, m_wbc, 1), (hct, m_hct, 1), (plt, m_plt, 0),
            (bun, m_bun, 0), (cr, m_cr, 1), (glu, m_glu, 0), (ca, m_ca, 1), (na, m_na, 0),
            (k, m_k, 1), (hco3, m_hco3, 0), (ag, m_ag, 0), (lac, m_lac, 1), (ast, m_ast, 0),
            (alt, m_alt, 0), (bili, m_bili, 1), (alb, m_alb, 1), (ldh, m_ldh, 0), (inr, m_inr, 1),
            (lip, m_lip, 0), (y, allm, 0)]
    lines = [','.join(COLS)]
    for i in range(n):
        row = []
        for arr, msk, d in spec:
            row.append(fmt(arr[i], d) if msk[i] else '')
        lines.append(','.join(row))
    with open(path, 'w', newline='') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
