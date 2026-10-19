import sys
import numpy as np

COLS = ['age','male','height','weight','alb_min','alp_max','alt_max','ast_max','be_min','bicar_min','bili_max','bili_dir_max','bnd_max','bun_max','ca_min','cai_min','ck_max','ckmb_max','cl_max','crea_max','crp_max','fgn_min','glu_max','hgb_min','inr_max','k_max','lact_max','lymph_min','mch_mean','mchc_mean','mcv_mean','methb_max','mg_min','na_min','neut_max','pco2_max','ph_min','phos_max','plt_min','po2_min','ptt_max','tnt_max','wbc_max','hr_max','sbp_min','dbp_min','map_min','resp_max','temp_max','o2sat_min','fio2_max','urine_24h','outcome']


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def lg(p):
    return np.log(p / (1.0 - p))


def sp(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    path = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20240517)
    mrng = np.random.default_rng(777001)

    def z():
        return rng.standard_normal(n)

    # ---------------- latent case mix ----------------
    names = ['sepsis', 'cmed', 'csurg', 'resp', 'neuro', 'gi', 'liver', 'trauma', 'gsurg', 'metab', 'other']
    probs = np.array([0.17, 0.14, 0.12, 0.10, 0.12, 0.07, 0.04, 0.07, 0.08, 0.06, 0.03])
    probs = probs / probs.sum()
    g = rng.choice(len(names), size=n, p=probs)
    G = {nm: (g == i).astype(float) for i, nm in enumerate(names)}

    def by(d):
        v = np.zeros(n)
        for nm, val in d.items():
            v[g == names.index(nm)] = val
        return v

    age_mu = by({'sepsis': 67, 'cmed': 69, 'csurg': 66, 'resp': 66, 'neuro': 64, 'gi': 63, 'liver': 56, 'trauma': 50, 'gsurg': 63, 'metab': 45, 'other': 62})
    age_sd = by({'sepsis': 15, 'cmed': 14, 'csurg': 11, 'resp': 15, 'neuro': 16, 'gi': 15, 'liver': 11, 'trauma': 20, 'gsurg': 15, 'metab': 17, 'other': 16})
    age = np.clip(np.round(age_mu + age_sd * z()), 18, 95)
    pmale = by({'sepsis': 0.52, 'cmed': 0.58, 'csurg': 0.70, 'resp': 0.50, 'neuro': 0.52, 'gi': 0.58, 'liver': 0.62, 'trauma': 0.70, 'gsurg': 0.52, 'metab': 0.55, 'other': 0.52})
    male = (rng.random(n) < pmale).astype(float)
    female = 1.0 - male
    a = (age - 62.0) / 10.0

    sev_mu = by({'sepsis': 0.5, 'cmed': 0.0, 'csurg': -0.6, 'resp': 0.4, 'neuro': 0.1, 'gi': -0.1, 'liver': 0.6, 'trauma': 0.1, 'gsurg': -0.2, 'metab': -0.3, 'other': 0.1})
    sev = sev_mu + 0.12 * a + z()

    def bern(lo):
        return (rng.random(n) < sig(lo)).astype(float)

    # comorbid state
    ckd = bern(lg(0.12) + 0.3 * a + 0.4 * G['cmed'] + 1.8 * G['other'])
    esrd = ckd * (rng.random(n) < 0.2)
    cirr = bern(lg(0.02) + 5.0 * G['liver'] + 2.5 * G['gi'])
    u_m = rng.random(n)
    dka = G['metab'] * (u_m < 0.4)
    tox = G['metab'] * (u_m >= 0.4) * (u_m < 0.85)
    diab = bern(lg(0.25) + 0.15 * a + 0.3 * G['cmed'] + 0.3 * G['csurg'])
    diab = np.maximum(diab, dka)
    chf = bern(lg(0.10) + 0.3 * a + 2.0 * G['cmed'] + 1.0 * G['csurg'])
    copd = bern(lg(0.09) + 0.2 * a + 1.9 * G['resp'])
    malig = bern(lg(0.10) + 0.7 * G['sepsis'] + 1.3 * G['gsurg'] + 0.6 * G['resp'])
    warf = bern(lg(0.07) + 0.2 * a + 0.8 * G['cmed'])
    hepar = bern(lg(0.05) + 2.5 * G['cmed'] + 2.0 * G['csurg'])

    # organ dysfunction latents
    shock = sp(-1.8 + 0.8 * sev + 1.0 * G['sepsis'] + 0.6 * G['csurg'] + 0.3 * G['cmed'] + 0.4 * G['gi'] + 0.6 * G['liver'] + 0.4 * G['trauma'] + 0.6 * z())
    renal = sp(-1.8 + 0.45 * sev + 0.5 * shock + 1.6 * ckd + 0.5 * G['sepsis'] + 0.4 * G['liver'] + 0.9 * G['other'] + 0.5 * dka + 0.3 * chf + 0.5 * z())
    hepat = sp(-2.6 + 0.3 * sev + 0.4 * shock + 2.0 * G['liver'] + 1.5 * cirr + 0.3 * chf + 0.5 * z())
    coag = sp(-2.2 + 0.35 * sev + 0.5 * hepat + 0.5 * G['sepsis'] + 0.3 * shock + 0.4 * G['trauma'] + 0.5 * z())
    respd = sp(-1.5 + 0.5 * sev + 1.3 * G['resp'] + 0.6 * G['sepsis'] + 0.3 * G['trauma'] + 0.4 * chf + 0.4 * copd + 0.6 * z())
    infl = sp(-1.5 + 2.0 * G['sepsis'] + 0.3 * sev + 0.6 * G['gsurg'] + 0.5 * G['trauma'] + 0.5 * G['resp'] + 0.4 * G['csurg'] + 0.5 * z())
    bleed = sp(-2.5 + 2.2 * G['gi'] + 1.4 * G['trauma'] + 1.6 * G['csurg'] + 0.6 * G['gsurg'] + 0.5 * G['liver'] + 0.5 * z())
    cinj = sp(-2.5 + 2.2 * G['cmed'] + 1.5 * G['csurg'] + 0.5 * shock + 0.3 * chf + 0.3 * sev + 0.6 * z())
    neurod = sp(-2.0 + 2.2 * G['neuro'] + 0.4 * sev + 0.8 * tox + 0.5 * G['trauma'] + 0.5 * z())
    musc = sp(-2.5 + 1.5 * G['trauma'] + 0.8 * tox + 0.3 * sev + 0.6 * G['csurg'] + 0.5 * z())

    vbase = by({'sepsis': 0.4, 'cmed': 0.25, 'csurg': 0.85, 'resp': 0.7, 'neuro': 0.45, 'gi': 0.2, 'liver': 0.35, 'trauma': 0.5, 'gsurg': 0.5, 'metab': 0.35, 'other': 0.3})
    vent = bern(lg(vbase) + 0.6 * sev + 0.4 * respd + 0.3 * neurod)

    # ---------------- anthropometry ----------------
    height = np.clip(np.where(male > 0, 176.0 + 7.5 * z(), 162.0 + 7.0 * z()), 140, 205)
    bmi = np.clip(28.0 * np.exp(0.22 * z() - 0.05 * G['liver'] - 0.04 * malig), 14, 65)
    weight = np.clip(bmi * (height / 100.0) ** 2, 35, 250)

    # ---------------- chemistry ----------------
    crea = 0.95 * (1 - 0.2 * female) * np.exp(0.55 * renal + 0.22 * z())
    crea = np.where(esrd > 0, crea * 3.0, crea)
    crea = np.clip(crea, 0.2, 20)
    bun = np.clip(16.0 * crea ** 0.75 * np.exp(0.28 * z() + 0.35 * G['gi'] + 0.04 * a), 2, 250)
    glu = np.clip(125.0 * np.exp(0.12 * sev + 0.25 * diab + 1.2 * dka + 0.15 * G['csurg'] + 0.28 * z()), 40, 1500)
    na = np.clip(138.5 - 1.2 * hepat - 1.0 * chf - 2.0 * dka + 3.8 * z(), 108, 170)
    k = np.clip(4.3 + 0.3 * renal + 0.8 * dka + 0.15 * shock + 0.45 * z(), 2.5, 8.5)
    cl = np.clip(105.0 + 0.6 * (na - 138.5) + 1.0 * shock - 2.0 * copd + 2.5 * z(), 80, 135)
    bicar = np.clip(24.5 - 1.6 * shock - 1.4 * renal - 11.0 * dka - 0.8 * hepat + 3.5 * copd + 2.6 * z(), 4, 45)
    lact = np.clip(1.3 * np.exp(0.45 * shock + 0.25 * hepat + 0.3 * G['csurg'] + 0.35 * z()), 0.3, 25)
    pco2 = np.clip(41.0 + 0.6 * (bicar - 24.0) + 6.0 * respd * (0.4 + copd) + 4.0 * tox + 6.0 * z(), 18, 130)
    ph = np.clip(6.1 + np.log10((bicar + 1.5) / (0.0307 * pco2)) - 0.03 + 0.025 * z(), 6.7, 7.65)
    be = np.clip((bicar - 24.5) * 1.05 - 0.3 * (lact - 1.3) - 1.0 + 1.8 * z(), -30, 25)
    po2 = np.clip(90.0 * np.exp(-0.22 * respd + 0.1 * vent + 0.3 * z()), 25, 550)
    cai = np.clip(1.13 - 0.04 * shock - 0.06 * G['csurg'] - 0.03 * bleed - 0.02 * renal + 0.06 * z(), 0.5, 1.6)
    methb = 0.8 * np.exp(0.35 * z())
    hi_m = rng.random(n) < 0.005
    methb = np.where(hi_m, 3.0 + 10.0 * rng.random(n), methb)
    methb = np.clip(methb, 0.1, 20)

    alb = np.clip(3.4 - 0.2 * sev - 0.35 * hepat - 0.3 * infl - 0.3 * malig + 0.45 * z(), 1.0, 5.2)
    shock_liver = np.maximum(0.0, shock - 1.5)
    alt = np.clip(24.0 * np.exp(0.5 * hepat + 0.8 * shock_liver + 0.6 * z()), 3, 8000)
    ast = np.clip(alt * np.exp(0.25 + 0.25 * musc + 0.35 * z()), 5, 15000)
    alp = np.clip(85.0 * np.exp(0.35 * hepat + 0.4 * z()), 15, 2500)
    bili = np.clip(0.6 * np.exp(0.75 * hepat + 0.15 * infl + 0.5 * z()), 0.1, 45)
    bdir = np.clip(bili * np.clip(0.35 + 0.08 * hepat + 0.1 * z(), 0.1, 0.9), 0.1, 40)
    ca = np.clip(8.4 + 0.75 * (alb - 3.4) - 0.15 * renal + 0.5 * z(), 4.5, 15)
    mg = np.clip(1.95 + 0.12 * renal + 0.25 * z(), 0.7, 5)
    phos = np.clip(3.4 * np.exp(0.18 * renal + 0.08 * shock + 0.25 * z()), 0.5, 16)
    ck = np.clip(120.0 * np.exp(1.3 * musc + 0.5 * cinj + 0.9 * z()), 10, 150000)
    ckmb = np.clip(2.5 * np.exp(1.1 * cinj + 0.2 * musc + 0.7 * z()), 0.5, 600)
    tnt = np.clip(0.015 * np.exp(1.5 * cinj + 0.35 * renal + 0.25 * shock + 0.8 * z()), 0.01, 25)
    crp = np.clip(40.0 * np.exp(0.7 * infl + 0.9 * z()), 0.3, 450)

    # ---------------- hematology ----------------
    hgb = np.where(male > 0, 12.8, 11.6) - 0.2 * sev - 1.3 * bleed - 1.2 * ckd - 0.8 * malig - 0.4 * infl + 1.4 * z()
    hgb = np.clip(hgb, 3.5, 19)
    plt = np.clip(215.0 * np.exp(-0.35 * coag - 0.4 * cirr - 0.15 * bleed + 0.38 * z()), 3, 1200)
    inr = 1.12 * np.exp(0.18 * coag + 0.35 * hepat + 0.12 * z())
    inr = np.where(warf > 0, inr * np.exp(0.5 + 0.3 * z()), inr)
    inr = np.clip(inr, 0.8, 15)
    ptt = 29.0 * np.exp(0.15 * coag + 0.15 * hepat + 0.15 * z())
    ptt = np.where(hepar > 0, ptt * np.exp(0.6 + 0.35 * z()), ptt)
    ptt = np.clip(ptt, 18, 150)
    fgn = np.clip(330.0 * np.exp(0.2 * infl - 0.35 * coag - 0.25 * bleed - 0.4 * hepat + 0.3 * z()), 40, 1100)
    wbc = 9.5 * np.exp(0.28 * infl + 0.08 * sev + 0.38 * z())
    neutrop = (malig > 0) & (rng.random(n) < 0.05)
    wbc = np.where(neutrop, wbc * 0.15, wbc)
    wbc = np.clip(wbc, 0.1, 120)
    neut = np.clip(74.0 + 5.0 * infl + 7.0 * z(), 20, 98)
    neut = np.where(neutrop, np.clip(30.0 + 10.0 * z(), 2, 70), neut)
    lymph = np.clip((100.0 - neut) * 0.55 + 2.0 * z(), 0.5, 70)
    bnd = np.clip(2.0 * np.exp(0.5 * infl + 0.8 * z()) - 1.0, 0, 60)
    mcv = np.clip(90.0 + 3.0 * cirr + 4.5 * z(), 60, 125)
    mchc = np.clip(33.3 + 1.0 * z(), 28, 37)
    mch = np.clip(mcv * mchc / 100.0 + 0.5 * z(), 18, 42)

    # ---------------- vitals and urine ----------------
    temp = np.clip(37.3 + 0.6 * infl + 0.4 * z(), 34.5, 41.5)
    hr = np.clip(88.0 + 7.0 * shock + 6.0 * infl + 4.0 * respd + 14.0 * z(), 45, 210)
    sbp = np.clip(102.0 - 10.0 * shock + 1.5 * a + 13.0 * z(), 45, 210)
    dbp = np.clip(0.45 * sbp + 6.0 + 6.0 * z(), 15, 130)
    mapv = np.clip((sbp + 2.0 * dbp) / 3.0 + 3.0 * z(), 25, 150)
    resp = np.clip(22.0 + 3.0 * respd + 1.5 * infl + 2.0 * dka + 4.5 * z(), 8, 60)
    o2sat = np.clip(100.0 - 6.0 * np.exp(0.35 * respd + 0.45 * z()), 50, 100)
    fio2 = np.where(vent > 0, 40.0 + 12.0 * respd + 10.0 * z(), 30.0 + 10.0 * respd + 10.0 * z())
    fio2 = np.clip(fio2, 21, 100)
    urine = 1900.0 * np.exp(-0.5 * renal - 0.2 * shock + 0.38 * z())
    urine = np.where(esrd > 0, urine * 0.25, urine)
    anuric = (esrd > 0) & (rng.random(n) < 0.4)
    urine = np.where(anuric, 0.0, urine)
    urine = np.clip(urine, 0, 9000)

    # ---------------- outcome ----------------
    lp = (0.30 * a + 0.5 * sev + 0.35 * shock + 0.3 * renal + 0.35 * hepat + 0.25 * coag + 0.35 * respd
          + 0.5 * neurod + 0.5 * malig + 0.3 * cirr + 0.3 * chf + 0.4 * vent
          + 0.45 * np.log(lact / 1.3) + 0.02 * np.maximum(0.0, 65.0 - mapv) - 0.3 * (alb - 3.4)
          + 0.2 * np.log(bun / 18.0) + 0.03 * np.maximum(0.0, resp - 25.0) + 0.4 * (plt < 50)
          - 0.9 * G['csurg'] - 0.6 * dka - 0.5 * tox)
    target = 0.095
    lo, hi = -15.0, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sig(mid + lp).mean() > target:
            hi = mid
        else:
            lo = mid
    p_death = sig(0.5 * (lo + hi) + lp)
    outcome = (rng.random(n) < p_death).astype(float)

    # ---------------- test ordering (separate stream) ----------------
    def U():
        return mrng.random(n)

    nan = np.nan
    bmp = U() < 0.985
    ul = U()
    m_ca = bmp & (ul < sig(lg(0.85) + 0.3 * sev))
    m_mg = bmp & (ul < sig(lg(0.90) + 0.3 * sev))
    m_ph = bmp & (ul < sig(lg(0.80) + 0.3 * sev + 0.3 * renal))
    cbc = U() < 0.98
    m_idx = cbc & (U() < 0.99)
    m_diff = cbc & (U() < sig(lg(0.45) + 0.9 * G['sepsis'] + 0.4 * infl + 0.2 * sev))
    m_bnd = m_diff & (U() < sig(lg(0.35) + 0.4 * infl + 0.5 * G['sepsis']))
    uc = U()
    p_coag = sig(lg(0.65) + 2.0 * G['csurg'] + 1.0 * G['liver'] + 1.0 * G['gi'] + 0.8 * G['trauma'] + 0.6 * warf + 0.4 * hepar + 0.35 * sev + 0.3 * hepat)
    m_inr = uc < p_coag
    m_ptt = uc < p_coag * 0.95
    m_fgn = m_inr & (U() < sig(lg(0.12) + 1.5 * G['csurg'] + 1.0 * G['liver'] + 0.8 * bleed + 0.5 * coag + 0.8 * G['trauma']))
    uf = U()
    p_lft = sig(lg(0.40) + 0.4 * sev + 1.5 * G['liver'] + 0.8 * G['sepsis'] + 0.5 * hepat + 0.6 * G['gi'] - 0.8 * G['csurg'])
    m_alt = uf < p_lft
    m_ast = uf < p_lft * 0.99
    m_alp = uf < p_lft * 0.96
    m_bili = uf < p_lft * 0.98
    m_alb = (m_alt & (U() < 0.85)) | ((~m_alt) & (U() < 0.12))
    m_bdir = m_bili & (U() < sig(lg(0.12) + 0.9 * np.log(bili / 0.8) + 1.0 * G['liver']))
    m_bg = U() < sig(lg(0.35) + 2.8 * vent + 0.6 * sev + 0.6 * shock + 0.8 * respd + 1.0 * dka)
    m_be = m_bg & (U() < 0.97)
    m_cai = (m_bg & (U() < 0.85)) | ((~m_bg) & (U() < 0.15))
    m_methb = m_bg & (U() < 0.55)
    m_lact = U() < sig(lg(0.35) + 1.2 * G['sepsis'] + 0.8 * shock + 0.5 * sev + 1.0 * m_bg + 0.5 * G['csurg'])
    m_tnt = U() < sig(lg(0.30) + 2.5 * G['cmed'] + 0.5 * G['csurg'] + 0.5 * shock + 0.3 * sev + 0.4 * G['sepsis'])
    m_ck = U() < sig(lg(0.22) + 1.5 * G['trauma'] + 1.2 * G['cmed'] + 0.8 * tox + 0.4 * sev + 0.5 * musc)
    m_ckmb = m_ck & (U() < sig(lg(0.40) + 1.5 * G['cmed']))
    m_crp = U() < sig(lg(0.04) + 0.8 * G['sepsis'] + 0.4 * infl)
    m_vit = U() < 0.995
    m_map = m_vit & (U() < 0.99)
    m_temp = U() < 0.98
    m_fio2 = U() < np.where(vent > 0, 0.92, sig(lg(0.25) + 0.6 * respd))
    m_urine = U() < 0.96
    m_height = U() < sig(lg(0.55) + 1.5 * G['csurg'])
    m_weight = U() < 0.85

    def mask(arr, m):
        arr = arr.astype(float).copy()
        arr[~m] = nan
        return arr

    data = [
        (age, 0), (male, 0), (mask(height, m_height), 1), (mask(weight, m_weight), 1),
        (mask(alb, m_alb), 1), (mask(alp, m_alp), 0), (mask(alt, m_alt), 0), (mask(ast, m_ast), 0),
        (mask(be, m_be), 0), (mask(bicar, bmp), 0), (mask(bili, m_bili), 1), (mask(bdir, m_bdir), 1),
        (mask(bnd, m_bnd), 0), (mask(bun, bmp), 0), (mask(ca, m_ca), 1), (mask(cai, m_cai), 2),
        (mask(ck, m_ck), 0), (mask(ckmb, m_ckmb), 1), (mask(cl, bmp), 0), (mask(crea, bmp), 1),
        (mask(crp, m_crp), 1), (mask(fgn, m_fgn), 0), (mask(glu, bmp), 0), (mask(hgb, cbc), 1),
        (mask(inr, m_inr), 1), (mask(k, bmp), 1), (mask(lact, m_lact), 1), (mask(lymph, m_diff), 1),
        (mask(mch, m_idx), 1), (mask(mchc, m_idx), 1), (mask(mcv, m_idx), 1), (mask(methb, m_methb), 1),
        (mask(mg, m_mg), 1), (mask(na, bmp), 0), (mask(neut, m_diff), 1), (mask(pco2, m_bg), 0),
        (mask(ph, m_bg), 2), (mask(phos, m_ph), 1), (mask(plt, cbc), 0), (mask(po2, m_bg), 0),
        (mask(ptt, m_ptt), 1), (mask(tnt, m_tnt), 2), (mask(wbc, cbc), 1), (mask(hr, m_vit), 0),
        (mask(sbp, m_vit), 0), (mask(dbp, m_vit), 0), (mask(mapv, m_map), 0), (mask(resp, m_vit), 0),
        (mask(temp, m_temp), 1), (mask(o2sat, m_vit), 0), (mask(fio2, m_fio2), 0), (mask(urine, m_urine), 0),
        (outcome, 0),
    ]
    assert len(data) == len(COLS)

    strs = []
    for arr, d in data:
        fmt = '%.' + str(d) + 'f'
        col = []
        for v in arr.tolist():
            if v != v:
                col.append('')
            else:
                col.append(fmt % (round(v, d) + 0.0))
        strs.append(col)

    with open(path, 'w', newline='') as f:
        print(','.join(COLS), file=f)
        for row in zip(*strs):
            print(','.join(row), file=f)


if __name__ == '__main__':
    main()
