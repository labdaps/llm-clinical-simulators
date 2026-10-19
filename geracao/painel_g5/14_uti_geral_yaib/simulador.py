import sys
import numpy as np

COLS = ['age', 'male', 'height', 'weight', 'alb_min', 'alp_max', 'alt_max', 'ast_max', 'be_min', 'bicar_min', 'bili_max', 'bili_dir_max', 'bnd_max', 'bun_max', 'ca_min', 'cai_min', 'ck_max', 'ckmb_max', 'cl_max', 'crea_max', 'crp_max', 'fgn_min', 'glu_max', 'hgb_min', 'inr_max', 'k_max', 'lact_max', 'lymph_min', 'mch_mean', 'mchc_mean', 'mcv_mean', 'methb_max', 'mg_min', 'na_min', 'neut_max', 'pco2_max', 'ph_min', 'phos_max', 'plt_min', 'po2_min', 'ptt_max', 'tnt_max', 'wbc_max', 'hr_max', 'sbp_min', 'dbp_min', 'map_min', 'resp_max', 'temp_max', 'o2sat_min', 'fio2_max', 'urine_24h', 'outcome']

DEC = dict(age=0, male=0, height=1, weight=1, alb_min=1, alp_max=0, alt_max=0, ast_max=0, be_min=0, bicar_min=0, bili_max=1, bili_dir_max=1, bnd_max=0, bun_max=0, ca_min=1, cai_min=2, ck_max=0, ckmb_max=1, cl_max=0, crea_max=1, crp_max=1, fgn_min=0, glu_max=0, hgb_min=1, inr_max=1, k_max=1, lact_max=1, lymph_min=1, mch_mean=1, mchc_mean=1, mcv_mean=1, methb_max=1, mg_min=1, na_min=0, neut_max=1, pco2_max=0, ph_min=2, phos_max=1, plt_min=0, po2_min=0, ptt_max=1, tnt_max=2, wbc_max=1, hr_max=0, sbp_min=0, dbp_min=0, map_min=0, resp_max=0, temp_max=1, o2sat_min=0, fio2_max=0, urine_24h=0, outcome=0)

NL = chr(10)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n):
    rng = np.random.default_rng(20240917)
    rngm = np.random.default_rng(55501)

    def Z():
        return rng.standard_normal(n)

    def U():
        return rng.random(n)

    def UM():
        return rngm.random(n)

    def pos(x):
        return np.maximum(x, 0.0)

    bd = np.clip

    # case mix: 0 cardiac surgery, 1 sepsis, 2 resp failure, 3 cardiac medical,
    # 4 neuro, 5 GI bleed / liver, 6 general surgery / trauma, 7 metabolic / toxic
    P = np.array([0.17, 0.16, 0.12, 0.12, 0.12, 0.09, 0.13, 0.09])
    P = P / P.sum()
    cat = rng.choice(8, size=n, p=P)
    cs, sp, rs, cm, nr, gi, tr, mt = [(cat == k).astype(float) for k in range(8)]

    age_mu = np.array([67, 66, 64, 70, 60, 58, 52, 44], dtype=float)
    age_sd = np.array([10, 16, 15, 13, 18, 14, 20, 16], dtype=float)
    age = np.round(bd(age_mu[cat] + age_sd[cat] * Z(), 18, 95))
    pm = np.array([0.70, 0.53, 0.50, 0.58, 0.52, 0.60, 0.66, 0.52])
    male = (U() < pm[cat]).astype(float)
    agez = (age - 60.0) / 15.0

    mi = cm * (U() < 0.45)
    gib = gi * (U() < 0.55)
    dka = mt * (U() < 0.45)
    od = mt * (1.0 - dka)

    # comorbid state
    chf = (U() < sig(-2.4 + 0.6 * agez + 1.4 * cm + 0.6 * cs)).astype(float)
    ckd = (U() < sig(-2.3 + 0.5 * agez + 0.3 * cm + 0.2 * sp)).astype(float)
    esrd = ckd * (U() < 0.2)
    cirr = (U() < sig(-3.6 + 3.0 * gi + 0.5 * sp)).astype(float)
    diab = np.maximum((U() < sig(-1.1 + 0.3 * agez + 0.4 * cs + 0.3 * cm)).astype(float), dka)
    copd = (U() < sig(-2.4 + 0.4 * agez + 1.7 * rs)).astype(float)
    etoh = np.maximum(cirr * (U() < 0.6), (U() < 0.06).astype(float))
    anticoag = (U() < sig(-2.6 + 0.5 * agez + 0.9 * cm + 0.4 * nr)).astype(float)
    heparin = (U() < sig(-2.2 + 1.6 * cm + 0.6 * cs)).astype(float)

    # severity and organ dysfunction latents
    sev_base = np.array([-0.6, 0.5, 0.35, 0.1, 0.05, 0.25, -0.1, -0.4])
    sev = sev_base[cat] + 0.25 * agez + 0.25 * chf + 0.2 * ckd + 0.4 * cirr + 0.2 * copd + 0.95 * Z()
    shk_off = np.array([0.1, 0.6, 0.0, 0.3, -0.4, 0.2, 0.0, 0.0])
    shock = 0.6 * sev + shk_off[cat] + 0.65 * Z()
    shock_c = np.maximum(shock, -1.0)
    renal = -0.2 + 0.4 * sev + 0.3 * shock + 1.2 * ckd + 1.5 * esrd + 0.2 * agez + 0.4 * dka + 0.7 * Z()
    liver = -0.3 + 0.25 * sev + 0.25 * pos(shock) + 1.6 * cirr + 0.6 * gi * (1 - gib) + 0.3 * etoh + 0.7 * Z()
    coag = -0.3 + 0.35 * sev + 0.6 * liver + 0.2 * pos(shock) + 0.4 * cs + 0.7 * Z()
    resp_off = np.array([0.0, 0.3, 1.2, 0.2, -0.2, -0.3, 0.0, 0.0])
    resp = 0.5 * sev + resp_off[cat] + 0.6 * copd + 0.3 * chf + 0.4 * od + 0.7 * Z()
    inf_off = np.array([0.3, 1.3, 0.5, -0.2, -0.3, 0.0, 0.4, -0.2])
    inflam = 0.4 * sev + inf_off[cat] + 0.7 * Z()
    brain = 0.4 * sev + 1.2 * nr + 0.6 * od + 0.7 * Z()
    vent = U() < sig(-1.2 + 1.1 * resp + 0.4 * sev + 3.2 * cs + 0.8 * nr + 1.5 * od + 0.5 * tr)

    V = {}
    V['age'] = age
    V['male'] = male
    h_m = 176.0 + 7.5 * Z()
    h_f = 162.0 + 7.0 * Z()
    height = bd(np.where(male > 0, h_m, h_f), 140, 205)
    bmi = bd(np.exp(np.log(27.5) + 0.2 * Z()), 15, 65)
    V['height'] = height
    V['weight'] = bd(bmi * (height / 100.0) ** 2, 35, 250)

    alb = bd(3.5 - 0.25 * inflam - 0.25 * liver - 0.15 * sev - 0.3 * cs + 0.45 * Z(), 1.0, 5.2)
    V['alb_min'] = alb
    V['alp_max'] = bd(np.exp(np.log(80) + 0.3 * liver + 0.1 * inflam + 0.4 * Z()), 15, 2500)
    zl = Z()
    V['alt_max'] = bd(np.exp(np.log(28) + 0.35 * liver + 0.5 * pos(shock - 1) + 0.75 * zl), 4, 9000)
    V['ast_max'] = bd(np.exp(np.log(35) + 0.4 * liver + 0.6 * pos(shock - 1) + 0.3 * etoh + 0.65 * zl + 0.35 * Z()), 6, 15000)
    bili = bd(np.exp(np.log(0.7) + 0.55 * liver + 0.15 * pos(shock) + 0.5 * Z()), 0.1, 45)
    V['bili_max'] = bili
    frac = bd(0.35 + 0.08 * liver + 0.1 * Z(), 0.1, 0.9)
    V['bili_dir_max'] = bd(bili * frac, 0.1, 40)

    zr = Z()
    V['crea_max'] = bd(np.exp(np.log(0.95) + 0.45 * renal + 0.15 * male + 0.9 * esrd + 0.25 * zr + 0.15 * Z()), 0.2, 16)
    bun = bd(np.exp(np.log(17) + 0.4 * renal + 0.45 * gib + 0.6 * esrd + 0.25 * zr + 0.25 * Z()), 2, 250)
    V['bun_max'] = bun

    bicar = bd(24.0 - 2.2 * shock_c - 1.0 * pos(renal) - 9.0 * dka + 3.0 * copd + 2.3 * Z(), 4, 45)
    V['bicar_min'] = bicar
    V['be_min'] = bd(1.1 * (bicar - 24.0) - 0.8 + 1.5 * Z(), -30, 20)
    lact = bd(np.exp(np.log(1.4) + 0.42 * shock + 0.15 * liver + 0.3 * od + 0.35 * cs + 0.4 * Z()), 0.3, 25)
    V['lact_max'] = lact
    pco2 = bd(41.0 + 4.0 * resp + 11.0 * copd + 0.45 * (bicar - 24.0) + 3.0 * od + 6.0 * Z(), 18, 130)
    V['pco2_max'] = pco2
    ph = bd(6.1 + np.log10(bicar / (0.0307 * pco2)) - 0.02 + 0.03 * Z(), 6.8, 7.65)
    V['ph_min'] = ph
    V['po2_min'] = bd(np.exp(np.log(100) - 0.22 * resp + 0.3 * Z()), 30, 500)
    V['cai_min'] = bd(1.12 - 0.035 * pos(shock) - 0.03 * cs + 0.03 * (alb - 3.3) + 0.05 * Z(), 0.6, 1.5)
    V['ca_min'] = bd(8.4 + 0.7 * (alb - 3.3) - 0.15 * pos(shock) - 0.3 * esrd + 0.4 * Z(), 5, 13)
    V['ck_max'] = bd(np.exp(np.log(130) + 0.6 * cs + 0.8 * tr + 0.25 * pos(shock) + 1.3 * mi + 0.3 * od + 0.9 * Z()), 10, 100000)
    V['ckmb_max'] = bd(np.exp(np.log(2.5) + 1.6 * cs + 2.2 * mi + 0.2 * pos(shock) + 0.15 * renal + 0.8 * Z()), 0.5, 500)
    V['tnt_max'] = bd(np.exp(np.log(0.02) + 2.0 * cs + 2.8 * mi + 0.5 * pos(shock) + 0.45 * renal + 0.5 * chf + 0.9 * Z()), 0.01, 25)
    na = bd(138.5 - 1.5 * cirr - 1.2 * chf - 1.5 * dka + 4.0 * Z(), 112, 165)
    V['na_min'] = na
    V['cl_max'] = bd(na - 33.0 + 0.25 * (24.0 - bicar) + 3.0 * Z(), 80, 135)
    V['k_max'] = bd(4.1 + 0.3 * renal + 0.04 * (24.0 - bicar) + 0.6 * dka + 0.45 * Z(), 2.4, 8.5)
    V['crp_max'] = bd(np.exp(np.log(50) + 0.7 * inflam + 0.9 * Z()), 0.3, 500)
    V['fgn_min'] = bd(330.0 + 50.0 * inflam - 90.0 * coag - 60.0 * cs + 90.0 * Z(), 40, 1000)
    V['glu_max'] = bd(np.exp(np.log(140) + 0.08 * sev + 0.3 * diab + 1.2 * dka + 0.15 * cs + 0.3 * Z()), 35, 1500)
    V['hgb_min'] = bd(11.3 - 1.8 * cs - 2.8 * gib - 0.35 * sev - 1.0 * ckd - 0.5 * tr + 1.0 * dka + 0.8 * male + 1.4 * Z(), 4, 19)
    V['inr_max'] = bd(np.exp(np.log(1.15) + 0.22 * coag + anticoag * (0.6 + 0.25 * Z()) + 0.12 * Z()), 0.8, 15)
    V['ptt_max'] = bd(np.exp(np.log(29) + 0.15 * coag + 0.7 * heparin + 0.18 * Z()), 18, 150)
    plt = bd(np.exp(np.log(210) - 0.3 * coag - 0.35 * cs - 0.6 * cirr + 0.35 * Z()), 5, 1000)
    V['plt_min'] = plt
    wbc = np.exp(np.log(10.5) + 0.3 * inflam + 0.05 * cs + 0.4 * Z())
    neutrop = sp * (U() < 0.03)
    wbc = bd(np.where(neutrop > 0, wbc * 0.1, wbc), 0.1, 150)
    V['wbc_max'] = wbc
    neut = bd(76.0 + 4.5 * inflam + 7.0 * Z(), 15, 98)
    V['neut_max'] = neut
    V['lymph_min'] = bd(100.0 - neut - 9.0 + 3.0 * Z(), 0.5, 70)
    bbase = np.exp(0.7 + 0.6 * inflam + 0.7 * Z())
    V['bnd_max'] = bd(np.where(U() < sig(0.3 - 0.9 * inflam), 0.0, np.round(bbase)), 0, 60)
    mcv = bd(90.0 + 5.0 * etoh + 4.5 * Z(), 60, 125)
    mch = bd(mcv * 0.334 + 0.8 * Z(), 18, 42)
    V['mcv_mean'] = mcv
    V['mch_mean'] = mch
    V['mchc_mean'] = bd(100.0 * mch / mcv + 0.5 * Z(), 27, 38)
    V['methb_max'] = bd(np.exp(np.log(0.8) + 0.35 * Z()), 0.1, 10)
    V['mg_min'] = bd(1.95 + 0.15 * renal - 0.2 * etoh + 0.25 * cs + 0.25 * Z(), 0.6, 4.5)
    V['phos_max'] = bd(np.exp(np.log(3.6) + 0.22 * renal + 0.12 * pos(shock) + 0.25 * Z()), 0.8, 15)

    # vital signs
    V['hr_max'] = bd(96.0 + 8.0 * shock + 4.0 * inflam - 4.0 * cs + 14.0 * Z(), 45, 210)
    sbp = bd(94.0 - 9.0 * shock + 4.0 * agez + 12.0 * Z(), 40, 190)
    dbp = bd(0.47 * sbp + 3.0 - 2.0 * shock + 6.0 * Z(), 15, 110)
    dbp = np.minimum(dbp, sbp - 10.0)
    mapv = (sbp + 2.0 * dbp) / 3.0 + 3.0 * Z()
    mapv = np.clip(mapv, dbp + 1.0, sbp - 1.0)
    V['sbp_min'] = sbp
    V['dbp_min'] = dbp
    V['map_min'] = mapv
    V['resp_max'] = bd(23.0 + 3.0 * resp + 2.0 * inflam + 3.0 * dka + 5.0 * Z(), 10, 60)
    V['temp_max'] = bd(37.5 + 0.45 * inflam + 0.45 * Z(), 34, 41.5)
    V['o2sat_min'] = bd(100.0 - np.exp(np.log(5) + 0.38 * resp + 0.4 * Z()), 50, 100)
    fv = np.round(bd(40.0 + 14.0 * pos(resp) + 8.0 * Z(), 30, 100) / 5.0) * 5.0
    fnv = bd(np.exp(np.log(35) + 0.2 * resp + 0.2 * Z()), 21, 100)
    V['fio2_max'] = np.where(vent, fv, fnv)
    urine = bd(np.exp(np.log(1900) - 0.35 * renal - 0.2 * pos(shock) + 0.2 * cs + 0.45 * Z()), 0, 10000)
    V['urine_24h'] = np.where(esrd > 0, urine * 0.15, urine)

    # outcome: ICU death, calibrated intercept
    moff = np.array([-1.2, 0.2, 0.2, 0.0, 0.3, 0.1, -0.3, -0.8])
    lp = (0.85 * sev + 0.35 * agez + 0.3 * shock + 0.25 * liver + 0.15 * renal + 0.3 * resp
          + 0.35 * pos(brain) + moff[cat] + 0.3 * cirr + 0.2 * chf
          + 0.35 * np.log(lact / 1.5) + 0.25 * np.log(bun / 20.0)
          + 0.4 * (plt < 50) + 0.3 * (ph < 7.2) - 0.01 * (mapv - 65.0))
    target = 0.09
    lo, hi = -15.0, 5.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if sig(mid + lp).mean() > target:
            hi = mid
        else:
            lo = mid
    p = sig(0.5 * (lo + hi) + lp)
    V['outcome'] = (U() < p).astype(float)

    # test ordering model (separate random stream rngm)
    M = {}
    allm = np.ones(n, dtype=bool)
    M['age'] = allm
    M['male'] = allm
    M['outcome'] = allm
    M['height'] = UM() < 0.55
    M['weight'] = UM() < 0.9

    bmp = UM() < 0.985
    for c in ['na_min', 'k_max', 'cl_max', 'bicar_min', 'bun_max', 'crea_max', 'glu_max']:
        M[c] = bmp & (UM() < 0.99)
    ext = bmp & (UM() < sig(2.0 + 0.5 * sev))
    M['ca_min'] = ext & (UM() < 0.97)
    M['mg_min'] = ext & (UM() < 0.97)
    M['phos_max'] = ext & (UM() < 0.9)

    cbc = UM() < 0.985
    for c in ['hgb_min', 'plt_min', 'wbc_max']:
        M[c] = cbc & (UM() < 0.995)
    ind = cbc & (UM() < 0.99)
    for c in ['mcv_mean', 'mch_mean', 'mchc_mean']:
        M[c] = ind
    diff = cbc & (UM() < sig(-0.4 + 0.6 * inflam + 0.3 * sev + 0.5 * sp))
    M['neut_max'] = diff
    M['lymph_min'] = diff
    M['bnd_max'] = diff & (UM() < sig(-1.0 + 0.6 * inflam + 0.5 * sp))

    coagp = UM() < sig(0.4 + 0.6 * sev + 3.5 * cs + 2.0 * gi + 1.0 * anticoag + 0.8 * cm + 0.5 * tr + 0.5 * pos(coag))
    M['inr_max'] = coagp & (UM() < 0.99)
    M['ptt_max'] = coagp & (UM() < 0.96)
    M['fgn_min'] = UM() < sig(-2.6 + 1.8 * cs + 0.8 * pos(coag) + 0.8 * gib + 0.4 * sev)

    lft = UM() < sig(-0.7 + 0.6 * sev + 2.5 * gi + 0.8 * sp + 0.5 * pos(liver) - 0.8 * cs + 0.3 * mt)
    am = lft & (UM() < 0.98)
    M['alt_max'] = am
    M['ast_max'] = am
    M['alp_max'] = lft & (UM() < 0.97)
    M['bili_max'] = lft & (UM() < 0.98)
    M['alb_min'] = (lft & (UM() < 0.8)) | ((~lft) & (UM() < 0.12))
    M['bili_dir_max'] = M['bili_max'] & (UM() < sig(-2.0 + 1.0 * np.log(bili) + 1.2 * gi))

    gas = UM() < sig(-1.0 + 3.5 * vent + 0.8 * pos(shock) + 0.6 * pos(resp) + 1.5 * dka)
    gm = gas & (UM() < 0.995)
    M['ph_min'] = gm
    M['pco2_max'] = gm
    M['po2_min'] = gm
    M['be_min'] = gm & (UM() < 0.95)
    M['lact_max'] = (gas & (UM() < sig(0.6 + 0.8 * shock + 1.0 * sp + 1.0 * cs))) | ((~gas) & (UM() < sig(-2.0 + 1.5 * sp + 0.8 * shock + 0.5 * gi)))
    M['cai_min'] = (gas & (UM() < sig(0.8 + 1.0 * cs))) | ((~gas) & (UM() < 0.08))
    M['methb_max'] = gas & (UM() < 0.45)

    card = UM() < sig(-1.2 + 3.5 * cm + 1.5 * cs + 0.4 * sev + 0.8 * chf)
    M['ck_max'] = (card & (UM() < 0.85)) | ((~card) & (UM() < sig(-2.5 + 1.5 * tr + 1.0 * od)))
    M['ckmb_max'] = M['ck_max'] & card & (UM() < 0.85)
    M['tnt_max'] = (card & (UM() < 0.85)) | ((~card) & (UM() < 0.04))
    M['crp_max'] = UM() < sig(-3.0 + 0.8 * sp + 0.3 * pos(inflam))

    bp = UM() < 0.995
    M['sbp_min'] = bp
    M['dbp_min'] = bp
    M['map_min'] = bp
    M['hr_max'] = UM() < 0.997
    M['resp_max'] = UM() < 0.99
    M['temp_max'] = UM() < 0.985
    M['o2sat_min'] = UM() < 0.99
    M['fio2_max'] = (vent & (UM() < 0.9)) | ((~vent) & (UM() < 0.35))
    M['urine_24h'] = UM() < 0.97
    return V, M


def fmt(v, m, d):
    out = []
    for x, k in zip(v.tolist(), m.tolist()):
        if not k:
            out.append('')
        elif d == 0:
            out.append(str(int(round(x))))
        else:
            out.append('%.*f' % (d, round(x, d) + 0.0))
    return out


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    path = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    V, M = simulate(n)
    cols = [fmt(np.asarray(V[c], dtype=float), np.asarray(M[c], dtype=bool), DEC[c]) for c in COLS]
    with open(path, 'w') as f:
        f.write(','.join(COLS) + NL)
        for i in range(n):
            f.write(','.join(col[i] for col in cols) + NL)
    print('rows', n, 'mortality', float(np.mean(V['outcome'])))
