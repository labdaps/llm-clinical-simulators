import sys
import csv
import numpy as np

SEED = 20240611

COLS = ['age','male','wbc_max','hematocrit_min','platelets_min','bun_max','creatinine_max','glucose_max','calcium_min','sodium_min','potassium_max','bicarbonate_min','aniongap_max','lactate_max','ast_max','alt_max','bilirubin_max','albumin_min','ldh_max','inr_max','lipase_max','outcome']

FMT = {'age':'{:.0f}','male':'{:.0f}','wbc_max':'{:.1f}','hematocrit_min':'{:.1f}','platelets_min':'{:.0f}','bun_max':'{:.0f}','creatinine_max':'{:.2f}','glucose_max':'{:.0f}','calcium_min':'{:.1f}','sodium_min':'{:.0f}','potassium_max':'{:.1f}','bicarbonate_min':'{:.0f}','aniongap_max':'{:.0f}','lactate_max':'{:.1f}','ast_max':'{:.0f}','alt_max':'{:.0f}','bilirubin_max':'{:.1f}','albumin_min':'{:.1f}','ldh_max':'{:.0f}','inr_max':'{:.2f}','lipase_max':'{:.0f}','outcome':'{:.0f}'}


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(SEED)
    rng_ord = np.random.default_rng(SEED + 7919)
    z = lambda: rng.standard_normal(n)

    # ---------------- latent structure ----------------
    alc = rng.random(n) < 0.60
    age = np.where(alc, rng.normal(55, 10, n), rng.normal(62, 11, n))
    age = np.clip(np.round(age), 18, 95)
    male = (rng.random(n) < np.where(alc, 0.72, 0.55)).astype(int)
    # presentation: 0 GI bleed, 1 hepatic encephalopathy, 2 sepsis/SBP, 3 AKI/HRS, 4 alcoholic hepatitis, 5 other (resp etc.)
    pres = rng.choice(6, size=n, p=[0.28, 0.22, 0.20, 0.10, 0.08, 0.12])
    idx = (~alc) & (pres == 4)
    if idx.sum() > 0:
        pres[idx] = rng.choice([1, 5], size=int(idx.sum()))
    bleed = (pres == 0).astype(float)
    he = (pres == 1).astype(float)
    sepsis = (pres == 2).astype(float)
    aki = (pres == 3).astype(float)
    ah = (pres == 4).astype(float)
    infection = np.maximum(sepsis, (rng.random(n) < 0.20).astype(float))
    L = z() + 0.8 * ah + 0.3 * sepsis + 0.5 * aki + 0.3 * he - 0.2 * bleed
    S = 0.8 * z() + 1.0 * sepsis + 0.6 * bleed + 0.3 * L + 0.3 * infection * (1 - sepsis)
    R = 0.8 * z() + 0.4 * L + 1.5 * aki + 0.4 * S + 0.3 * infection
    F = z()
    diab = rng.random(n) < np.where(alc, 0.25, 0.50)
    ischemic = (S > 1.6) & (rng.random(n) < 0.30)

    # ---------------- labs ----------------
    bili = np.exp(np.log(2.5) + 0.9 * L + 0.6 * ah + 0.6 * z())
    bili = np.clip(bili, 0.2, 60)
    inr = 1.0 + np.exp(np.log(0.5) + 0.5 * L + 0.2 * ah + 0.4 * z())
    inr = np.clip(inr, 0.9, 10)
    alb = np.clip(2.9 - 0.3 * L - 0.1 * infection + 0.45 * z(), 1.0, 4.8)
    cr = np.exp(0.55 * R - 0.15 * (1 - male) + 0.35 * z())
    cr = np.clip(cr, 0.2, 12)
    bun = np.exp(np.log(22) + 0.7 * np.log(cr) + 0.5 * bleed + 0.35 * z())
    bun = np.clip(bun, 2, 250)
    na = np.clip(135 - 2.5 * L - 1.0 * R + 4.5 * z(), 105, 165)
    k = np.clip(4.0 + 0.35 * R + 0.5 * z(), 2.2, 8.0)
    lac = np.exp(np.log(2.0) + 0.45 * S + 0.15 * L + 0.45 * z())
    lac = np.clip(lac, 0.4, 25)
    hco3 = 23 - 1.2 * np.maximum(lac - 1.5, 0) - 1.2 * np.maximum(R, 0) + 3.0 * z()
    hco3 = np.clip(hco3, 5, 40)
    ag = 13 + 0.9 * np.maximum(lac - 1.5, 0) + 0.8 * np.maximum(R, 0) + 2.5 * z()
    ag = np.clip(ag, 3, 40)
    ca = np.clip(8.0 + 0.6 * (alb - 2.9) - 0.15 * R + 0.5 * z(), 5.0, 11.5)
    glu = np.exp(np.log(130) + 0.12 * S + 0.3 * diab - 0.05 * L + 0.3 * z())
    glu = np.clip(glu, 30, 900)
    wbc = np.exp(np.log(7.0) + 0.5 * infection + 0.6 * ah + 0.15 * S + 0.1 * bleed + 0.4 * z())
    wbc = np.clip(wbc, 0.5, 80)
    hct = np.clip(30 - 6 * bleed - 1.0 * L + 4.5 * z(), 12, 55)
    plt = np.exp(np.log(85) - 0.2 * L - 0.15 * bleed - 0.15 * infection + 0.5 * z())
    plt = np.clip(plt, 5, 600)
    ast = np.exp(np.log(70) + 0.3 * L + 0.5 * ah + 0.2 * S + 0.6 * z())
    ratio = np.exp(np.where(alc, np.log(2.0), np.log(1.2)) + 0.3 * z())
    alt = ast / ratio
    isc_a = rng.normal(2.0, 0.6, n)
    isc_b = rng.normal(1.8, 0.6, n)
    ast = np.where(ischemic, ast * np.exp(isc_a), ast)
    alt = np.where(ischemic, alt * np.exp(isc_b), alt)
    ast = np.clip(ast, 8, 20000)
    alt = np.clip(alt, 4, 15000)
    ldh = np.exp(np.log(260) + 0.15 * L + 0.25 * S + 0.3 * z())
    ldh = np.where(ischemic, ldh * np.exp(rng.normal(1.1, 0.4, n)), ldh)
    ldh = np.clip(ldh, 80, 15000)
    panc = rng.random(n) < np.where(alc, 0.05, 0.02)
    lip = np.exp(np.log(40) + 0.3 * alc + 0.4 * np.maximum(R, 0) + 0.8 * z())
    lip = np.where(panc, lip * np.exp(rng.normal(2.0, 0.7, n)), lip)
    lip = np.clip(lip, 3, 8000)

    # ---------------- outcome ----------------
    meld = 3.78 * np.log(np.maximum(bili, 1)) + 11.2 * np.log(np.maximum(inr, 1)) + 9.57 * np.log(np.clip(cr, 1, 4)) + 6.43
    lp = (0.09 * (meld - 20) + 0.5 * np.log(lac / 2.0) + 0.04 * np.maximum(135 - na, 0)
          + 0.35 * S + 0.5 * infection + 0.025 * (age - 58) + 0.2 * F
          + 0.3 * (alb < 2.3) + 0.3 * ischemic + 0.3 * ah - 0.4 * bleed
          + 0.02 * np.maximum(bun - 40, 0) / 2.0 + 0.2 * (plt < 50))
    target = 0.27
    lo, hi = -15.0, 15.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sig(lp + mid).mean() > target:
            hi = mid
        else:
            lo = mid
    p = sig(lp + 0.5 * (lo + hi))
    outcome = (rng.random(n) < p).astype(int)

    # ---------------- test ordering (separate stream) ----------------
    zo = rng_ord.standard_normal(n)  # patient-level ordering intensity
    u = lambda: rng_ord.random(n)
    sick = 0.5 * S + 0.3 * L
    bmp = u() < sig(4.2 + 0.3 * zo)
    cbc = u() < sig(4.2 + 0.3 * zo)
    hct_gas = u() < 0.30
    calcium_m = bmp & (u() < sig(2.6 + 0.3 * zo + 0.2 * sick))
    hep = u() < sig(1.6 + 0.5 * zo + 0.3 * sick + 0.8 * ah)
    alb_m = np.where(hep, u() < sig(1.4 + 0.4 * zo + 0.2 * sick), u() < 0.20)
    inr_m = u() < sig(1.5 + 0.5 * zo + 0.8 * bleed + 0.3 * sick + 0.4 * hep)
    lac_m = u() < sig(-0.1 + 0.4 * zo + 0.9 * S + 0.8 * sepsis + 0.4 * bleed)
    ldh_m = hep & (u() < sig(-0.9 + 0.4 * zo + 0.4 * S + 0.8 * ischemic))
    lip_m = u() < sig(-1.3 + 0.4 * zo + 0.4 * alc + 0.3 * ah + 0.3 * sepsis)

    M = {
        'wbc_max': cbc, 'hematocrit_min': cbc | hct_gas, 'platelets_min': cbc,
        'bun_max': bmp, 'creatinine_max': bmp, 'glucose_max': bmp, 'calcium_min': calcium_m,
        'sodium_min': bmp, 'potassium_max': bmp, 'bicarbonate_min': bmp, 'aniongap_max': bmp,
        'lactate_max': lac_m, 'ast_max': hep, 'alt_max': hep, 'bilirubin_max': hep,
        'albumin_min': alb_m, 'ldh_max': ldh_m, 'inr_max': inr_m, 'lipase_max': lip_m,
    }
    V = {
        'age': age, 'male': male, 'wbc_max': wbc, 'hematocrit_min': hct, 'platelets_min': plt,
        'bun_max': bun, 'creatinine_max': cr, 'glucose_max': glu, 'calcium_min': ca,
        'sodium_min': na, 'potassium_max': k, 'bicarbonate_min': hco3, 'aniongap_max': ag,
        'lactate_max': lac, 'ast_max': ast, 'alt_max': alt, 'bilirubin_max': bili,
        'albumin_min': alb, 'ldh_max': ldh, 'inr_max': inr, 'lipase_max': lip, 'outcome': outcome,
    }

    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            row = []
            for c in COLS:
                if c in M and not bool(M[c][i]):
                    row.append('')
                else:
                    row.append(FMT[c].format(float(V[c][i])))
            w.writerow(row)


if __name__ == '__main__':
    main()
