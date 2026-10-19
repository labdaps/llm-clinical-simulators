import sys
import csv
import numpy as np

SEED = 20200301
COLS = ['idade','sexo_masc','raca','escolaridade','regiao','zona_urbana','nosocomial','cardiopati','hematologi','sind_down','hepatica','asma','diabetes','neurologic','pneumopati','imunodepre','renal','obesidade','puerpera','febre','tosse','garganta','dispneia','desc_resp','saturacao','diarreia','vomito','dor_abd','fadiga','perd_olft','perd_pala','outcome']
TARGET_RATE = 0.37


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def bern(rng, p, n):
    p = np.broadcast_to(np.asarray(p, dtype=float), (n,))
    return (rng.random(n) < p).astype(int)


def simulate(n):
    rng = np.random.default_rng(SEED)
    rrec = np.random.default_rng(SEED + 7919)

    # ---------------- latent context: region, period, service, SES ----------------
    reg = rng.choice(5, size=n, p=[0.10, 0.22, 0.50, 0.09, 0.09])
    mw = np.array([
        [0.03, 0.15, 0.30, 0.25, 0.14, 0.08, 0.05],
        [0.03, 0.12, 0.28, 0.27, 0.16, 0.09, 0.05],
        [0.04, 0.12, 0.20, 0.20, 0.18, 0.15, 0.11],
        [0.02, 0.05, 0.08, 0.14, 0.28, 0.26, 0.17],
        [0.01, 0.03, 0.08, 0.18, 0.28, 0.25, 0.17]])
    mw = mw / mw.sum(axis=1, keepdims=True)
    u = rng.random(n)
    month = 3 + (u[:, None] > np.cumsum(mw[reg], axis=1)).sum(axis=1)
    month = np.minimum(month, 9)
    private = bern(rng, np.array([0.15, 0.20, 0.35, 0.30, 0.28])[reg], n)
    ses = rng.normal(0.0, 1.0, n) + np.array([-0.5, -0.5, 0.3, 0.4, 0.1])[reg] + 0.8 * private

    # ---------------- age ----------------
    ped = rng.random(n) < 0.035
    age = np.zeros(n)
    k = int(ped.sum())
    if k > 0:
        grp = rng.choice(4, size=k, p=[0.35, 0.20, 0.20, 0.25])
        lows = np.array([0, 1, 5, 12])
        highs = np.array([0, 4, 11, 17])
        pa = lows[grp] + np.floor(rng.random(k) * (highs[grp] - lows[grp] + 1))
        age[ped] = pa
    m = n - k
    aa = rng.normal(61.0, 16.5, m)
    for _ in range(30):
        bad = (aa < 18) | (aa > 104)
        if not bad.any():
            break
        aa[bad] = rng.normal(61.0, 16.5, int(bad.sum()))
    aa = np.clip(aa, 18, 104)
    age[~ped] = np.floor(aa)
    age = age.astype(int)
    adult = age >= 18
    child = (~adult).astype(float)
    agec = age - 60.0

    male = bern(rng, np.where(adult, 0.565, 0.53), n)
    urban = bern(rng, sig(np.array([1.3, 1.3, 2.8, 2.1, 2.4])[reg] + 0.5 * ses), n)

    # ---------------- race ----------------
    base = np.array([
        [0.18, 0.06, 0.015, 0.70, 0.045],
        [0.25, 0.09, 0.015, 0.64, 0.005],
        [0.55, 0.09, 0.015, 0.345, 0.001],
        [0.80, 0.04, 0.010, 0.145, 0.005],
        [0.38, 0.07, 0.020, 0.52, 0.010]])[reg]
    mult = np.stack([np.exp(0.4 * ses), np.exp(-0.15 * ses), np.ones(n), np.exp(-0.15 * ses), np.exp(-0.5 * ses)], axis=1)
    w = base * mult
    w = w / w.sum(axis=1, keepdims=True)
    u = rng.random(n)
    race = (u[:, None] > np.cumsum(w, axis=1)).sum(axis=1) + 1
    race = np.minimum(race, 5)

    # ---------------- schooling ----------------
    lat = 0.8 * ses - 0.025 * (age - 50) + 0.3 * urban + rng.normal(0.0, 1.0, n)
    thr = np.array([-1.7, -0.4, 0.2, 1.3])
    edu_ad = (lat[:, None] > thr).sum(axis=1)
    edu_ch = np.where(age < 7, -1, np.where(age <= 10, 1, np.where(age <= 14, 2, 3)))
    edu = np.where(adult, edu_ad, edu_ch).astype(int)

    # ---------------- comorbid state ----------------
    C = rng.normal(0.0, 1.0, n)
    obes = bern(rng, sig(-2.5 - 0.02 * (age - 50) + 0.3 * C - 0.25 * male - 1.5 * child), n)
    cardio = bern(rng, sig(-0.9 + 0.055 * agec + 0.6 * C + 0.3 * obes), n)
    diab = bern(rng, sig(-1.0 + 0.025 * agec - 0.0008 * agec ** 2 + 0.8 * obes + 0.4 * C), n)
    renal = bern(rng, sig(-3.1 + 0.03 * agec + 0.5 * C + 0.7 * diab + 0.3 * cardio), n)
    pneumo = bern(rng, sig(-3.0 + 0.04 * agec + 0.4 * C), n)
    asma = bern(rng, sig(-3.1 - 0.01 * (age - 40) + 0.4 * obes + 0.7 * child), n)
    down = bern(rng, sig(-5.2 - 0.03 * np.maximum(age - 25, 0) + 0.8 * child), n)
    neuro = bern(rng, sig(-3.0 + 0.05 * agec + 0.4 * C + 2.0 * down), n)
    imuno = bern(rng, sig(-3.2 + 0.005 * agec + 0.3 * C), n)
    hepat = bern(rng, sig(-4.2 + 0.3 * C), n)
    hemat = bern(rng, sig(-4.3 + 0.2 * C + 0.5 * child), n)
    puerp = bern(rng, np.where((male == 0) & (age >= 14) & (age <= 48), 0.07, 0.0), n)
    noso = bern(rng, sig(-3.4 + 0.4 * C + 0.01 * agec + 0.6 * imuno + 0.5 * renal), n)

    # ---------------- latent severity at admission ----------------
    S = (rng.normal(0.0, 1.0, n) + np.where(adult, 0.012 * agec, -0.6) + 0.25 * C + 0.3 * obes
         + np.array([0.25, 0.25, 0.0, -0.1, 0.05])[reg] - 0.15 * private - 0.1 * ses)

    febre = bern(rng, sig(1.0 + 0.1 * S - 0.01 * agec + 0.3 * child), n)
    tosse = bern(rng, sig(1.2 + 0.1 * S - 0.01 * agec), n)
    garg = bern(rng, sig(-1.2 - 0.02 * (age - 50)), n)
    disp = bern(rng, sig(1.2 + 1.0 * S - 0.8 * child), n)
    desc = bern(rng, sig(-0.2 + 1.1 * S + 0.5 * disp), n)
    sat = bern(rng, sig(0.1 + 1.2 * S + 0.4 * disp), n)
    diar = bern(rng, sig(-1.7 - 0.01 * (age - 50)), n)
    vomi = bern(rng, sig(-2.3 + 0.8 * child), n)
    dabd = bern(rng, sig(-2.3 + 0.4 * child), n)
    fadi = bern(rng, sig(-0.6 + 0.1 * S), n)
    olf = bern(rng, sig(-1.9 - 0.025 * (age - 55) - 0.3 * S), n)
    pal = bern(rng, np.where(olf == 1, sig(2.0), sig(-3.0 - 0.01 * (age - 55))), n)

    # ---------------- outcome ----------------
    f_age = np.where(adult, 0.055 * agec, np.where(age < 1, -1.9, -2.8))
    race_eff = np.array([0.0, 0.15, 0.0, 0.15, 0.3])[race - 1]
    edu_eff = np.where(adult, -0.08 * np.maximum(edu, 0), 0.0)
    lp = (f_age + 0.9 * S + 0.7 * sat + 0.5 * desc + 0.2 * disp
          + 0.15 * cardio + 0.25 * diab + 0.6 * renal + 0.55 * neuro + 0.35 * pneumo
          + 0.55 * imuno + 0.6 * hepat + 0.35 * hemat + 0.35 * obes + 1.0 * down
          - 0.05 * asma + 0.2 * puerp + 0.6 * noso
          + np.array([0.45, 0.5, 0.1, 0.0, 0.15])[reg] - 0.5 * private - 0.15 * ses
          + race_eff + edu_eff + 0.15 * (1 - urban) + 0.15 * male
          - 0.1 * febre - 0.1 * tosse - 0.2 * garg - 0.15 * diar - 0.25 * olf - 0.15 * pal - 0.05 * fadi)
    lo, hi = -15.0, 15.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.mean(sig(lp + mid)) > TARGET_RATE:
            hi = mid
        else:
            lo = mid
    b0 = 0.5 * (lo + hi)
    y = bern(rng, sig(lp + b0), n)

    # ---------------- recording model (separate stream) ----------------
    q = (rrec.normal(0.0, 1.0, n) + np.array([-0.4, -0.2, 0.2, 0.4, 0.1])[reg]
         + np.select([month == 3, month == 4, month == 5], [-0.5, -0.3, -0.1], 0.0)
         - 0.1 * private - 0.1 * S)

    def miss(p):
        return rrec.random(n) < p

    out = {}
    out['idade'] = age
    out['sexo_masc'] = male
    out['regiao'] = reg + 1
    out['outcome'] = y
    out['raca'] = np.where(miss(sig(-1.1 - 0.6 * q + 0.5 * private)), -1, race)
    pe = np.where(adult, sig(0.5 - 0.7 * q + 0.5 * private), 0.85)
    out['escolaridade'] = np.where(miss(pe) | (edu < 0), -1, edu)
    out['zona_urbana'] = np.where(miss(sig(-2.2 - 0.5 * q)), -1, urban)
    out['nosocomial'] = np.where(miss(sig(-1.0 - 0.6 * q)), -1, noso)

    blk_unk = miss(sig(-2.6 - 0.4 * q))
    expl = rrec.random(n) < sig(-0.3 + 0.6 * q)

    def rec_item(v, pdet):
        det = rrec.random(n) < pdet
        r0 = rrec.random(n) < 0.5
        stray0 = rrec.random(n) < 0.15
        o = np.full(n, -1)
        o = np.where((v == 1) & det, 1, o)
        o = np.where((v == 1) & (~det) & expl & r0, 0, o)
        o = np.where((v == 0) & expl, 0, o)
        o = np.where((v == 0) & (~expl) & stray0, 0, o)
        o = np.where(blk_unk, -1, o)
        return o

    out['cardiopati'] = rec_item(cardio, 0.92)
    out['hematologi'] = rec_item(hemat, 0.85)
    out['sind_down'] = rec_item(down, 0.95)
    out['hepatica'] = rec_item(hepat, 0.85)
    out['asma'] = rec_item(asma, 0.90)
    out['diabetes'] = rec_item(diab, 0.93)
    out['neurologic'] = rec_item(neuro, 0.88)
    out['pneumopati'] = rec_item(pneumo, 0.85)
    out['imunodepre'] = rec_item(imuno, 0.85)
    out['renal'] = rec_item(renal, 0.88)
    out['obesidade'] = rec_item(obes, 0.70)
    pu = rec_item(puerp, 0.90)
    na = (male == 1) | (age < 12)
    pu_na = np.where(expl & (rrec.random(n) < 0.4) & (~blk_unk), 0, -1)
    out['puerpera'] = np.where(na, pu_na, pu)

    sblk = miss(sig(-3.0 - 0.4 * q))
    sexpl = rrec.random(n) < sig(0.9 + 0.6 * q)
    p_av = np.select([month == 3, month == 4], [0.05, 0.45], 1.0)
    avail = rrec.random(n) < p_av
    nexpl = sexpl & (rrec.random(n) < 0.8)

    def rec_sym(v, ex, extra, newf):
        det = rrec.random(n) < 0.96
        z_ex = rrec.random(n) < 0.97
        z_st = rrec.random(n) < 0.15
        xm = rrec.random(n) < extra
        o = np.full(n, -1)
        o = np.where((v == 1) & det, 1, o)
        o = np.where((v == 0) & ex & z_ex, 0, o)
        o = np.where((v == 0) & (~ex) & z_st, 0, o)
        o = np.where(xm | sblk, -1, o)
        if newf:
            o = np.where(avail, o, -1)
        return o

    out['febre'] = rec_sym(febre, sexpl, 0.02, False)
    out['tosse'] = rec_sym(tosse, sexpl, 0.02, False)
    out['garganta'] = rec_sym(garg, sexpl, 0.04, False)
    out['dispneia'] = rec_sym(disp, sexpl, 0.02, False)
    out['desc_resp'] = rec_sym(desc, sexpl, 0.06, False)
    out['saturacao'] = rec_sym(sat, sexpl, 0.07, False)
    out['diarreia'] = rec_sym(diar, sexpl, 0.04, False)
    out['vomito'] = rec_sym(vomi, sexpl, 0.04, False)
    out['dor_abd'] = rec_sym(dabd, nexpl, 0.08, True)
    out['fadiga'] = rec_sym(fadi, nexpl, 0.08, True)
    out['perd_olft'] = rec_sym(olf, nexpl, 0.08, True)
    out['perd_pala'] = rec_sym(pal, nexpl, 0.08, True)
    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    path = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    out = simulate(n)
    data = np.column_stack([np.asarray(out[c]).astype(int) for c in COLS])
    with open(path, 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(COLS)
        for row in data:
            wr.writerow(['' if v < 0 else str(int(v)) for v in row])


if __name__ == '__main__':
    main()
