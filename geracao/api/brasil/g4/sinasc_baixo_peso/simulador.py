#!/usr/bin/env python3
# Knowledge-only synthetic SINASC-like cohort simulator (Sao Paulo live births 2019-2023)
# Outcome: low birth weight (<2500 g). Python 3.11, standard library + numpy only.
import sys
import csv
import math
import numpy as np

SEED = 20190101
REC_SEED = 77777

HEADER = ['idade_mae', 'estado_civil', 'escolaridade', 'raca', 'qtdfilvivo', 'qtdfilmort',
          'qtdgestant', 'qtdpartnor', 'qtdpartces', 'gravidez_multipla', 'consultas_prenatal',
          'mes_inicio_prenatal', 'outcome']

# approximate median birth weight (g) by completed gestational week, singletons
MED = {22: 500, 23: 580, 24: 660, 25: 760, 26: 880, 27: 1000, 28: 1130, 29: 1290, 30: 1460,
       31: 1650, 32: 1850, 33: 2060, 34: 2280, 35: 2500, 36: 2720, 37: 2950, 38: 3150,
       39: 3290, 40: 3400, 41: 3480, 42: 3530}


def sig(x):
    if x < -40:
        return 0.0
    if x > 40:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def cat(rng, w):
    s = float(sum(w))
    u = rng.random() * s
    acc = 0.0
    for i, wi in enumerate(w):
        acc += wi
        if u < acc:
            return i
    return len(w) - 1


def sched_visits(ws, g):
    # Brazilian schedule: monthly to 28 wk, fortnightly 28-36, weekly after 36
    v = 1.0
    if ws < 28.0:
        v += (min(g, 28.0) - ws) / 4.0
    lo = max(ws, 28.0)
    hi = min(g, 36.0)
    if hi > lo:
        v += (hi - lo) / 2.0
    lo = max(ws, 36.0)
    if g > lo:
        v += (g - lo)
    return max(v, 1.0)


def simulate_one(rng, rrec):
    # ---------------- latent context ----------------
    year = 2019 + cat(rng, [0.21, 0.20, 0.195, 0.195, 0.20])
    t = year - 2019
    region = cat(rng, [0.27, 0.22, 0.51])  # 0 capital, 1 rest of metro area, 2 interior/coast
    if region == 0:
        rw = [0.48 - 0.01 * t, 0.11, 0.015, 0.39 + 0.01 * t, 0.002]
    elif region == 1:
        rw = [0.45 - 0.01 * t, 0.10, 0.006, 0.44 + 0.01 * t, 0.002]
    else:
        rw = [0.56 - 0.01 * t, 0.07, 0.006, 0.36 + 0.01 * t, 0.002]
    race = cat(rng, rw) + 1  # 1 white 2 black 3 amarela 4 parda 5 indigenous
    race_shift = {1: 0.25, 2: -0.30, 3: 0.50, 4: -0.25, 5: -0.60}[race]
    ses = rng.normal(race_shift + (0.10 if region == 0 else 0.0), 1.0)
    private = rng.random() < sig(-1.0 + 1.3 * ses + 0.3 * (region == 0))

    # ---------------- mother age ----------------
    p_teen = sig(-2.3 - 0.8 * ses)
    if rng.random() < p_teen:
        age = 13 + cat(rng, [0.02, 0.04, 0.09, 0.14, 0.19, 0.24, 0.28])
    else:
        mean_g = max(9.5 + 1.8 * ses, 2.5)
        age = int(round(20.0 + rng.gamma(2.5, mean_g / 2.5)))
    if rng.random() < 0.003:
        age = 11 + cat(rng, [0.1, 0.3, 0.6])
    age = min(max(age, 11), 52)

    # ---------------- marital status ----------------
    w_single = math.exp(0.35 - 0.45 * ses - 0.06 * (age - 28))
    w_married = math.exp(-0.10 + 0.55 * ses + 0.05 * (age - 28)) * (0.3 if age < 18 else 1.0)
    w_widow = 0.004 * math.exp(0.05 * (age - 28))
    w_div = 0.025 * math.exp(0.06 * (age - 28))
    w_union = 1.0
    estado_civil = [1, 2, 3, 4, 5][cat(rng, [w_single, w_married, w_widow, w_div, w_union])]

    # ---------------- schooling ----------------
    el = (ses + rng.normal(0.0, 0.5)) / 1.12
    cuts = [-2.75, -2.0, -0.98, 0.62, 0.89]
    esc = 0
    for c in cuts:
        if el > c:
            esc += 1
    if age < 15:
        esc = min(esc, 2)
    elif age < 18:
        esc = min(esc, 3)
    elif age < 21:
        esc = min(esc, 4)
    elif age < 23 and esc == 5 and rng.random() < 0.6:
        esc = 4

    # ---------------- obstetric history ----------------
    lam = max(age - 15, 0) * 0.075 * math.exp(-0.30 * ses)
    if lam > 0:
        D = int(rng.poisson(rng.gamma(2.0, lam / 2.0)))
    else:
        D = 0
    D = min(D, 14)
    p_ces_first = sig(-0.3 + 1.4 * private + 0.25 * ses)
    nces = 0
    nvag = 0
    prev_ces = False
    for k in range(D):
        if prev_ces:
            pc = 0.88
        elif k == 0:
            pc = p_ces_first
        else:
            pc = p_ces_first * 0.6
        if rng.random() < pc:
            nces += 1
            prev_ces = True
        else:
            nvag += 1
    lam_l = 0.013 * max(age - 14, 0) * math.exp(-0.05 * ses) * (1.0 + 0.08 * D)
    abortions = min(int(rng.poisson(lam_l)), 10)
    still = int(rng.binomial(D, 0.012 + (0.006 if ses < -1.0 else 0.0))) if D > 0 else 0
    extra = 1 if (D > 0 and rng.random() < 0.012) else 0
    filvivo = max(D - still + extra, 0)
    filmort = abortions + still
    gest = D + abortions
    nullip = (D == 0)

    # ---------------- multiple pregnancy ----------------
    p_mult = 0.016 * (1.5 if age >= 35 else 1.0) * (1.35 if private else 1.0) * (1.1 if D >= 2 else 1.0)
    mult = 1 if rng.random() < p_mult else 0

    # ---------------- comorbid latent states ----------------
    H = rng.random() < sig(-2.6 + 0.05 * (age - 28) + 0.3 * (age >= 35) + 0.4 * nullip
                           + 0.3 * mult - 0.1 * ses + 0.25 * (race == 2))
    S = rng.random() < sig(-2.7 - 0.6 * ses + 0.4 * (age < 20) + 0.3 * (estado_civil == 1))
    frail = rng.normal(0.0, 1.0)
    ooh = rng.random() < sig(-5.5 - 0.5 * ses + 0.3 * (D >= 3))  # out-of-hospital birth

    # ---------------- gestational age (latent, not recorded) ----------------
    lp = (-2.45 + 2.95 * mult + 0.7 * H + 0.45 * S + 0.3 * (abortions + still > 0)
          + 0.1 * min(abortions + still, 4) + 0.35 * (age < 18) + 0.1 * (18 <= age < 20)
          + 0.15 * (35 <= age < 40) + 0.35 * (age >= 40) - 0.12 * ses + 0.2 * (race == 2)
          + 0.15 * nullip + 0.1 * private + 0.25 * frail)
    if rng.random() < sig(lp):
        if mult:
            band = cat(rng, [0.08, 0.15, 0.25, 0.52])
        else:
            band = cat(rng, [0.08, 0.12, 0.15, 0.65])
        if band == 0:
            ga = 22 + cat(rng, [0.06, 0.10, 0.15, 0.19, 0.23, 0.27])
        elif band == 1:
            ga = 28 + cat(rng, [0.20, 0.23, 0.26, 0.31])
        elif band == 2:
            ga = 32 + cat(rng, [0.45, 0.55])
        else:
            ga = 34 + cat(rng, [0.25, 0.32, 0.43])
    else:
        if mult:
            ga = 37 + cat(rng, [0.60, 0.35, 0.05])
        elif private:
            ga = 37 + cat(rng, [0.17, 0.38, 0.31, 0.10, 0.04])
        else:
            ga = 37 + cat(rng, [0.14, 0.25, 0.31, 0.21, 0.08, 0.01])

    # ---------------- birth weight and outcome ----------------
    mu = (-0.45 * H - 0.40 * S - 0.15 * nullip - 0.12 * (age < 18) - 0.10 * (race == 2)
          - 0.15 * (race == 3) + 0.08 * max(min(ses, 2.0), -2.0) - 0.12 * (age >= 40)
          + 0.05 * min(D, 3) - 0.10 * (abortions + still > 1))
    if mult:
        if ga < 32:
            mu -= 0.25
        elif ga < 36:
            mu -= 0.6
        else:
            mu -= 1.0
    mu += rng.normal(0.0, 0.3)  # unmeasured growth restriction / maternal size
    mu += 0.12 if rng.random() < 0.51 else -0.12  # baby sex, not recorded
    z = rng.normal(mu, 1.0)
    sd = 0.14 if ga < 37 else 0.125
    bw = MED[ga] * math.exp(sd * z)
    outcome = 1 if bw < 2500.0 else 0

    # ---------------- antenatal care ----------------
    none = rng.random() < sig(-5.0 - 0.7 * ses + 1.3 * S + 0.5 * (age < 18) + 1.5 * ooh + 0.3 * (D >= 3))
    late = rng.random() < sig(-1.7 - 0.55 * ses - 0.5 * private + 0.6 * (age < 18)
                              + 0.3 * (18 <= age < 20) + 0.8 * S + 0.25 * (D >= 3) - 0.2 * H)
    if none:
        consultas = 0
        mes = None
    else:
        if late:
            mes = 4 + cat(rng, [0.40, 0.25, 0.17, 0.10, 0.06, 0.02])
        else:
            mes = 1 + cat(rng, [0.18, 0.47, 0.35])
        ga_month = max(1, min(9, int(math.ceil(ga / 4.33))))
        if mes > ga_month:
            mes = ga_month
        ws = (mes - 1) * 4.33 + rng.random() * 4.33
        ws = min(ws, ga - 0.5)
        adh = math.exp(rng.normal(-0.22 + 0.12 * ses + 0.12 * private - 0.25 * S + 0.12 * H
                                  + 0.10 * mult - 0.10 * (D >= 3), 0.3))
        consultas = int(rng.poisson(sched_visits(ws, float(ga)) * adh))
        consultas = min(max(consultas, 1), 30)

    # ---------------- recording model (separate stream) ----------------
    lowfac = rrec.random() < sig(-2.0 + 0.4 * (region == 1) + 0.2 * (region == 0) - 0.8 * private - 0.2 * ses)
    fq = (1.0 + 2.5 * lowfac + 3.0 * ooh) * (1.15 if year in (2020, 2021) else 1.0)

    rec = {}
    rec['idade_mae'] = None if rrec.random() < 0.0005 * fq else age
    rec['estado_civil'] = None if rrec.random() < 0.008 * fq * (1.3 if age < 18 else 1.0) else estado_civil
    rec['escolaridade'] = None if rrec.random() < 0.012 * fq * math.exp(-0.3 * ses) else esc
    rec['raca'] = None if rrec.random() < (0.03 - 0.0035 * t) * fq else race
    rec['gravidez_multipla'] = None if rrec.random() < 0.002 * fq else mult

    gest_rec = gest + (1 if rrec.random() < 0.03 else 0)  # current pregnancy counted by mistake
    obst = {'qtdfilvivo': filvivo, 'qtdfilmort': filmort, 'qtdgestant': gest_rec,
            'qtdpartnor': nvag, 'qtdpartces': nces}
    base_zero = {'qtdfilvivo': 0.035, 'qtdfilmort': 0.07, 'qtdgestant': 0.035,
                 'qtdpartnor': 0.05, 'qtdpartces': 0.05}
    base_pos = {'qtdfilvivo': 0.008, 'qtdfilmort': 0.015, 'qtdgestant': 0.008,
                'qtdpartnor': 0.010, 'qtdpartces': 0.010}
    block = rrec.random() < 0.015 * fq
    for k in ['qtdfilvivo', 'qtdfilmort', 'qtdgestant', 'qtdpartnor', 'qtdpartces']:
        if block:
            miss = rrec.random() < 0.9
        else:
            pz = base_zero[k] if obst[k] == 0 else base_pos[k]
            miss = rrec.random() < min(pz * fq, 0.9)
        rec[k] = None if miss else obst[k]

    emerg = 1.6 if ga < 32 else 1.0
    cons_miss = rrec.random() < 0.012 * fq * emerg * (1.5 if none else 1.0)
    rec['consultas_prenatal'] = None if cons_miss else consultas
    if mes is None:
        rec['mes_inicio_prenatal'] = None
    elif cons_miss:
        rec['mes_inicio_prenatal'] = None if rrec.random() < 0.75 else mes
    else:
        pm = 0.03 * fq * emerg * math.exp(-0.2 * ses) * (1.5 if late else 1.0)
        rec['mes_inicio_prenatal'] = None if rrec.random() < min(pm, 0.9) else mes
    rec['outcome'] = outcome
    return rec


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(SEED)
    rrec = np.random.default_rng(REC_SEED)
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for _ in range(n):
            r = simulate_one(rng, rrec)
            w.writerow(['' if r[c] is None else str(int(r[c])) for c in HEADER])


if __name__ == '__main__':
    main()
