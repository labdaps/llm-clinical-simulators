import sys
import csv
import math
import numpy as np

SEED = 20240611
TARGET_RATE = 0.14

COLS = ['idade', 'sexo_masc', 'raca', 'escolaridade', 'regiao', 'institucionalizado',
        'raiox_suspeito', 'baciloscopia_positiva', 'trm_detectavel', 'hiv_positivo', 'aids',
        'alcool', 'diabetes', 'doenca_mental', 'drogas_ilicitas', 'tabagismo',
        'beneficio_governo', 'outcome']

REGS = [1, 2, 3, 4, 5]
REG_P = [0.12, 0.27, 0.45, 0.11, 0.05]
YEARS = list(range(2015, 2023))
_yw = np.array([1.0, 1.0, 1.03, 1.06, 1.07, 0.90, 0.95, 1.05])
YW = list(_yw / _yw.sum())
RACE_P = {
    1: [0.13, 0.08, 0.01, 0.75, 0.03],
    2: [0.15, 0.13, 0.01, 0.70, 0.01],
    3: [0.38, 0.16, 0.005, 0.45, 0.005],
    4: [0.68, 0.10, 0.005, 0.20, 0.015],
    5: [0.25, 0.10, 0.01, 0.60, 0.04],
}
METRO_P = {1: 0.45, 2: 0.40, 3: 0.65, 4: 0.45, 5: 0.45}
QREG = {1: -0.3, 2: -0.2, 3: 0.2, 4: 0.35, 5: 0.0}
VREG = {1: 0.3, 2: 0.35, 3: -0.1, 4: -0.3, 5: 0.0}
HIVREG = {1: 0.2, 2: -0.1, 3: 0.1, 4: 0.7, 5: 0.0}
OUTREG = {1: 0.2, 2: -0.1, 3: 0.15, 4: 0.1, 5: 0.0}
TRM_YEAR = {2015: 0.12, 2016: 0.22, 2017: 0.30, 2018: 0.36, 2019: 0.42,
            2020: 0.46, 2021: 0.50, 2022: 0.55}


def lg(x):
    if x > 35:
        return 1.0
    if x < -35:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def bern(rng, p):
    return 1 if rng.random() < p else 0


def clip(x, a, b):
    return max(a, min(b, x))


def sample_true(rng):
    t = {}
    reg = int(rng.choice(REGS, p=REG_P))
    year = int(rng.choice(YEARS, p=YW))
    metro = bern(rng, METRO_P[reg])
    serv = int(rng.choice([0, 1, 2], p=[0.65, 0.20, 0.15]))  # 0 primary care, 1 outpatient reference, 2 hospital
    hosp = 1 if serv == 2 else 0
    Q = QREG[reg] + 0.1 * metro + 0.04 * (year - 2018) + rng.normal(0.0, 0.8)
    male = bern(rng, 0.67)
    scale = 11.5 if male else 12.5
    age = int(min(95.0, 18.0 + rng.gamma(2.3, scale)))
    race = int(rng.choice(REGS, p=RACE_P[reg]))
    vuln = VREG[reg] + (0.35 if race in (2, 4, 5) else 0.0) + (0.3 if race == 5 else 0.0) \
        - 0.15 * metro + rng.normal(0.0, 0.9)
    edu_lat = 4.3 - 1.1 * vuln - 0.05 * (age - 40) + (-1.0 if race == 5 else 0.0) + rng.normal(0.0, 1.6)
    edu = int(clip(round(edu_lat), 0, 8))
    S = rng.normal(0.0, 1.0) + 0.5 * male + 0.35 * vuln - 0.015 * (age - 40)
    alc = bern(rng, lg(-2.4 + 1.1 * S + 0.3 * male))
    drugs = bern(rng, lg(-3.4 + 1.3 * S - 0.04 * max(age - 30, 0) + 0.3 * metro))
    smoke = bern(rng, lg(-1.5 + 0.8 * S + 0.2 * male + 0.01 * (age - 40)))
    mental = bern(rng, lg(-3.6 + 0.5 * S + 0.6 * drugs))
    diab = bern(rng, lg(-4.3 + 0.06 * min(age - 18, 50) + 0.25 * (1 - male) + (0.2 if reg == 2 else 0.0)))
    hiv = bern(rng, lg(-3.1 + 0.3 * male + 0.9 * drugs + 0.2 * S - 0.0015 * (age - 40) ** 2
                       + HIVREG[reg] + 0.9 * hosp + 0.2 * metro + 0.25 * vuln))
    aids = 1 if (hiv == 1 and rng.random() < 0.6) else 0
    instit = bern(rng, lg(-5.2 + 2.0 * mental + 0.04 * max(age - 50, 0) + 0.5 * hosp + 0.3 * vuln))
    benef = bern(rng, lg(-2.7 + 0.8 * vuln + (0.3 if reg in (1, 2) else 0.0)
                         - 0.03 * max(age - 50, 0) + 0.3 * (1 - male)))
    sev = rng.normal(0.0, 1.0) + 0.5 * hosp + 0.3 * vuln + 0.3 * alc
    L = 0.4 + 0.7 * sev + rng.normal(0.0, 0.7) - 0.5 * aids - 0.2 * (hiv - aids) + 0.15 * smoke
    smear_true = 1 if (L + rng.normal(0.0, 0.5) > -0.2) else 0
    trm_true = 1 if (L + rng.normal(0.0, 0.5) > -1.5) else 0
    p_trm = clip(TRM_YEAR[year] * (1.3 if metro else 0.65) + 0.1 * hosp, 0.02, 0.9)
    trm_done = bern(rng, p_trm)
    p_smear = (0.62 if trm_done else 0.88) + 0.04 * Q
    smear_done = bern(rng, clip(p_smear, 0.3, 0.97))
    bact = 1 if ((smear_done and smear_true) or (trm_done and trm_true)) else 0
    p_rx = 0.70 + 0.2 * hosp + 0.05 * Q + (0.15 if bact == 0 else 0.0)
    rx_done = bern(rng, clip(p_rx, 0.3, 0.98))
    rx = bern(rng, lg(2.2 + 0.8 * sev + (1.0 if bact == 0 else 0.0)))
    hiv_tested = bern(rng, lg(1.2 + 0.18 * (year - 2015) + 0.4 * Q + 0.8 * hosp - 0.02 * max(age - 60, 0)))
    E = rng.normal(0.0, 1.0)
    lp = (0.35 * male - 0.022 * (age - 40) - 0.08 * (edu - 4) + 0.45 * alc + 0.85 * drugs
          + 0.3 * smoke + 0.55 * hiv + 0.25 * aids + 0.3 * mental - 0.15 * diab - 0.2 * benef
          + 0.1 * instit + 0.3 * vuln - 0.25 * Q + OUTREG[reg] + 0.2 * metro
          + (0.15 if year in (2020, 2021) else 0.0) + (0.12 if race == 2 else 0.0) + 0.7 * E)
    t.update(dict(regiao=reg, year=year, metro=metro, serv=serv, Q=Q, sexo_masc=male, idade=age,
                  raca=race, escolaridade=edu, alcool=alc, drogas=drugs, tabagismo=smoke,
                  doenca_mental=mental, diabetes=diab, hiv=hiv, aids=aids, instit=instit,
                  benef=benef, smear=smear_true, smear_done=smear_done, trm=trm_true,
                  trm_done=trm_done, rx=rx, rx_done=rx_done, hiv_tested=hiv_tested, lp=lp))
    return t


def record(rrec, t):
    o = {}
    yt = (t['year'] - 2015) / 7.0
    F = t['Q'] + rrec.normal(0.0, 0.7)
    ab = t['outcome']
    hosp = 1 if t['serv'] == 2 else 0
    o['idade'] = t['idade']
    o['sexo_masc'] = t['sexo_masc']
    o['regiao'] = t['regiao']
    o['raca'] = None if rrec.random() < lg(-2.7 - 0.5 * F - 0.4 * yt) else t['raca']
    esc_miss = rrec.random() < lg(-1.3 - 0.6 * F + 0.5 * hosp + 0.015 * (t['idade'] - 40) - 0.3 * yt + 0.15 * ab)
    em = 1 if esc_miss else 0
    o['escolaridade'] = None if esc_miss else t['escolaridade']
    o['institucionalizado'] = None if rrec.random() < lg(-1.9 - 0.6 * F + 0.6 * em) else t['instit']
    o['beneficio_governo'] = None if rrec.random() < lg(-1.0 - 0.6 * F - 0.5 * yt + 0.5 * em) else t['benef']
    o['raiox_suspeito'] = t['rx'] if (t['rx_done'] == 1 and rrec.random() >= 0.02) else None
    o['baciloscopia_positiva'] = t['smear'] if (t['smear_done'] == 1 and rrec.random() >= 0.01) else None
    o['trm_detectavel'] = t['trm'] if (t['trm_done'] == 1 and rrec.random() >= 0.03) else None
    if t['hiv_tested'] == 1 and rrec.random() >= lg(-3.0 - 0.4 * F + 0.9 * ab):
        o['hiv_positivo'] = t['hiv']
    else:
        o['hiv_positivo'] = None
    block = rrec.random() < lg(-2.6 - 0.6 * F + 0.3 * hosp)
    aids_base = -3.5 if o['hiv_positivo'] == 1 else -2.9
    fields = [('aids', 'aids', aids_base), ('alcool', 'alcool', -3.2), ('diabetes', 'diabetes', -3.3),
              ('doenca_mental', 'doenca_mental', -3.0), ('drogas_ilicitas', 'drogas', -2.6 - 0.4 * yt),
              ('tabagismo', 'tabagismo', -2.6 - 0.4 * yt)]
    for name, key, base in fields:
        if block or rrec.random() < lg(base - 0.4 * F):
            o[name] = None
        else:
            o[name] = t[key]
    o['outcome'] = ab
    return o


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(SEED)
    rrec = np.random.default_rng(SEED + 7919)
    rows = [sample_true(rng) for _ in range(n)]
    lps = np.array([r['lp'] for r in rows], dtype=float)
    lo, hi = -12.0, 6.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        m = float(np.mean(1.0 / (1.0 + np.exp(-(mid + lps))))) if n > 0 else TARGET_RATE
        if m > TARGET_RATE:
            hi = mid
        else:
            lo = mid
    b0 = 0.5 * (lo + hi)
    for r in rows:
        r['outcome'] = bern(rng, lg(b0 + r['lp']))
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for r in rows:
            o = record(rrec, r)
            w.writerow(['' if o[c] is None else int(o[c]) for c in COLS])


if __name__ == '__main__':
    main()
