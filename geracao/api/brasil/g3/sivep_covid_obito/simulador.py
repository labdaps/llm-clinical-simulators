#!/usr/bin/env python3
# Synthetic SIVEP-Gripe 2020 COVID-19 hospitalised cohort simulator (knowledge-only)
import sys, csv, math, random

HEADER = ['idade','sexo_masc','raca','escolaridade','regiao','zona_urbana','nosocomial',
          'cardiopati','hematologi','sind_down','hepatica','asma','diabetes','neurologic','pneumopati',
          'imunodepre','renal','obesidade','puerpera','febre','tosse','garganta','dispneia','desc_resp',
          'saturacao','diarreia','vomito','dor_abd','fadiga','perd_olft','perd_pala','outcome']

COMORB = ['cardiopati','hematologi','sind_down','hepatica','asma','diabetes','neurologic',
          'pneumopati','imunodepre','renal','obesidade','puerpera']
SYMP_OLD = ['febre','tosse','garganta','dispneia','desc_resp','saturacao','diarreia','vomito']
SYMP_NEW = ['dor_abd','fadiga','perd_olft','perd_pala']

REG_W = [0.10, 0.22, 0.50, 0.08, 0.10]
# months 3..9 (late Feb folded into March)
MONTH_W = {1: [.02,.15,.35,.22,.12,.08,.06],
           2: [.02,.10,.28,.27,.17,.10,.06],
           3: [.03,.10,.20,.20,.20,.15,.12],
           4: [.02,.04,.07,.15,.30,.25,.17],
           5: [.01,.03,.07,.15,.28,.27,.19]}
STRAIN = {1: [.2,.8,1.0,.6,.4,.3,.3],
          2: [.2,.5,.9,.8,.5,.3,.3],
          3: [.2,.5,.6,.6,.5,.4,.3],
          4: [.1,.1,.2,.4,.6,.5,.3],
          5: [.1,.1,.2,.4,.6,.6,.4]}
# race codes 1 white, 2 black, 3 amarela, 4 parda, 5 indigenous
RACE_W = {1: [.18,.06,.01,.72,.03],
          2: [.26,.10,.01,.62,.01],
          3: [.52,.09,.015,.37,.003],
          4: [.76,.05,.01,.17,.01],
          5: [.38,.08,.015,.51,.015]}
SES_REG = {1: -0.5, 2: -0.6, 3: 0.3, 4: 0.35, 5: 0.1}
SES_RACE = {1: 0.3, 2: -0.25, 3: 0.4, 4: -0.2, 5: -0.9}
PRIV_REG = {1: -0.3, 2: -0.1, 3: 0.2, 4: 0.1, 5: 0.1}
RUR_REG = {1: -1.8, 2: -1.7, 3: -3.0, 4: -2.4, 5: -2.6}
Q_REG = {1: -0.4, 2: -0.3, 3: 0.1, 4: 0.4, 5: 0.0}
REG_EFF = {1: 0.45, 2: 0.40, 3: 0.0, 4: -0.1, 5: 0.05}
RACE_EFF = {1: 0.0, 2: 0.10, 3: 0.0, 4: 0.15, 5: 0.45}
CO_EFF = {'cardiopati': 0.10, 'hematologi': 0.30, 'sind_down': 1.2, 'hepatica': 0.5, 'asma': -0.05,
          'diabetes': 0.25, 'neurologic': 0.55, 'pneumopati': 0.30, 'imunodepre': 0.5, 'renal': 0.55,
          'obesidade': 0.30, 'puerpera': 0.30}
SENS = {'cardiopati': 0.92, 'hematologi': 0.92, 'sind_down': 0.95, 'hepatica': 0.90, 'asma': 0.92,
        'diabetes': 0.93, 'neurologic': 0.92, 'pneumopati': 0.90, 'imunodepre': 0.90, 'renal': 0.92,
        'obesidade': 0.75, 'puerpera': 0.90}


def sig(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def pick(r, w):
    u = r.random() * sum(w)
    c = 0.0
    for i, p in enumerate(w):
        c += p
        if u < c:
            return i
    return len(w) - 1


def bern(r, p):
    return 1 if r.random() < p else 0


def simulate_one(r, rr):
    # ---------- context latents ----------
    reg = pick(r, REG_W) + 1
    month = 3 + pick(r, MONTH_W[reg])
    strain = min(1.0, max(0.0, STRAIN[reg][month - 3] + r.gauss(0, 0.15)))
    # ---------- age / sex ----------
    if r.random() < 0.03:
        v = r.random()
        if v < 0.35:
            age = 0
        elif v < 0.55:
            age = r.randint(1, 4)
        elif v < 0.75:
            age = r.randint(5, 11)
        else:
            age = r.randint(12, 17)
        male = bern(r, 0.53)
    else:
        while True:
            age = int(round(r.gauss(61, 16.5)))
            if 18 <= age <= 104:
                break
        male = bern(r, 0.56)
    a = (age - 60) / 10.0
    child = age < 18
    # ---------- social ----------
    race = pick(r, RACE_W[reg]) + 1
    ses = SES_REG[reg] + SES_RACE[race] + r.gauss(0, 0.9)
    private = r.random() < sig(-1.2 + 0.8 * ses + PRIV_REG[reg])
    rural = r.random() < sig(RUR_REG[reg] - 0.5 * ses)
    if age < 7:
        esc = None
    elif age < 18:
        esc = 1 if age <= 10 else (2 if age <= 14 else 3)
    else:
        z = 0.9 * ses - 0.03 * (age - 50) + r.gauss(0, 1)
        if z < -1.6:
            esc = 0
        elif z < -0.3:
            esc = 1
        elif z < 0.4:
            esc = 2
        elif z < 1.4:
            esc = 3
        else:
            esc = 4
    # ---------- comorbid state ----------
    m = r.gauss(0, 1)   # metabolic latent
    fr = r.gauss(0, 1)  # frailty latent
    t = {}
    t['cardiopati'] = bern(r, sig(-0.6 + 0.55 * a + 0.5 * m + 0.3 * fr))
    t['diabetes'] = bern(r, sig(-0.9 + 0.35 * a - 0.06 * a * a + 0.7 * m + 0.4 * t['cardiopati'] - 0.2 * ses))
    t['obesidade'] = bern(r, sig(-2.3 - 0.15 * a - 0.06 * a * a + 0.9 * m))
    t['renal'] = bern(r, sig(-3.4 + 0.35 * a + 0.4 * m + 0.4 * fr + 0.5 * t['diabetes']))
    t['neurologic'] = bern(r, sig(-3.2 + 0.5 * a + 0.5 * fr + (1.2 if child else 0.0)))
    t['pneumopati'] = bern(r, sig(-3.4 + 0.45 * a + 0.3 * fr - 0.2 * ses))
    t['asma'] = bern(r, sig(-3.1 - 0.05 * a + (0.6 if child else 0.0)))
    t['imunodepre'] = bern(r, sig(-3.3 + 0.4 * fr + (0.4 if child else 0.0)))
    t['hepatica'] = bern(r, sig(-4.6 + 0.1 * a + 0.3 * fr))
    t['hematologi'] = bern(r, sig(-4.6 + 0.2 * fr + (0.8 if child else 0.0)))
    if child:
        pdown = 0.02
    elif age < 60:
        pdown = 0.004
    else:
        pdown = 0.001
    t['sind_down'] = bern(r, pdown)
    t['puerpera'] = bern(r, 0.07) if (male == 0 and 15 <= age <= 49) else 0
    n_com = sum(t[k] for k in COMORB if k != 'puerpera')
    noso = bern(r, sig(-3.6 + 0.2 * a + 0.4 * t['imunodepre'] + 0.5 * t['renal'] + 0.3 * t['neurologic'] + 0.6 * strain))
    # ---------- severity and phenotypes ----------
    S = r.gauss(0, 1) + 0.1 * a + 0.15 * (n_com - 1) + 0.3 * (strain - 0.4) - 0.1 * ses - (0.3 if child else 0.0)
    g = r.gauss(0, 1)  # GI phenotype
    u = r.gauss(0, 1)  # upper-airway / olfactory phenotype
    s = {}
    s['febre'] = bern(r, sig(1.0 - 0.08 * a - 0.1 * S))
    s['tosse'] = bern(r, sig(1.1 + 0.1 * u))
    s['garganta'] = bern(r, sig(-1.1 - 0.12 * a + 0.8 * u - 0.15 * S))
    s['dispneia'] = bern(r, sig(1.2 + 0.9 * S + 0.05 * a - (0.8 if child else 0.0)))
    s['desc_resp'] = bern(r, sig(0.2 + 1.0 * S))
    s['saturacao'] = bern(r, sig(0.6 + 1.1 * S + 0.05 * a - (0.5 if child else 0.0)))
    s['diarreia'] = bern(r, sig(-1.6 + 0.9 * g - 0.05 * a))
    s['vomito'] = bern(r, sig(-2.3 + 0.9 * g - 0.12 * a))
    s['dor_abd'] = bern(r, sig(-2.4 + 0.9 * g - 0.08 * a))
    s['fadiga'] = bern(r, sig(-0.4 + 0.3 * S + 0.1 * u))
    s['perd_olft'] = bern(r, sig(-1.9 + 1.0 * u - 0.15 * a - 0.3 * S - (2.0 if age < 8 else 0.0)))
    if s['perd_olft']:
        s['perd_pala'] = bern(r, sig(1.6))
    else:
        s['perd_pala'] = bern(r, sig(-3.0 + 0.5 * u - (1.5 if age < 8 else 0.0)))
    # ---------- outcome ----------
    lin = -1.35 + 0.042 * (age - 60) + 0.25 * male
    for k in COMORB:
        lin += CO_EFF[k] * t[k]
    lin += REG_EFF[reg] + (-0.5 if private else 0.0) + 0.6 * strain + RACE_EFF[race]
    lin += (0.15 if rural else 0.0) + 0.6 * noso + 1.1 * S - 0.15 * u - 0.1 * g
    lin += -0.05 * (month - 6) - 0.12 * ses + (0.5 if age == 0 else 0.0)
    died = 1 if r.random() < sig(lin) else 0

    # ---------- recording model (separate stream rr) ----------
    q = (Q_REG[reg] + (0.4 if private else 0.0) - 0.6 * (strain - 0.4) + 0.05 * (month - 6)
         + rr.gauss(0, 0.7) - (0.2 if died else 0.0))
    dd = 0.2 if died else 0.0
    raca_r = None if rr.random() < sig(-1.2 - 0.8 * q + dd) else race
    if esc is None:
        esc_r = None
    elif age < 18:
        esc_r = None if rr.random() < sig(1.0 - 0.7 * q) else esc
    else:
        esc_r = None if rr.random() < sig(0.5 - 0.7 * q + 0.01 * (age - 60) + dd) else esc
    zona_r = None if rr.random() < sig(-2.3 - 0.7 * q) else (0 if rural else 1)
    noso_r = None if rr.random() < sig(-1.1 - 0.7 * q + dd) else noso
    # comorbidity section: 'fator de risco' gate
    anyc = any(t[k] == 1 for k in COMORB)
    rec = {}
    if anyc and rr.random() < sig(1.8 + 0.5 * q):
        fill_neg = rr.random() < sig(-0.3 + 0.9 * q)
        for k in COMORB:
            if t[k] == 1:
                if rr.random() < SENS[k]:
                    rec[k] = 1
                else:
                    rec[k] = None if rr.random() < 0.7 else 0
            else:
                if fill_neg:
                    rec[k] = 0 if rr.random() < 0.9 else None
                else:
                    rec[k] = None if rr.random() < 0.85 else 0
    else:
        fill = rr.random() < sig(-0.2 + 0.9 * q)
        for k in COMORB:
            if fill:
                rec[k] = 0 if rr.random() < 0.95 else None
            else:
                rec[k] = None if rr.random() < 0.97 else 0
    eligible = (male == 0 and 10 <= age <= 55)
    if not eligible and rec['puerpera'] is not None and rr.random() < 0.5:
        rec['puerpera'] = None
    # symptoms section
    block_miss = rr.random() < sig(-3.2 - 0.5 * q + 2 * dd)
    srec = {}
    for k in SYMP_OLD:
        if block_miss:
            srec[k] = None
            continue
        p = sig(-2.6 - 0.5 * q)
        p = p * 0.4 if s[k] == 1 else min(0.95, p * 1.8)
        srec[k] = None if rr.random() < p else s[k]
    base_new = -0.2 if month <= 4 else -0.9
    new_block = block_miss or (rr.random() < sig(-2.0 - 0.5 * q + (0.8 if month <= 4 else 0.0)))
    for k in SYMP_NEW:
        if new_block:
            srec[k] = None
            continue
        p = sig(base_new - 0.5 * q)
        p = p * 0.5 if s[k] == 1 else min(0.95, p * 1.2)
        srec[k] = None if rr.random() < p else s[k]

    row = [age, male, raca_r, esc_r, reg, zona_r, noso_r]
    row += [rec[k] for k in COMORB]
    row += [srec[k] for k in SYMP_OLD + SYMP_NEW]
    row.append(died)
    return row


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    r = random.Random(20200226)
    rr = random.Random(91919)
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for _ in range(n):
            row = simulate_one(r, rr)
            w.writerow(['' if v is None else str(v) for v in row])


if __name__ == '__main__':
    main()
