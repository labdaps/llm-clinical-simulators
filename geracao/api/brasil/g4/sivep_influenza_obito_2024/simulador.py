import sys, csv, math
import numpy as np

COLS = ['idade','sexo_masc','raca','escolaridade','regiao','zona_urbana','nosocomial','cardiopati','hematologi','sind_down','hepatica','asma','diabetes','neurologic','pneumopati','imunodepre','renal','obesidade','puerpera','febre','tosse','garganta','dispneia','desc_resp','saturacao','diarreia','vomito','dor_abd','fadiga','perd_olft','perd_pala','vacina_gripe','vacina_covid','outcome']

def expit(x):
    if x < -40: return 0.0
    if x > 40: return 1.0
    return 1.0/(1.0+math.exp(-x))

def logit(p):
    p = min(max(p, 1e-5), 1-1e-5)
    return math.log(p/(1.0-p))

AG = [0,2,5,12,20,30,40,50,60,70,80,90,100]
PREV = {
 'diabetes':  [.002,.002,.003,.005,.01,.03,.06,.13,.22,.28,.27,.22,.20],
 'cardiopati':[.03,.02,.02,.02,.03,.05,.10,.20,.33,.45,.52,.55,.55],
 'renal':     [.005,.005,.01,.01,.02,.03,.04,.05,.07,.09,.10,.10,.10],
 'pneumopati':[.04,.03,.02,.02,.02,.02,.03,.05,.09,.13,.14,.13,.12],
 'asma':      [.03,.09,.12,.10,.08,.07,.06,.05,.04,.04,.03,.03,.03],
 'neurologic':[.05,.06,.07,.07,.05,.04,.04,.05,.07,.11,.18,.24,.25],
 'imunodepre':[.015,.02,.03,.04,.05,.06,.07,.07,.06,.05,.04,.03,.03],
 'hematologi':[.01,.015,.02,.02,.02,.015,.015,.015,.015,.02,.02,.02,.02],
 'hepatica':  [.003,.003,.003,.004,.01,.015,.025,.03,.03,.025,.015,.01,.01],
 'obesidade': [.005,.01,.02,.03,.08,.11,.12,.11,.09,.07,.04,.02,.02],
 'sind_down': [.006,.008,.008,.006,.004,.003,.002,.001,.0005,.0002,.0001,.0001,.0001]}
LOAD = {'diabetes':.6,'cardiopati':.7,'renal':.8,'pneumopati':.5,'asma':.2,'neurologic':.4,'imunodepre':.5,'hematologi':.3,'hepatica':.4,'obesidade':.4,'sind_down':0.0}
COEF = {'cardiopati':0.2,'hematologi':0.4,'sind_down':0.8,'hepatica':0.6,'asma':-0.3,'diabetes':0.2,'neurologic':0.45,'pneumopati':0.35,'imunodepre':0.6,'renal':0.5,'obesidade':0.25}
GEN_ORDER = ['diabetes','cardiopati','renal','pneumopati','asma','neurologic','imunodepre','hematologi','hepatica','obesidade','sind_down']
COMORB = ['cardiopati','hematologi','sind_down','hepatica','asma','diabetes','neurologic','pneumopati','imunodepre','renal','obesidade']
CORE = ['febre','tosse','garganta','dispneia','desc_resp','saturacao']
EXTRA = ['diarreia','vomito','dor_abd','fadiga','perd_olft','perd_pala']

REG_P = np.array([0.07,0.20,0.42,0.20,0.11]); REG_P = REG_P/REG_P.sum()
REG_SES = {1:-0.4,2:-0.4,3:0.2,4:0.2,5:0.0}
REG_Q = {1:-0.4,2:-0.2,3:0.1,4:0.4,5:0.0}
REG_MORT = {1:0.25,2:0.2,3:0.0,4:-0.05,5:0.1}
REG_URB = {1:0.80,2:0.80,3:0.95,4:0.90,5:0.92}
RACE_P = {1:[0.20,0.07,0.02,0.65,0.06],2:[0.25,0.12,0.02,0.60,0.01],3:[0.50,0.12,0.02,0.35,0.01],4:[0.75,0.06,0.01,0.17,0.01],5:[0.38,0.09,0.02,0.50,0.01]}
BANDS = [(0,0,0.12),(1,4,0.16),(5,11,0.08),(12,19,0.03),(20,39,0.07),(40,59,0.12),(60,79,0.25),(80,-1,0.17)]
BW = np.array([b[2] for b in BANDS]); BW = BW/BW.sum()
AGE_PTS = [0,1,5,12,20,40,60,80,100]
AGE_EFF = [-0.9,-1.7,-1.9,-1.6,-1.0,-0.3,0.4,1.1,1.6]

def bern(rng, p):
    return 1 if rng.random() < p else 0

def simulate(rng):
    k = int(rng.choice(len(BANDS), p=BW))
    lo, hi, _ = BANDS[k]
    if hi < 0:
        age = min(80 + int(rng.exponential(6.5)), 104)
    else:
        age = int(rng.integers(lo, hi+1))
    pm = 0.54 if age < 15 else (0.42 if age >= 80 else 0.49)
    male = bern(rng, pm)
    reg = int(rng.choice(5, p=REG_P)) + 1
    ses = REG_SES[reg] + rng.normal()
    rp = np.array(RACE_P[reg], dtype=float)
    rp[0] *= math.exp(0.4*ses); rp[4] *= math.exp(-0.5*ses); rp = rp/rp.sum()
    raca = int(rng.choice(5, p=rp)) + 1
    urb = bern(rng, expit(logit(REG_URB[reg]) + 0.5*ses - (1.5 if raca == 5 else 0.0)))
    if age < 7:
        esc = None
    elif age <= 10:
        esc = 1
    elif age <= 14:
        esc = 2 if age >= 12 else int(rng.choice([1,2]))
    elif age <= 17:
        esc = 3 if rng.random() < 0.75 else 2
    else:
        s = 0.7*ses - 0.035*(age-40) + rng.normal() - (0.4 if urb == 0 else 0.0)
        esc = 0 if s < -1.6 else (1 if s < -0.5 else (2 if s < 0.2 else (3 if s < 1.1 else 4)))
    large = bern(rng, 0.55 + (0.1 if reg in (3,4) else 0.0) - (0.15 if urb == 0 else 0.0))
    q = REG_Q[reg] + 0.3*large + rng.normal(0, 0.8)
    fr = (rng.normal() + 0.03*(age-75)) if age >= 65 else 0.0
    b = rng.normal()
    c = {}
    for name in GEN_ORDER:
        p = float(np.interp(age, AG, PREV[name])); l = LOAD[name]
        a = logit(p)*math.sqrt(1+0.346*l*l) + l*b
        if name in ('cardiopati','renal') and c.get('diabetes', 0) == 1:
            a += 0.6
        if name == 'neurologic':
            a += 0.4*fr
        c[name] = bern(rng, expit(a))
    puer = bern(rng, 0.06) if (male == 0 and 14 <= age <= 45) else 0
    subtype = int(rng.choice(3, p=[0.5,0.32,0.18]))
    st = 0.0
    if subtype == 1 and 20 <= age < 60: st = 0.25
    elif subtype == 0 and age >= 60: st = 0.15
    elif subtype == 2 and age < 12: st = 0.05
    delay = rng.gamma(2.0, 2.2)
    ncom = sum(c.values())
    nos = bern(rng, expit(logit(0.02) + 0.6*(age >= 60) + 0.9*c['imunodepre'] + 0.4*c['renal'] + 0.3*c['hematologi'] + 0.5*large + 0.3*fr))
    sev = rng.normal() + 0.3*b + 0.2*fr - 0.12*ses + st + 0.07*(delay-4.4) + 0.3*nos + 0.25*puer + (0.1 if age < 1 else 0.0)
    fb = 2.0 if age < 5 else (1.5 if age < 60 else 0.9)
    febre = bern(rng, expit(fb - 0.4*fr - (0.4 if nos else 0.0)))
    tosse = bern(rng, expit(1.8 + 0.3*c['pneumopati'] - 0.2*fr + 0.1*sev))
    pg = 0.12 if age < 5 else (0.40 if age < 18 else (0.35 if age < 60 else 0.22))
    garganta = bern(rng, expit(logit(pg) - 0.1*sev))
    dispneia = bern(rng, expit(1.0 + 1.0*sev + 0.4*c['pneumopati'] + 0.3*c['asma']))
    desc = bern(rng, expit(-0.4 + 1.1*sev + (0.3 if age < 5 else 0.0) + 0.8*dispneia))
    sat = bern(rng, expit(-0.2 + 1.2*sev + 0.4*c['pneumopati'] + 0.5*dispneia))
    pdi = 0.14 if age < 5 else (0.10 if age < 60 else 0.09)
    diarreia = bern(rng, pdi)
    pvo = 0.28 if age < 5 else (0.25 if age < 18 else (0.12 if age < 60 else 0.09))
    vomito = bern(rng, pvo)
    pda = 0.05 if age < 5 else (0.12 if age < 18 else (0.10 if age < 60 else 0.06))
    dor_abd = bern(rng, pda)
    pfa = 0.08 if age < 5 else (0.20 if age < 18 else (0.38 if age < 60 else 0.35))
    fadiga = bern(rng, expit(logit(pfa) + 0.2*sev + 0.2*fr))
    pol = 0.005 if age < 5 else (0.06 if 12 <= age < 70 else 0.03)
    olft = bern(rng, pol)
    pala = bern(rng, 0.7) if olft else bern(rng, 0.02)
    if age == 0: pv = 0.15
    elif age <= 5: pv = 0.35
    elif age < 12: pv = 0.15
    elif age < 60: pv = 0.15
    else: pv = 0.50
    vg = bern(rng, expit(logit(pv) + 0.5*(ncom > 0) + 0.2*ses + (0.2 if reg == 4 else (-0.2 if reg == 1 else 0.0)) + 0.3*puer))
    if age == 0: pc = 0.02
    elif age <= 4: pc = 0.15
    elif age <= 11: pc = 0.40
    elif age <= 17: pc = 0.70
    elif age <= 59: pc = 0.85
    else: pc = 0.93
    vc = bern(rng, expit(logit(pc) + 0.2*ses + (0.4 if (ncom > 0 and age >= 18) else 0.0)))
    lp = -3.1 + float(np.interp(age, AGE_PTS, AGE_EFF)) + 0.85*sev
    lp += sum(COEF[kk]*c[kk] for kk in COMORB)
    lp += 0.3*puer + 0.8*nos + 0.35*fr - 0.25*vg - 0.1*ses - 0.15*q + REG_MORT[reg] + 0.15*male + 0.15*(urb == 0)
    lp += 0.25*sat + 0.15*desc - 0.15*febre
    death = bern(rng, expit(lp))
    t = {'idade':age,'sexo_masc':male,'raca':raca,'escolaridade':esc,'regiao':reg,'zona_urbana':urb,'nosocomial':nos,'puerpera':puer,
         'febre':febre,'tosse':tosse,'garganta':garganta,'dispneia':dispneia,'desc_resp':desc,'saturacao':sat,'diarreia':diarreia,
         'vomito':vomito,'dor_abd':dor_abd,'fadiga':fadiga,'perd_olft':olft,'perd_pala':pala,'vacina_gripe':vg,'vacina_covid':vc,'outcome':death}
    for kk in COMORB:
        t[kk] = c[kk]
    return t, q

def record(rr, t, q):
    o = dict(t)
    d = t['outcome']; age = t['idade']; male = t['sexo_masc']
    if rr.random() < expit(-1.7 - 0.5*q): o['raca'] = None
    if o['escolaridade'] is not None:
        pm = expit(0.4 - 0.5*q + 0.3*(age >= 80)) if age >= 18 else expit(0.9 - 0.4*q)
        if rr.random() < pm: o['escolaridade'] = None
    if rr.random() < expit(-2.4 - 0.4*q): o['zona_urbana'] = None
    if rr.random() < expit(-1.3 - 0.5*q): o['nosocomial'] = None
    anyc = any(t[kk] == 1 for kk in COMORB) or t['puerpera'] == 1
    if rr.random() < expit(-3.2 - 0.5*q):
        for kk in COMORB + ['puerpera']: o[kk] = None
    else:
        full = rr.random() < expit((-0.3 if anyc else -1.0) + 0.7*q + 0.4*d)
        for kk in COMORB + ['puerpera']:
            v = t[kk]
            if kk == 'puerpera' and (male == 1 or age < 10 or age > 55):
                o[kk] = 0 if (full and rr.random() < 0.5) else None
                continue
            if full:
                if v == 1: o[kk] = 1 if rr.random() < 0.95 else None
                else: o[kk] = 0 if rr.random() < 0.93 else None
            else:
                if v == 1: o[kk] = 1 if rr.random() < 0.90 else None
                else: o[kk] = 0 if rr.random() < 0.03 else None
    if rr.random() < expit(-3.5 - 0.4*q):
        for kk in CORE + EXTRA: o[kk] = None
    else:
        full = rr.random() < expit(0.5 + 0.6*q + 0.2*d)
        for kk in CORE + EXTRA:
            v = t[kk]
            if v == 1:
                keep = 0.97 if full else 0.93
                o[kk] = 1 if rr.random() < keep else None
            else:
                if full:
                    pz = 0.93
                    if kk in EXTRA: pz -= 0.15
                    if kk in ('perd_olft','perd_pala'): pz -= 0.10
                    if age < 5 and kk in ('garganta','fadiga','perd_olft','perd_pala'): pz -= 0.30
                    if kk == 'saturacao': pz -= 0.05 + (0.10 if q < -0.5 else 0.0)
                else:
                    pz = 0.15 if kk in CORE else 0.05
                o[kk] = 0 if rr.random() < pz else None
    if rr.random() < expit(-0.3 - 0.6*q - 0.3*(age >= 60) - 0.3*d): o['vacina_gripe'] = None
    if rr.random() < expit(-1.0 - 0.6*q - 0.2*d): o['vacina_covid'] = None
    return o

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20240501)
    rr = np.random.default_rng(777001)
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for _ in range(n):
            t, q = simulate(rng)
            o = record(rr, t, q)
            row = []
            for col in COLS:
                v = o[col]
                row.append('' if v is None else str(int(v)))
            w.writerow(row)

if __name__ == '__main__':
    main()
