#!/usr/bin/env python3
# Synthetic SIVEP-Gripe 2024 influenza SARI cohort - knowledge-only generative model
import sys, math, random, csv

COLS = ['idade','sexo_masc','raca','escolaridade','regiao','zona_urbana','nosocomial',
        'cardiopati','hematologi','sind_down','hepatica','asma','diabetes','neurologic','pneumopati',
        'imunodepre','renal','obesidade','puerpera','febre','tosse','garganta','dispneia','desc_resp',
        'saturacao','diarreia','vomito','dor_abd','fadiga','perd_olft','perd_pala','vacina_gripe',
        'vacina_covid','outcome']
COM = ['cardiopati','hematologi','sind_down','hepatica','asma','diabetes','neurologic','pneumopati',
       'imunodepre','renal','obesidade']
SYM = ['febre','tosse','garganta','dispneia','desc_resp','saturacao','diarreia','vomito','dor_abd',
       'fadiga','perd_olft','perd_pala']
G = ['inf','pre','sch','ado','ya','ma','e60','e70','e80','e90']

def expit(x):
    if x < -35: return 0.0
    if x > 35: return 1.0
    return 1.0 / (1.0 + math.exp(-x))

def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))

def wchoice(r, items, weights):
    t = r.random() * sum(weights)
    acc = 0.0
    for it, w in zip(items, weights):
        acc += w
        if t < acc:
            return it
    return items[-1]

def group(age):
    if age == 0: return 'inf'
    if age <= 4: return 'pre'
    if age <= 11: return 'sch'
    if age <= 19: return 'ado'
    if age <= 39: return 'ya'
    if age <= 59: return 'ma'
    if age <= 69: return 'e60'
    if age <= 79: return 'e70'
    if age <= 89: return 'e80'
    return 'e90'

AGE_BANDS = [(0,0),(1,4),(5,11),(12,19),(20,39),(40,59),(60,69),(70,79),(80,89),(90,105)]
AGE_W = [0.12,0.18,0.09,0.03,0.07,0.12,0.11,0.13,0.11,0.04]
REG_W = [0.08,0.20,0.42,0.20,0.10]
RURAL = {1:0.18,2:0.20,3:0.06,4:0.10,5:0.08}
SES_MEAN = {1:-0.5,2:-0.5,3:0.3,4:0.3,5:0.1}
RACE_W = {1:[0.20,0.07,0.01,0.68,0.04],2:[0.25,0.10,0.01,0.63,0.01],3:[0.50,0.10,0.01,0.38,0.005],
          4:[0.75,0.05,0.01,0.18,0.01],5:[0.38,0.08,0.01,0.52,0.01]}

COM_BASE = {
 'cardiopati': [.03,.02,.02,.03,.08,.25,.45,.52,.55,.55],
 'hematologi': [.01,.01,.015,.02,.02,.015,.015,.015,.015,.01],
 'sind_down':  [.006,.005,.005,.005,.004,.003,.001,.0005,.0002,.0001],
 'hepatica':   [.003,.002,.003,.005,.02,.03,.025,.02,.015,.01],
 'asma':       [.01,.07,.12,.10,.08,.06,.05,.04,.03,.02],
 'diabetes':   [.001,.002,.005,.02,.05,.18,.28,.28,.24,.18],
 'neurologic': [.04,.06,.08,.08,.06,.06,.08,.12,.20,.25],
 'pneumopati': [.03,.03,.03,.03,.03,.06,.10,.12,.12,.10],
 'imunodepre': [.02,.02,.03,.04,.08,.08,.06,.05,.04,.03],
 'renal':      [.005,.005,.007,.01,.03,.05,.07,.08,.09,.09],
 'obesidade':  [.002,.005,.02,.06,.15,.15,.09,.06,.03,.02],
}
FRAIL_C = {'cardiopati':.6,'hematologi':.3,'sind_down':0.0,'hepatica':.4,'asma':.1,'diabetes':.5,
           'neurologic':.6,'pneumopati':.5,'imunodepre':.5,'renal':.6,'obesidade':.3}
METAB_C = {'cardiopati':.4,'diabetes':.7,'obesidade':.8,'renal':.3}
DRAW_ORDER = ['sind_down','obesidade','diabetes','cardiopati','renal','hematologi','hepatica','asma',
              'neurologic','pneumopati','imunodepre']

FLU_BASE = [.15,.35,.20,.12,.18,.22,.45,.52,.55,.50]
COV_BASE = [.02,.25,.45,.70,.82,.88,.93,.94,.93,.90]
REG_VAC = {1:-0.2,2:-0.05,3:0.0,4:0.2,5:0.0}
AGE_S = {'inf':0.25,'pre':0.0,'sch':-0.1,'ado':-0.1,'ya':0.0,'ma':0.05,'e60':0.1,'e70':0.15,'e80':0.25,'e90':0.3}
AGE_EFF = {'inf':0.4,'pre':0.0,'sch':0.0,'ado':0.2,'ya':0.7,'ma':1.4,'e60':1.9,'e70':2.35,'e80':2.8,'e90':3.2}
REG_OUT = {1:0.3,2:0.25,3:0.0,4:-0.1,5:0.1}

FEB = [.85,.88,.87,.85,.84,.82,.76,.72,.68,.65]
TOS = [.86,.88,.87,.86,.86,.86,.84,.82,.80,.78]
GAR = [.08,.18,.35,.40,.38,.30,.25,.20,.15,.12]
DIS = [.65,.62,.60,.62,.68,.72,.78,.80,.80,.80]
DESC = [.62,.58,.50,.45,.45,.48,.52,.55,.58,.60]
SAT = [.50,.48,.45,.45,.50,.58,.65,.68,.70,.72]
DIA = [.15,.15,.10,.10,.12,.12,.10,.10,.10,.09]
VOM = [.20,.28,.25,.18,.12,.10,.08,.08,.07,.07]
DAB = [.04,.06,.12,.12,.10,.10,.07,.06,.05,.04]
FAD = [.05,.10,.18,.25,.38,.40,.40,.40,.38,.35]
OLF = [.003,.005,.03,.05,.06,.06,.05,.04,.03,.02]

SYM_MISS = {'febre':.06,'tosse':.06,'garganta':.14,'dispneia':.06,'desc_resp':.09,'saturacao':.10,
            'diarreia':.15,'vomito':.14,'dor_abd':.18,'fadiga':.18,'perd_olft':.25,'perd_pala':.25}
Q_REG = {1:-0.4,2:-0.3,3:0.1,4:0.3,5:0.0}

def simulate(r, rr):
    def draw(p):
        return 1 if r.random() < p else 0
    # ---------------- latent: case mix ----------------
    lo, hi = wchoice(r, AGE_BANDS, AGE_W)
    if lo == 90:
        age = min(105, 90 + int(r.expovariate(1 / 3.5)))
    else:
        age = r.randint(lo, hi)
    g = group(age)
    gi = G.index(g)
    elder = age >= 60
    pm = 0.53 if age < 12 else (0.47 if age < 80 else 0.42)
    male = draw(pm)
    reg = wchoice(r, [1,2,3,4,5], REG_W)
    rural = draw(RURAL[reg])
    ses = r.gauss(SES_MEAN[reg] - (0.4 if rural else 0.0), 1.0)
    w = list(RACE_W[reg])
    w[0] *= math.exp(0.35 * ses)
    w[1] *= math.exp(-0.15 * ses)
    w[3] *= math.exp(-0.15 * ses)
    if rural:
        w[4] *= 3.0
    raca = wchoice(r, [1,2,3,4,5], w)
    # schooling
    if age < 7:
        esc = None
    elif age < 18:
        if age <= 10: esc = 1
        elif age <= 14: esc = 2
        else: esc = 3
        if r.random() < 0.2 and esc > 1:
            esc -= 1
    else:
        e = 0.9 * ses - 0.03 * (age - 40) + r.gauss(0, 0.7)
        if e < -1.3: esc = 0
        elif e < -0.2: esc = 1
        elif e < 0.5: esc = 2
        elif e < 1.4: esc = 3
        else: esc = 4
        if age < 20:
            esc = min(esc, 3)
    subtype = wchoice(r, ['H1','H3','B'], [0.33,0.47,0.20])
    frail = r.gauss(0, 1)
    metab = r.gauss(0, 1)
    # ---------------- comorbidities ----------------
    c = {}
    for f in DRAW_ORDER:
        base = COM_BASE[f][gi]
        lp = logit(base) + FRAIL_C[f] * frail + METAB_C.get(f, 0.0) * metab
        if f == 'cardiopati':
            lp += 0.4 * c['diabetes'] + 0.3 * c['obesidade'] + 1.6 * c['sind_down']
        elif f == 'renal':
            lp += 0.7 * c['diabetes'] + 0.4 * c['cardiopati']
        elif f == 'neurologic':
            lp += 0.8 * c['sind_down']
        elif f == 'asma':
            lp += 0.3 * c['obesidade']
        elif f == 'imunodepre':
            lp += 0.5 * c['hematologi'] + 0.4 * c['renal']
        elif f == 'pneumopati':
            lp += -0.15 * ses
        c[f] = draw(expit(lp))
    puerp = 0
    if not male:
        if 15 <= age <= 45:
            puerp = draw(0.06)
        elif 13 <= age <= 14:
            puerp = draw(0.02)
    anycom = 1 if (sum(c.values()) + puerp) > 0 else 0
    # ---------------- vaccination ----------------
    lv = logit(FLU_BASE[gi]) + 0.2 * ses + 0.3 * anycom + 0.6 * puerp + REG_VAC[reg]
    flu = draw(expit(lv))
    lc = logit(COV_BASE[gi]) + 0.5 * flu + 0.15 * ses + 0.5 * REG_VAC[reg]
    cov = draw(expit(lc))
    # nosocomial
    ln = logit(0.03) + 0.5 * frail + 0.8 * c['imunodepre'] + 0.4 * c['renal'] + (0.4 if age >= 80 else 0.0)
    noso = draw(expit(ln))
    # ---------------- latent severity ----------------
    sub = 0.0
    if subtype == 'H1' and g in ('ya','ma'): sub = 0.2
    elif subtype == 'H3' and elder: sub = 0.15
    elif subtype == 'B' and g in ('pre','sch','ado'): sub = 0.1
    S = (r.gauss(0, 1) + 0.35 * frail + AGE_S[g] + sub + (0.15 if reg in (1, 2) else 0.0)
         - 0.15 * flu - 0.05 * cov + 0.2 * c['pneumopati'] - 0.05 * ses)
    # ---------------- symptoms ----------------
    R = r.gauss(0, 0.5)
    GI = r.gauss(0, 0.6)
    s = {}
    s['febre'] = draw(expit(logit(FEB[gi]) - 0.1 * S))
    s['tosse'] = draw(expit(logit(TOS[gi]) + 0.1 * S))
    s['garganta'] = draw(expit(logit(GAR[gi]) - 0.15 * S + R))
    s['dispneia'] = draw(expit(logit(DIS[gi]) + 0.9 * S + 0.5 * c['asma'] + 0.3 * c['pneumopati']))
    s['desc_resp'] = draw(expit(logit(DESC[gi]) + 0.9 * S + 0.2 * c['asma']))
    s['saturacao'] = draw(expit(logit(SAT[gi]) + 0.9 * S + 0.3 * c['pneumopati']))
    s['diarreia'] = draw(expit(logit(DIA[gi]) + R + GI))
    s['vomito'] = draw(expit(logit(VOM[gi]) + 0.5 * R + GI))
    s['dor_abd'] = draw(expit(logit(DAB[gi]) + R + GI))
    s['fadiga'] = draw(expit(logit(FAD[gi]) + R + 0.2 * S))
    s['perd_olft'] = draw(expit(logit(OLF[gi]) + R))
    if s['perd_olft'] == 1 and r.random() < 0.75:
        s['perd_pala'] = 1
    else:
        s['perd_pala'] = draw(expit(logit(OLF[gi] * 0.6) + R))
    # ---------------- outcome ----------------
    lp = (-4.6 + AGE_EFF[g] + 0.75 * S + 0.2 * frail
          + 0.55 * s['saturacao'] + 0.45 * s['desc_resp'] + 0.2 * s['dispneia']
          - 0.2 * s['febre'] - 0.1 * s['tosse'] - 0.3 * s['garganta']
          + 0.35 * c['cardiopati'] + 0.3 * c['diabetes'] + 0.55 * c['neurologic'] + 0.45 * c['pneumopati']
          + 0.9 * c['imunodepre'] + 0.8 * c['renal'] + 0.3 * c['obesidade'] + 0.7 * c['hepatica']
          + 0.5 * c['hematologi'] + 0.7 * c['sind_down'] - 0.3 * c['asma'] + 0.3 * puerp
          + 0.9 * noso + REG_OUT[reg] + 0.12 * male + 0.1 * rural - 0.1 * ses
          - 0.3 * flu - 0.15 * cov)
    death = draw(expit(lp))
    # ---------------- recording model (separate stream rr) ----------------
    def miss(lm):
        return rr.random() < expit(lm)
    sentinel = rr.random() < 0.15
    q = Q_REG[reg] + rr.gauss(0, 0.6) + (0.5 if sentinel else 0.0)
    rec = {'idade': age, 'sexo_masc': male, 'regiao': reg, 'outcome': death}
    rec['raca'] = None if miss(logit(0.12) - 0.6 * q) else raca
    if esc is None:
        rec['escolaridade'] = None
    elif age < 18:
        rec['escolaridade'] = None if miss(logit(0.70) - 0.5 * q) else esc
    else:
        rec['escolaridade'] = None if miss(logit(0.55) - 0.6 * q + (0.4 if age >= 80 else 0.0)) else esc
    rec['zona_urbana'] = None if miss(logit(0.07) - 0.4 * q) else (0 if rural else 1)
    rec['nosocomial'] = None if miss(logit(0.22) - 0.5 * q) else noso
    # comorbidity section: ticked positives; negatives often left blank
    truec = dict(c)
    truec['puerpera'] = puerp
    fields = COM + ['puerpera']
    if anycom:
        full = rr.random() < expit(-0.1 + 0.6 * q)
        for f in fields:
            v = truec[f]
            if v == 1:
                if rr.random() < 0.93:
                    rec[f] = 1
                else:
                    rec[f] = 0 if full else None
            else:
                if full:
                    rec[f] = 0 if rr.random() < 0.92 else None
                else:
                    rec[f] = 0 if rr.random() < 0.15 else None
    else:
        full = rr.random() < expit(-1.0 + 0.6 * q)
        for f in fields:
            if full:
                rec[f] = 0 if rr.random() < 0.95 else None
            else:
                rec[f] = None
    # symptoms section
    whole_blank = rr.random() < expit(-3.2 - 0.5 * q)
    u = rr.gauss(0, 0.6)
    m_olf = None
    for f in SYM:
        v = s[f]
        if whole_blank:
            rec[f] = None
            continue
        lm = logit(SYM_MISS[f]) - 0.5 * q + u - (1.0 if v == 1 else 0.0) + 0.15 * death
        if age < 2 and f in ('garganta','dor_abd','fadiga','perd_olft','perd_pala'):
            lm += 0.6
        if f == 'perd_pala' and m_olf is not None and rr.random() < 0.9:
            m = m_olf
        else:
            m = miss(lm)
        if f == 'perd_olft':
            m_olf = m
        rec[f] = None if m else v
    # vaccination section
    uv = rr.gauss(0, 0.7)
    lg = logit(0.40) - 0.5 * q + uv + (0.3 if 20 <= age <= 59 else 0.0) - 0.3 * death
    rec['vacina_gripe'] = None if miss(lg) else flu
    lcv = logit(0.28) - 0.5 * q + 0.8 * uv - 0.2 * death + (0.3 if age < 5 else 0.0)
    rec['vacina_covid'] = None if miss(lcv) else cov
    return rec

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    r = random.Random(20240917)
    rr = random.Random(9137)
    with open(out, 'w', newline='') as fh:
        wr = csv.writer(fh, lineterminator=chr(10))
        wr.writerow(COLS)
        for _ in range(n):
            rec = simulate(r, rr)
            wr.writerow(['' if rec.get(k) is None else rec[k] for k in COLS])

if __name__ == '__main__':
    main()
