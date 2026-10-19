import sys
import csv
import math
import numpy as np

HEADER = ['idade','sexo_masc','raca','grupo_dx','dx_cid','urgencia','diabetes','renal_cronica','dpoc','cancer','demencia','hepatopatia','fa_arritmia','obesidade','pneumonia','icc_sec','insuf_renal_aguda','tem_dx_secundario','uf','outcome']
COMORB = ['diabetes','renal_cronica','dpoc','cancer','demencia','hepatopatia','fa_arritmia','obesidade','pneumonia','icc_sec','insuf_renal_aguda']

UF_P = [0.46, 0.20, 0.27, 0.07]
N_HOSP = {1: 180, 2: 80, 3: 130, 4: 25}
HTYPE_P = {1: [0.30, 0.40, 0.30], 2: [0.35, 0.40, 0.25], 3: [0.45, 0.37, 0.18], 4: [0.40, 0.40, 0.20]}
GRP_P = {0: [0.14, 0.16, 0.40, 0.30], 1: [0.10, 0.24, 0.36, 0.30], 2: [0.07, 0.38, 0.30, 0.25]}
DX_CODES = {1: ([10, 11, 12, 13, 15], [0.70, 0.20, 0.04, 0.03, 0.03]),
            2: ([20, 21, 22, 24, 25], [0.35, 0.40, 0.01, 0.04, 0.20]),
            3: ([50], [1.0]),
            4: ([60, 61, 62, 63, 64], [0.03, 0.12, 0.02, 0.20, 0.63])}
AGE_EXCESS = {1: 12.0, 2: 10.0, 3: 14.0, 4: 13.0}
PMALE = {1: 0.38, 2: 0.58, 3: 0.47, 4: 0.48}
URG = {10: 0.93, 11: 0.92, 12: 0.90, 13: 0.90, 15: 0.85, 20: 0.80, 21: 0.98, 22: 0.98, 24: 0.97, 25: 0.55,
       50: 0.96, 60: 0.98, 61: 0.98, 62: 0.97, 63: 0.97, 64: 0.98}
BASE_DEATH = {10: -3.7, 11: -3.1, 12: -2.7, 13: -2.6, 15: -3.3, 20: -4.0, 21: -2.0, 22: -1.8, 24: -2.7, 25: -3.5,
              50: -2.4, 60: -1.1, 61: -1.0, 62: -1.4, 63: -2.0, 64: -1.8}
COEF_COMORB = {'diabetes': 0.15, 'renal_cronica': 0.45, 'dpoc': 0.25, 'cancer': 0.75, 'demencia': 0.5,
               'hepatopatia': 0.6, 'fa_arritmia': 0.2, 'obesidade': -0.05, 'pneumonia': 1.0, 'icc_sec': 0.4,
               'insuf_renal_aguda': 1.0}
REC_W = {'diabetes': 1.0, 'renal_cronica': 1.0, 'dpoc': 0.8, 'cancer': 1.0, 'demencia': 0.8, 'hepatopatia': 0.8,
         'fa_arritmia': 0.9, 'obesidade': 0.4, 'pneumonia': 2.0, 'icc_sec': 1.2, 'insuf_renal_aguda': 1.8}
W_OTHER = 2.5
UF_DEATH = {1: 0.0, 2: 0.25, 3: 0.05, 4: 0.10}
HT_DEATH = {0: 0.30, 1: 0.0, 2: -0.10}
UF_FILL = {1: 0.2, 2: -0.2, 3: 0.0, 4: -0.1}
UF_RACE_MISS = {1: -1.0, 2: -0.4, 3: -0.8, 4: -0.8}
RACE_P = {1: [0.62, 0.06, 0.28, 0.035, 0.001], 2: [0.48, 0.13, 0.38, 0.01, 0.001],
          3: [0.45, 0.10, 0.44, 0.01, 0.001], 4: [0.44, 0.09, 0.46, 0.01, 0.002]}


def logit(p):
    return math.log(p / (1.0 - p))


def expit(x):
    if x < -50:
        return 0.0
    if x > 50:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def bern(rng, p):
    return 1 if rng.random() < p else 0


def build_hospitals(rng, rrec):
    hosps = {}
    for uf in (1, 2, 3, 4):
        k = N_HOSP[uf]
        types = rng.choice(3, size=k, p=HTYPE_P[uf])
        vol = rng.lognormal(0.0, 0.8, size=k) * np.array([0.5, 1.0, 2.5])[types]
        u = rng.normal(0.0, 0.25, size=k)
        q = rrec.normal(0.0, 1.0, size=k) + 0.5 * (types - 1)
        hosps[uf] = {'types': types, 'w': vol / vol.sum(), 'u': u, 'q': q}
    return hosps


def simulate(n, rng, rrec):
    hosps = build_hospitals(rng, rrec)
    rows = []
    for _ in range(n):
        uf = int(rng.choice([1, 2, 3, 4], p=UF_P))
        H = hosps[uf]
        h = int(rng.choice(len(H['w']), p=H['w']))
        htype = int(H['types'][h])
        u_h = float(H['u'][h])
        q_h = float(H['q'][h])
        zmean = 0.3 if htype == 0 else (-0.2 if htype == 2 else 0.0)
        z = rng.normal(zmean, 1.0)
        grupo = int(rng.choice([1, 2, 3, 4], p=GRP_P[htype]))
        codes, pc = DX_CODES[grupo]
        code = int(codes[int(rng.choice(len(codes), p=pc))])
        ex = AGE_EXCESS[grupo]
        age = 60 + int(rng.gamma(1.5, ex / 1.5))
        if age > 105:
            age = 105
        a = age - 72
        male = bern(rng, expit(logit(PMALE[grupo]) - 0.025 * a))
        lu = logit(URG[code])
        if code in (20, 25):
            if htype == 2:
                lu -= 0.8
            elif htype == 0:
                lu += 0.5
        urg = bern(rng, expit(lu))
        c = rng.normal(0.03 * a + 0.2 * z, 1.0)
        sev = rng.normal(0.15 * z + 0.01 * a, 1.0)
        if urg == 0:
            sev -= 0.5
        t = {}
        t['diabetes'] = bern(rng, expit(-0.9 + (0.3 if grupo == 2 else 0) + (0.2 if grupo == 1 else 0) - 0.01 * a + 0.4 * c))
        t['renal_cronica'] = bern(rng, expit(-2.2 + (2.5 if code in (12, 13) else 0) + (0.5 if grupo == 3 else 0) + 0.6 * t['diabetes'] + 0.02 * a + 0.5 * c))
        t['dpoc'] = bern(rng, expit(-2.2 + (0.4 if grupo == 3 else 0) + 0.3 * male + 0.4 * c))
        t['cancer'] = bern(rng, expit(-3.2 + 0.01 * a + 0.3 * c))
        t['demencia'] = bern(rng, expit(-3.0 + 0.08 * a + (0.4 if grupo == 4 else 0) + 0.3 * c))
        t['hepatopatia'] = bern(rng, expit(-4.0 + 0.3 * c))
        t['fa_arritmia'] = bern(rng, expit(-1.9 + (0.8 if grupo == 3 else 0) + (0.5 if grupo == 4 else 0) + (0.3 if code == 63 else 0) + 0.04 * a))
        t['obesidade'] = bern(rng, expit(-2.3 - 0.05 * a + 0.5 * t['diabetes']))
        t['pneumonia'] = bern(rng, expit(-2.8 + (0.6 if grupo == 4 else 0) + (0.4 if grupo == 3 else 0) + 0.6 * t['demencia'] + 0.6 * t['dpoc'] + 0.03 * a + 0.6 * sev))
        if grupo == 3:
            t['icc_sec'] = 0
        else:
            t['icc_sec'] = bern(rng, expit(-2.0 + (0.6 if code in (21, 22) else 0) + (1.5 if code in (11, 13) else 0) + 0.03 * a + 0.3 * c))
        t['insuf_renal_aguda'] = bern(rng, expit(-3.2 + (0.5 if grupo == 3 else 0) + 0.8 * t['renal_cronica'] + 0.7 * sev + 0.02 * a))
        lo = BASE_DEATH[code] - 0.2 + 0.035 * a + 0.9 * sev + 0.08 * male + HT_DEATH[htype] + u_h + UF_DEATH[uf] + 0.1 * z
        for k in COMORB:
            lo += COEF_COMORB[k] * t[k]
        if urg == 0:
            lo -= 0.9
        death = bern(rng, expit(lo))
        rp = np.array(RACE_P[uf], dtype=float)
        rp[0] *= math.exp(-0.3 * z)
        rp[1] *= math.exp(0.3 * z)
        rp[2] *= math.exp(0.3 * z)
        rp = rp / rp.sum()
        race = int(rng.choice([1, 2, 3, 4, 5], p=rp))
        # ---- recording model (separate stream rrec) ----
        ncom = sum(t[k] for k in COMORB)
        lf = -1.3 + 0.7 * q_h + 0.3 * sev + 0.6 * death + 0.15 * ncom + UF_FILL[uf] - (0.2 if urg == 0 else 0.0)
        filled = 1 if rrec.random() < expit(lf) else 0
        rec = {k: 0 for k in COMORB}
        if filled:
            keys = [k for k in COMORB if t[k] == 1]
            w = [REC_W[k] for k in keys] + [W_OTHER]
            ws = np.array(w, dtype=float)
            ws = ws / ws.sum()
            j = int(rrec.choice(len(w), p=ws))
            if j < len(keys):
                rec[keys[j]] = 1
        lr = UF_RACE_MISS[uf] - 0.6 * q_h + (0.2 if htype == 0 else 0.0) + 0.2 * death + 0.1 * urg
        race_missing = rrec.random() < expit(lr)
        raca = '' if race_missing else str(race)
        row = [age, male, raca, grupo, code, urg] + [rec[k] for k in COMORB] + [filled, uf, death]
        rows.append(row)
    return rows


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20240611)
    rrec = np.random.default_rng(777001)
    rows = simulate(n, rng, rrec)
    with open(out, 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(HEADER)
        for r in rows:
            wr.writerow(r)


if __name__ == '__main__':
    main()
