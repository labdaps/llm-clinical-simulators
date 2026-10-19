import sys
import csv
import numpy as np

SEED_MAIN = 20240611
SEED_REC = 7700913

COLS = ['idade', 'sexo_masc', 'raca', 'escolaridade', 'regiao', 'institucionalizado',
        'raiox_suspeito', 'baciloscopia_positiva', 'trm_detectavel', 'hiv_positivo', 'aids',
        'alcool', 'diabetes', 'doenca_mental', 'drogas_ilicitas', 'tabagismo',
        'beneficio_governo', 'outcome']


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def by_region(regiao, vals):
    return np.array([0.0] + list(vals))[regiao]


def bern(rng, p):
    p = np.asarray(p, dtype=float)
    return rng.random(p.shape[0]) < p


def calibrate(lp, target):
    lo, hi = -15.0, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if expit(mid + lp).mean() > target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def simulate(n):
    rng = np.random.default_rng(SEED_MAIN)   # clinical / social / outcome stream
    rec = np.random.default_rng(SEED_REC)    # recording (form completeness) stream

    # ---------------- setting ----------------
    regiao = rng.choice(np.array([1, 2, 3, 4, 5]), size=n, p=[0.12, 0.28, 0.44, 0.10, 0.06])
    anos = np.arange(2015, 2023)
    pa = np.array([1.0, 1.0, 1.03, 1.06, 1.08, 0.92, 1.0, 1.08])
    pa = pa / pa.sum()
    ano = rng.choice(anos, size=n, p=pa)
    t = (ano - 2015) / 7.0
    covid = (ano >= 2020).astype(float)
    # service type: 0 primary care, 1 specialised outpatient/reference, 2 hospital/emergency
    ps = {1: [0.55, 0.25, 0.20], 2: [0.60, 0.22, 0.18], 3: [0.58, 0.20, 0.22],
          4: [0.50, 0.25, 0.25], 5: [0.55, 0.22, 0.23]}
    servico = np.zeros(n, dtype=int)
    for r in range(1, 6):
        m = regiao == r
        k = int(m.sum())
        if k:
            servico[m] = rng.choice(3, size=k, p=ps[r])
    hosp = (servico == 2)
    espec = (servico == 1)
    urbano = bern(rng, by_region(regiao, [0.45, 0.45, 0.60, 0.50, 0.50]))

    # ---------------- demographics ----------------
    male = rng.random(n) < 0.69
    comp = rng.choice(3, size=n, p=[0.44, 0.39, 0.17])
    mu = np.array([29.0, 46.0, 66.0])[comp] + 1.0 * male
    sd = np.array([6.5, 8.0, 8.5])[comp]
    idade = np.clip(np.round(rng.normal(mu, sd)), 18, 99).astype(int)

    praca = {1: [0.12, 0.08, 0.006, 0.755, 0.039], 2: [0.17, 0.12, 0.005, 0.70, 0.005],
             3: [0.40, 0.14, 0.006, 0.45, 0.002], 4: [0.70, 0.10, 0.003, 0.19, 0.007],
             5: [0.27, 0.10, 0.005, 0.58, 0.045]}
    raca = np.zeros(n, dtype=int)
    for r in range(1, 6):
        m = regiao == r
        k = int(m.sum())
        if k:
            p = np.array(praca[r])
            raca[m] = rng.choice(np.array([1, 2, 3, 4, 5]), size=k, p=p / p.sum())
    negro_pardo = np.isin(raca, [2, 4])

    # ---------------- latent factors ----------------
    vul = (rng.normal(0, 1, n) + by_region(regiao, [0.30, 0.35, -0.05, -0.20, 0.0])
           + 0.25 * negro_pardo + 0.5 * (raca == 5) - 0.1 * (raca == 3) + 0.1 * male)
    af = np.exp(-((idade - 38.0) / 16.0) ** 2)
    sub = 0.35 * vul + 0.9 * rng.normal(0, 1, n) + 0.45 * male + 0.6 * (af - 0.5)
    eng = rng.normal(0, 1, n) - 0.25 * vul - 0.35 * sub + 0.15 * (idade >= 50)
    sev = rng.normal(0, 1, n) + 0.25 * vul + 0.15 * male + 0.2 * hosp

    # ---------------- social variables ----------------
    el = (4.6 - 0.85 * vul - 0.045 * (idade - 40) + 0.25 * (~male) - 0.6 * (raca == 5)
          + 0.3 * urbano + rng.normal(0, 1.5, n))
    esc = np.clip(np.round(el), 0, 8).astype(int)
    ment = bern(rng, expit(-3.8 + 0.5 * sub + 0.2 * vul))
    inst = bern(rng, expit(-5.0 + 0.05 * np.maximum(idade - 60, 0) + 1.8 * ment + 0.3 * vul))
    benef = bern(rng, expit(-3.0 + 0.8 * vul + 0.5 * (regiao == 2) + 0.3 * (regiao == 1)
                            + 0.3 * (~male) - 0.02 * np.maximum(idade - 60, 0)))

    # ---------------- comorbidities ----------------
    hiv = bern(rng, expit(-3.2 + 0.35 * male + 0.45 * sub + 0.9 * np.exp(-((idade - 40.0) / 13.0) ** 2)
                          + by_region(regiao, [0.2, -0.1, 0.0, 0.7, 0.0]) + 0.2 * vul
                          + 0.4 * hosp + 0.3 * espec))
    aids = hiv & bern(rng, expit(0.4 + 0.4 * sev))
    dm = bern(rng, expit(-4.6 + 0.065 * (idade - 18) + 0.15 * vul))
    alc = bern(rng, expit(-2.6 + 1.1 * sub + 0.5 * male))
    drog = bern(rng, expit(-3.3 + 1.3 * sub - 0.04 * np.clip(idade - 35, -15, 40)))
    tab = bern(rng, expit(-1.6 + 0.9 * sub + 0.2 * male + 0.3 * alc))

    # ---------------- diagnostic work-up (care process) ----------------
    trm_done = bern(rng, expit(-2.2 + 2.3 * t + 0.6 * urbano + 0.3 * (regiao == 3) + 0.2 * hosp
                               - 0.3 * (regiao == 1)))
    smear_done = bern(rng, expit(1.8 - 1.0 * trm_done + 0.2 * (servico == 0) - 0.3 * (idade > 70)))
    xray_done = bern(rng, expit(0.9 + 0.9 * hosp + 0.2 * urbano + 0.3 * (idade > 60)))
    hiv_done = bern(rng, expit(1.4 + 0.12 * (ano - 2015) + 0.5 * (servico > 0) + 0.3 * eng
                               - 0.3 * (idade > 70) + by_region(regiao, [-0.1, -0.2, 0.0, 0.3, 0.0])))
    smear_pos = bern(rng, expit(0.7 + 0.7 * sev - 0.9 * hiv - 0.4 * (idade >= 65)))
    p_trm = np.where(smear_done & smear_pos, 0.97, expit(0.9 + 0.6 * sev - 0.3 * hiv))
    trm_pos = bern(rng, p_trm)
    confirmed = (smear_done & smear_pos) | (trm_done & trm_pos)
    xray_susp = bern(rng, expit(2.0 + 0.5 * sev + 1.0 * (~confirmed)))

    # ---------------- outcome ----------------
    age_eff = np.select([idade < 25, idade < 35, idade < 50, idade < 65], [0.45, 0.45, 0.2, 0.0], default=-0.4)
    lp = (0.30 * male + age_eff + 0.18 * negro_pardo - 0.10 * (esc - 4)
          + by_region(regiao, [0.15, -0.05, 0.15, 0.30, 0.0])
          + 0.75 * hiv + 0.25 * aids + 0.45 * alc + 0.85 * drog + 0.25 * tab - 0.15 * dm
          + 0.25 * ment - 0.25 * benef + 0.10 * inst - 0.10 * (smear_done & smear_pos)
          + 0.15 * covid + 0.20 * hosp - 0.50 * eng + 0.20 * vul)
    b0 = calibrate(lp, 0.13)
    y = bern(rng, expit(b0 + lp))

    # ---------------- recording model (separate stream) ----------------
    q = (rec.normal(0, 1, n) + 0.2 * (servico == 0) - 0.35 * hosp
         + by_region(regiao, [-0.2, -0.1, 0.0, 0.2, 0.0]) + 0.25 * eng + 0.05 * (ano - 2015))

    def nanify(val, miss):
        out = val.astype(float)
        out[miss] = np.nan
        return out

    m_raca = bern(rec, expit(-3.2 - 0.6 * q + 0.3 * (regiao == 3) + 0.3 * hosp))
    m_esc = bern(rec, expit(-1.6 - 0.7 * q + 0.4 * hosp + 0.3 * (idade >= 65) + 0.2 * (regiao == 3)))
    m_inst = bern(rec, expit(-2.2 - 0.7 * q + 0.2 * hosp))
    # associated conditions block of the form: often skipped as a whole
    block = bern(rec, expit(-2.7 - 0.8 * q + 0.3 * hosp))

    def miss_field(val, extra):
        p = expit(-3.4 - 0.5 * q + extra - 0.7 * val.astype(float))
        return block | bern(rec, p)

    m_alc = miss_field(alc, 0.2)
    m_dm = miss_field(dm, 0.0)
    m_ment = miss_field(ment, 0.3)
    m_drog = miss_field(drog, 0.4)
    m_tab = miss_field(tab, 0.2)
    m_benef = bern(rec, expit(-1.5 - 0.7 * q + 0.9 * (ano <= 2016) + 0.2 * hosp))

    # exam results: not done -> empty; plus unknown / pending / inconclusive never updated
    m_xray = (~xray_done) | bern(rec, np.full(n, 0.02))
    m_smear = (~smear_done) | bern(rec, np.full(n, 0.02))
    m_trm = (~trm_done) | bern(rec, np.full(n, 0.03))
    hiv_pending = bern(rec, 0.04 + 0.10 * y)  # pending results get updated only if patient stays in care
    m_hiv = (~hiv_done) | hiv_pending
    hiv_rec = nanify(hiv, m_hiv)
    # AIDS field: belongs to associated-conditions block, rarely blank when HIV positive recorded
    hiv_known_pos = (~m_hiv) & hiv
    m_aids_extra = bern(rec, expit(-3.4 - 0.5 * q - 0.3 - 1.0 * hiv_known_pos))
    m_aids = (block & ~hiv_known_pos) | m_aids_extra

    data = {
        'idade': idade.astype(float),
        'sexo_masc': male.astype(float),
        'raca': nanify(raca, m_raca),
        'escolaridade': nanify(esc, m_esc),
        'regiao': regiao.astype(float),
        'institucionalizado': nanify(inst, m_inst),
        'raiox_suspeito': nanify(xray_susp, m_xray),
        'baciloscopia_positiva': nanify(smear_pos, m_smear),
        'trm_detectavel': nanify(trm_pos, m_trm),
        'hiv_positivo': hiv_rec,
        'aids': nanify(aids, m_aids),
        'alcool': nanify(alc, m_alc),
        'diabetes': nanify(dm, m_dm),
        'doenca_mental': nanify(ment, m_ment),
        'drogas_ilicitas': nanify(drog, m_drog),
        'tabagismo': nanify(tab, m_tab),
        'beneficio_governo': nanify(benef, m_benef),
        'outcome': y.astype(float),
    }
    return data


def fmt(v):
    if np.isnan(v):
        return ''
    return str(int(v))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    path = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    data = simulate(n)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(COLS)
        cols = [data[c] for c in COLS]
        for i in range(n):
            w.writerow([fmt(col[i]) for col in cols])


if __name__ == '__main__':
    main()
