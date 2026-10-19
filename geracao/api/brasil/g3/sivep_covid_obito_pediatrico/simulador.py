import sys
import csv
import numpy as np

COLS = ['idade','sexo_masc','raca','escolaridade','regiao','zona_urbana','nosocomial',
        'cardiopati','hematologi','sind_down','hepatica','asma','diabetes','neurologic',
        'pneumopati','imunodepre','renal','obesidade','puerpera','febre','tosse','garganta',
        'dispneia','desc_resp','saturacao','diarreia','vomito','dor_abd','fadiga',
        'perd_olft','perd_pala','outcome']


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20200215)   # clinical / epidemiological stream
    rr = np.random.default_rng(5310021)     # recording (missingness) stream

    def bern(p):
        return (rng.random(n) < p).astype(int)

    # ---------------- demographics / context latents ----------------
    w = np.array([30, 9, 5.5, 4, 3.5, 3, 2.8, 2.7, 2.6, 2.6, 2.7, 2.9, 3.3, 3.6, 3.9, 4.2, 4.5, 4.8, 5.0, 5.2])
    idade = rng.choice(20, size=n, p=w / w.sum())
    inf = (idade == 0).astype(float)
    a14 = ((idade >= 1) & (idade <= 4)).astype(float)
    ado = (idade >= 12).astype(float)

    pm = np.where(idade >= 15, 0.44, np.where(idade >= 12, 0.50, 0.53))
    sexo = bern(pm)
    fem_ado = (sexo == 0) & (idade >= 13)

    regiao = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.11, 0.26, 0.40, 0.12, 0.11])
    # period: 0 = early 2020 (before form update), 1 = rest of 2020, 2 = 2021 (Gamma wave)
    period = rng.choice([0, 1, 2], size=n, p=[0.04, 0.51, 0.45])

    racep = {1: [0.14, 0.05, 0.01, 0.70, 0.10],
             2: [0.20, 0.08, 0.01, 0.69, 0.02],
             3: [0.48, 0.09, 0.01, 0.415, 0.005],
             4: [0.75, 0.05, 0.005, 0.19, 0.005],
             5: [0.33, 0.06, 0.01, 0.55, 0.05]}
    raca = np.zeros(n, dtype=int)
    for r in range(1, 6):
        idx = np.where(regiao == r)[0]
        p = np.array(racep[r]); p = p / p.sum()
        raca[idx] = rng.choice([1, 2, 3, 4, 5], size=idx.size, p=p)
    regdep = np.array([0, 0.6, 0.5, -0.2, -0.4, 0.0])[regiao]
    racdep = np.array([0, -0.3, 0.4, -0.2, 0.3, 1.2])[raca]
    dep = regdep + racdep + rng.normal(0, 1, n)   # social deprivation latent
    indig = (raca == 5).astype(float)
    nne = ((regiao == 1) | (regiao == 2)).astype(float)
    rural = bern(sig(-2.4 + 0.5 * dep + 2.2 * indig + 0.3 * nne))
    zona = 1 - rural

    delay = rng.poisson(0.2 + 0.4 * np.clip(dep, 0, None))
    grade = idade - 6 - delay
    esc = np.select([grade < 0, grade <= 4, grade <= 8], [0, 1, 2], default=3)
    higher = (idade >= 18) & (grade >= 12) & (rng.random(n) < 0.4)
    esc = np.where(higher, 4, esc)

    # ---------------- clinical phenotype latent ----------------
    # 0 typical respiratory, 1 GI / inflammatory (MIS-C-like), 2 incidental / other reason for admission
    pGI = np.where((idade >= 3) & (idade <= 14), 0.16, 0.07)
    pInc = np.where(idade == 0, 0.22, np.where(idade >= 15, 0.20, 0.15))
    u = rng.random(n)
    pheno = np.where(u < pGI, 1, np.where(u < pGI + pInc, 2, 0))

    # ---------------- comorbidity latent ----------------
    C = rng.normal(0, 1, n)
    down = bern(sig(-4.8 + 0.8 * C))
    neuro = bern(sig(-3.4 + 1.0 * C + 0.8 * down + 0.2 * (idade >= 1)))
    cardio = bern(sig(-3.6 + 0.9 * C + 2.0 * down + 0.3 * inf))
    asma = bern(sig(np.where(idade < 2, -5.0, -3.0) + 0.4 * C))
    imuno = bern(sig(-3.9 + 0.9 * C + 0.6 * (idade >= 5)))
    obes = bern(sig(np.where(idade < 5, -5.0, np.where(idade < 12, -3.8, -3.0)) + 0.3 * C))
    hemat = bern(sig(-4.4 + 0.9 * C + 0.3 * (idade >= 2)))
    renal = bern(sig(-4.5 + 0.9 * C))
    pneumo = bern(sig(-4.1 + 0.9 * C + 0.5 * inf + 0.3 * neuro))
    diab = bern(sig(np.where(idade < 10, -6.5, -4.2) + 0.5 * C))
    hepat = bern(sig(-5.2 + 0.8 * C))
    puer_raw = bern(sig(-4.8 + 0.4 * (idade - 13) + 0.3 * dep))
    puer = np.where(fem_ado, puer_raw, 0)
    pheno = np.where((puer == 1) & (rng.random(n) < 0.5), 2, pheno)

    ncom = down + neuro + cardio + asma + imuno + obes + hemat + renal + pneumo + diab + hepat
    ncc = np.minimum(ncom, 3)

    noso = bern(sig(-3.7 + 0.45 * ncc + 0.5 * inf + 1.0 * (pheno == 2)))

    # ---------------- severity latent ----------------
    S = (rng.normal(0, 1, n) + 0.35 * ncc + 0.25 * dep + 0.3 * inf - 0.1 * a14 + 0.15 * ado
         + np.select([pheno == 0, pheno == 1], [0.2, 0.2], default=-0.8)
         + 0.2 * (period == 2) + 0.25 * (regiao == 1) + 0.3 * noso)
    gi = (pheno == 1).astype(float)
    inc = (pheno == 2).astype(float)

    febre = bern(sig(0.6 + 0.2 * S + 1.5 * gi - 1.0 * inc))
    tosse = bern(sig(0.3 + 0.3 * S - 1.2 * gi - 1.0 * inc))
    garganta = bern(sig(-3.4 + 0.13 * idade + 0.1 * S - 0.5 * inc - 1.0 * (idade < 3)))
    dispneia = bern(sig(0.0 + 1.0 * S - 0.8 * gi - 1.0 * inc))
    desc_resp = bern(sig(-0.5 + 1.1 * S - 0.6 * gi - 0.8 * inc + 0.8 * dispneia - 0.4))
    saturacao = bern(sig(-0.8 + 1.2 * S - 0.6 * gi - 0.6 * inc))
    diarreia = bern(sig(-2.0 + 1.8 * gi + 0.3 * inf))
    vomito = bern(sig(-1.6 + 1.8 * gi + 0.1 * S))
    dor_abd = bern(sig(-3.0 + 2.0 * gi + 0.08 * idade - 1.0 * (idade < 3)))
    fadiga = bern(sig(-2.0 + 0.3 * S + 0.06 * idade - 1.0 * (idade < 3)))
    olf_lp = np.where(idade >= 6, -4.0 + 0.15 * (idade - 6), -6.5)
    perd_olft = bern(sig(olf_lp))
    perd_pala = np.where(perd_olft == 1, bern(0.65), bern(sig(olf_lp - 0.7)))

    # ---------------- outcome ----------------
    lp = (1.0 * S + 0.3 * inf - 0.2 * a14 + 0.3 * ado
          + 0.6 * neuro + 0.5 * cardio + 0.9 * imuno + 0.7 * renal + 0.7 * hepat + 0.5 * hemat
          + 0.7 * down + 0.4 * diab + 0.4 * obes + 0.4 * pneumo - 0.2 * asma + 0.2 * puer
          + 0.8 * noso + np.array([0, 0.6, 0.5, 0.0, -0.2, 0.1])[regiao] + 0.8 * indig
          + 0.2 * dep + 0.2 * rural + 0.5 * saturacao + 0.4 * desc_resp + 0.3 * dispneia
          - 0.1 * febre - 0.2 * tosse - 0.3 * garganta - 0.4 * perd_olft - 0.2 * perd_pala
          + 0.1 * (period == 2) - 0.3 * inc)
    target = 0.075
    lo, hi = -15.0, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sig(mid + lp).mean() < target:
            lo = mid
        else:
            hi = mid
    prob = sig(0.5 * (lo + hi) + lp)
    outcome = (rng.random(n) < prob).astype(int)

    # ---------------- recording model (separate stream) ----------------
    q = (0.8 * rr.normal(0, 1, n) + np.array([0, -0.4, -0.3, 0.1, 0.4, 0.0])[regiao]
         + np.array([-0.5, 0.0, 0.2])[period] + 0.25 * outcome + 0.15 * np.clip(S, -2, 3))

    data = {}
    data['idade'] = idade.astype(float)
    data['sexo_masc'] = sexo.astype(float)
    data['regiao'] = regiao.astype(float)
    data['outcome'] = outcome.astype(float)

    def with_miss(v, m):
        a = v.astype(float).copy()
        a[m] = np.nan
        return a

    p = sig(-1.6 - 0.6 * q + 0.4 * (regiao == 3))
    p = np.where(raca == 5, 0.4 * p, p)
    data['raca'] = with_miss(raca, rr.random(n) < p)

    p = np.where(idade < 6, 0.97, np.where(idade < 12, sig(1.3 - 0.6 * q), sig(0.5 - 0.7 * q)))
    data['escolaridade'] = with_miss(esc, rr.random(n) < p)

    data['zona_urbana'] = with_miss(zona, rr.random(n) < sig(-2.4 - 0.6 * q))
    data['nosocomial'] = with_miss(noso, rr.random(n) < sig(-1.1 - 0.7 * q - 1.0 * noso))

    comorbs = [('cardiopati', cardio), ('hematologi', hemat), ('sind_down', down), ('hepatica', hepat),
               ('asma', asma), ('diabetes', diab), ('neurologic', neuro), ('pneumopati', pneumo),
               ('imunodepre', imuno), ('renal', renal), ('obesidade', obes), ('puerpera', puer)]
    anyc = (ncom > 0) | (puer == 1)
    explicit_no = rr.random(n) < sig(-0.5 + 0.7 * q)
    for col, v in comorbs:
        uu = rr.random(n)
        rec_pos = uu < sig(2.2 + 0.5 * q)
        rec_abs_any = uu < sig(-0.3 + 0.7 * q)
        rec_abs_none = explicit_no & (uu < 0.88)
        recorded = np.where(v == 1, rec_pos, np.where(anyc, rec_abs_any, rec_abs_none))
        data[col] = with_miss(v, ~recorded)

    symptoms = [('febre', febre, -2.4), ('tosse', tosse, -2.3), ('garganta', garganta, -1.6),
                ('dispneia', dispneia, -2.2), ('desc_resp', desc_resp, -1.8), ('saturacao', saturacao, -1.5),
                ('diarreia', diarreia, -1.4), ('vomito', vomito, -1.4), ('dor_abd', dor_abd, -1.2),
                ('fadiga', fadiga, -1.2), ('perd_olft', perd_olft, -1.0), ('perd_pala', perd_pala, -1.0)]
    new_fields = {'dor_abd', 'fadiga', 'perd_olft', 'perd_pala'}
    lazy = rr.normal(0, 0.7, n)
    sec_blank = rr.random(n) < sig(-3.6 - 0.5 * q)
    for col, v, m in symptoms:
        p = sig(m - 0.7 * q + lazy - 1.1 * v)
        mi = sec_blank | (rr.random(n) < p)
        if col in new_fields:
            mi = mi | (period == 0)
        data[col] = with_miss(v, mi)

    strcols = []
    for c in COLS:
        a = data[c]
        s = np.nan_to_num(a, nan=-1).astype(int).astype(str)
        s = np.where(np.isnan(a), '', s)
        strcols.append(s.tolist())
    with open(out, 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(COLS)
        wr.writerows(zip(*strcols))


if __name__ == '__main__':
    main()
