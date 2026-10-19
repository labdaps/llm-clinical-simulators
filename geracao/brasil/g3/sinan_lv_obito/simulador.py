import sys
import csv
import numpy as np

COLS = ['idade','sexo_masc','raca','regiao','febre','fraqueza','edema','emagrecimento','tosse_diarreia','palidez','esplenomegalia','quadro_infeccioso','hemorragia','hepatomegalia','ictericia','coinfeccao_hiv','outcome']
SIGNS = ['febre','fraqueza','edema','emagrecimento','tosse_diarreia','palidez','esplenomegalia','quadro_infeccioso','hemorragia','hepatomegalia','ictericia']


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def lg(p):
    return float(np.log(p / (1.0 - p)))


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20240607)
    rrec = np.random.default_rng(777123)

    # ---------------- context latents ----------------
    year = rng.integers(2007, 2020, N)
    t = (year - 2007) / 12.0
    regiao = rng.choice(5, size=N, p=[0.17, 0.55, 0.19, 0.01, 0.08]) + 1

    # age group shares shift from children to adults over the period
    p0 = 0.09 - 0.02 * t
    p1 = 0.30 - 0.10 * t
    p2 = 0.12 - 0.03 * t
    p3 = 0.33 + 0.09 * t
    p4 = 0.16 + 0.06 * t
    P = np.stack([p0, p1, p2, p3, p4], axis=1)
    southlike = np.isin(regiao, [3, 4, 5])
    P[southlike, :3] *= 0.7
    P = P / P.sum(axis=1, keepdims=True)
    cum = np.cumsum(P, axis=1)
    u = rng.random(N)
    g = (u[:, None] > cum).sum(axis=1)
    g = np.minimum(g, 4)

    idade = np.zeros(N)
    m0 = g == 0
    idade[m0] = np.round(rng.integers(1, 12, m0.sum()) / 12.0, 2)
    m1 = g == 1
    idade[m1] = rng.integers(1, 5, m1.sum())
    m2 = g == 2
    idade[m2] = rng.integers(5, 15, m2.sum())
    m3 = g == 3
    idade[m3] = 15 + np.floor(rng.beta(1.3, 1.8, m3.sum()) * 35)
    m4 = g == 4
    idade[m4] = np.minimum(50 + np.floor(rng.exponential(11.0, m4.sum())), 98)

    child = idade < 15
    infant = g == 0
    old = g == 4

    pmale = np.where(child, 0.52, np.where(old, 0.65, 0.72))
    sexo = (rng.random(N) < pmale).astype(int)

    race_p = {1: [0.10, 0.06, 0.01, 0.80, 0.03], 2: [0.12, 0.09, 0.01, 0.77, 0.01],
              3: [0.30, 0.12, 0.01, 0.56, 0.01], 4: [0.70, 0.05, 0.01, 0.23, 0.01],
              5: [0.22, 0.08, 0.01, 0.66, 0.03]}
    raca = np.zeros(N, dtype=int)
    for r, pr in race_p.items():
        m = regiao == r
        raca[m] = rng.choice(5, size=m.sum(), p=pr) + 1

    # social vulnerability latent
    V = rng.normal(0, 1, N) + 0.3 * np.isin(regiao, [1, 2]) + 0.2 * np.isin(raca, [2, 4, 5])

    # HIV co-infection (true state)
    adult = ~child
    hl = -3.3 + 0.8 * sexo + 0.08 * (year - 2007) + 0.4 * southlike - 0.5 * old + 0.3 * ((idade >= 25) & (idade <= 45))
    hl = np.where(adult, hl, -6.0)
    hiv = (rng.random(N) < sig(hl)).astype(int)

    # diagnostic delay, malnutrition, severity
    D = rng.gamma(2.0, 1.0, N) * np.exp(0.15 * V)
    M = rng.normal(0, 1, N) + 0.4 * V + 0.5 * hiv + 0.3 * (g <= 1)
    S = (0.8 * rng.normal(0, 1, N) + 0.35 * (D - 2.0) / 1.4 + 0.25 * V + 0.6 * hiv
         + 0.5 * infant + 0.02 * np.maximum(idade - 50, 0) + 0.2 * M)
    S = (S - S.mean()) / S.std()

    # ---------------- clinical signs (true) ----------------
    lin = {
        'febre': lg(0.93) + 0.1 * S - 0.5 * hiv + 0.3 * child,
        'fraqueza': lg(0.78) + 0.6 * S + 0.3 * old,
        'edema': lg(0.20) + 0.7 * S + 0.5 * M + 0.4 * old,
        'emagrecimento': lg(0.72) + 0.4 * S + 0.6 * M + 0.5 * (g >= 3) - 0.3 * infant,
        'tosse_diarreia': lg(0.42) + 0.3 * S + 0.3 * child + 0.4 * hiv,
        'palidez': lg(0.80) + 0.5 * S + 0.2 * M,
        'esplenomegalia': lg(0.88) + 0.1 * S - 0.6 * hiv + 0.2 * child,
        'quadro_infeccioso': lg(0.16) + 0.6 * S + 0.3 * M + 0.3 * infant + 0.3 * hiv,
        'hemorragia': lg(0.10) + 0.8 * S,
        'hepatomegalia': lg(0.66) + 0.3 * S + 0.3 * child,
        'ictericia': lg(0.11) + 0.8 * S + 0.2 * old,
    }
    X = {}
    for k in SIGNS:
        X[k] = (rng.random(N) < sig(lin[k])).astype(int)

    # ---------------- outcome ----------------
    age_term = np.where(infant, 0.7, np.where(g == 1, -0.2, np.where(g == 2, -0.5,
                        0.045 * np.maximum(idade - 35, 0))))
    reg_term = np.select([regiao == 1, regiao == 3, regiao == 5], [-0.1, 0.2, 0.2], 0.0)
    lp = (age_term + 0.9 * hiv + 1.1 * X['hemorragia'] + 0.9 * X['ictericia'] + 0.5 * X['edema']
          + 0.7 * X['quadro_infeccioso'] + 0.4 * X['fraqueza'] + 0.15 * X['tosse_diarreia']
          + 0.2 * X['palidez'] + 0.15 * X['hepatomegalia'] + 0.05 * X['emagrecimento']
          - 0.3 * X['febre'] - 0.25 * X['esplenomegalia'] + 0.6 * S + 0.2 * M
          + 0.1 * sexo + reg_term - 0.02 * (year - 2013))
    target = 0.075
    lo, hi = -15.0, 5.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if sig(mid + lp).mean() > target:
            hi = mid
        else:
            lo = mid
    b0 = 0.5 * (lo + hi)
    outcome = (rng.random(N) < sig(b0 + lp)).astype(int)

    # ---------------- recording model (separate stream) ----------------
    hosp = (rrec.random(N) < 0.6).astype(int)
    qreg = np.select([regiao == 1, regiao == 2, regiao == 3, regiao == 4], [-0.4, -0.2, 0.3, 0.3], 0.0)
    Q = rrec.normal(0, 1, N) + qreg + 0.05 * (year - 2013) + 0.4 * hosp

    block = rrec.random(N) < sig(-3.4 - 0.6 * Q + 0.5 * outcome)
    onlyyes = rrec.random(N) < sig(-3.3 - 0.5 * Q)
    item_base = {'febre': -4.4, 'fraqueza': -3.9, 'edema': -3.6, 'emagrecimento': -3.8,
                 'tosse_diarreia': -3.4, 'palidez': -3.8, 'esplenomegalia': -4.2,
                 'quadro_infeccioso': -3.3, 'hemorragia': -3.5, 'hepatomegalia': -3.9,
                 'ictericia': -3.5}
    R = {}
    for k in SIGNS:
        v = X[k].astype(float)
        miss = block | (rrec.random(N) < sig(item_base[k] - 0.3 * Q + 0.3 * outcome))
        miss = miss | (onlyyes & (X[k] == 0) & (rrec.random(N) < 0.85))
        v[miss] = np.nan
        R[k] = v

    hm = (-1.3 - 0.12 * (year - 2007) - 0.5 * Q + 0.8 * child + 0.3 * outcome
          - 2.0 * hiv + 1.0 * block - 0.3 * hosp)
    hiv_rec = hiv.astype(float)
    hiv_rec[rrec.random(N) < sig(hm)] = np.nan

    raca_rec = raca.astype(float)
    raca_rec[rrec.random(N) < sig(-2.6 - 0.5 * Q + 0.3 * block)] = np.nan

    # ---------------- write ----------------
    def f01(x):
        return '' if np.isnan(x) else str(int(x))

    with open(out, 'w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(COLS)
        for i in range(N):
            a = idade[i]
            a_s = ('%.2f' % a) if a < 1 else str(int(a))
            row = [a_s, str(int(sexo[i])), f01(raca_rec[i]), str(int(regiao[i]))]
            for k in SIGNS:
                row.append(f01(R[k][i]))
            row.append(f01(hiv_rec[i]))
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == '__main__':
    main()
