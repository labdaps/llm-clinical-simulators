import sys
import numpy as np


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20070101)   # biological / clinical stream
    rrec = np.random.default_rng(99119)     # recording (missingness) stream

    def bern(logit):
        return (rng.random(n) < expit(logit)).astype(int)

    # ---------------- setting: year and region ----------------
    years = np.arange(2007, 2020)
    wy = np.array([3600, 3900, 3900, 3700, 3900, 3300, 3300, 3500, 3400, 3300, 4300, 3500, 2500], float)
    year = rng.choice(years, size=n, p=wy / wy.sum())
    t = (year - 2007) / 12.0
    preg = np.array([0.17, 0.55, 0.19, 0.005, 0.085])
    preg = preg / preg.sum()
    reg = rng.choice(np.arange(1, 6), size=n, p=preg)

    # ---------------- age group (shift to adults over the period) ----------------
    p0 = np.array([0.11, 0.31, 0.11, 0.08, 0.18, 0.14, 0.07])
    p1 = np.array([0.09, 0.22, 0.08, 0.08, 0.23, 0.19, 0.11])
    p0 = p0 / p0.sum()
    p1 = p1 / p1.sum()
    P = (1 - t)[:, None] * p0[None, :] + t[:, None] * p1[None, :]
    cum = np.cumsum(P, axis=1)
    u = rng.random(n)
    g = np.minimum((u[:, None] > cum).sum(axis=1), 6)
    months = rng.integers(2, 12, size=n) + rng.random(n)
    a0 = np.clip(np.round(months / 12.0, 2), 0.08, 0.99)
    a1 = rng.choice(np.array([1, 2, 3, 4]), size=n, p=[0.32, 0.28, 0.22, 0.18]).astype(float)
    a2 = rng.integers(5, 10, size=n).astype(float)
    a3 = rng.integers(10, 20, size=n).astype(float)
    a4 = rng.integers(20, 40, size=n).astype(float)
    a5 = rng.integers(40, 60, size=n).astype(float)
    a6 = np.minimum(60 + np.floor(rng.exponential(8.0, size=n)), 98).astype(float)
    age = np.select([g == 0, g == 1, g == 2, g == 3, g == 4, g == 5, g == 6], [a0, a1, a2, a3, a4, a5, a6])
    child = (g <= 2).astype(float)
    adult = (g >= 4).astype(float)

    # ---------------- sex ----------------
    pm = np.array([0.52, 0.52, 0.53, 0.58, 0.72, 0.74, 0.68])[g]
    male = (rng.random(n) < pm).astype(int)

    # ---------------- race by region ----------------
    R = np.array([
        [0.10, 0.05, 0.01, 0.80, 0.04],
        [0.10, 0.09, 0.01, 0.80, 0.003],
        [0.30, 0.12, 0.01, 0.57, 0.001],
        [0.75, 0.08, 0.01, 0.15, 0.01],
        [0.22, 0.08, 0.01, 0.66, 0.03]])
    R = R / R.sum(axis=1, keepdims=True)
    cr = np.cumsum(R[reg - 1], axis=1)
    ur = rng.random(n)
    race = np.minimum((ur[:, None] > cr).sum(axis=1), 4) + 1

    # ---------------- latent social vulnerability ----------------
    rshift = np.array([0.4, 0.3, -0.3, -0.4, -0.1])
    raceshift = np.array([-0.2, 0.15, -0.1, 0.15, 0.8])
    vuln = 0.8 * rng.standard_normal(n) + rshift[reg - 1] + raceshift[race - 1]

    # ---------------- HIV co-infection ----------------
    hbase = np.array([-6.5, -6.5, -6.0, -3.8, -2.2, -2.3, -3.5])[g]
    hreg = np.array([-0.3, 0.0, 0.4, 0.5, 0.3])[reg - 1]
    hiv = bern(hbase + 0.5 * male * (g >= 3) + hreg + 0.6 * t)

    # ---------------- illness duration, malnutrition, severity ----------------
    ldur = 0.6 * rng.standard_normal(n) + 0.15 * vuln + 0.2 * (reg == 1) + 0.1 * adult + 0.2 * hiv
    malnut = 0.6 * vuln + 0.4 * ldur + 0.8 * rng.standard_normal(n) + 0.3 * (g <= 1)
    sage = np.array([0.4, 0.0, -0.2, -0.1, 0.1, 0.3, 0.6])[g]
    S = rng.standard_normal(n) + 0.25 * vuln + 0.35 * ldur + 0.3 * malnut + sage + 0.5 * hiv

    # ---------------- clinical signs ----------------
    febre = bern(2.7 + 0.2 * S - 0.5 * hiv)
    fraq = bern(1.0 + 0.5 * S + 0.5 * (g >= 3))
    edema = bern(-1.5 + 0.6 * S + 0.4 * malnut)
    emag = bern(0.7 + 0.6 * ldur + 0.3 * malnut + 0.3 * (g >= 3) + 0.3 * hiv)
    tosse = bern(-0.3 + 0.3 * S + 0.3 * child)
    pal = bern(1.1 + 0.5 * S + 0.2 * malnut)
    espl = bern(1.9 + 0.6 * ldur + 0.3 * child - 0.3 * hiv)
    infec = bern(-1.7 + 0.6 * S + 0.3 * hiv + 0.2 * (g == 0))
    hem = bern(-2.1 + 0.7 * S)
    hep = bern(0.8 + 0.3 * S + 0.5 * child)
    ict = bern(-2.2 + 0.6 * S + 0.4 * adult)

    # ---------------- outcome ----------------
    aeff = np.array([0.8, 0.0, -0.4, -0.1, 0.5, 1.1, 1.9])[g]
    regeff = np.array([0.0, 0.1, 0.15, 0.0, 0.1])[reg - 1]
    lp = (aeff + 0.9 * S + 0.7 * hiv + 0.75 * hem + 0.6 * ict + 0.35 * edema + 0.55 * infec
          + 0.35 * fraq + 0.2 * pal + 0.15 * male + 0.2 * tosse - 0.1 * febre - 0.15 * espl
          + 0.1 * hep + regeff + 0.15 * t)
    target = 0.075
    lo, hi = -20.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if expit(mid + lp).mean() > target:
            hi = mid
        else:
            lo = mid
    b0 = 0.5 * (lo + hi)
    y = (rng.random(n) < expit(b0 + lp)).astype(int)

    # ---------------- recording model (separate stream) ----------------
    pref = np.array([0.45, 0.45, 0.6, 0.6, 0.5])[reg - 1]
    ref = (rrec.random(n) < pref).astype(float)
    qreg = np.array([-0.3, -0.2, 0.1, 0.1, 0.0])[reg - 1]
    q = 0.7 * rrec.standard_normal(n) + 0.5 * ref + qreg + 0.8 * t
    sloppy = rrec.standard_normal(n)
    death = y.astype(float)

    block = rrec.random(n) < expit(-3.3 - 0.8 * q + 0.6 * death + 0.6 * sloppy)

    def item_missing(v, base):
        lg = base - 0.6 * q + 0.4 * (v == 0) + 0.3 * death + 0.8 * sloppy
        return block | (rrec.random(n) < expit(lg))

    signs = [
        ('febre', febre, -4.2), ('fraqueza', fraq, -3.7), ('edema', edema, -3.3),
        ('emagrecimento', emag, -3.5), ('tosse_diarreia', tosse, -3.3), ('palidez', pal, -3.6),
        ('esplenomegalia', espl, -3.8), ('quadro_infeccioso', infec, -3.0), ('hemorragia', hem, -3.3),
        ('hepatomegalia', hep, -3.5), ('ictericia', ict, -3.3)]
    sign_str = {}
    for name, v, base in signs:
        m = item_missing(v, base)
        sign_str[name] = np.where(m, '', v.astype(str))

    hreg_m = np.array([0.3, 0.3, 0.0, 0.0, 0.1])[reg - 1]
    hiv_m = rrec.random(n) < expit(-1.2 - 1.6 * t - 0.7 * q + 0.9 * child + 0.5 * death
                                   + hreg_m - 1.5 * hiv + 0.4 * sloppy + 0.6 * block)
    hiv_s = np.where(hiv_m, '', hiv.astype(str))
    race_m = rrec.random(n) < expit(-2.6 - 0.5 * q - 0.8 * t + 0.3 * (reg == 3) + 0.3 * sloppy)
    race_s = np.where(race_m, '', race.astype(str))

    age_s = [('%.2f' % a) if a < 1 else str(int(a)) for a in age]
    header = ['idade', 'sexo_masc', 'raca', 'regiao', 'febre', 'fraqueza', 'edema', 'emagrecimento',
              'tosse_diarreia', 'palidez', 'esplenomegalia', 'quadro_infeccioso', 'hemorragia',
              'hepatomegalia', 'ictericia', 'coinfeccao_hiv', 'outcome']
    cols = [age_s, male.astype(str), race_s, reg.astype(str)]
    for name, _, _ in signs:
        cols.append(sign_str[name])
    cols.append(hiv_s)
    cols.append(y.astype(str))
    with open(out, 'w', newline='') as f:
        f.write(','.join(header) + '\n')
        for i in range(n):
            f.write(','.join(str(c[i]) for c in cols) + '\n')


if __name__ == '__main__':
    main()
