import sys
import math
import numpy as np

HEADER = ['idade_mae', 'estado_civil', 'escolaridade', 'raca', 'qtdfilvivo', 'qtdfilmort', 'qtdgestant', 'qtdpartnor', 'qtdpartces', 'gravidez_multipla', 'consultas_prenatal', 'mes_inicio_prenatal', 'outcome']

# median birth weight (g) by completed gestational week, both sexes
MED = {22: 500, 23: 580, 24: 660, 25: 770, 26: 880, 27: 1000, 28: 1130, 29: 1280, 30: 1450, 31: 1630, 32: 1820, 33: 2030, 34: 2250, 35: 2480, 36: 2700, 37: 2930, 38: 3130, 39: 3280, 40: 3400, 41: 3480, 42: 3520}
PT_W = list(range(22, 37))
_pt = np.array([0.8, 1, 1.2, 1.3, 1.5, 1.7, 2, 2.3, 2.8, 3.5, 5, 7, 12, 20, 38], dtype=float)
PT_P = _pt / _pt.sum()
TERM_W = [37, 38, 39, 40, 41, 42]
TERM_SUS = np.array([0.09, 0.23, 0.33, 0.21, 0.12, 0.02])
TERM_PRIV = np.array([0.16, 0.34, 0.30, 0.14, 0.05, 0.01])
TERM_SUS = TERM_SUS / TERM_SUS.sum()
TERM_PRIV = TERM_PRIV / TERM_PRIV.sum()


def lg(x):
    return 1.0 / (1.0 + math.exp(-x))


def clip(x, a, b):
    return max(a, min(b, x))


def sched(s, g):
    # Brazilian schedule: monthly to 28w, fortnightly to 36w, weekly after
    n = 0
    w = s
    while w < g:
        n += 1
        if w < 28:
            w += 4
        elif w < 36:
            w += 2
        else:
            w += 1
    return n


def fmt(v, miss):
    if miss or v is None:
        return ''
    return str(int(v))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20190101)
    rrec = np.random.default_rng(55501)
    rows = []
    while len(rows) < n:
        # ---------- context latents ----------
        u = rng.random()
        if u < 0.48:
            region = 'metro'
            rmean = 0.05
        elif u < 0.93:
            region = 'interior'
            rmean = 0.0
        else:
            region = 'litoral'
            rmean = -0.3
        year = int(rng.choice([2019, 2020, 2021, 2022, 2023], p=[0.215, 0.205, 0.200, 0.192, 0.188]))
        covid = 1 if year in (2020, 2021) else 0
        ses = rng.normal(rmean, 1.0)
        private = 1 if rng.random() < lg(-0.9 + 1.3 * ses + (0.2 if region == 'metro' else 0.0)) else 0
        # ---------- mother ----------
        age = int(round(clip(rng.normal(28 + 2.0 * ses, 6.0), 12, 50)))
        teen = 1 if age < 18 else 0
        e = 1.3 * ses + 0.04 * (age - 27) + rng.normal()
        esc = sum(1 for t in (-4.5, -3.13, -1.63, 0.95, 1.33) if e > t)
        if age < 15:
            esc = min(esc, 2)
        elif age < 18:
            esc = min(esc, 3)
        elif age < 22:
            esc = min(esc, 4)
        u = rng.random()
        pa = 0.008 * math.exp(0.4 * ses)
        if u < pa:
            raca = 3
        elif u < pa + 0.002:
            raca = 5
        else:
            adj = 0.25 if region == 'interior' else (-0.3 if region == 'litoral' else 0.0)
            if rng.random() < lg(0.05 + 0.75 * ses + adj):
                raca = 1
            else:
                raca = 2 if rng.random() < 0.16 else 4
        lw = np.array([
            0.2 + 1.0 * (age < 20) - 0.35 * ses,
            -0.4 + 0.7 * ses + 0.05 * (age - 27) - 1.5 * (age < 18),
            -6.0 + 0.06 * (age - 27),
            -3.6 + 0.06 * (age - 27),
            0.0 - 0.15 * ses])
        pw = np.exp(lw - lw.max())
        pw = pw / pw.sum()
        civ = int(rng.choice(5, p=pw)) + 1
        # ---------- obstetric history ----------
        lam = max(0.03, (age - 15.5) * 0.11) * math.exp(-0.3 * ses) * rng.gamma(3.0, 1.0 / 3.0)
        G = int(min(rng.poisson(lam), 14))
        L = D = still = ces = vag = 0
        ploss = clip(0.12 + 0.004 * (age - 28), 0.06, 0.3)
        for _ in range(G):
            if rng.random() < ploss:
                L += 1
            else:
                D += 1
                if rng.random() < 0.012:
                    still += 1
                if ces > 0:
                    pc = 0.85
                elif vag > 0:
                    pc = lg(-1.6 + 1.3 * private)
                else:
                    pc = lg(-0.25 + 1.6 * private + 0.3 * ses)
                if rng.random() < pc:
                    ces += 1
                else:
                    vag += 1
        filvivo = D - still
        filmort = L + still
        nullip = 1 if D == 0 else 0
        # ---------- multiple pregnancy ----------
        nb = 1
        if rng.random() < lg(-4.65 + 0.05 * (age - 28) + 0.35 * private + 0.08 * min(G, 4)):
            nb = 3 if rng.random() < 0.03 else 2
        mult = 1 if nb > 1 else 0
        # ---------- clinical latents ----------
        hyp = 1 if rng.random() < lg(-2.9 + 0.5 * (age >= 35) + 0.5 * (age >= 40) + 0.45 * nullip + 0.35 * (raca == 2) + 0.8 * mult - 0.1 * ses + 0.3 * teen) else 0
        gdm = 1 if rng.random() < lg(-2.9 + 0.07 * (age - 28) + 0.3 * mult) else 0
        smoke = 1 if rng.random() < lg(-2.7 - 0.6 * ses + 0.5 * (civ == 1) + 0.2 * (raca == 2)) else 0
        infect = 1 if rng.random() < lg(-2.3 - 0.4 * ses + 0.3 * teen) else 0
        frail = rng.normal(0, 0.5)
        # ---------- gestational age (latent, not recorded) ----------
        pl = (-2.5 + 0.35 * teen + 0.12 * (18 <= age < 20) + 0.2 * (35 <= age < 40) + 0.45 * (age >= 40)
              + 0.7 * hyp + 0.3 * gdm + 0.35 * smoke + 0.35 * infect + 0.12 * min(filmort, 3)
              + 0.15 * (ces > 0) + 0.15 * private + 0.15 * (raca == 2) - 0.12 * ses + frail)
        if nb == 2:
            pl += 2.6
        elif nb == 3:
            pl += 3.6
        if rng.random() < lg(pl):
            ga = int(rng.choice(PT_W, p=PT_P))
        else:
            if nb == 3:
                ga = 37
            elif nb == 2:
                ga = int(rng.choice([37, 38, 39], p=[0.55, 0.35, 0.10]))
            else:
                ga = int(rng.choice(TERM_W, p=(TERM_PRIV if private else TERM_SUS)))
        # ---------- antenatal care ----------
        noprenat = rng.random() < lg(-4.5 - 0.6 * ses + 0.7 * teen + 1.4 * smoke + 0.4 * (civ == 1))
        if noprenat:
            visits = 0
            month = None
        else:
            m = math.exp(-0.3 * ses + 0.35 * teen + 0.2 * (age < 20) - 0.2 * private + 0.3 * smoke + 0.15 * (G >= 4) + 0.1 * covid)
            s = 3.5 + rng.gamma(2.0, 2.7 * m)
            s = min(s, ga - 1.5)
            month = int(min(9, max(1, math.ceil(s / 4.345))))
            a = 0.82 + 0.07 * ses + 0.08 * private - 0.06 * covid - 0.06 * teen + 0.12 * (hyp or gdm) - 0.1 * smoke + rng.normal(0, 0.12)
            a = clip(a, 0.25, 1.5)
            visits = int(clip(max(1, rng.poisson(a * sched(s, ga))), 1, 40))
        # ---------- fetal growth and outcome ----------
        mu = (0.05 - 0.35 * smoke - 0.45 * hyp + 0.2 * gdm - 0.15 * nullip + 0.04 * min(D, 4) + 0.06 * ses
              - 0.15 * teen - 0.1 * (age >= 40) - 0.1 * (raca == 2) - 0.2 * (raca == 3) - 0.1 * infect)
        if nb == 2:
            mu -= 0.85
        elif nb == 3:
            mu -= 1.3
        shared = rng.normal()
        sd = 0.12 if ga >= 37 else 0.15
        babies = []
        for _ in range(nb):
            male = rng.random() < 0.512
            if nb == 1:
                z = mu + (0.1 if male else -0.1) + shared
            else:
                z = mu + (0.1 if male else -0.1) + 0.75 * shared + 0.66 * rng.normal()
            w = max(300.0, MED[ga] * math.exp(sd * z))
            babies.append(1 if w < 2500 else 0)
        # ---------- recording model (separate stream) ----------
        q = rrec.normal(0.1 * (year - 2021) - 0.3 * (region == 'litoral') - 0.1 * (region == 'metro' and not private), 0.7)
        mq = math.exp(-0.9 * q)
        lowses = 1.4 if ses < -1 else 1.0
        m_age = rrec.random() < 0.0003
        m_civ = rrec.random() < 0.010 * mq * lowses
        m_esc = rrec.random() < 0.013 * mq * lowses
        m_raca = rrec.random() < 0.012 * mq * (1.6 if private else 1.0)
        block = rrec.random() < 0.012 * mq * lowses
        m_fv = block or rrec.random() < 0.012 * mq * (1.5 if filvivo == 0 else 1.0)
        m_fm = block or rrec.random() < 0.03 * mq * (2.5 if filmort == 0 else 1.0)
        m_ge = block or rrec.random() < 0.012 * mq * (1.5 if G == 0 else 1.0)
        m_pn = block or rrec.random() < 0.02 * mq * (1.8 if vag == 0 else 1.0)
        m_pc = block or rrec.random() < 0.02 * mq * (1.8 if ces == 0 else 1.0)
        m_gm = rrec.random() < 0.002 * mq
        m_co = rrec.random() < 0.004 * mq * (4.0 if noprenat else 1.0)
        if month is None:
            m_me = True
        else:
            m_me = rrec.random() < 0.025 * mq * (1.5 if month >= 6 else 1.0) * lowses
            if m_co and rrec.random() < 0.7:
                m_me = True
        for y in babies:
            rows.append([
                fmt(age, m_age), fmt(civ, m_civ), fmt(esc, m_esc), fmt(raca, m_raca),
                fmt(filvivo, m_fv), fmt(filmort, m_fm), fmt(G, m_ge), fmt(vag, m_pn), fmt(ces, m_pc),
                fmt(mult, m_gm), fmt(visits, m_co), fmt(month, m_me), str(int(y))])
    perm = rng.permutation(len(rows))[:n]
    with open(out, 'w', newline='') as f:
        f.write(','.join(HEADER) + '\n')
        for i in perm:
            f.write(','.join(rows[int(i)]) + '\n')


if __name__ == '__main__':
    main()
