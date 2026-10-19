import sys
import numpy as np

COLS = ['idade','sexo_masc','raca','escolaridade','regiao','zona_urbana','nosocomial',
        'cardiopati','hematologi','sind_down','hepatica','asma','diabetes','neurologic','pneumopati',
        'imunodepre','renal','obesidade','puerpera','febre','tosse','garganta','dispneia','desc_resp',
        'saturacao','diarreia','vomito','dor_abd','fadiga','perd_olft','perd_pala','outcome']


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def bern(rng, p):
    p = np.asarray(p, dtype=float)
    return (rng.random(p.shape) < p).astype(int)


def cat_rows(rng, P):
    P = np.asarray(P, dtype=float)
    P = P / P.sum(axis=1, keepdims=True)
    cum = np.cumsum(P, axis=1)
    u = rng.random(P.shape[0])[:, None]
    idx = (u > cum).sum(axis=1)
    return np.minimum(idx, P.shape[1] - 1)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    path = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20200216)
    rrec = np.random.default_rng(55501)

    # ---------------- period (month index 0 = Feb 2020 ... 15 = May 2021)
    mw = np.array([0.2, 1, 3, 6, 8, 9, 7, 5, 4, 5, 6, 6, 6, 9, 8, 6.0])
    month = rng.choice(16, size=n, p=mw / mw.sum())
    wave2 = (month >= 11).astype(int)
    early = month <= 4

    # ---------------- region (epidemic moved from North/Northeast to South over time)
    RP_early = np.array([.14, .30, .42, .05, .09])
    RP_mid = np.array([.07, .22, .44, .14, .13])
    RP_w2 = np.array([.08, .22, .40, .17, .13])
    P = np.where(early[:, None], RP_early[None, :], np.where((wave2 == 1)[:, None], RP_w2[None, :], RP_mid[None, :]))
    reg = cat_rows(rng, P) + 1
    rN = (reg == 1).astype(float)
    rNE = (reg == 2).astype(float)

    # ---------------- social context
    dep = np.array([0, .6, .5, -.2, -.4, 0.0])[reg] + rng.normal(0, 1, n)
    rural = bern(rng, expit(-2.4 + 0.6 * dep + 0.4 * np.maximum(rN, rNE)))
    RB = np.array([[.15, .06, .01, .70, .08],
                   [.20, .09, .01, .69, .01],
                   [.50, .09, .01, .395, .005],
                   [.78, .05, .01, .155, .005],
                   [.35, .07, .01, .55, .02]])[reg - 1].copy()
    RB[:, 0] *= np.exp(-0.3 * dep)
    RB[:, 1] *= np.exp(0.1 * dep)
    RB[:, 4] *= np.exp(1.2 * rural)
    race = cat_rows(rng, RB) + 1
    padj = np.array([-0.3, -0.2, 0.3, 0.2, 0.0])[reg - 1]
    private = bern(rng, expit(-1.0 - 0.8 * dep + padj))

    # ---------------- age and sex
    aw = np.array([26, 8, 5, 4, 3.5, 2.6, 2.4, 2.3, 2.3, 2.4, 2.5, 2.7, 3.0, 3.4, 3.8, 4.2, 4.6, 5.0, 5.3, 5.5])
    age = rng.choice(20, size=n, p=aw / aw.sum())
    sex = bern(rng, np.where(age >= 12, 0.46, 0.54))
    a0 = (age == 0).astype(float)
    a511 = ((age >= 5) & (age <= 11)).astype(float)
    a12 = (age >= 12).astype(float)

    # ---------------- comorbid state (latent frailty f)
    f = rng.normal(0, 1, n)
    down = bern(rng, expit(-5.3 + 0.8 * f))
    cardio = bern(rng, expit(-3.7 + 0.9 * f + 0.6 * a0 + 1.8 * down))
    neuro = bern(rng, expit(-3.4 + 1.0 * f + 0.3 * ((age >= 1) & (age <= 11)) + 0.8 * down))
    immuno = bern(rng, expit(-3.6 + 0.9 * f + 0.4 * (age >= 2)))
    renal = bern(rng, expit(-4.7 + 0.9 * f + 0.4 * (age >= 5)))
    hemat = bern(rng, expit(-4.6 + 0.8 * f + 0.8 * (race == 2) + 0.3 * (race == 4)))
    hep = bern(rng, expit(-5.3 + 0.8 * f))
    pneumo = bern(rng, expit(-4.4 + 0.9 * f + 0.5 * (age < 2) + 0.5 * neuro))
    asma = bern(rng, expit(-4.0 + 0.3 * f + 1.1 * (age >= 2)))
    diab = bern(rng, expit(-6.2 + 0.5 * f + 2.0 * (age >= 10)))
    obes = bern(rng, expit(-5.3 + 0.3 * f + 1.2 * ((age >= 5) & (age <= 9)) + 2.5 * (age >= 10)))
    fem_adol = ((sex == 0) & (age >= 12)).astype(int)
    puerp = bern(rng, expit(-5.0 + 0.35 * (age - 12) + 0.3 * dep)) * fem_adol
    noso = bern(rng, expit(-3.7 + 0.5 * f + 0.7 * a0 + 0.5 * immuno + 0.3 * cardio))

    # ---------------- clinical subtype: GI / inflammatory predominant presentation
    g = bern(rng, expit(-2.1 + 0.6 * ((age >= 5) & (age <= 14))))

    # ---------------- latent respiratory severity at admission
    cb = (0.5 * neuro + 0.6 * immuno + 0.5 * cardio + 0.5 * renal + 0.4 * obes + 0.4 * pneumo +
          0.3 * hemat + 0.5 * down + 0.4 * hep + 0.3 * diab + 0.1 * asma + 0.3 * puerp)
    access = np.array([0.25, 0.2, 0.0, -0.05, 0.05])[reg - 1]
    mu = (0.3 * a0 - 0.1 * a511 + 0.2 * a12 + 0.4 * cb + 0.2 * dep + access + 0.15 * wave2 +
          0.3 * noso - 0.2 * private)
    s = mu + rng.normal(0, 1, n)

    # ---------------- signs and symptoms (true state)
    febre = bern(rng, expit(0.6 + 0.3 * (age < 5) + 0.8 * g + 0.1 * s - 0.3 * immuno))
    tosse = bern(rng, expit(0.1 + 0.3 * s - 0.3 * g + 0.3 * asma - 0.1 * a0))
    garganta = bern(rng, expit(-2.6 + 1.3 * (age >= 5) + 0.3 * (age >= 12) - 0.2 * s - 2.0 * (age < 2)))
    dispneia = bern(rng, expit(-0.2 + 1.0 * s + 0.5 * asma - 0.5 * g))
    desc = bern(rng, expit(-0.7 + 1.1 * s + 0.3 * (age < 2) + 0.3 * asma - 0.4 * g))
    sat = bern(rng, expit(-0.9 + 1.2 * s + 0.2 * pneumo))
    diarr = bern(rng, expit(-2.0 + 1.2 * g + 0.2 * (age < 5)))
    vomit = bern(rng, expit(-1.6 + 1.3 * g + 0.3 * (age < 5)))
    dorabd = bern(rng, expit(-2.6 + 1.6 * g + 0.8 * (age >= 5) - 1.0 * (age < 2)))
    fadiga = bern(rng, expit(-2.2 + 0.9 * (age >= 10) + 0.3 * s - 1.0 * (age < 3)))
    lo = np.where(age < 5, -6.0, np.where(age < 8, -4.0, -2.6 + 0.5 * (age >= 13))) - 0.3 * s
    olft = bern(rng, expit(lo))
    pala = np.where(olft == 1, bern(rng, np.full(n, 0.7)), bern(rng, expit(lo - 0.8)))

    # ---------------- schooling (true)
    d = rng.poisson(0.3 + 0.4 * np.clip(dep, 0, None))
    grade = age - 6 - d
    esc = np.where(grade <= 0, 0, np.where(grade <= 5, 1, np.where(grade <= 9, 2, 3)))
    esc = np.where((grade >= 13) & (rng.random(n) < 0.4), 4, esc)
    esc = np.where((neuro == 1) & (rng.random(n) < 0.35), 0, esc)

    # ---------------- outcome: in-hospital death
    indig = (race == 5).astype(float)
    racc = np.array([0.4, 0.35, 0.0, -0.1, 0.1])[reg - 1]
    lp = (1.1 * s + 0.6 * neuro + 0.9 * immuno + 0.5 * cardio + 0.7 * renal + 0.4 * obes +
          0.3 * pneumo + 0.3 * hemat + 0.6 * down + 0.7 * hep + 0.4 * diab - 0.4 * asma +
          0.4 * puerp + 0.6 * noso + 0.5 * a0 + 0.3 * a12 + 0.9 * indig + racc + 0.2 * dep +
          0.2 * rural - 0.4 * private + 0.15 * wave2 + 0.6 * sat + 0.4 * desc -
          0.2 * garganta - 0.1 * g - 0.15 * olft)
    target = 0.075
    lo_b, hi_b = -14.0, 4.0
    for _ in range(80):
        mid = 0.5 * (lo_b + hi_b)
        if expit(mid + lp).mean() > target:
            hi_b = mid
        else:
            lo_b = mid
    p = expit(0.5 * (lo_b + hi_b) + lp)
    y = bern(rng, p)

    # ================= recording model (separate stream rrec)
    qreg = np.array([-0.4, -0.2, 0.2, 0.4, 0.0])[reg - 1]
    q = qreg + rrec.normal(0, 0.6, n) + 0.03 * month + 0.3 * y

    M = np.full((n, len(COLS)), -1, dtype=int)

    def put(name, arr):
        M[:, COLS.index(name)] = arr

    put('idade', age)
    put('sexo_masc', sex)
    put('regiao', reg)
    put('outcome', y)

    miss = rrec.random(n) < expit(-1.3 - 0.5 * q + 0.8 * private + 0.3 * (month <= 3))
    put('raca', np.where(miss, -1, race))
    miss = (age < 7) | (rrec.random(n) < expit(0.9 - 0.4 * q + 0.3 * private))
    put('escolaridade', np.where(miss, -1, esc))
    miss = rrec.random(n) < expit(-2.0 - 0.4 * q + 0.4 * private)
    put('zona_urbana', np.where(miss, -1, 1 - rural))
    miss = rrec.random(n) < expit(-1.0 - 0.5 * q + 0.3 * private - 0.3 * noso)
    put('nosocomial', np.where(miss, -1, noso))

    # comorbidity block: 'fator de risco' gate, absent items often left blank
    com_names = ['cardiopati', 'hematologi', 'sind_down', 'hepatica', 'asma', 'diabetes', 'neurologic',
                 'pneumopati', 'imunodepre', 'renal', 'obesidade', 'puerpera']
    com_true = np.column_stack([cardio, hemat, down, hep, asma, diab, neuro, pneumo, immuno, renal, obes, puerp])
    anycom = com_true.max(axis=1) == 1
    u1 = rrec.random(n)
    declared = anycom & (u1 < 0.92)
    u2 = rrec.random(n)
    zero_mode = np.where(anycom, u2 < expit(-0.3 + 0.5 * q), u2 < expit(-1.3 + 0.5 * q))
    zero_ok = zero_mode & ((~anycom) | declared)
    for j, name in enumerate(com_names):
        t = com_true[:, j]
        ua = rrec.random(n)
        ub = rrec.random(n)
        rec = np.where(t == 1, np.where(declared & (ua < 0.93), 1, -1),
                       np.where(zero_ok & (ub < 0.93), 0, -1))
        if name == 'puerpera':
            uc = rrec.random(n)
            extra = ((sex == 1) | (age < 10)) & (uc < 0.5)
            rec = np.where(extra & (rec == 0), -1, rec)
        put(name, rec)

    # symptom block
    blank_all = rrec.random(n) < expit(-3.0 - 0.4 * q)
    zl = 1.0 + 0.5 * q + rrec.normal(0, 0.8, n)
    sym = [('febre', febre, 0.0), ('tosse', tosse, 0.0), ('garganta', garganta, -0.2),
           ('dispneia', dispneia, 0.0), ('desc_resp', desc, -0.1), ('saturacao', sat, -0.5),
           ('diarreia', diarr, -0.2), ('vomito', vomit, -0.2), ('dor_abd', dorabd, -0.3),
           ('fadiga', fadiga, -0.3), ('perd_olft', olft, -0.3), ('perd_pala', pala, -0.3)]
    newitems = ('dor_abd', 'fadiga', 'perd_olft', 'perd_pala')
    for name, t, off in sym:
        ua = rrec.random(n)
        ub = rrec.random(n)
        pz = expit(zl + off)
        rec = np.where(t == 1, np.where(ua < 0.96, 1, -1), np.where(ub < pz, 0, -1))
        if name in newitems:
            uc = rrec.random(n)
            rec = np.where((month <= 5) & (uc < 0.85), -1, rec)
        if name in ('perd_olft', 'perd_pala', 'garganta'):
            ud = rrec.random(n)
            rec = np.where((age < 5) & (rec == 0) & (ud < 0.4), -1, rec)
        rec = np.where(blank_all, -1, rec)
        put(name, rec)

    with open(path, 'w', newline='') as fh:
        fh.write(','.join(COLS) + '\n')
        for row in M.tolist():
            fh.write(','.join('' if v < 0 else str(v) for v in row) + '\n')


if __name__ == '__main__':
    main()
