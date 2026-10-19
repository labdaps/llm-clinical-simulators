import sys
import numpy as np

HEADER = ['idade','sexo_masc','raca','grupo_dx','dx_cid','urgencia','diabetes','renal_cronica','dpoc','cancer','demencia','hepatopatia','fa_arritmia','obesidade','pneumonia','icc_sec','insuf_renal_aguda','tem_dx_secundario','uf','outcome']


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    p = np.asarray(p, dtype=float)
    return np.log(p / (1.0 - p))


def cat(gen, P):
    P = np.asarray(P, dtype=float)
    P = P / P.sum(axis=1, keepdims=True)
    c = np.cumsum(P, axis=1)
    c[:, -1] = 1.0
    u = gen.random(P.shape[0])
    return (u[:, None] >= c).sum(axis=1)


def lut(d, size=70):
    arr = np.zeros(size)
    for k, v in d.items():
        arr[k] = v
    return arr


def bern(gen, lo):
    return (gen.random(lo.shape[0]) < sig(lo)).astype(float)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20112012)
    rrec = np.random.default_rng(551112)

    # ---------------- hospitals (latent setting) ----------------
    nh = {1: 320, 2: 130, 3: 240, 4: 50}
    st_q = {1: 0.10, 2: -0.30, 3: 0.0, 4: -0.05}
    Hs, Ht, Hv, Hq = [], [], [], []
    for s in (1, 2, 3, 4):
        k = nh[s]
        t = rng.choice(3, size=k, p=[0.15, 0.45, 0.40])  # 0 reference, 1 general, 2 small
        vol = rng.lognormal(0.0, 0.8, size=k) * np.array([4.0, 1.0, 0.35])[t]
        q = rng.normal(0.0, 0.4, size=k) + np.array([0.25, 0.0, -0.30])[t] + st_q[s]
        Hs.append(np.full(k, s)); Ht.append(t); Hv.append(vol); Hq.append(q)
    H_state = np.concatenate(Hs)
    H_type = np.concatenate(Ht)
    H_vol = np.concatenate(Hv)
    H_q = np.concatenate(Hq)
    nH = H_state.size

    # hospital recording culture (separate stream)
    shared = rrec.normal(0.0, 1.0, nH)
    st_dx = np.array([0.0, 0.10, -0.10, 0.10, 0.0])[H_state]
    c_dx = 0.7 * (0.5 * shared + 0.866 * rrec.normal(0.0, 1.0, nH)) + np.array([0.3, 0.0, -0.3])[H_type] + st_dx
    c_race = 1.0 * (0.5 * shared + 0.866 * rrec.normal(0.0, 1.0, nH)) + np.array([0.2, 0.0, -0.2])[H_type]

    # ---------------- patients ----------------
    uf = rng.choice(np.array([1, 2, 3, 4]), size=n, p=[0.47, 0.19, 0.28, 0.06])
    grupo = rng.choice(np.array([1, 2, 3, 4]), size=n, p=[0.15, 0.27, 0.33, 0.25])
    codes = {1: ([10, 11, 12, 13, 15], [0.72, 0.19, 0.04, 0.02, 0.03]),
             2: ([20, 21, 22, 24, 25], [0.36, 0.40, 0.01, 0.03, 0.20]),
             3: ([50], [1.0]),
             4: ([60, 61, 62, 63, 64], [0.04, 0.13, 0.01, 0.25, 0.57])}
    dx = np.zeros(n, dtype=int)
    for g in (1, 2, 3, 4):
        c, p = codes[g]
        idx = np.where(grupo == g)[0]
        if idx.size > 0:
            dx[idx] = rng.choice(np.array(c), size=idx.size, p=p)

    shp = np.array([1.0, 1.5, 1.5, 1.8, 1.8])[grupo]
    scl = np.array([1.0, 8.5, 7.0, 8.0, 8.0])[grupo]
    age_raw = 60.0 + rng.gamma(shp, scl)
    idade = np.clip(np.floor(age_raw), 60, 105).astype(int)
    a = idade.astype(float) - 72.0

    pm = np.array([0.5, 0.40, 0.58, 0.48, 0.48])[grupo]
    sexo = (rng.random(n) < sig(logit(pm) - 0.025 * a)).astype(int)
    male = sexo.astype(float)

    RP = np.array([[1.0, 0.0, 0.0, 0.0, 0.0],
                   [0.665, 0.07, 0.235, 0.027, 0.003],
                   [0.55, 0.13, 0.313, 0.005, 0.002],
                   [0.50, 0.10, 0.393, 0.005, 0.002],
                   [0.48, 0.09, 0.422, 0.005, 0.003]])
    race_true = cat(rng, RP[uf]) + 1

    ses = rng.normal(0.0, 1.0, n) - 0.45 * np.isin(race_true, [2, 3]) + 0.3 * (race_true == 4) + 0.15 * (uf == 1) - 0.1 * (uf == 3)
    frail = rng.normal(0.0, 1.0, n)
    sev = rng.normal(0.0, 1.0, n) + 0.2 * frail - 0.1 * ses
    metab = rng.normal(0.0, 1.0, n) - 0.2 * ses

    pe_map = {10: 0.08, 11: 0.06, 12: 0.10, 13: 0.05, 15: 0.15, 20: 0.30, 21: 0.03, 22: 0.03, 24: 0.05, 25: 0.45,
              50: 0.05, 60: 0.02, 61: 0.02, 62: 0.03, 63: 0.02, 64: 0.02}
    pe = lut(pe_map)[dx]
    lo_e = logit(pe) - 0.5 * sev + 0.2 * (uf == 1) + 0.1 * ses
    elective = (rng.random(n) < sig(lo_e))
    el = elective.astype(float)
    urg = 1 - elective.astype(int)

    # hospital assignment
    cls = np.where(elective, 0, np.where(np.isin(dx, [21, 22, 24, 60, 61, 62]), 1, 2))
    mult = np.array([[6.0, 1.0, 0.15], [2.0, 1.0, 0.5], [1.0, 1.0, 1.0]])
    hosp = np.zeros(n, dtype=int)
    for s in (1, 2, 3, 4):
        hid = np.where(H_state == s)[0]
        for c in (0, 1, 2):
            idx = np.where((uf == s) & (cls == c))[0]
            if idx.size == 0:
                continue
            w = H_vol[hid] * mult[c, H_type[hid]]
            cw = np.cumsum(w)
            cw = cw / cw[-1]
            u = rng.random(idx.size)
            j = np.minimum(np.searchsorted(cw, u, side='right'), hid.size - 1)
            hosp[idx] = hid[j]
    q = H_q[hosp]

    # true comorbid / complication state
    is_isch = (grupo == 2).astype(float)
    is_hf = (grupo == 3).astype(float)
    is_str = (grupo == 4).astype(float)
    isch_str = np.isin(dx, [63, 64]).astype(float)
    ami = (dx == 21).astype(float)
    hhd = np.isin(dx, [11, 13]).astype(float)
    renhyp = np.isin(dx, [12, 13]).astype(float)

    diab = bern(rng, -0.9 + 0.6 * metab + 0.25 * is_isch + 0.15 * is_str - 0.012 * a)
    obes = bern(rng, -2.3 + 0.7 * metab - 0.035 * a - 0.3 * male)
    ckd = bern(rng, -2.3 + 0.35 * metab + 0.03 * a + 1.0 * renhyp + 0.3 * is_hf + 0.5 * diab)
    copd = bern(rng, -2.2 + 0.5 * male + 0.35 * is_hf - 0.2 * ses + 0.01 * a)
    canc = bern(rng, -3.4 + 0.02 * a + 0.3 * male)
    dem = bern(rng, -3.6 + 0.09 * a + 0.45 * is_str + 0.4 * frail)
    liver = bern(rng, -4.2 + 0.6 * male - 0.02 * a - 0.1 * ses)
    af = bern(rng, -2.4 + 0.05 * a + 0.9 * is_hf + 0.6 * isch_str - 0.2 * is_isch)
    hfs = bern(rng, -2.1 + 0.7 * ami + 1.3 * hhd + 0.03 * a + 0.4 * af + 0.3 * ckd) * (1.0 - is_hf)
    pneu = bern(rng, -2.9 + 0.6 * sev + 0.6 * is_str + 0.4 * is_hf + 0.03 * a + 0.5 * dem + 0.5 * copd + 0.3 * frail - 1.0 * el)
    aki = bern(rng, -3.3 + 0.6 * sev + 0.6 * ckd + 0.4 * is_hf + 0.3 * ami + 0.02 * a + 0.2 * diab - 1.0 * el)

    # outcome
    base = lut({10: -4.0, 11: -3.3, 12: -2.7, 13: -2.5, 15: -3.3, 20: -4.2, 21: -2.3, 22: -1.9, 24: -2.4, 25: -3.6,
                50: -2.9, 60: -1.2, 61: -1.1, 62: -1.6, 63: -2.5, 64: -2.2})
    st_out = np.array([0.0, 0.0, 0.25, -0.10, 0.0])[uf]
    lo_y = (base[dx] + 0.035 * a + 0.8 * sev + 0.3 * frail + 0.05 * male - 0.9 * el
            + 1.0 * pneu + 1.1 * aki + 0.8 * canc + 0.4 * dem + 0.4 * ckd + 0.2 * copd + 0.15 * diab
            + 0.7 * liver + 0.15 * af - 0.15 * obes + 0.6 * hfs + st_out - 0.1 * ses - 0.35 * q)
    outcome = (rng.random(n) < sig(lo_y)).astype(int)

    # ---------------- recording model (separate stream rrec) ----------------
    rr = race_true.copy()
    u = rrec.random(n)
    rr = np.where((race_true == 3) & (u < 0.04), 1, rr)
    rr = np.where((race_true == 3) & (u >= 0.04) & (u < 0.07), 2, rr)
    rr = np.where((race_true == 2) & (u < 0.12), 3, rr)
    rr = np.where((race_true == 1) & (u < 0.03), 3, rr)
    base_miss = np.array([0.3, 0.22, 0.40, 0.30, 0.35])[uf]
    lo_m = logit(base_miss) - 0.8 * c_race[hosp] + 0.3 * urg + 0.1 * sev
    race_miss = rrec.random(n) < sig(lo_m)

    flags = np.stack([diab, ckd, copd, canc, dem, liver, af, obes, pneu, hfs, aki], axis=1)
    wvec = np.array([1.5, 1.2, 1.0, 1.2, 0.8, 0.8, 1.0, 0.4, 2.0, 1.2, 1.5])
    ntrue = flags.sum(axis=1)
    acute = np.maximum(pneu, aki)
    lo_any = -1.3 + 0.9 * c_dx[hosp] + 0.2 * sev + 0.25 * ntrue + 0.5 * acute + 0.15 * outcome - 0.2 * el
    any_rec = rrec.random(n) < sig(lo_any)
    w_other = np.where(grupo == 1, 1.2, 2.2)
    W = np.concatenate([flags * wvec[None, :], w_other[:, None]], axis=1)
    choice = cat(rrec, W)
    rec = np.zeros((n, 11), dtype=int)
    for k in range(11):
        rec[:, k] = (any_rec & (choice == k)).astype(int)
    tem = any_rec.astype(int)

    # ---------------- write ----------------
    idl = idade.tolist(); sxl = sexo.tolist(); rrl = rr.tolist(); rml = race_miss.tolist()
    grl = grupo.tolist(); dxl = dx.tolist(); ugl = urg.tolist(); recl = rec.tolist()
    teml = tem.tolist(); ufl = uf.tolist(); outl = outcome.tolist()
    with open(out, 'w', newline='') as fh:
        fh.write(','.join(HEADER) + '\n')
        for i in range(n):
            raca = '' if rml[i] else str(int(rrl[i]))
            vals = [str(int(idl[i])), str(int(sxl[i])), raca, str(int(grl[i])), str(int(dxl[i])), str(int(ugl[i]))]
            vals += [str(int(x)) for x in recl[i]]
            vals += [str(int(teml[i])), str(int(ufl[i])), str(int(outl[i]))]
            fh.write(','.join(vals) + '\n')


if __name__ == '__main__':
    main()
