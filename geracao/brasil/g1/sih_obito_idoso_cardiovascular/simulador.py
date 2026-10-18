"""Simulador sintetico (conhecimento apenas) - SIH/SUS, Sudeste 2011-2012,
internacoes de idosos (>=60) por doenca hipertensiva, isquemica, IC ou AVC.
Desfecho: obito hospitalar.

Uso: python simulador.py N saida.csv

Estrutura:
  1. Latentes de contexto: UF, ano, hospital (porte, hemodinamica, qualidade
     assistencial), contexto metropolitano e nivel socioeconomico (NSE).
  2. Latentes clinicos: subtipo verdadeiro do diagnostico (inclui AVC
     isquemico/hemorragico/HSA), fragilidade, gravidade, comorbidades
     verdadeiras e complicacoes agudas.
  3. Desfecho: logit do subtipo + idade + gravidade + fragilidade +
     comorbidades verdadeiras + hospital + UF.
  4. Modelo de registro (stream aleatorio separado): campo unico de
     diagnostico secundario (preenchido ou nao, e qual codigo entra),
     raca/cor nao registrada ou reclassificada, especificidade do CID de AVC
     (I64 vs I61/I63) e erro de codificacao do carater de internacao.
"""
import csv
import sys

import numpy as np

SEED = 20111231
COLS = ["idade", "sexo_masc", "raca", "grupo_dx", "dx_cid", "urgencia",
        "diabetes", "renal_cronica", "dpoc", "cancer", "demencia",
        "hepatopatia", "fa_arritmia", "obesidade", "pneumonia", "icc_sec",
        "insuf_renal_aguda", "tem_dx_secundario", "uf", "outcome"]


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def categorical(rng, probs):
    """probs: (n, k) linhas somando 1 -> indices 0..k-1."""
    cum = np.cumsum(probs, axis=1)
    cum[:, -1] = 1.0
    u = rng.random(probs.shape[0])[:, None]
    return (u > cum).sum(axis=1)


def build_hospitals(rng, rng_rec):
    # uf: 1 SP, 2 RJ, 3 MG, 4 ES
    spec = {1: (650, [0.45, 0.38, 0.17]),
            2: (220, [0.40, 0.40, 0.20]),
            3: (520, [0.62, 0.28, 0.10]),
            4: (80, [0.50, 0.35, 0.15])}
    uf, tipo = [], []
    for u, (n, p) in spec.items():
        uf.append(np.full(n, u))
        tipo.append(rng.choice(3, size=n, p=p))  # 0 pequeno, 1 medio, 2 grande
    uf = np.concatenate(uf)
    tipo = np.concatenate(tipo)
    nh = uf.size
    vol = np.exp(np.log(np.array([1.0, 4.0, 12.0]))[tipo] + rng.normal(0, 0.5, nh))
    metro = rng.random(nh) < np.array([0.15, 0.45, 0.75])[tipo]
    hemod = rng.random(nh) < np.array([0.0, 0.25, 0.80])[tipo]
    qual_assist = rng.normal(0, 1, nh)
    # latentes do registro (stream separado)
    qual_doc = rng_rec.normal(0, 1, nh)
    qual_raca = 0.6 * qual_doc + 0.8 * rng_rec.normal(0, 1, nh)
    nunca_raca = rng_rec.random(nh) < 0.07
    erro_carater = np.where(rng_rec.random(nh) < 0.08, 0.30, 0.01)
    return dict(uf=uf, tipo=tipo, vol=vol, metro=metro, hemod=hemod,
                qual_assist=qual_assist, qual_doc=qual_doc,
                qual_raca=qual_raca, nunca_raca=nunca_raca,
                erro_carater=erro_carater)


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_clin, s_rec = ss.spawn(2)
    rng = np.random.default_rng(s_clin)
    rr = np.random.default_rng(s_rec)

    H = build_hospitals(rng, rr)

    # ---------------- 1. contexto ----------------
    uf = rng.choice([1, 2, 3, 4], size=n, p=[0.47, 0.18, 0.27, 0.08])
    hosp = np.empty(n, dtype=int)
    for u in (1, 2, 3, 4):
        idx = np.where(uf == u)[0]
        hs = np.where(H["uf"] == u)[0]
        w = H["vol"][hs] / H["vol"][hs].sum()
        hosp[idx] = rng.choice(hs, size=idx.size, p=w)
    tipo = H["tipo"][hosp]
    hemod = H["hemod"][hosp]
    metro = H["metro"][hosp]
    ano2012 = (rng.random(n) < 0.51).astype(float)
    nse = (np.where(metro, 0.3, -0.3)
           + np.array([0, 0.2, 0.0, -0.2, -0.1])[uf]
           + rng.normal(0, 1, n))

    # ---------------- 2. diagnostico e subtipo verdadeiro ----------------
    base_g = np.array([[0.18, 0.18, 0.40, 0.24],
                       [0.11, 0.27, 0.34, 0.28],
                       [0.08, 0.34, 0.29, 0.29]])[tipo]
    base_g[:, 1] *= np.where(hemod, 1.3, 1.0)
    base_g /= base_g.sum(axis=1, keepdims=True)
    grupo = categorical(rng, base_g) + 1

    cid = np.zeros(n, dtype=int)
    avc_tipo = np.zeros(n, dtype=int)  # 1 isquemico, 2 HIC, 3 HSA
    m = grupo == 1
    cid[m] = rng.choice([10, 11, 12, 13, 15], size=m.sum(),
                        p=[0.78, 0.13, 0.03, 0.04, 0.02])
    m = grupo == 2
    p_isq = np.where(hemod[m][:, None],
                     np.array([[0.33, 0.37, 0.01, 0.03, 0.26]]),
                     np.array([[0.42, 0.43, 0.01, 0.04, 0.10]]))
    cid[m] = np.array([20, 21, 22, 24, 25])[categorical(rng, p_isq)]
    cid[grupo == 3] = 50
    m = grupo == 4
    avc_tipo[m] = rng.choice([1, 2, 3], size=m.sum(), p=[0.80, 0.15, 0.05])
    # cid verdadeiro do AVC (especificidade decidida no modelo de registro)
    cid[m] = np.array([0, 63, 61, 60])[avc_tipo[m]]

    ami = np.isin(cid, [21, 22])
    hf = grupo == 3
    stroke = grupo == 4
    htn = grupo == 1
    ihd = grupo == 2
    hhd = np.isin(cid, [11, 13])          # cardiopatia hipertensiva
    hrd = np.isin(cid, [12, 13])          # nefropatia hipertensiva

    # ---------------- idade e sexo ----------------
    mean_extra = np.select(
        [htn, cid == 20, ami | (cid == 24), cid == 25, hf, stroke],
        [11.0, 9.0, 10.5, 8.5, 14.5, 13.0], 12.0)
    shape = 2.2
    extra = rng.gamma(shape, mean_extra / shape)
    bad = extra > 45
    while bad.any():
        extra[bad] = rng.gamma(shape, mean_extra[bad] / shape)
        bad = extra > 45
    idade = (60 + np.floor(extra)).astype(int)
    a = idade - 72.0

    male_base = np.select(
        [htn, cid == 20, ami, cid == 24, cid == 25, hf,
         avc_tipo == 1, avc_tipo == 2, avc_tipo == 3],
        [-0.5, 0.2, 0.45, 0.4, 0.5, -0.05, 0.0, 0.05, -0.6], 0.0)
    sexo = (rng.random(n) < expit(male_base - 0.035 * a)).astype(int)

    # ---------------- raca/cor verdadeira ----------------
    rp = np.array([[0, 0, 0, 0, 0],
                   [0.66, 0.07, 0.24, 0.025, 0.002],
                   [0.52, 0.13, 0.34, 0.004, 0.002],
                   [0.50, 0.10, 0.39, 0.004, 0.002],
                   [0.47, 0.09, 0.43, 0.004, 0.003]])[uf].copy()
    rp[:, 0] *= np.exp(0.35 * nse)
    rp[:, 1] *= np.exp(-0.2 * nse)
    rp[:, 2] *= np.exp(-0.2 * nse)
    rp /= rp.sum(axis=1, keepdims=True)
    raca_v = categorical(rng, rp) + 1
    negra_parda = np.isin(raca_v, [2, 3]).astype(float)

    # ---------------- fragilidade, carater, gravidade ----------------
    frag = 0.9 * rng.normal(0, 1, n) + 0.04 * (idade - 74) - 0.1 * nse
    p_elet = np.select(
        [cid == 25, cid == 20, ami | (cid == 24), cid == 12, htn, hf, stroke],
        [np.where(hemod, 0.65, 0.35), np.where(hemod, 0.30, 0.12),
         0.03, 0.20, 0.10, 0.04, 0.015], 0.05)
    eletiva = rng.random(n) < p_elet
    urg_v = (~eletiva).astype(int)
    grav = rng.normal(0, 1, n) - 0.6 * eletiva + 0.15 * frag

    # ---------------- comorbidades verdadeiras ----------------
    def bern(logit):
        return (rng.random(n) < expit(logit)).astype(int)

    dm = bern(-0.9 + 0.35 * ihd + 0.2 * hf + 0.2 * htn + 0.1 * stroke
              - 0.015 * a + 0.25 * negra_parda - 0.1 * sexo - 0.1 * nse
              + 0.25 * frag)
    obes = bern(-2.0 + 0.7 * dm - 0.04 * a - 0.3 * sexo + 0.3 * htn + 0.2 * hf)
    drc = bern(-2.3 + 0.7 * dm + 2.0 * hrd + 0.6 * hf + 0.025 * a
               + 0.3 * frag + 0.2 * (raca_v == 2))
    dpoc = bern(-2.6 + 0.5 * sexo + 0.02 * a + 0.4 * hf - 0.2 * nse + 0.2 * frag)
    canc = bern(-3.2 + 0.3 * sexo + 0.015 * a + 0.2 * frag)
    dem = bern(-3.6 + 0.09 * a + 0.6 * stroke + 0.3 * frag)
    hep = bern(-4.0 + 0.6 * sexo - 0.03 * a - 0.2 * nse)
    fa = bern(-2.4 + 0.05 * a + 1.0 * hf + 0.7 * (avc_tipo == 1)
              + 0.2 * sexo + 0.4 * obes)
    icc = bern(np.select([hhd, htn, ihd, stroke], [0.0, -2.2, -1.8 + 0.5 * ami, -2.3], -9.0)
               + 0.6 * fa + 0.3 * drc + 0.03 * a)
    icc[hf] = 0
    pneu = bern(-3.1 + 0.55 * grav + 0.5 * dem + 0.6 * dpoc + 0.6 * stroke
                + 0.4 * hf + 0.025 * a + 0.3 * frag)
    ira = bern(-3.4 + 0.55 * grav + 1.0 * drc + 0.5 * hf + 0.4 * ami
               + 0.2 * dm + 0.02 * a)

    # ---------------- 3. desfecho ----------------
    base = np.select(
        [cid == 10, hhd, cid == 12, cid == 15, cid == 20, cid == 21,
         cid == 22, cid == 24, cid == 25, hf,
         avc_tipo == 1, avc_tipo == 2, avc_tipo == 3],
        [-4.2, -3.15, -2.75, -3.7, -4.2, -2.35, -2.0, -2.65, -4.4, -2.85,
         -2.25, -1.05, -1.2], -3.5)
    acute = ami | hf | stroke | (cid == 24)
    lp = (base + 0.03 * (idade - 75) + 0.05 * sexo
          + 0.9 * grav + 0.3 * frag
          + 0.15 * dm + 0.45 * drc + 0.25 * dpoc + 0.75 * canc + 0.55 * dem
          + 0.6 * hep + 0.25 * fa - 0.25 * obes + 0.95 * pneu + 0.45 * icc
          + 1.0 * ira
          - 0.6 * eletiva
          + acute * np.array([0.35, 0.10, 0.0])[tipo]
          - 0.3 * (ami & hemod)
          - 0.2 * H["qual_assist"][hosp]
          + np.array([0, 0.0, 0.25, -0.05, 0.0])[uf]
          - 0.04 * ano2012 - 0.08 * nse)
    outcome = (rng.random(n) < expit(lp)).astype(int)

    # ---------------- 4. modelo de registro (stream rr) ----------------
    qdoc = H["qual_doc"][hosp]

    # 4a. especificidade do CID de AVC (sem TC / codificacao generica -> I64)
    p64 = expit(np.array([1.6, 0.2, -1.1])[tipo] - 0.8 * qdoc
                - 0.15 * ano2012)
    p64 = np.where(avc_tipo == 3, 0.15, p64)
    to64 = stroke & (rr.random(n) < p64)
    to62 = (avc_tipo == 2) & ~to64 & (rr.random(n) < 0.05)
    dx_cid = cid.copy()
    dx_cid[to64] = 64
    dx_cid[to62] = 62

    # 4b. carater da internacao (erro de codificacao por hospital)
    flip_u = (urg_v == 1) & (rr.random(n) < H["erro_carater"][hosp])
    flip_e = (urg_v == 0) & (rr.random(n) < 0.05)
    urgencia = urg_v.copy()
    urgencia[flip_u] = 0
    urgencia[flip_e] = 1

    # 4c. campo unico de diagnostico secundario
    n_cond = dm + drc + dpoc + canc + dem + hep + fa + obes + pneu + icc + ira
    p_fill = expit(np.array([0, -1.45, -1.85, -1.65, -1.75])[uf]
                   + np.array([-0.5, 0.0, 0.4])[tipo]
                   + 0.9 * qdoc + 0.25 * ano2012
                   + 0.3 * grav + 0.35 * outcome + 0.15 * n_cond)
    filled = rr.random(n) < p_fill
    conds = np.stack([dm, drc, dpoc, canc, dem, hep, fa, obes, pneu, icc, ira], axis=1)
    sal = np.array([2.0, 1.8, 1.2, 1.5, 1.0, 1.0, 1.5, 0.4, 3.0, 1.8, 2.5])
    w = conds * sal[None, :]
    outro = np.full((n, 1), 1.8)       # HAS secundaria, dislipidemia, sepse, R-codes etc.
    w = np.concatenate([w, outro], axis=1)
    w /= w.sum(axis=1, keepdims=True)
    escolha = categorical(rr, w)        # 0..10 condicao listada, 11 = outro
    rec = np.zeros_like(conds)
    sel = filled & (escolha < 11)
    rec[np.where(sel)[0], escolha[sel]] = 1
    tem_sec = filled.astype(int)

    # 4d. raca/cor: nao registrada ou reclassificada
    p_miss = expit(np.array([0, -1.75, -0.6, -1.0, -1.25])[uf]
                   + np.array([0.3, 0.0, -0.1])[tipo]
                   - 0.9 * H["qual_raca"][hosp]
                   + 0.25 * urg_v + 0.2 * (grav > 1) - 0.15 * ano2012
                   - 0.3 * filled)
    p_miss = np.where(H["nunca_raca"][hosp], 0.95, p_miss)
    miss_raca = rr.random(n) < p_miss
    raca_r = raca_v.copy()
    u = rr.random(n)
    raca_r[(raca_v == 2) & (u < 0.15)] = 3
    raca_r[(raca_v == 1) & (u < 0.05)] = 3
    raca_r[(raca_v == 3) & (u < 0.08)] = 1
    raca_r[(raca_v == 4) & (u < 0.20)] = 1
    raca_r[(raca_v == 5) & (u < 0.30)] = 3

    out = {
        "idade": idade, "sexo_masc": sexo,
        "raca": [("" if mr else int(r)) for mr, r in zip(miss_raca, raca_r)],
        "grupo_dx": grupo, "dx_cid": dx_cid, "urgencia": urgencia,
        "diabetes": rec[:, 0], "renal_cronica": rec[:, 1], "dpoc": rec[:, 2],
        "cancer": rec[:, 3], "demencia": rec[:, 4], "hepatopatia": rec[:, 5],
        "fa_arritmia": rec[:, 6], "obesidade": rec[:, 7],
        "pneumonia": rec[:, 8], "icc_sec": rec[:, 9],
        "insuf_renal_aguda": rec[:, 10], "tem_dx_secundario": tem_sec,
        "uf": uf, "outcome": outcome,
    }
    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    path = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    d = simulate(n)
    cols = [d[c] for c in COLS]
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(COLS)
        for i in range(n):
            wr.writerow([(c[i] if isinstance(c[i], str) else int(c[i])) for c in cols])


if __name__ == "__main__":
    main()
