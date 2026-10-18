"""Simulador knowledge-only: internacoes SUS (SIH/AIH) de idosos (>=60) por doenca
cardiovascular no Sudeste, 2011-2012. Desfecho: obito hospitalar.

Uso: python simulador.py N saida.csv

Estrutura:
  1. Latentes: hospital (UF, porte, qualidade de preenchimento, efeito de mortalidade),
     ano, vulnerabilidade social, fragilidade, carga de comorbidade, gravidade aguda,
     subtipo verdadeiro do diagnostico (ex.: AVC isquemico x hemorragico).
  2. Variaveis verdadeiras condicionais aos latentes (idade, sexo, raca, urgencia,
     comorbidades verdadeiras).
  3. Desfecho = logistica do estado latente e das variaveis verdadeiras.
  4. Modelo de registro (fluxo aleatorio separado): campo raca vazio, codigo do AVC
     colapsado para I64 em hospital sem imagem, preenchimento do unico campo de
     diagnostico secundario e escolha de qual condicao vai para ele.
"""
import csv
import sys

import numpy as np

SEED_MODEL = 20112012
SEED_RECORD = 77031

COLS = ["idade", "sexo_masc", "raca", "grupo_dx", "dx_cid", "urgencia", "diabetes",
        "renal_cronica", "dpoc", "cancer", "demencia", "hepatopatia", "fa_arritmia",
        "obesidade", "pneumonia", "icc_sec", "insuf_renal_aguda", "tem_dx_secundario",
        "uf", "outcome"]


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    p = np.asarray(p, dtype=float)
    return np.log(p / (1.0 - p))


def cat(rng, probs):
    """Amostra categorica linha a linha; probs: (n, k) nao normalizado."""
    probs = probs / probs.sum(axis=1, keepdims=True)
    u = rng.random(probs.shape[0])[:, None]
    return (u > np.cumsum(probs, axis=1)).sum(axis=1)


def simulate(n):
    rng = np.random.default_rng(SEED_MODEL)
    rr = np.random.default_rng(SEED_RECORD)  # fluxo do modelo de registro

    # ------------------------------------------------------------------ hospitais
    # UF: 1 SP, 2 RJ, 3 MG, 4 ES. Porte: 0 pequeno, 1 medio/filantropico, 2 grande/referencia
    n_hosp = {1: 230, 2: 95, 3: 270, 4: 35}
    porte_p = {1: [0.35, 0.45, 0.20], 2: [0.30, 0.50, 0.20],
               3: [0.55, 0.35, 0.10], 4: [0.40, 0.45, 0.15]}
    vol_mean = np.array([1.0, 4.0, 12.0])
    H = {}
    for uf in (1, 2, 3, 4):
        k = n_hosp[uf]
        porte = rng.choice(3, size=k, p=porte_p[uf])
        vol = vol_mean[porte] * rng.lognormal(0.0, 0.5, size=k)
        # qualidade do preenchimento da AIH (setor de faturamento), maior em hospital grande
        q = rng.normal(0, 1, k) + np.array([-0.3, 0.0, 0.35])[porte]
        H[uf] = dict(
            porte=porte, w=vol / vol.sum(), q=q,
            mort_re=rng.normal(0, 0.25, k),
            raca_re=rng.normal(0, 0.9, k),       # ruido hospitalar do campo raca
            sec_re=rng.normal(0, 0.6, k),        # ruido hospitalar do dx secundario
            amarela=rng.random(k) < 0.04,        # artefato: raca "amarela" usada como padrao
        )

    uf = rng.choice([1, 2, 3, 4], size=n, p=[0.47, 0.18, 0.28, 0.07])
    porte = np.zeros(n, int)
    q = np.zeros(n)
    mort_re = np.zeros(n)
    raca_re = np.zeros(n)
    sec_re = np.zeros(n)
    amarela_h = np.zeros(n, bool)
    for u in (1, 2, 3, 4):
        idx = np.where(uf == u)[0]
        h = rng.choice(n_hosp[u], size=idx.size, p=H[u]["w"])
        porte[idx] = H[u]["porte"][h]
        q[idx] = H[u]["q"][h]
        mort_re[idx] = H[u]["mort_re"][h]
        raca_re[idx] = H[u]["raca_re"][h]
        sec_re[idx] = H[u]["sec_re"][h]
        amarela_h[idx] = H[u]["amarela"][h]
    ano2012 = (rng.random(n) < 0.51).astype(float)

    # ------------------------------------------------------------ case mix / dx
    mix = np.array([[0.20, 0.20, 0.36, 0.24],    # pequeno: mais HAS e IC
                    [0.13, 0.28, 0.30, 0.29],
                    [0.08, 0.40, 0.24, 0.28]])   # referencia: mais coronariopatia
    grupo = cat(rng, mix[porte]) + 1

    code = np.zeros(n, int)
    g1 = grupo == 1
    code[g1] = rng.choice([10, 11, 12, 13, 15], size=g1.sum(), p=[0.84, 0.09, 0.03, 0.01, 0.03])
    g2 = grupo == 2
    ihd_p = np.array([[0.40, 0.40, 0.01, 0.04, 0.15],
                      [0.36, 0.45, 0.01, 0.04, 0.14],
                      [0.33, 0.42, 0.01, 0.04, 0.20]])
    code[g2] = np.array([20, 21, 22, 24, 25])[cat(rng, ihd_p[porte[g2]])]
    code[grupo == 3] = 50
    g4 = grupo == 4
    # subtipo verdadeiro do AVC (em idosos: isquemico predominante)
    code[g4] = rng.choice([60, 61, 62, 63], size=g4.sum(), p=[0.04, 0.18, 0.02, 0.76])

    # urgencia (carater da internacao): eletiva so faz sentido para angina estavel/DAC cronica
    p_elet = np.select([g1, code == 20, code == 25, np.isin(code, [21, 22, 24]), grupo == 3, g4],
                       [0.10, 0.25, 0.30, 0.02, 0.04, 0.015])
    p_elet = np.where(g2 & (porte == 2), np.minimum(p_elet * 1.4, 0.6), p_elet)
    p_elet = np.where(porte == 0, p_elet * 0.6, p_elet)
    eletiva = rng.random(n) < p_elet
    urgencia = (~eletiva).astype(int)

    # ------------------------------------------------------------------- idade
    exc = np.select([g1, code == 20, code == 25, np.isin(code, [21, 22, 24]), grupo == 3,
                     code == 60, code == 61, code == 62, code == 63],
                    [13.0, 10.5, 10.0, 12.0, 16.0, 10.0, 13.0, 14.0, 15.0])
    exc = exc - 1.5 * eletiva
    shape = 2.2
    excess = rng.gamma(shape, exc / shape)
    over = excess > 45  # limite plausivel ~105
    while over.any():
        excess[over] = rng.gamma(shape, exc[over] / shape)
        over = excess > 45
    idade = (60 + np.floor(excess)).astype(int)
    a10 = (idade - 75) / 10.0

    # -------------------------------------------------------------------- sexo
    male_base = np.array([0.0, 0.38, 0.58, 0.47, 0.48])[grupo]
    sexo = (rng.random(n) < sig(logit(male_base) - 0.25 * (idade - 72) / 10.0)).astype(int)

    # ---------------------------------------------------------------- latentes
    vuln = rng.normal(0, 1, n) + np.array([0, 0.0, 0.15, 0.10, 0.05])[uf] + 0.2 * (porte == 0)
    frail = rng.normal(0, 1, n) + 0.4 * a10
    C = 0.4 * frail + np.sqrt(1 - 0.16) * rng.normal(0, 1, n)   # carga de comorbidade
    sev = (rng.normal(0, 1, n) + 0.25 * vuln + 0.2 * frail - 0.8 * eletiva
           + 0.1 * (porte == 2))                                  # gravidade aguda

    # ----------------------------------------------------- raca verdadeira
    rp = np.array([[0, 0, 0, 0, 0],
                   [0.62, 0.07, 0.28, 0.025, 0.002],
                   [0.47, 0.15, 0.37, 0.005, 0.002],
                   [0.43, 0.11, 0.45, 0.005, 0.003],
                   [0.42, 0.10, 0.47, 0.005, 0.003]])[uf]
    rp[:, 0] *= np.exp(-0.35 * vuln)
    rp[:, 1] *= np.exp(0.2 * vuln) * np.where(g1 | (code == 61), 1.25, 1.0)
    rp[:, 2] *= np.exp(0.2 * vuln)
    raca_true = cat(rng, rp) + 1

    # ---------------------------------------------- comorbidades verdadeiras
    gi = grupo - 1
    def prev(vals):
        return logit(np.array(vals)[gi])

    def draw(lp):
        return (rng.random(n) < sig(lp)).astype(int)

    obes = draw(prev([0.10, 0.08, 0.09, 0.05]) + 0.4 * C - 0.4 * a10 - 0.6 * sexo)
    diab = draw(prev([0.30, 0.33, 0.30, 0.27]) + 0.4 * C - 0.1 * a10 - 0.1 * sexo + 0.7 * obes)
    ckd = draw(prev([0.12, 0.08, 0.18, 0.06]) + 0.5 * C + 0.25 * a10 + 0.6 * diab)
    dpoc = draw(prev([0.07, 0.07, 0.13, 0.06]) + 0.5 * C + 0.1 * a10 + 0.4 * sexo)
    cancer = draw(prev([0.03, 0.03, 0.04, 0.04]) + 0.3 * C + 0.15 * a10 + 0.2 * sexo)
    dem = draw(prev([0.06, 0.03, 0.07, 0.09]) + 0.4 * C + 0.7 * a10 - 0.2 * sexo
               + 0.4 * (code == 63))
    liver = draw(prev([0.012, 0.010, 0.025, 0.012]) + 0.4 * C - 0.2 * a10 + 0.6 * sexo)
    af_base = np.select([code == 63, code == 61, g4], [0.22, 0.08, 0.15],
                        np.array([0.08, 0.09, 0.30, 0.18])[gi])
    af = draw(logit(af_base) + 0.3 * C + 0.35 * a10)
    icc_base = np.where(code == 21, 0.22, np.array([0.15, 0.15, 0.001, 0.07])[gi])
    icc = draw(logit(icc_base) + 0.4 * C + 0.25 * a10 + 0.4 * af + 0.3 * sev)
    icc[grupo == 3] = 0  # IC ja e o diagnostico principal
    pneu = draw(prev([0.03, 0.04, 0.09, 0.10]) + 0.3 * C + 0.3 * a10 + 0.8 * dem
                + 0.6 * dpoc + 0.5 * sev)
    aki = draw(prev([0.03, 0.04, 0.07, 0.04]) + 0.3 * C + 0.2 * a10 + 0.9 * ckd
               + 0.6 * sev + 0.4 * pneu)

    # ----------------------------------------------------------------- desfecho
    base_code = {10: 0.03, 11: 0.05, 12: 0.06, 13: 0.08, 15: 0.04,
                 20: 0.025, 21: 0.20, 22: 0.22, 24: 0.12, 25: 0.05,
                 50: 0.12, 60: 0.28, 61: 0.33, 62: 0.25, 63: 0.16}
    lp = np.zeros(n)
    for c, p in base_code.items():
        lp[code == c] = logit(p)
    lp += np.array([0.0, -0.55, -0.75, -0.85, -0.75])[grupo]  # calibracao (variancia latente)
    acute_ihd_stroke = np.isin(code, [21, 22, 24]) | g4
    lp += (0.35 * a10 + 0.25 * frail + 0.75 * sev - 0.9 * eletiva + 0.05 * sexo
           + 0.15 * diab + 0.45 * ckd + 0.25 * dpoc + 0.8 * cancer + 0.5 * dem + 0.8 * liver
           + 0.25 * af - 0.25 * obes + 1.0 * pneu + 0.5 * icc + 1.1 * aki
           + np.array([0, 0.0, 0.30, -0.05, 0.0])[uf]
           + np.where(porte == 0, np.where(acute_ihd_stroke, 0.35, -0.10), 0.0)
           + np.where(porte == 2, np.where(g2, -0.20, np.where(g4, -0.10, 0.0)), 0.0)
           + mort_re - 0.04 * ano2012 + 0.08 * vuln)
    outcome = (rng.random(n) < sig(lp)).astype(int)

    # ======================================================= modelo de registro
    # (a) codigo do AVC: sem TC, o subtipo vira I64 (AVC nao especificado)
    p64 = np.array([0.75, 0.45, 0.20])[porte] - 0.05 * ano2012
    dx_cid = code.copy()
    collapse = g4 & (rr.random(n) < p64)
    dx_cid[collapse] = 64
    # pequena fracao de I11 registrada como I10 (crise hipertensiva) em hospital pequeno
    dx_cid[(code == 11) & (porte == 0) & (rr.random(n) < 0.4)] = 10

    # (b) raca/cor: campo frequentemente vazio; mesmo setor/cultura de preenchimento do dx sec.
    lr = (np.array([0, -0.85, -0.15, -1.05, -1.20])[uf]
          + np.array([0.15, 0.0, -0.10])[porte]
          - 0.8 * q + raca_re - 0.15 * ano2012
          + 0.25 * urgencia + 0.10 * sev + 0.25 * dem)
    raca_miss = rr.random(n) < sig(lr)
    raca_rec = raca_true.copy()
    u = rr.random(n)
    raca_rec[(raca_true == 2) & (u < 0.10)] = 3      # preta -> parda (heteroclassificacao)
    raca_rec[(raca_true == 3) & (u < 0.07)] = 1      # parda -> branca
    raca_rec[(raca_true == 1) & (u < 0.04)] = 3      # branca -> parda
    raca_rec[amarela_h & (rr.random(n) < 0.15)] = 4  # artefato de codigo padrao
    raca_rec = raca_rec.astype(object)
    raca_rec[raca_miss] = ""

    # (c) campo unico de diagnostico secundario
    true_c = np.column_stack([diab, ckd, dpoc, cancer, dem, liver, af, obes, pneu, icc, aki])
    ncom = true_c.sum(axis=1)
    lf = (-1.85 + 0.8 * q + sec_re
          + np.array([-0.30, 0.0, 0.35])[porte]
          + np.array([0, 0.10, -0.15, 0.0, -0.10])[uf]
          + 0.10 * ano2012 + 0.25 * ncom + 0.9 * pneu + 0.9 * aki + 0.15 * sev
          - 0.2 * eletiva)
    filled = rr.random(n) < sig(lf)
    # pesos de saliencia: o que o faturamento tende a escolher para o unico campo
    sal = np.array([1.5, 1.5, 1.2, 1.5, 1.0, 1.2, 1.5, 0.4, 3.0, 2.0, 2.5])
    w = true_c * sal
    w_other = np.where(g1, 1.5, 3.5)  # outro CID (ex.: I10 como secundario, E78, etc.)
    W = np.column_stack([w, w_other])
    pick = cat(rr, W)
    flags = np.zeros((n, 11), int)
    rows = np.where(filled & (pick < 11))[0]
    flags[rows, pick[rows]] = 1
    tem_sec = filled.astype(int)

    out = [idade, sexo, raca_rec, grupo, dx_cid, urgencia]
    out += [flags[:, j] for j in range(11)]
    out += [tem_sec, uf, outcome]
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit("uso: python simulador.py N saida.csv")
    n = int(sys.argv[1])
    cols = simulate(n)
    with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(COLS)
        for i in range(n):
            wr.writerow([c[i] for c in cols])


if __name__ == "__main__":
    main()
