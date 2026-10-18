"""Simulador knowledge-only: TB pulmonar nova, adultos, SINAN 2015-2022, cura vs abandono.

Uso: python simulador.py N saida.csv

Modelo generativo em quatro camadas:
  1. Latentes de contexto e do paciente (ano, regiao, porte/capital, tipo de servico,
     nivel socioeconomico, vulnerabilidade/uso de substancias, gravidade/carga bacilar,
     qualidade do cuidado local, infeccao por HIV).
  2. Variaveis registraveis condicionais aos latentes (valores "verdadeiros").
  3. Desfecho (abandono) como funcao logistica dos latentes e das variaveis.
  4. Modelo de registro (fluxo aleatorio separado): realizacao de exames e preenchimento
     de cada campo da ficha, com blocos de campos que somem juntos.
Somente biblioteca padrao + numpy. Semente fixa, saida deterministica.
"""
import csv
import sys

import numpy as np

SEED = 20151022
TARGET_ABANDONO = 0.13  # proporcao de abandono entre (cura + abandono), casos novos

COLS = [
    "idade", "sexo_masc", "raca", "escolaridade", "regiao", "institucionalizado",
    "raiox_suspeito", "baciloscopia_positiva", "trm_detectavel", "hiv_positivo", "aids",
    "alcool", "diabetes", "doenca_mental", "drogas_ilicitas", "tabagismo",
    "beneficio_governo", "outcome",
]


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def bern(rng, p):
    return (rng.random(p.shape) < p).astype(np.int8)


def cat_from_logits(rng, logits):
    """Amostra categorica linha a linha a partir de uma matriz de logits (n x k)."""
    logits = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    u = rng.random(logits.shape[0])[:, None]
    return (u > np.cumsum(p, axis=1)).sum(axis=1)


def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_true, s_rec = ss.spawn(2)
    rg = np.random.default_rng(s_true)   # processo clinico/epidemiologico
    rr = np.random.default_rng(s_rec)    # processo de registro (ficha SINAN)

    # ------------------------------------------------------------------
    # 1. Contexto: ano, regiao, municipio grande/capital, qualidade do cuidado
    # ------------------------------------------------------------------
    anos = np.arange(2015, 2023)
    w_ano = np.array([1.00, 1.00, 1.03, 1.06, 1.08, 0.93, 0.98, 1.10])
    ano = rg.choice(anos, size=n, p=w_ano / w_ano.sum())
    t = ano - 2015
    covid = np.isin(ano, [2020, 2021]).astype(float)

    regiao = rg.choice([1, 2, 3, 4, 5], size=n, p=[0.12, 0.27, 0.45, 0.11, 0.05])
    N_, NE, SE, S_, CO = [(regiao == k).astype(float) for k in (1, 2, 3, 4, 5)]
    p_metro = np.select([regiao == 1, regiao == 2, regiao == 3, regiao == 4],
                        [0.50, 0.45, 0.60, 0.45], 0.50)
    metro = bern(rg, p_metro).astype(float)  # capital / regiao metropolitana

    # qualidade do cuidado na unidade (adesao, busca ativa, TDO)
    q_mu = -0.20 * N_ - 0.10 * NE + 0.10 * SE + 0.10 * S_ + 0.05 * t - 0.30 * covid
    Q = q_mu + rg.normal(0, 1, n)

    # ------------------------------------------------------------------
    # 2. Paciente: sexo, idade, NSE, raca, escolaridade
    # ------------------------------------------------------------------
    masc = bern(rg, np.full(n, 0.66))
    idade_raw = np.where(masc == 1,
                         18 + rg.gamma(2.3, 9.6, n),
                         18 + rg.gamma(2.0, 10.8, n))
    idade = np.clip(np.floor(idade_raw), 18, 99).astype(int)
    a = idade.astype(float)

    ses_mu = -0.40 * N_ - 0.50 * NE + 0.20 * SE + 0.25 * S_ + 0.05 * CO + 0.20 * metro
    ses = ses_mu + rg.normal(0, 1, n)

    # raca: branca, preta, amarela, parda, indigena (ordem dos codigos 1..5)
    base_raca = np.zeros((n, 5))
    tab = {
        1: [0.12, 0.08, 0.010, 0.74, 0.050],
        2: [0.14, 0.14, 0.010, 0.70, 0.010],
        3: [0.35, 0.18, 0.010, 0.455, 0.005],
        4: [0.68, 0.12, 0.005, 0.19, 0.005],
        5: [0.25, 0.11, 0.010, 0.58, 0.050],
    }
    for k, v in tab.items():
        base_raca[regiao == k] = np.log(v)
    beta_ses = np.array([0.35, -0.10, 0.20, -0.05, -0.40])
    raca = cat_from_logits(rg, base_raca + ses[:, None] * beta_ses) + 1
    preta, parda, indig, amarela = (raca == 2), (raca == 4), (raca == 5), (raca == 3)

    edu_raw = (0.90 * ses - 0.035 * (a - 40) - 0.20 * (preta | parda) - 0.60 * indig
               + 0.15 * amarela + 0.10 * metro + 0.02 * t + rg.normal(0, 1, n))
    edu_z = (edu_raw + 0.05) / 1.47
    cortes = np.array([-1.555, -0.842, -0.583, -0.050, 0.202, 0.468, 1.282, 1.555])
    escolaridade = np.searchsorted(cortes, edu_z).astype(int)  # 0..8

    # ------------------------------------------------------------------
    # 3. Vulnerabilidade / uso de substancias, comorbidades, HIV
    # ------------------------------------------------------------------
    jovem = np.clip(45 - a, 0, 27) / 27.0       # 1 aos 18, 0 a partir de 45
    V = (rg.normal(0, 1, n) + 0.50 * masc - 0.35 * ses + 0.40 * jovem
         + 0.15 * metro)

    drogas = bern(rg, expit(-3.6 + 1.30 * V + 0.30 * masc - 0.03 * np.clip(a - 35, 0, None)))
    alc_age = np.exp(-((a - 47) / 14.0) ** 2)    # pico de alcoolismo 40-55
    alcool = bern(rg, expit(-3.25 + 0.95 * V + 0.80 * masc + 0.70 * alc_age + 0.6 * drogas))
    tabag = bern(rg, expit(-2.3 + 0.75 * V + 0.35 * masc + 0.012 * (a - 35)
                           + 0.9 * alcool + 0.6 * drogas - 0.10 * (escolaridade - 4)))
    mental = bern(rg, expit(-4.1 + 0.55 * V + 0.6 * drogas - 0.2 * masc))
    instit = bern(rg, expit(-5.6 + 2.2 * mental + 0.05 * np.clip(a - 60, 0, None)
                            + 0.4 * alcool))

    hiv_age = np.exp(-((a - 37) / 12.0) ** 2)
    hiv = bern(rg, expit(-4.25 + 0.65 * V + 0.30 * masc + 0.70 * hiv_age + 0.60 * S_
                         + 0.35 * metro + 0.5 * drogas + 0.2 * N_))
    # AIDS registrada como agravo: HIV com doenca avancada (CD4 baixo)
    aids = (hiv * bern(rg, expit(0.25 - 0.20 * ses + 0.3 * drogas))).astype(np.int8)

    diab = bern(rg, expit(-5.4 + 0.058 * a - 0.10 * ses + 0.15 * (preta | parda)
                          - 0.6 * hiv))

    # Bolsa Familia / transferencia de renda
    benef = bern(rg, expit(-2.15 - 0.85 * ses + 0.45 * NE + 0.25 * N_ - 0.35 * S_
                           - 0.15 * SE + 0.45 * (1 - masc) + 0.15 * (escolaridade <= 3)
                           - 1.10 * (a >= 65) - 0.2 * instit))

    # ------------------------------------------------------------------
    # 4. Gravidade e exames diagnosticos (valores verdadeiros se realizados)
    # ------------------------------------------------------------------
    grav = (rg.normal(0, 1, n) + 0.25 * masc - 0.20 * ses + 0.20 * V
            + 0.15 * tabag + 0.20 * diab)
    carga = grav - 0.70 * hiv - 0.4 * aids + rg.normal(0, 0.6, n)  # carga bacilar
    bac_true = bern(rg, expit(0.45 + 1.6 * carga))
    trm_true = bern(rg, expit(2.0 + 2.0 * carga + 1.5 * bac_true))
    rx_true = bern(rg, expit(2.5 + 0.7 * grav - 1.0 * aids + 0.3 * (a > 60)))

    # tipo de servico notificante: 0 atencao primaria, 1 hospital, 2 ambulatorio de referencia
    p_hosp = expit(-1.9 + 0.55 * grav + 1.2 * aids + 0.4 * hiv + 0.5 * (a >= 65)
                   + 0.25 * metro + 0.3 * alcool)
    hosp = bern(rg, p_hosp)
    ref = ((hosp == 0) & (rg.random(n) < np.where(metro == 1, 0.18, 0.09))).astype(np.int8)
    aps = ((hosp == 0) & (ref == 0)).astype(np.int8)

    # ------------------------------------------------------------------
    # 5. Desfecho: abandono (1) vs cura (0)
    # ------------------------------------------------------------------
    f_idade = np.interp(a, [18, 22, 30, 38, 45, 55, 65, 80, 99],
                        [0.30, 0.45, 0.45, 0.30, 0.10, -0.15, -0.45, -0.70, -0.80])
    lp = (f_idade
          + 0.30 * masc
          + 0.15 * preta + 0.10 * parda - 0.20 * amarela - 0.10 * indig
          - 0.08 * (escolaridade - 4)
          + 0.95 * drogas + 0.45 * alcool + 0.25 * tabag + 0.30 * mental
          + 0.65 * hiv + 0.25 * aids
          - 0.25 * diab
          - 0.40 * benef
          - 0.40 * instit
          + 0.40 * V - 0.15 * ses - 0.35 * Q
          + 0.15 * metro + 0.25 * S_ + 0.15 * SE - 0.05 * NE
          + 0.25 * covid
          + 0.25 * hosp - 0.10 * ref
          - 0.10 * grav)
    # calibra o intercepto (bisseccao, deterministica) para a taxa-alvo
    lo, hi = -10.0, 5.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if expit(lp + mid).mean() > TARGET_ABANDONO:
            hi = mid
        else:
            lo = mid
    p_out = expit(lp + 0.5 * (lo + hi))
    outcome = bern(rg, p_out)

    # ------------------------------------------------------------------
    # 6. Modelo de registro (fluxo rr separado)
    # ------------------------------------------------------------------
    interior_nnne = (1 - metro) * (N_ + NE)
    # completude da unidade/notificador: herda da qualidade do cuidado + ruido proprio
    R = 0.6 * Q + 0.8 * rr.normal(0, 1, n) + 0.3 * ref - 0.2 * hosp
    # latentes de bloco
    B_social = rr.normal(0, 1, n)   # bloco sociodemografico/populacoes especiais
    B_comorb = rr.normal(0, 1, n)   # bloco "doencas e agravos associados"

    def miss(logit):
        return rr.random(n) < expit(logit)

    # -- exames: realizacao (care/setting) + resultado nao registrado
    trm_feito = rr.random(n) < expit(-2.1 + 0.30 * t + 1.30 * metro + 0.40 * ref
                                     + 0.30 * hosp + 0.4 * hiv - 0.30 * interior_nnne
                                     - 0.25 * covid + 0.2 * R)
    trm_miss = (~trm_feito) | miss(np.full(n, -3.5))  # inconclusivo / ignorado

    bac_feito = np.where(trm_feito,
                         rr.random(n) < expit(0.6 - 0.12 * t + 0.3 * hosp),
                         rr.random(n) < expit(2.1 + 0.4 * R - 0.3 * hosp))
    bac_miss = (~bac_feito) | miss(np.full(n, -3.8))

    bac_pos_obs = (~bac_miss) & (bac_true == 1)
    rx_miss = miss(-1.7 - 0.4 * R + 0.5 * N_ + 0.25 * NE - 1.3 * hosp + 0.3 * aps
                   + 0.5 * bac_pos_obs + 0.1 * covid)

    hiv_miss = miss(-1.35 - 0.50 * R - 0.09 * t + 0.018 * (a - 40) - 0.8 * hosp
                    - 1.2 * hiv + 0.6 * outcome + 0.35 * interior_nnne + 0.25 * covid)

    raca_miss = miss(-2.8 - 0.45 * R + 0.35 * hosp - 0.06 * t + 0.25 * outcome
                     + 0.25 * SE - 0.2 * S_ + 0.3 * B_social)
    esc_miss = miss(-1.35 - 0.50 * R + 0.65 * B_social + 0.45 * hosp + 0.012 * (a - 40)
                    + 0.30 * outcome + 0.30 * SE - 0.20 * S_ - 0.04 * t)
    inst_miss = miss(-1.55 - 0.50 * R + 0.70 * B_social + 0.30 * hosp + 0.15 * outcome)
    benef_miss = miss(-0.55 - 0.50 * R + 0.75 * B_social - 0.12 * t + 0.30 * hosp
                      + 0.25 * outcome + 0.15 * SE)

    bloco_ign = miss(-2.9 - 0.50 * R + 0.40 * hosp + 0.25 * outcome + 0.2 * covid)
    hiv_pos_obs = (~hiv_miss) & (hiv == 1)

    def item(base, extra=0.0):
        return bloco_ign | miss(base - 0.35 * R + 0.55 * B_comorb + 0.2 * hosp + extra)

    aids_miss = item(-3.0, -1.5 * hiv_pos_obs + 0.4 * hiv_miss)
    alc_miss = item(-3.0, 0.15 * outcome)
    diab_miss = item(-3.1)
    ment_miss = item(-2.6)
    drog_miss = item(-2.5, 0.25 * outcome + 0.5 * (ano == 2015))
    tab_miss = item(-2.5, 0.5 * (ano == 2015))

    sexo_miss = np.zeros(n, dtype=bool)  # sexo ignorado e praticamente inexistente

    cols = {
        "idade": (idade, np.zeros(n, bool)),
        "sexo_masc": (masc, sexo_miss),
        "raca": (raca, raca_miss),
        "escolaridade": (escolaridade, esc_miss),
        "regiao": (regiao, np.zeros(n, bool)),
        "institucionalizado": (instit, inst_miss),
        "raiox_suspeito": (rx_true, rx_miss),
        "baciloscopia_positiva": (bac_true, bac_miss),
        "trm_detectavel": (trm_true, trm_miss),
        "hiv_positivo": (hiv, hiv_miss),
        "aids": (aids, aids_miss),
        "alcool": (alcool, alc_miss),
        "diabetes": (diab, diab_miss),
        "doenca_mental": (mental, ment_miss),
        "drogas_ilicitas": (drogas, drog_miss),
        "tabagismo": (tabag, tab_miss),
        "beneficio_governo": (benef, benef_miss),
        "outcome": (outcome, np.zeros(n, bool)),
    }
    return cols


def main():
    if len(sys.argv) != 3:
        print("uso: python simulador.py N saida.csv")
        sys.exit(1)
    n = int(sys.argv[1])
    out = sys.argv[2]
    cols = simulate(n)
    vals = [np.asarray(cols[c][0]).astype(int) for c in COLS]
    miss = [np.asarray(cols[c][1], dtype=bool) for c in COLS]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            w.writerow(["" if m[i] else str(v[i]) for v, m in zip(vals, miss)])


if __name__ == "__main__":
    main()
