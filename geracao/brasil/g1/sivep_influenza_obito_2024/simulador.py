"""Simulador knowledge-only: SRAG por influenza (RT-PCR) notificada no SIVEP-Gripe, Brasil, 2024.

Uso:  python simulador.py N saida.csv

Modelo generativo/causal em quatro camadas:
  1. Latentes: regiao, faixa etaria (case mix), periodo sazonal (pico x fora do pico),
     tipo de servico notificador, nivel socioeconomico, subtipo viral, fenotipo
     gastrointestinal, fragilidade/carga de comorbidade, disposicao a vacinar,
     atraso ate o atendimento e gravidade aguda.
  2. Variaveis registradas condicionais aos latentes.
  3. Desfecho (obito) como funcao logistica dos latentes e das variaveis.
  4. Modelo de registro (preenchimento da ficha) com stream aleatorio separado:
     blocos da ficha que somem juntos, campo "fator de risco" como porta do bloco de
     comorbidades, estilo de preenchimento dos sintomas, e completude dependente da
     regiao, do servico, do pico sazonal e da investigacao de obito.

Somente biblioteca padrao + numpy. Semente fixa, saida deterministica.
"""

import csv
import sys

import numpy as np

SEED_TRUE = 20240611
SEED_REC = 77031

COLUMNS = [
    "idade", "sexo_masc", "raca", "escolaridade", "regiao", "zona_urbana", "nosocomial",
    "cardiopati", "hematologi", "sind_down", "hepatica", "asma", "diabetes", "neurologic",
    "pneumopati", "imunodepre", "renal", "obesidade", "puerpera",
    "febre", "tosse", "garganta", "dispneia", "desc_resp", "saturacao", "diarreia",
    "vomito", "dor_abd", "fadiga", "perd_olft", "perd_pala",
    "vacina_gripe", "vacina_covid", "outcome",
]

COMORB = ["cardiopati", "hematologi", "sind_down", "hepatica", "asma", "diabetes",
          "neurologic", "pneumopati", "imunodepre", "renal", "obesidade", "puerpera"]
SYMPT_CORE = ["febre", "tosse", "garganta", "dispneia", "desc_resp", "saturacao"]
SYMPT_EXT = ["diarreia", "vomito", "dor_abd", "fadiga", "perd_olft", "perd_pala"]

# intercepto do desfecho por faixa etaria (<1, 1-4, 5-11, 12-17, 18-39, 40-59, 60-79, 80+),
# fixado para letalidade-alvo aproximada por faixa: 2.2%, 1%, 1.2%, 2.2%, 6%, 12%, 20%, 30%
AGE_LP = [-4.97, -5.36, -5.22, -4.90, -3.94, -3.71, -3.35, -3.00]


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def bern(rng, p):
    return (rng.random(np.shape(p)) < p).astype(np.int64)


def cat(rng, probs):
    """Amostra categorica por linha; probs com shape (n, k)."""
    probs = probs / probs.sum(axis=1, keepdims=True)
    c = probs.cumsum(axis=1)
    u = rng.random((probs.shape[0], 1))
    return (u > c).sum(axis=1)


def simulate(n):
    rng = np.random.default_rng(SEED_TRUE)

    # ------------------------------------------------------------------ latentes de contexto
    # regiao: 0 N, 1 NE, 2 SE, 3 S, 4 CO  (coluna = indice + 1)
    reg = rng.choice(5, size=n, p=[0.09, 0.20, 0.40, 0.21, 0.10])
    isN, isNE, isSE, isS, isCO = [(reg == k) for k in range(5)]

    # faixa etaria (case mix): 0 <1, 1 1-4, 2 5-11, 3 12-17, 4 18-39, 5 40-59, 6 60-79, 7 80+
    base_age = np.array([0.10, 0.20, 0.09, 0.03, 0.07, 0.11, 0.25, 0.15])
    kid_mult = np.select([isN, isNE, isS], [1.30, 1.12, 0.90], 1.0)
    old_mult = np.select([isN, isNE, isS], [0.75, 0.90, 1.10], 1.0)
    w = np.tile(base_age, (n, 1))
    w[:, :4] *= kid_mult[:, None]
    w[:, 6:] *= old_mult[:, None]
    ag = cat(rng, w)

    idade = np.zeros(n, dtype=np.int64)
    m = ag == 1
    idade[m] = rng.choice([1, 2, 3, 4], size=m.sum(), p=[0.36, 0.27, 0.20, 0.17])
    m = ag == 2
    p = np.linspace(1.4, 0.6, 7); p /= p.sum()
    idade[m] = rng.choice(np.arange(5, 12), size=m.sum(), p=p)
    m = ag == 3
    idade[m] = rng.integers(12, 18, size=m.sum())
    m = ag == 4
    idade[m] = rng.integers(18, 40, size=m.sum())
    m = ag == 5
    p = np.linspace(0.8, 1.3, 20); p /= p.sum()
    idade[m] = rng.choice(np.arange(40, 60), size=m.sum(), p=p)
    m = ag == 6
    p = np.linspace(0.9, 1.3, 20); p /= p.sum()
    idade[m] = rng.choice(np.arange(60, 80), size=m.sum(), p=p)
    m = ag == 7
    idade[m] = np.minimum(80 + rng.geometric(0.11, size=m.sum()) - 1, 106)

    # sexo
    p_male = np.select([ag <= 3, ag == 4, ag == 5, ag == 6], [0.55, 0.42, 0.47, 0.48], 0.40)
    sexo = bern(rng, p_male)

    # raca/cor verdadeira por regiao: branca, preta, amarela, parda, indigena
    race_p = np.array([
        [0.17, 0.06, 0.010, 0.700, 0.060],
        [0.22, 0.10, 0.010, 0.665, 0.005],
        [0.52, 0.10, 0.010, 0.369, 0.001],
        [0.76, 0.05, 0.005, 0.180, 0.005],
        [0.35, 0.07, 0.010, 0.550, 0.020],
    ])
    raca_t = cat(rng, race_p[reg]) + 1  # 1..5

    # nivel socioeconomico (z; maior = melhor)
    ses_reg = np.array([-0.50, -0.50, 0.30, 0.30, 0.10])[reg]
    ses_race = np.array([0, 0.30, -0.20, 0.40, -0.15, -0.90])[raca_t]
    ses = ses_reg + ses_race + rng.normal(0, 1, n)

    # zona rural
    rur_base = np.array([0.15, 0.16, 0.04, 0.08, 0.06])[reg]
    rural = bern(rng, expit(logit(rur_base) - 0.45 * ses + 2.2 * (raca_t == 5)))
    urbana = 1 - rural

    # periodo: pico sazonal regional (N/NE no 1o semestre cedo; S/SE no outono-inverno)
    peak = bern(rng, np.select([isS, isSE], [0.68, 0.62], 0.55))

    # tipo de servico: 0 hospital publico de referencia, 1 hospital municipal pequeno,
    # 2 hospital privado/suplementar, 3 pronto atendimento/UPA (obito antes de internar)
    lp_ref = np.zeros(n)
    lp_small = -0.6 + 1.3 * rural + 0.5 * (isN | isNE) - 0.2 * ses
    lp_priv = -1.0 + 0.9 * ses - 0.6 * rural + 0.3 * isSE
    lp_upa = -3.2 + 0.4 * (isN | isNE) + 0.3 * peak
    serv = cat(rng, np.exp(np.column_stack([lp_ref, lp_small, lp_priv, lp_upa])))

    # subtipo viral: 0 A(H3N2), 1 A(H1N1)pdm09, 2 B
    vp = np.tile([0.52, 0.33, 0.15], (n, 1))
    vp[isS] = [0.38, 0.50, 0.12]
    vp[ag <= 3, 2] *= 1.8
    virus = cat(rng, vp)

    # fenotipo gastrointestinal (mais em criancas e influenza B)
    gi = bern(rng, expit(-2.0 + 0.7 * (ag <= 2) + 0.5 * (virus == 2)))

    # ------------------------------------------------------------------ fragilidade / comorbidades
    F_mean = np.array([-1.2, -1.3, -1.1, -0.9, -0.6, 0.0, 0.6, 1.0])[ag]
    F = F_mean + 0.8 * rng.normal(0, 1, n) - 0.12 * ses
    Fc = F - F_mean

    prev = {
        "cardiopati": [0.020, 0.020, 0.020, 0.030, 0.07, 0.28, 0.52, 0.60],
        "hematologi": [0.010, 0.020, 0.030, 0.030, 0.015, 0.010, 0.010, 0.010],
        "sind_down":  [0.008, 0.012, 0.012, 0.010, 0.008, 0.004, 0.001, 0.0005],
        "hepatica":   [0.004, 0.004, 0.005, 0.010, 0.015, 0.030, 0.020, 0.012],
        "asma":       [0.010, 0.070, 0.140, 0.130, 0.090, 0.060, 0.040, 0.025],
        "diabetes":   [0.001, 0.002, 0.005, 0.010, 0.045, 0.20, 0.30, 0.25],
        "neurologic": [0.030, 0.050, 0.070, 0.070, 0.050, 0.060, 0.12, 0.24],
        "pneumopati": [0.030, 0.030, 0.030, 0.030, 0.040, 0.080, 0.15, 0.16],
        "imunodepre": [0.010, 0.020, 0.040, 0.060, 0.060, 0.070, 0.060, 0.035],
        "renal":      [0.005, 0.005, 0.010, 0.015, 0.030, 0.060, 0.09, 0.11],
        "obesidade":  [0.001, 0.010, 0.040, 0.060, 0.12, 0.13, 0.07, 0.025],
    }
    load = {"cardiopati": 0.9, "hematologi": 0.5, "sind_down": 0.2, "hepatica": 0.6,
            "asma": 0.2, "diabetes": 0.6, "neurologic": 0.7, "pneumopati": 0.7,
            "imunodepre": 0.7, "renal": 0.9, "obesidade": 0.4}
    co = {}

    def lp_c(name):
        return logit(np.array(prev[name])[ag]) + load[name] * Fc

    co["sind_down"] = bern(rng, expit(lp_c("sind_down")))
    co["obesidade"] = bern(rng, expit(lp_c("obesidade") + 0.15 * (ses < 0)))
    co["diabetes"] = bern(rng, expit(lp_c("diabetes") + 0.7 * co["obesidade"]))
    co["cardiopati"] = bern(rng, expit(lp_c("cardiopati") + 0.6 * co["diabetes"]
                                       + 0.4 * co["obesidade"] + 1.8 * co["sind_down"]))
    co["renal"] = bern(rng, expit(lp_c("renal") + 0.9 * co["diabetes"] + 0.5 * co["cardiopati"]))
    co["hepatica"] = bern(rng, expit(lp_c("hepatica") + 0.3 * sexo * (ag >= 4) - 0.15 * ses))
    co["hematologi"] = bern(rng, expit(lp_c("hematologi")))
    co["imunodepre"] = bern(rng, expit(lp_c("imunodepre") + 0.8 * co["hematologi"]
                                       + 0.6 * co["renal"] + 0.4 * co["hepatica"]))
    co["neurologic"] = bern(rng, expit(lp_c("neurologic") + 0.8 * co["sind_down"]))
    co["pneumopati"] = bern(rng, expit(lp_c("pneumopati") + 0.3 * co["neurologic"]))
    co["asma"] = bern(rng, expit(lp_c("asma") + 0.2 * co["obesidade"] - 0.4 * co["pneumopati"]))
    fertile = (sexo == 0) & (idade >= 13) & (idade <= 47)
    p_puerp = np.select([idade < 18, idade < 35, idade < 41], [0.05, 0.075, 0.035], 0.008)
    co["puerpera"] = bern(rng, p_puerp) * fertile

    any_comorb = np.zeros(n, dtype=np.int64)
    for k in COMORB:
        any_comorb |= co[k]

    # ------------------------------------------------------------------ vacinacao
    V = rng.normal(0, 1, n)  # disposicao/acesso a vacinacao
    eligible_infant = rng.random(n) < 0.5  # metade dos <1 ano tem >= 6 meses
    vg_base = np.array([0.18, 0.28, 0.11, 0.08, 0.12, 0.20, 0.47, 0.47])[ag]
    vg_base = np.where((ag == 0) & ~eligible_infant, 0.005, vg_base)
    lp = (logit(vg_base) + 0.9 * V + 0.20 * ses - 0.25 * rural
          + np.array([-0.35, -0.05, 0.0, 0.25, -0.05])[reg]
          + 0.5 * any_comorb * (ag >= 2) * (ag <= 5) + 1.0 * co["puerpera"])
    vac_flu = bern(rng, expit(lp))

    vc_base = np.array([0.02, 0.15, 0.40, 0.60, 0.80, 0.88, 0.92, 0.90])[ag]
    vc_base = np.where((ag == 0) & ~eligible_infant, 0.001, vc_base)
    lp = (logit(vc_base) + 0.8 * V + 0.25 * ses - 0.2 * rural
          + np.array([-0.40, -0.10, 0.10, 0.10, -0.10])[reg])
    vac_cov = bern(rng, expit(lp))

    # ------------------------------------------------------------------ nosocomial
    lp = (-3.7 + 0.5 * Fc + 0.25 * (ag >= 6) + 0.9 * co["imunodepre"] + 0.5 * co["hematologi"]
          + 0.4 * co["renal"] + 0.4 * co["neurologic"] + 0.3 * (serv == 0) - 2.5 * (serv == 3)
          - 0.4 * (ag <= 2))
    noso = bern(rng, expit(lp))

    # ------------------------------------------------------------------ gravidade aguda
    delay = (0.30 * rural - 0.20 * ses + 0.20 * (isN | isNE) + 0.6 * (serv == 3)
             + rng.normal(0, 0.5, n))
    vir_eff = (0.30 * (virus == 1) * ((ag >= 4) & (ag <= 5)) + 0.20 * (virus == 0) * (ag >= 6)
               - 0.20 * (virus == 2))
    age_sev = np.array([0.35, 0.0, -0.15, -0.05, 0.0, 0.15, 0.30, 0.45])[ag]
    S = (0.45 * F + age_sev + vir_eff + delay + 0.5 * noso + 0.35 * co["imunodepre"]
         + 0.25 * co["pneumopati"] + 0.2 * co["obesidade"] - 0.30 * vac_flu
         + 0.25 * peak + rng.normal(0, 0.9, n))
    S = S - S.mean()
    R = rng.normal(0, 0.6, n)  # componente respiratorio compartilhado

    # ------------------------------------------------------------------ sinais e sintomas (verdade)
    sy = {}
    febre_b = np.array([0.88, 0.90, 0.88, 0.86, 0.84, 0.80, 0.68, 0.56])[ag]
    sy["febre"] = bern(rng, expit(logit(febre_b) - 0.15 * S - 0.4 * co["imunodepre"]
                                  - 0.3 * noso))
    tosse_b = np.array([0.82, 0.88, 0.88, 0.86, 0.86, 0.86, 0.82, 0.76])[ag]
    sy["tosse"] = bern(rng, expit(logit(tosse_b) + 0.1 * R))
    garg_b = np.array([0.04, 0.12, 0.38, 0.45, 0.40, 0.33, 0.22, 0.13])[ag]
    sy["garganta"] = bern(rng, expit(logit(garg_b) - 0.25 * S))
    disp_b = np.array([0.66, 0.70, 0.70, 0.72, 0.80, 0.84, 0.83, 0.78])[ag]
    sy["dispneia"] = bern(rng, expit(logit(disp_b) + 0.9 * S + R + 0.5 * co["asma"]))
    dr_b = np.array([0.62, 0.55, 0.50, 0.48, 0.50, 0.55, 0.58, 0.58])[ag]
    sy["desc_resp"] = bern(rng, expit(logit(dr_b) + 1.0 * S + R + 0.3 * co["asma"]))
    sat_b = np.array([0.50, 0.45, 0.42, 0.45, 0.55, 0.65, 0.70, 0.72])[ag]
    sy["saturacao"] = bern(rng, expit(logit(sat_b) + 1.1 * S + 0.8 * R + 0.4 * co["pneumopati"]))
    dia_b = np.array([0.16, 0.14, 0.10, 0.09, 0.10, 0.10, 0.08, 0.07])[ag]
    sy["diarreia"] = bern(rng, expit(logit(dia_b) + 1.6 * gi))
    vom_b = np.array([0.24, 0.30, 0.25, 0.18, 0.14, 0.12, 0.09, 0.07])[ag]
    sy["vomito"] = bern(rng, expit(logit(vom_b) + 1.8 * gi))
    abd_b = np.array([0.03, 0.06, 0.16, 0.15, 0.12, 0.10, 0.07, 0.05])[ag]
    sy["dor_abd"] = bern(rng, expit(logit(abd_b) + 1.4 * gi))
    fad_b = np.array([0.05, 0.10, 0.22, 0.30, 0.40, 0.42, 0.42, 0.40])[ag]
    sy["fadiga"] = bern(rng, expit(logit(fad_b) + 0.25 * S + 0.3 * gi))
    olf_b = np.array([0.002, 0.005, 0.02, 0.04, 0.05, 0.045, 0.03, 0.02])[ag]
    sy["perd_olft"] = bern(rng, olf_b)
    sy["perd_pala"] = np.where(sy["perd_olft"] == 1, bern(rng, np.full(n, 0.70)),
                               bern(rng, olf_b * 0.6))

    # ------------------------------------------------------------------ desfecho
    age_lp = np.array(AGE_LP)[ag]
    # gradiente continuo dentro de 60-79 e 80+
    age_lp = age_lp + 0.025 * np.where(ag == 6, idade - 70, 0) + 0.03 * np.where(ag == 7, idade - 85, 0)
    coef = {"cardiopati": 0.25, "hematologi": 0.45, "sind_down": 0.8, "hepatica": 0.65,
            "asma": -0.35, "diabetes": 0.15, "neurologic": 0.45, "pneumopati": 0.30,
            "imunodepre": 0.70, "renal": 0.55, "obesidade": 0.20, "puerpera": 0.30}
    lp = age_lp + 0.70 * S
    for k, b in coef.items():
        lp = lp + b * co[k]
    lp = (lp + 0.9 * noso + 0.12 * sexo
          + np.array([0.0, 0.30, -0.30, 1.40])[serv]
          + 0.12 * peak - 0.10 * ses + 0.10 * rural
          + np.array([0.20, 0.15, 0.0, -0.05, 0.05])[reg]
          - 0.25 * vac_flu
          - 0.20 * sy["febre"] - 0.15 * sy["garganta"]
          + 0.15 * sy["dispneia"] + 0.30 * sy["desc_resp"] + 0.40 * sy["saturacao"])
    outcome = bern(rng, expit(lp))

    # escolaridade verdadeira (-1 = nao se aplica: < 7 anos)
    esc = np.full(n, -1, dtype=np.int64)
    esc[(idade >= 7) & (idade <= 10)] = 1
    m = (idade >= 11) & (idade <= 14)
    esc[m] = 1 + bern(rng, np.full(m.sum(), 0.8))
    m = (idade >= 15) & (idade <= 17)
    esc[m] = 2 + bern(rng, np.full(m.sum(), 0.45))
    m = idade >= 18
    # coortes mais velhas com menos escolaridade
    cohort = np.clip((idade[m] - 18) / 70.0, 0, 1.2)
    edu_lat = 0.9 * ses[m] - 2.2 * cohort - 0.4 * rural[m] + rng.normal(0, 0.7, m.sum())
    cuts = np.array([-2.3, -0.9, -0.2, 1.3])
    esc[m] = (edu_lat[:, None] > cuts[None, :]).sum(axis=1)

    truth = {"idade": idade, "sexo_masc": sexo, "raca": raca_t, "escolaridade": esc,
             "regiao": reg + 1, "zona_urbana": urbana, "nosocomial": noso,
             "vacina_gripe": vac_flu, "vacina_covid": vac_cov, "outcome": outcome}
    truth.update(co)
    truth.update(sy)
    latent = {"ag": ag, "reg": reg, "serv": serv, "peak": peak, "ses": ses,
              "any_comorb": any_comorb, "fertile": fertile}
    return truth, latent


def record(truth, latent, n):
    """Modelo de registro: decide o que fica vazio (-1). Stream aleatorio proprio."""
    rr = np.random.default_rng(SEED_REC)
    ag, reg, serv, peak = latent["ag"], latent["reg"], latent["serv"], latent["peak"]
    death = truth["outcome"]
    out = {k: truth[k].copy() for k in COLUMNS}

    # qualidade da ficha (vigilancia local + servico + sobrecarga do pico)
    Q = (np.array([-0.50, -0.35, 0.15, 0.40, 0.00])[reg]
         + np.array([0.30, -0.50, -0.05, -0.70])[serv]
         - 0.20 * peak + rr.normal(0, 0.8, n))
    Qd = Q + 0.5 * death  # obitos passam por investigacao/encerramento mais cuidadoso

    def blank(field, p):
        mask = rr.random(n) < p
        out[field][mask] = -1

    # identificacao/dados do paciente
    blank("sexo_masc", np.full(n, 0.0005))
    blank("raca", expit(-2.1 - 0.9 * Q + 0.6 * (serv == 2) + 0.2 * (ag == 0)))
    esc_p = expit(0.05 - 0.7 * Q + 0.25 * (ag >= 6) + 0.3 * (serv == 2))
    esc_p = np.where(truth["escolaridade"] < 0, 1.0, esc_p)  # nao se aplica -> vazio
    blank("escolaridade", esc_p)
    blank("zona_urbana", expit(-2.5 - 0.7 * Q + 0.3 * (serv == 2)))

    # dados clinicos: nosocomial
    blank("nosocomial", expit(-1.2 - 0.8 * Q - 1.5 * truth["nosocomial"] + 0.5 * (serv == 3)))

    # ---- bloco de comorbidades: campo-porta "possui fator de risco"
    anyc = latent["any_comorb"] == 1
    gate_yes = anyc & (rr.random(n) < expit(2.0 + 0.6 * Qd))
    # quando a porta e "sim": estilo da linha (marca todos os quadros x so os presentes)
    fill_all_yes = rr.random(n) < expit(-0.4 + 0.9 * Qd)
    # quando a porta e "nao"/ignorado: quase sempre bloco inteiro vazio
    fill_all_no = rr.random(n) < expit(-1.7 + 0.6 * Qd)
    male = truth["sexo_masc"] == 1
    for k in COMORB:
        v = truth[k]
        extra = 0.0
        if k in ("obesidade", "hematologi", "sind_down", "hepatica"):
            extra = 0.4
        u = rr.random(n)
        res = np.full(n, -1, dtype=np.int64)
        # porta sim, condicao presente: marcada 1 (algum sub-registro vira vazio/0)
        pres = gate_yes & (v == 1)
        res[pres & (u < 0.92)] = 1
        res[pres & (u >= 0.92) & (u < 0.94)] = 0
        # porta sim, condicao ausente
        absent_yes = gate_yes & (v == 0)
        p0 = np.where(fill_all_yes, expit(2.6 - extra), expit(-2.2 - extra))
        if k == "puerpera":
            p0 = np.where(male, p0 * 0.35, np.where(latent["fertile"], p0, p0 * 0.7))
        res[absent_yes & (u < p0)] = 0
        # porta nao/ignorado: condicao presente (sub-notificada) ou ausente
        nog = ~gate_yes
        p0n = np.where(fill_all_no, expit(2.4 - extra), 0.02)
        if k == "puerpera":
            p0n = np.where(male, p0n * 0.35, p0n)
        res[nog & (u < p0n)] = 0
        out[k] = res

    # ---- bloco de sinais e sintomas: estilo de preenchimento da linha
    sec_blank = rr.random(n) < expit(-3.8 - 0.5 * Q + 0.8 * (serv == 3))
    full = rr.random(n) < expit(0.5 + 0.8 * Q)
    for k in SYMPT_CORE + SYMPT_EXT:
        v = truth[k]
        ext = k in SYMPT_EXT
        new = k in ("dor_abd", "fadiga", "perd_olft", "perd_pala")
        p_abs_full = 0.03 + (0.20 if ext else 0.0) + (0.12 if new else 0.0)
        p_abs_part = 0.70 + (0.20 if ext else 0.0)
        if k in ("desc_resp", "saturacao"):
            p_abs_full += 0.05
            p_abs_part = 0.78
        p_abs = np.where(full, p_abs_full, p_abs_part)
        if k == "garganta":
            p_abs = np.where(ag <= 1, np.minimum(p_abs + 0.20, 0.97), p_abs)
        if k == "saturacao":
            p_abs = np.where(serv == 1, np.minimum(p_abs + 0.08, 0.97), p_abs)
        if k in ("perd_olft", "perd_pala"):
            p_abs = np.where(ag <= 1, np.minimum(p_abs + 0.20, 0.98), p_abs)
        p_pres = 0.02 + (0.04 if ext else 0.0)
        p = np.where(v == 1, p_pres, p_abs)
        p = np.where(sec_blank, 1.0, p)
        blank(k, p)

    # ---- bloco de vacinacao (linha compartilhada: cartao disponivel ou nao)
    card = rr.normal(0, 1, n)
    blank("vacina_gripe", expit(-0.05 - 0.7 * Qd + 0.9 * card - 0.5 * (ag <= 1)
                                + 0.2 * (ag >= 7) - 0.4 * truth["vacina_gripe"]))
    blank("vacina_covid", expit(-0.55 - 0.6 * Qd + 0.9 * card + 0.7 * (ag == 0)
                                - 0.4 * truth["vacina_covid"]))
    return out


def main():
    if len(sys.argv) != 3:
        print("uso: python simulador.py N saida.csv")
        sys.exit(1)
    n = int(sys.argv[1])
    path = sys.argv[2]
    truth, latent = simulate(n)
    rec = record(truth, latent, n)
    cols = [rec[c] for c in COLUMNS]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for i in range(n):
            w.writerow(["" if c[i] < 0 else str(int(c[i])) for c in cols])


if __name__ == "__main__":
    main()
