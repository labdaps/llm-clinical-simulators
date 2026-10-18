"""Simulador knowledge-only: criancas e adolescentes (0-19 anos) hospitalizados com SRAG por
COVID-19 (RT-PCR) no SIVEP-Gripe, fev/2020 a mai/2021; desfecho = obito hospitalar.

Uso: python simulador.py N saida.csv

Estrutura (tudo vem de conhecimento previo, nenhum dado real):
  1. Latentes: regiao/periodo, vulnerabilidade social (V), tipo de servico (publico/privado),
     perfil cronico (classe de comorbidade), subtipo clinico (respiratorio tipico,
     inflamatorio/SIM-P-like, leve/incidental), gravidade continua (S).
  2. Variaveis registradas condicionais aos latentes.
  3. Obito ~ Bernoulli(expit(f(latentes, variaveis verdadeiras))).
  4. Modelo de registro (fluxo aleatorio separado): campos em branco por bloco do formulario,
     dependentes de regiao, periodo, servico, idade, gravidade e desfecho.
"""
import csv
import sys

import numpy as np

SEED = 20200226

COLS = [
    "idade", "sexo_masc", "raca", "escolaridade", "regiao", "zona_urbana", "nosocomial",
    "cardiopati", "hematologi", "sind_down", "hepatica", "asma", "diabetes", "neurologic",
    "pneumopati", "imunodepre", "renal", "obesidade", "puerpera",
    "febre", "tosse", "garganta", "dispneia", "desc_resp", "saturacao", "diarreia", "vomito",
    "dor_abd", "fadiga", "perd_olft", "perd_pala", "outcome",
]
COMORB = ["cardiopati", "hematologi", "sind_down", "hepatica", "asma", "diabetes", "neurologic",
          "pneumopati", "imunodepre", "renal", "obesidade", "puerpera"]
SINTOMAS = ["febre", "tosse", "garganta", "dispneia", "desc_resp", "saturacao", "diarreia",
            "vomito", "dor_abd", "fadiga", "perd_olft", "perd_pala"]
CAMPOS_NOVOS = ["dor_abd", "fadiga", "perd_olft", "perd_pala"]  # entraram na ficha em 2020


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    p = np.asarray(p, dtype=float)
    return np.log(p / (1.0 - p))


def cat(rng, probs):
    """Amostra categorica linha a linha; probs: (n, k)."""
    probs = probs / probs.sum(axis=1, keepdims=True)
    c = probs.cumsum(axis=1)
    u = rng.random(probs.shape[0])[:, None]
    return (u > c).sum(axis=1)


def simular(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_lat, s_rec = ss.spawn(2)
    rng = np.random.default_rng(s_lat)   # latentes, variaveis verdadeiras, desfecho
    rr = np.random.default_rng(s_rec)    # modelo de registro (missing)

    # ------------------------------------------------------------------ 1. contexto
    # regiao: 1 N, 2 NE, 3 SE, 4 S, 5 CO
    regiao = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.11, 0.25, 0.42, 0.11, 0.11])
    # mes de inicio de sintomas: 0 = fev/mar-2020 ... 14 = mai-2021
    base_mes = np.array([1, 3, 6, 8, 8, 6, 4, 3, 4, 5, 5, 5, 9, 8, 7], float)
    mod = {
        1: [2.0, 3.0, 2.5, 1.5, 1.0, .7, .6, .6, .7, 1.0, 2.2, 1.5, 1.0, .8, .7],
        2: [1.5, 2.0, 2.0, 1.5, 1.0, .8, .7, .7, .8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        3: [1.0, 1.0, 1.0, 1.1, 1.1, 1.0, 1.0, 1.0, 1.1, 1.1, 1.0, 1.0, 1.1, 1.1, 1.0],
        4: [.3, .4, .5, .8, 1.2, 1.2, 1.0, 1.0, 1.4, 1.5, 1.0, 1.0, 1.5, 1.2, 1.0],
        5: [.3, .5, .7, 1.0, 1.4, 1.4, 1.2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.3, 1.1, 1.0],
    }
    pm = np.array([base_mes * np.array(mod[r]) for r in regiao])
    mes = cat(rng, pm)
    precoce = (mes <= 2).astype(float)          # mar-mai/2020: teste restrito, rede saturada
    onda2 = (mes >= 11).astype(float)

    # idade: bimodal (lactentes e adolescentes)
    w_idade = np.array([22, 9, 5, 4, 3.5, 3, 3, 3, 3, 3, 2.8, 2.8, 3, 3.2, 3.4,
                        4.2, 4.6, 5.0, 5.6, 6.2], float)
    idade = rng.choice(np.arange(20), size=n, p=w_idade / w_idade.sum())
    lact = (idade == 0)
    adol = (idade >= 15)

    p_masc = np.where(lact, 0.55, np.where(adol, 0.42, 0.52))
    sexo = (rng.random(n) < p_masc).astype(int)

    # raca (1 branca, 2 preta, 3 amarela, 4 parda, 5 indigena) por regiao
    pr = {1: [.13, .04, .01, .74, .08], 2: [.18, .08, .015, .715, .01],
          3: [.46, .10, .01, .427, .003], 4: [.78, .05, .005, .155, .01],
          5: [.33, .07, .015, .56, .025]}
    raca = 1 + cat(rng, np.array([pr[r] for r in regiao]))
    indig = raca == 5

    p_rural = np.array([0, .17, .20, .06, .10, .09])[regiao]
    p_rural = np.where(indig, 0.75, p_rural)
    rural = rng.random(n) < p_rural
    zona_urbana = (~rural).astype(int)

    # vulnerabilidade social (latente)
    v_reg = np.array([0, .6, .5, -.2, -.4, 0.0])[regiao]
    v_raca = np.array([0, -.25, .3, -.2, .2, 1.1])[raca]
    V = v_reg + v_raca + 0.5 * rural + rng.normal(0, 0.7, n)

    p_priv = np.array([0, .12, .15, .28, .25, .22])[regiao]
    privado = rng.random(n) < expit(logit(p_priv) - 0.6 * V)

    # ------------------------------------------------------------------ 2. perfil cronico
    # classes: 0 nenhuma, 1 neuro-complexo, 2 cardiopatia, 3 onco/hemato, 4 renal,
    #          5 metabolico (obesidade/diabetes), 6 respiratorio, 7 Down, 8 hepatico
    def perfil(a):
        if a == 0:
            p = [.03, .035, .008, .006, .002, .02, .012, .006]
        elif a <= 4:
            p = [.06, .03, .03, .01, .005, .05, .015, .005]
        elif a <= 11:
            p = [.07, .025, .06, .015, .03, .07, .012, .006]
        else:
            p = [.05, .02, .05, .02, .07, .05, .008, .006]
        return [1 - sum(p)] + p
    tab = {a: perfil(a) for a in range(20)}
    pc = np.array([tab[a] for a in idade])
    pc[:, 1:] *= np.exp(0.12 * V)[:, None]       # mais doenca cronica nao controlada em vulneraveis
    classe = cat(rng, pc)

    u = lambda: rng.random(n)
    c = {k: np.zeros(n, dtype=int) for k in COMORB}

    def marca(nome, cond, p):
        c[nome] = np.where(cond & (u() < p), 1, c[nome])

    k1, k2, k3, k4, k5, k6, k7, k8 = [(classe == i) for i in range(1, 9)]
    marca("neurologic", k1, 1.0); marca("pneumopati", k1, .25); marca("cardiopati", k1, .08)
    marca("imunodepre", k1, .03)
    marca("cardiopati", k2, 1.0); marca("pneumopati", k2, .08); marca("renal", k2, .04)
    marca("neurologic", k2, .08)
    falciforme = k3 & (u() < 0.4)
    onco = k3 & ~falciforme
    marca("hematologi", falciforme, 1.0); marca("imunodepre", falciforme, .08)
    marca("imunodepre", onco, 1.0); marca("hematologi", onco, .45)
    marca("renal", k4, 1.0); marca("imunodepre", k4, .30); marca("cardiopati", k4, .08)
    ob = k5 & (u() < 0.72)
    marca("obesidade", ob, 1.0); marca("diabetes", k5 & ~ob, 1.0); marca("diabetes", ob, .12)
    marca("asma", k5, .10)
    p_asma = np.where(idade >= 2, 0.65, 0.15)
    asm = k6 & (u() < p_asma)
    marca("asma", asm, 1.0); marca("pneumopati", k6 & ~asm, 1.0); marca("pneumopati", asm, .06)
    marca("sind_down", k7, 1.0); marca("cardiopati", k7, .45); marca("pneumopati", k7, .10)
    marca("neurologic", k7, .10); marca("obesidade", k7 & (idade >= 8), .15)
    marca("hepatica", k8, 1.0); marca("imunodepre", k8, .30)
    # fundo independente (asma leve, obesidade em adolescentes, DM1)
    marca("asma", idade >= 2, .025)
    marca("obesidade", idade >= 10, .025)
    marca("diabetes", idade >= 8, .004)

    # puerperio: adolescentes do sexo feminino (mais em N/NE e vulneraveis)
    pp = np.select([idade >= 18, idade >= 15, idade >= 12], [0.10, 0.06, 0.015], 0.0)
    pp = np.where(sexo == 0, pp, 0.0)
    pp = np.where(pp > 0, expit(logit(np.clip(pp, 1e-6, 1)) + 0.25 * V), 0.0)
    c["puerpera"] = (u() < pp).astype(int)

    peso = {"cardiopati": .5, "hematologi": .4, "sind_down": .5, "hepatica": .6, "asma": .05,
            "diabetes": .35, "neurologic": .6, "pneumopati": .5, "imunodepre": .7, "renal": .6,
            "obesidade": .3, "puerpera": .1}
    K = sum(peso[k] * c[k] for k in COMORB)       # carga cronica
    cronico = (classe > 0)

    # infeccao hospitalar: UTI neonatal, cronicos complexos, imunossuprimidos
    nos = (u() < expit(-3.8 + 1.0 * cronico + 0.9 * lact + 0.7 * c["imunodepre"]
                         + 0.2 * onda2)).astype(int)

    # escolaridade verdadeira (so faz sentido >= 7 anos)
    atraso = np.clip(np.round(rng.normal(0.4 + 0.6 * V, 1.0)), 0, None)
    anos = np.clip(idade - 6 - atraso, 0, None)
    escol = np.select([anos == 0, anos <= 5, anos <= 9, anos <= 12], [0, 1, 2, 3], 4)
    escol = np.where((idade >= 18) & (escol == 4) & (u() < 0.5), 3, escol)

    # ------------------------------------------------------------------ 3. subtipo e gravidade
    p_misc = np.select([idade == 0, idade <= 2, idade <= 14], [.02, .05, .10], .04)
    p_misc = p_misc * np.where(cronico, 0.5, 1.0)
    p_leve = np.select([idade == 0, idade <= 4, idade <= 11], [.40, .25, .20], .22)
    p_leve = np.where(c["puerpera"] == 1, 0.50, p_leve)
    p_leve = p_leve * np.where(precoce == 1, 0.6, 1.0)   # no inicio so testava o grave
    p_tip = 1 - p_misc - p_leve
    sub = cat(rng, np.column_stack([p_tip, p_misc, p_leve]))  # 0 tipico, 1 inflamatorio, 2 leve
    misc = sub == 1
    leve = sub == 2

    S = (rng.normal(0, 1, n) + np.array([0.0, 0.5, -1.1])[sub] + 0.45 * K + 0.25 * V
         + 0.25 * precoce + 0.10 * lact + 0.10 * adol + 0.3 * nos)

    # ------------------------------------------------------------------ sintomas verdadeiros
    def bern(lg):
        return (rng.random(n) < expit(lg)).astype(int)

    pre_verbal = idade <= 3
    escolar = (idade >= 5) & (idade <= 11)
    s = {}
    s["febre"] = bern(1.1 + 0.15 * S + 2.0 * misc - 0.6 * (c["puerpera"] == 1) + 0.2 * lact)
    s["tosse"] = bern(0.7 + 0.2 * S - 1.4 * misc - 0.6 * leve + 0.2 * (idade >= 5)
                      - 0.3 * lact)
    s["garganta"] = bern(-2.4 + 1.0 * escolar + 1.5 * (idade >= 12) - 0.6 * misc + 0.3 * leve
                         - 0.1 * S)
    s["dispneia"] = bern(-0.2 + 1.1 * S + 0.3 * (c["asma"] == 1) + 0.2 * (sub == 0))
    s["desc_resp"] = bern(-0.9 + 1.2 * S + 0.4 * pre_verbal + 0.4 * (c["neurologic"] == 1))
    s["saturacao"] = bern(-1.1 + 1.3 * S + 0.4 * (c["pneumopati"] + c["cardiopati"] > 0)
                          - 0.4 * misc)
    gi = rng.normal(0, 0.7, n) + 1.6 * misc          # latente gastrointestinal compartilhado
    s["diarreia"] = bern(-1.8 + gi + 0.3 * pre_verbal)
    s["vomito"] = bern(-1.5 + gi + 0.2 * pre_verbal + 0.1 * S)
    s["dor_abd"] = bern(-2.0 + gi - 1.5 * pre_verbal + 0.5 * (idade >= 5)
                        + 0.4 * (c["puerpera"] == 1))
    s["fadiga"] = bern(-2.6 + 0.9 * (idade >= 5) + 0.6 * (idade >= 12) + 0.35 * S
                       + 0.3 * misc)
    ol = (-5.0 + 1.8 * (idade >= 5) + 1.6 * (idade >= 12) - 0.3 * S - 0.8 * misc
          + 0.2 * leve)
    s["perd_olft"] = bern(ol)
    s["perd_pala"] = np.where(s["perd_olft"] == 1, bern(np.full(n, 1.3)),
                              bern(ol - 1.6))

    # ------------------------------------------------------------------ 4. desfecho
    ef_idade = np.select([idade == 0, idade == 1, idade <= 4, idade <= 11, idade <= 14],
                         [0.50, 0.15, -0.20, -0.25, 0.0], 0.15)
    b = {"cardiopati": .6, "hematologi": .5, "sind_down": .6, "hepatica": .8, "asma": -.1,
         "diabetes": .5, "neurologic": .7, "pneumopati": .5, "imunodepre": .9, "renal": .8,
         "obesidade": .5, "puerpera": .3}
    lo = (-4.72 + 1.05 * S + ef_idade
          + sum(b[k] * c[k] for k in COMORB)
          + np.array([0, .15, .15, 0, .15, .8])[raca]
          + np.array([0, .5, .45, 0, -.1, .15])[regiao]
          + 0.2 * rural + 0.7 * nos + 0.3 * V - 0.5 * privado
          + 0.25 * precoce - 0.1 * onda2 - 0.3 * misc
          + 0.5 * s["saturacao"] + 0.4 * s["desc_resp"] + 0.2 * s["dispneia"]
          - 0.3 * s["perd_olft"] - 0.2 * s["garganta"]
          + 0.12 * np.where(idade >= 7, atraso, 0))
    outcome = (rng.random(n) < expit(lo)).astype(int)

    # ------------------------------------------------------------------ 5. modelo de registro
    # completude do local/registro (latente, fluxo proprio)
    C = (np.array([0, -.4, -.2, .2, .4, 0.0])[regiao] + 0.03 * mes - 0.1 * privado
         + 0.35 * outcome + 0.1 * S + rr.normal(0, 0.6, n))
    ru = lambda: rr.random(n)
    out = {}

    out["idade"] = idade.astype(object)
    out["sexo_masc"] = sexo.astype(object)
    out["regiao"] = regiao.astype(object)
    out["outcome"] = outcome.astype(object)

    def com_missing(val, p_miss):
        v = val.astype(object)
        v[ru() < p_miss] = None
        return v

    out["raca"] = com_missing(raca, expit(-1.05 - 0.8 * C + 0.5 * privado
                                            + 0.3 * (regiao == 3) - 0.6 * indig))
    out["zona_urbana"] = com_missing(zona_urbana, expit(-2.3 - 0.8 * C + 0.3 * privado))
    out["nosocomial"] = com_missing(nos, expit(-1.0 - 0.9 * C + 0.2 * privado))
    pm_esc = np.where(idade < 7, 1.0, expit(0.7 - 0.6 * C + 0.4 * (idade < 12) + 0.3 * privado))
    out["escolaridade"] = com_missing(escol, pm_esc)

    # bloco "fatores de risco": se marcado "nao", os itens ficam em branco; se "sim",
    # os presentes recebem 1 e os ausentes as vezes 0, as vezes branco
    tem = sum(c[k] for k in COMORB) > 0
    reconhecido = tem & (ru() < expit(1.8 + 0.6 * C))
    zera_neg = ru() < expit(-1.4 + 0.7 * C)            # sem fator: preenche todos com "nao"
    zera_pos = ru() < expit(-0.3 + 0.8 * C)            # com fator: preenche ausentes com "nao"
    for k in COMORB:
        v = np.full(n, None, dtype=object)
        pres = reconhecido & (c[k] == 1)
        v[pres & (ru() < 0.94)] = 1
        aus_pos = reconhecido & (c[k] == 0) & zera_pos & (ru() < 0.9)
        aus_neg = ~reconhecido & zera_neg & (ru() < 0.93)
        v[aus_pos | aus_neg] = 0
        if k == "puerpera":
            nao_aplica = (sexo == 1) | (idade < 10)
            v[nao_aplica & (ru() < 0.45)] = None
        out[k] = v

    # bloco de sinais e sintomas
    bloco_vazio = ru() < expit(-3.3 - 0.5 * C)
    zera_s = ru() < expit(0.4 + 0.8 * C)
    disp_novos = np.where(mes <= 3, 0.35, np.where(mes <= 5, 0.75, 0.97))  # ficha atualizada
    for k in SINTOMAS:
        val = s[k]
        v = np.full(n, None, dtype=object)
        v[(val == 1) & (ru() < 0.95)] = 1
        p0 = np.where(zera_s, 0.92, 0.15)
        v[(val == 0) & (ru() < p0)] = 0
        if k == "saturacao":   # oximetria nem sempre feita/anotada, pior em lactente
            v[ru() < expit(-2.6 - 0.5 * C + 0.6 * lact + 0.3 * (regiao <= 2))] = None
        if k in ("perd_olft", "perd_pala", "garganta", "fadiga"):
            # nao avaliavel em pre-verbal: em geral fica em branco/ignorado
            v[pre_verbal & (val == 0) & (ru() < 0.55)] = None
        if k in CAMPOS_NOVOS:
            v[ru() > disp_novos] = None
        v[bloco_vazio] = None
        out[k] = v

    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    path = sys.argv[2] if len(sys.argv) > 2 else "saida.csv"
    out = simular(n)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        cols = [out[k] for k in COLS]
        for i in range(n):
            w.writerow(["" if col[i] is None else int(col[i]) for col in cols])


if __name__ == "__main__":
    main()
