"""Simulador knowledge-only: SRAG por influenza (RT-PCR), SIVEP-Gripe, Brasil 2024.

Uso: python simulador.py N saida.csv

Modelo gerativo em quatro camadas:
  1. Latentes: idade/case mix, regiao e periodo (pico sazonal), vulnerabilidade social,
     tipo de servico, fragilidade, subtipo viral, atraso ate a internacao, gravidade.
  2. Variaveis "verdadeiras" condicionais aos latentes.
  3. Desfecho (obito) como funcao logistica do estado latente e das variaveis verdadeiras.
  4. Modelo de registro (stream aleatorio separado): unidade notificadora com
     qualidade propria, blocos do formulario que somem juntos, campo "fator de risco"
     que governa o bloco de comorbidades, preenchimento so-positivos dos sintomas,
     e investigacao de obito que melhora a completude.

Apenas biblioteca padrao + numpy. Semente fixa, saida deterministica.
"""
import csv
import sys

import numpy as np

SEED = 2024_0517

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
SINTOMAS = ["febre", "tosse", "garganta", "dispneia", "desc_resp", "saturacao",
            "diarreia", "vomito", "dor_abd", "fadiga", "perd_olft", "perd_pala"]

# Intercepto do desfecho calibrado uma vez para letalidade-alvo ~11-12%
# (SRAG por influenza hospitalizada no Brasil pos-pandemia).
OUTCOME_INTERCEPT = -4.50


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def bern(rng, p):
    return (rng.random(p.shape) < p).astype(np.int8)


def piecewise(age, cuts, values):
    """values[i] para cuts[i-1] <= age < cuts[i]; len(values) == len(cuts) + 1."""
    idx = np.searchsorted(np.asarray(cuts), age, side="right")
    return np.asarray(values, dtype=float)[idx]


# ---------------------------------------------------------------------------
# Camadas 1-3: biologia, contexto e desfecho
# ---------------------------------------------------------------------------
def simulate_truth(n, rng):
    T = {}

    # --- idade: distribuicao bimodal tipica da SRAG por influenza ---
    groups = [(0, 0), (1, 4), (5, 11), (12, 19), (20, 39), (40, 59), (60, 69), (70, 79), (80, 104)]
    gp = np.array([0.11, 0.15, 0.07, 0.03, 0.08, 0.13, 0.12, 0.14, 0.17])
    g = rng.choice(len(groups), size=n, p=gp / gp.sum())
    age = np.empty(n, dtype=int)
    for k, (lo, hi) in enumerate(groups):
        m = g == k
        cnt = int(m.sum())
        if k == len(groups) - 1:
            # 80+: decaimento aproximadamente exponencial
            a = 80 + np.floor(rng.exponential(6.5, cnt)).astype(int)
            age[m] = np.minimum(a, hi)
        elif k == 1:
            # 1-4: mais concentrado em 1-2 anos
            age[m] = rng.choice([1, 2, 3, 4], size=cnt, p=[0.36, 0.27, 0.21, 0.16])
        else:
            age[m] = rng.integers(lo, hi + 1, cnt)
    # lactentes: meses (latente) para elegibilidade vacinal
    months = np.where(age == 0, rng.integers(0, 12, n), 12 * age)
    T["idade"] = age

    # --- sexo: leve predominio masculino em criancas e idosos ---
    p_male = np.where(age < 12, 0.53, np.where(age >= 60, 0.47, 0.44))
    sexo = bern(rng, p_male)
    T["sexo_masc"] = sexo

    # --- regiao e periodo (pico sazonal) ---
    regiao = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.07, 0.19, 0.43, 0.22, 0.09])
    T["regiao"] = regiao
    peak = bern(rng, np.full(n, 0.55))  # notificado na semana de pico regional

    # --- vulnerabilidade social (continua) ---
    mu_v = np.array([0, 0.6, 0.5, -0.2, -0.4, 0.0])[regiao]
    v = mu_v + rng.normal(0, 1, n)

    # --- zona de residencia ---
    reg_rural = np.array([0, 0.5, 0.5, -0.2, 0.1, 0.0])[regiao]
    rural = bern(rng, sig(-2.4 + 0.9 * v + reg_rural))
    T["zona_urbana"] = 1 - rural

    # --- tipo de servico: 0 publico de referencia, 1 publico pequeno/medio, 2 privado/filantropico ---
    reg_priv = np.array([0, -0.5, -0.3, 0.3, 0.2, 0.0])[regiao]
    p_priv = sig(-0.8 - 0.8 * v + reg_priv)
    reg_small = np.array([0, 0.6, 0.4, -0.2, 0.0, 0.1])[regiao]
    p_small = sig(-0.5 + 0.5 * v + reg_small + 0.6 * rural)
    u = rng.random(n)
    serv = np.where(u < p_priv, 2, np.where(rng.random(n) < p_small, 1, 0))

    # --- raca/cor (verdadeira) ---
    #                 branca preta amarela parda indigena
    base = {1: [0.16, 0.07, 0.01, 0.70, 0.06],
            2: [0.24, 0.11, 0.01, 0.635, 0.005],
            3: [0.50, 0.12, 0.012, 0.365, 0.003],
            4: [0.79, 0.055, 0.007, 0.143, 0.005],
            5: [0.34, 0.09, 0.012, 0.535, 0.023]}
    logb = np.log(np.array([base[r] for r in regiao]))
    vload = np.array([-0.5, 0.3, -0.2, 0.3, 0.4])
    logits = logb + v[:, None] * vload[None, :]
    logits[:, 4] += 1.3 * rural
    pr = np.exp(logits)
    pr /= pr.sum(1, keepdims=True)
    cum = pr.cumsum(1)
    raca = (rng.random(n)[:, None] > cum).sum(1) + 1
    raca = np.minimum(raca, 5)
    T["raca"] = raca

    # --- escolaridade (verdadeira; NA < 7 anos) ---
    s_lat = 2.4 - 0.028 * (age - 40) - 0.75 * v - 0.6 * rural + rng.normal(0, 0.9, n)
    esc = np.digitize(s_lat, [0.6, 1.6, 2.4, 3.4])
    kid = (age >= 7) & (age <= 17)
    esc_kid = np.where(age <= 10, 1, np.where(age <= 14, 2, np.where(rng.random(n) < 0.8, 3, 2)))
    esc_kid = np.where((esc_kid == 1) & (rng.random(n) < 0.05), 0, esc_kid)
    esc = np.where(kid, esc_kid, esc)
    esc = np.where(age < 7, -1, esc)
    T["escolaridade"] = esc

    # --- fragilidade (latente) ---
    f = rng.normal(0, 1, n) + 0.2 * v + np.where(age >= 85, 0.3, 0.0)

    # --- comorbidades verdadeiras ---
    A = age.astype(float)
    down = bern(rng, sig(piecewise(A, [20, 60], [-4.9, -5.8, -8.0])))

    def comorb(cuts, vals, load, extra=0.0):
        return bern(rng, sig(piecewise(A, cuts, vals) + load * f + extra))

    cardio = comorb([20, 40, 60, 80], [-4.8, -3.4, -1.6, -0.35, 0.15], 0.9, 2.0 * down)
    obes = comorb([5, 20, 40, 60, 80], [-5.0, -3.8, -1.9, -1.7, -2.5, -3.6], 0.3, 0.15 * v)
    diab = comorb([20, 40, 60, 80], [-6.0, -3.3, -1.5, -0.85, -1.1], 0.6, 0.9 * obes + 0.15 * v)
    renal = comorb([20, 40, 60, 80], [-6.0, -4.6, -3.3, -2.7, -2.5], 0.8, 0.9 * diab + 0.4 * cardio)
    neuro = comorb([5, 20, 60, 80], [-3.0, -2.9, -3.5, -2.4, -1.3], 0.8, 1.5 * down)
    pneumo = comorb([20, 40, 60, 80], [-4.6, -4.6, -3.0, -1.8, -1.9], 0.7, 0.2 * v)
    asma = comorb([2, 20, 60], [-4.0, -2.1, -2.8, -3.4], 0.25)
    imuno = comorb([20, 60], [-4.2, -3.0, -3.0], 0.6)
    hemat = comorb([20], [-4.4, -4.8], 0.5, 0.8 * (raca == 2))
    hepat = comorb([20, 60], [-6.0, -4.2, -4.0], 0.5)
    fert = (sexo == 0) & (age >= 13) & (age <= 49)
    p_puerp = np.where((age >= 15) & (age <= 44), 0.04, 0.008)
    puerp = np.where(fert, bern(rng, p_puerp), 0).astype(np.int8)

    T.update(cardiopati=cardio, hematologi=hemat, sind_down=down, hepatica=hepat, asma=asma,
             diabetes=diab, neurologic=neuro, pneumopati=pneumo, imunodepre=imuno,
             renal=renal, obesidade=obes, puerpera=puerp)
    n_major = cardio + diab + neuro + pneumo + renal + imuno + hepat + hemat + obes + down

    # --- vacinacao (verdadeira) ---
    g_base = np.where(months < 6, -9.0,
              np.where(age < 6, -0.6, np.where(age < 60, -1.7, 0.15)))
    vac_g = bern(rng, sig(g_base - 0.3 * v + 0.35 * (n_major > 0) + 0.8 * puerp
                          + 0.3 * (serv == 2)))
    c_base = np.where(months < 6, -9.0,
              np.where(age < 5, -1.6, np.where(age < 12, -0.4, np.where(age < 60, 1.8, 2.6))))
    vac_c = bern(rng, sig(c_base - 0.3 * v + 0.9 * vac_g))
    T["vacina_gripe"], T["vacina_covid"] = vac_g, vac_c

    # --- subtipo viral (latente): 0 A(H3N2), 1 A(H1N1)pdm09, 2 B ---
    sub_logit = np.stack([
        np.zeros(n),
        -0.6 + 0.5 * ((age >= 20) & (age < 60)) + np.where(regiao <= 2, 0.3, 0.0),
        -1.6 + 0.9 * ((age >= 5) & (age < 20)),
    ], 1)
    sp = np.exp(sub_logit)
    sp /= sp.sum(1, keepdims=True)
    subtipo = (rng.random(n)[:, None] > sp.cumsum(1)).sum(1)
    subtipo = np.minimum(subtipo, 2)

    # --- atraso sintoma -> internacao (dias, latente) ---
    delay = np.exp(np.log(3.5) + 0.15 * v + 0.15 * (regiao == 1) + 0.1 * (serv == 1)
                   + rng.normal(0, 0.55, n))

    # --- nosocomial ---
    noso = bern(rng, sig(-4.1 + 0.6 * f + 0.9 * imuno + 0.5 * (age >= 80)
                         + 0.4 * (serv == 0) + 0.3 * renal))
    T["nosocomial"] = noso

    # --- gravidade a admissao (latente continuo) ---
    sev_age = piecewise(A, [1, 5, 20, 40, 60, 70, 80], [0.35, 0.0, -0.3, -0.1, 0.15, 0.3, 0.45, 0.6])
    sev_sub = np.where(subtipo == 1, 0.15 + 0.25 * ((age >= 20) & (age < 60)),
               np.where(subtipo == 2, -0.2, 0.0))
    S = (sev_age + 0.35 * f + 0.18 * n_major + sev_sub + 0.35 * np.log(delay / 3.5)
         + 0.12 * v - 0.25 * vac_g - 0.1 * vac_c + 0.15 * peak
         + rng.normal(0, 0.85, n))

    # --- sinais e sintomas verdadeiros ---
    elder = np.clip(A - 60, 0, None)
    infant = (age < 2)
    febre = bern(rng, sig(1.8 - 0.03 * elder - 0.15 * f + 0.1 * S - 0.2 * noso))
    tosse = bern(rng, sig(2.0 + 0.2 * S - 0.4 * noso))
    garg = bern(rng, sig(-0.6 + 0.4 * ((age >= 5) & (age < 60)) - 1.6 * infant
                         - 0.5 * (age >= 70) - 0.25 * S))
    disp = bern(rng, sig(1.0 + 1.0 * S))
    desc = bern(rng, sig(-0.2 + 1.1 * S + 0.4 * infant))
    satu = bern(rng, sig(0.1 + 1.2 * S + 0.2 * (age >= 60) - 0.3 * infant))
    diarr = bern(rng, sig(-2.3 + 0.3 * (age < 12) + 0.3 * (subtipo == 2)))
    vomi = bern(rng, sig(-2.1 + 1.0 * (age < 12) + 0.2 * (subtipo == 2)))
    dorab = bern(rng, sig(-2.7 + 0.5 * ((age >= 5) & (age < 40))))
    fadi = bern(rng, sig(-1.0 + 0.5 * (age >= 20) - 1.5 * infant + 0.2 * S))
    polf = bern(rng, sig(-3.6 + 0.7 * ((age >= 15) & (age < 70)) - 2.0 * (age < 5)))
    ppal = bern(rng, sig(np.where(polf == 1, 2.0, -3.7 + 0.5 * ((age >= 15) & (age < 70))
                                  - 2.0 * (age < 5))))
    T.update(febre=febre, tosse=tosse, garganta=garg, dispneia=disp, desc_resp=desc,
             saturacao=satu, diarreia=diarr, vomito=vomi, dor_abd=dorab, fadiga=fadi,
             perd_olft=polf, perd_pala=ppal)

    # --- desfecho: obito por qualquer causa no episodio ---
    o_age = piecewise(A, [1, 5, 20, 40, 60, 70, 80, 90],
                      [-0.45, -0.6, -0.5, 0.0, 0.6, 1.0, 1.35, 1.7, 2.0])
    L = (OUTCOME_INTERCEPT + o_age + 1.0 * S + 0.15 * sexo
         + 0.2 * cardio + 0.2 * diab + 0.45 * neuro + 0.3 * pneumo + 0.55 * renal
         + 0.7 * imuno + 0.6 * hepat + 0.4 * hemat + 0.3 * obes + 0.8 * down
         - 0.3 * asma + 0.3 * puerp
         + 0.9 * noso - 0.3 * vac_g
         + np.where(serv == 1, 0.35, np.where(serv == 2, -0.3, 0.0))
         + 0.15 * v + 0.1 * rural + 0.15 * peak
         - 0.1 * febre - 0.15 * garg - 0.1 * vomi - 0.2 * polf
         + 0.25 * satu + 0.2 * desc)
    T["outcome"] = bern(rng, sig(L))

    latent = dict(v=v, serv=serv, peak=peak, f=f, S=S, months=months, rural=rural,
                  subtipo=subtipo, n_major=n_major)
    return T, latent


# ---------------------------------------------------------------------------
# Camada 4: modelo de registro (stream separado)
# ---------------------------------------------------------------------------
def apply_recording(T, lat, rr):
    n = len(T["idade"])
    age = T["idade"]
    regiao = T["regiao"]
    serv = lat["serv"]
    death = T["outcome"]
    R = {k: T[k].astype(float).copy() for k in T}

    # unidades notificadoras: 80 por celula regiao x tipo de servico, qualidade propria
    n_units = 80
    q_units = rr.normal(0, 0.8, size=(6, 3, n_units))
    unit = rr.integers(0, n_units, n)
    q = q_units[regiao, serv, unit]
    reg_eff = np.array([0, -0.4, -0.2, 0.0, 0.4, 0.0])[regiao]
    serv_eff = np.array([0.2, -0.3, 0.0])[serv]
    # diligencia do registro: unidade + regiao + servico - sobrecarga no pico
    # + investigacao de obito (ficha revisitada) + componente individual
    D = q + reg_eff + serv_eff - 0.25 * lat["peak"] + 0.6 * death + rr.normal(0, 0.5, n)

    def blank(col, mask):
        R[col][mask.astype(bool)] = np.nan

    def u():
        return rr.random(n)

    # --- identificacao / dados sociodemograficos ---
    blank("raca", u() < sig(-1.5 - 0.6 * D + 0.5 * (serv == 2) + 0.2 * (age < 1)))
    esc_na = T["escolaridade"] < 0
    p_esc = sig(0.5 - 0.7 * D + 0.3 * (serv == 2) + 0.3 * (age >= 80) + 0.3 * (age < 18))
    blank("escolaridade", esc_na | (u() < p_esc))
    blank("zona_urbana", u() < sig(-2.5 - 0.6 * D + 0.3 * (serv == 2)))

    # --- dados clinicos: nosocomial ---
    blank("nosocomial", u() < sig(-1.0 - 0.7 * D - 1.5 * T["nosocomial"]))

    # --- bloco de fatores de risco: campo-mestre "fator de risco" ---
    fem_fert = (T["sexo_masc"] == 0) & (age >= 10) & (age <= 55)
    any_true = np.zeros(n, dtype=bool)
    for c in COMORB:
        any_true |= T[c] == 1
    # se ha comorbidade, ficha marca "sim" com alta probabilidade
    master_yes = any_true & (u() < sig(2.0 + 0.6 * D))
    # quando "nao"/ignorado: maioria deixa os campos em branco; unidades diligentes marcam 0
    fill_all_zero = (~master_yes) & (u() < sig(-1.9 + 0.8 * D))
    field_neg_bias = {"cardiopati": 0.3, "diabetes": 0.3, "obesidade": -0.2, "puerpera": -0.6,
                      "sind_down": -0.3, "hematologi": -0.2, "hepatica": -0.2}
    for c in COMORB:
        truth = T[c] == 1
        rec_pos = u() < sig(2.6 + 0.5 * D)               # positivo transcrito
        rec_neg = u() < sig(-0.3 + 0.9 * D + field_neg_bias.get(c, 0.0))  # negativo marcado
        val = np.full(n, np.nan)
        # ficha com fator de risco = sim
        m = master_yes
        val[m & truth & rec_pos] = 1
        val[m & ~truth & rec_neg] = 0
        # ficha sem fator de risco marcado: zeros explicitos ou tudo em branco
        val[fill_all_zero] = 0
        if c == "puerpera":
            # fora de mulheres em idade fertil o campo costuma ficar em branco
            keep0 = u() < sig(-1.0 + 0.6 * D)
            val[(~fem_fert) & (val == 0) & ~keep0] = np.nan
        R[c] = val

    # --- bloco de sinais e sintomas ---
    complete_style = u() < sig(0.2 + 0.8 * D)
    block_missing = u() < sig(-4.0 - 0.5 * D)
    core = {"febre", "tosse", "dispneia", "desc_resp", "saturacao", "garganta"}
    newer = {"perd_olft", "perd_pala"}
    infant = age < 2
    shared_new = u()  # olfato e paladar costumam ser deixados juntos em branco
    for c in SINTOMAS:
        truth = T[c] == 1
        if c in core:
            p_blank_complete, p_neg_pos_only, p_pos = 0.03, 0.55, 0.96
        elif c in newer:
            p_blank_complete, p_neg_pos_only, p_pos = 0.22, 0.20, 0.90
        else:
            p_blank_complete, p_neg_pos_only, p_pos = 0.07, 0.35, 0.92
        logit_adj = np.zeros(n)
        if c in ("garganta", "perd_olft", "perd_pala", "fadiga"):
            logit_adj = 1.8 * infant  # sintoma nao referivel por lactente
        if c == "saturacao":
            logit_adj = 0.4 * (serv == 1)  # oximetria menos registrada em servico pequeno
        draw = shared_new if c in newer else u()
        pb_c = sig(np.log(p_blank_complete / (1 - p_blank_complete)) + logit_adj - 0.3 * D)
        pk_neg = sig(np.log(p_neg_pos_only / (1 - p_neg_pos_only)) - logit_adj + 0.4 * D)
        miss_complete = complete_style & (draw < pb_c)
        miss_pos_only = (~complete_style) & np.where(truth, u() > p_pos, draw > pk_neg)
        val = T[c].astype(float)
        val[miss_complete | miss_pos_only | block_missing] = np.nan
        R[c] = val

    # --- vacinacao ---
    young_inf = lat["months"] < 6
    blank("vacina_gripe", (young_inf & (u() < 0.7))
          | (u() < sig(-0.1 - 0.6 * D + 0.4 * ((age >= 20) & (age < 60))
                       - 0.2 * (age >= 60) - 0.6 * T["vacina_gripe"])))
    blank("vacina_covid", u() < sig(-0.8 - 0.6 * D + 0.6 * (age < 3) - 0.3 * T["vacina_covid"]))

    # nunca vazios
    for c in ("idade", "sexo_masc", "regiao", "outcome"):
        R[c] = T[c].astype(float)
    return R


def generate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_bio, s_rec = ss.spawn(2)
    T, lat = simulate_truth(n, np.random.default_rng(s_bio))
    R = apply_recording(T, lat, np.random.default_rng(s_rec))
    return R


def write_csv(R, path):
    n = len(R["idade"])
    cols = [R[c] for c in COLUMNS]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for i in range(n):
            w.writerow(["" if np.isnan(col[i]) else str(int(col[i])) for col in cols])


def main(argv):
    if len(argv) != 3:
        print("uso: python simulador.py N saida.csv", file=sys.stderr)
        return 2
    n = int(argv[1])
    R = generate(n)
    write_csv(R, argv[2])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
