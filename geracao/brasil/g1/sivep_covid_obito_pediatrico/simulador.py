"""Simulador knowledge-only: criancas e adolescentes (0-19 anos) hospitalizados com SRAG por
SARS-CoV-2 confirmado por RT-PCR no SIVEP-Gripe, inicio de sintomas fev/2020 a mai/2021.

Uso:  python simulador.py N saida.csv

Estrutura (modelo gerativo/causal pequeno):
  1. Latentes: periodo epidemico, regiao, servico (privado/publico, referencia), nivel
     socioeconomico (SES), carga cronica (fragilidade), fenotipo clinico (lactente
     respiratorio, crianca, quadro inflamatorio tipo SIM-P, adolescente tipo adulto,
     internacao guiada por condicao cronica com poucos sintomas tipicos), eixo
     gastrointestinal e gravidade.
  2. Variaveis registradas condicionais aos latentes.
  3. Obito hospitalar como funcao logistica da gravidade e do contexto.
  4. Modelo de registro (fluxo aleatorio separado): diligencia do preenchimento por ficha,
     com blocos da ficha (identificacao, fatores de risco, sinais e sintomas) que somem
     juntos, logica do campo "fator de risco" do SIVEP e "nao" deixado em branco.

Apenas biblioteca padrao + numpy. Semente fixa, saida deterministica.
"""
import csv
import sys

import numpy as np

SEED = 20200226  # data do primeiro caso confirmado no Brasil
TARGET_DEATH_RATE = 0.078  # decisao propria: letalidade hospitalar pediatrica, RT-PCR+

COLUMNS = [
    "idade", "sexo_masc", "raca", "escolaridade", "regiao", "zona_urbana", "nosocomial",
    "cardiopati", "hematologi", "sind_down", "hepatica", "asma", "diabetes", "neurologic",
    "pneumopati", "imunodepre", "renal", "obesidade", "puerpera",
    "febre", "tosse", "garganta", "dispneia", "desc_resp", "saturacao", "diarreia",
    "vomito", "dor_abd", "fadiga", "perd_olft", "perd_pala", "outcome",
]
COMORB = ["cardiopati", "hematologi", "sind_down", "hepatica", "asma", "diabetes",
          "neurologic", "pneumopati", "imunodepre", "renal", "obesidade", "puerpera"]
SYMPT = ["febre", "tosse", "garganta", "dispneia", "desc_resp", "saturacao", "diarreia",
         "vomito", "dor_abd", "fadiga", "perd_olft", "perd_pala"]


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def bern(rng, p):
    return (rng.random(np.shape(p)) < p).astype(np.int8)


def cat(rng, probs):
    """Amostra categorica linha a linha; probs tem forma (n, k)."""
    probs = probs / probs.sum(axis=1, keepdims=True)
    c = probs.cumsum(axis=1)
    u = rng.random((probs.shape[0], 1))
    return (u > c).sum(axis=1)


# --------------------------------------------------------------------------------------
# 1-3. Modelo clinico
# --------------------------------------------------------------------------------------
def simulate_clinical(n, rng):
    d = {}

    # Periodo: 0 = 1a onda inicial (fev-jul/2020), 1 = plato (ago-dez/2020),
    #          2 = 2a onda Gama (jan-mai/2021)
    period = rng.choice(3, size=n, p=[0.32, 0.28, 0.40])

    # Regiao (1 N, 2 NE, 3 SE, 4 S, 5 CO) condicional ao periodo: Norte e Nordeste
    # pesam mais no inicio de 2020; Sul cresce no 2o semestre e em 2021.
    reg_p = np.array([
        [0.14, 0.27, 0.40, 0.06, 0.13],
        [0.08, 0.20, 0.43, 0.15, 0.14],
        [0.11, 0.20, 0.39, 0.17, 0.13],
    ])
    region = cat(rng, reg_p[period]) + 1

    # SES latente (continuo), regionalmente estruturado
    ses_mu = np.array([0, -0.55, -0.50, 0.30, 0.45, 0.10])
    ses = rng.normal(ses_mu[region], 1.0)

    # Servico: privado/filantropico e hospital de referencia pediatrica
    priv_off = np.array([0, -1.4, -1.2, -0.5, -0.3, -0.7])
    private = bern(rng, expit(priv_off[region] + 0.9 * ses))
    reference = bern(rng, expit(0.1 + 0.3 * (region >= 3) + 0.2 * private))

    # Residencia rural
    rur_off = np.array([0, -1.4, -1.5, -2.9, -2.2, -2.2])
    rural = bern(rng, expit(rur_off[region] - 0.6 * ses))

    # Raca/cor verdadeira (1 branca, 2 preta, 3 amarela, 4 parda, 5 indigena)
    ind_base = np.array([0, 0.040, 0.008, 0.002, 0.005, 0.025])
    p_ind = np.clip(ind_base[region] * np.where(rural == 1, 4.0, 0.45), 0, 0.5)
    indig = bern(rng, p_ind)
    race_p = np.array([
        [0, 0, 0, 0],
        [0.12, 0.04, 0.010, 0.83],
        [0.19, 0.07, 0.010, 0.73],
        [0.48, 0.08, 0.012, 0.43],
        [0.77, 0.05, 0.006, 0.17],
        [0.34, 0.05, 0.010, 0.60],
    ])
    rp = race_p[region].copy()
    rp[:, 0] *= np.exp(0.45 * ses)
    rp[:, 1] *= np.exp(-0.25 * ses)
    rp[:, 3] *= np.exp(-0.15 * ses)
    race = np.array([1, 2, 3, 4])[cat(rng, rp)]
    race = np.where(indig == 1, 5, race)

    # Idade: lactentes concentram as internacoes; segundo pico na adolescencia
    w_age = np.array([28, 9, 5.5, 4, 3.5, 3, 2.8, 2.6, 2.5, 2.5, 2.6, 2.8, 3.2, 3.5,
                      4.0, 4.6, 5.2, 5.8, 6.4, 7.0])
    # 2a onda: deslocamento leve para adolescentes
    w2 = w_age * np.where(np.arange(20) >= 12, 1.15, 1.0)
    age = np.where(period == 2,
                   rng.choice(20, size=n, p=w2 / w2.sum()),
                   rng.choice(20, size=n, p=w_age / w_age.sum()))
    infant = (age == 0).astype(float)
    under2 = (age <= 1).astype(float)
    adol = (age >= 12).astype(float)

    # Sexo: predominio masculino na infancia; adolescencia feminina mais representada
    # (gestantes/puerperas testadas na admissao obstetrica)
    male = bern(rng, np.where(age >= 13, 0.45, 0.56))

    # ---- Carga cronica latente e comorbidades correlacionadas ------------------------
    frail = rng.normal(0, 1, n)
    down = bern(rng, expit(-4.75 + 0.5 * frail))
    neuro = bern(rng, expit(-3.4 + 1.0 * frail + 1.1 * down + 0.3 * ((age >= 1) & (age <= 12))))
    cardio = bern(rng, expit(-3.9 + 0.8 * frail + 2.4 * down + 0.6 * under2 + 0.4 * neuro))
    pneumo = bern(rng, expit(-4.1 + 0.8 * frail + 1.2 * neuro + 0.6 * under2 + 0.4 * cardio))
    immuno = bern(rng, expit(-3.6 + 0.7 * frail + 0.5 * ((age >= 2) & (age <= 17))
                             - 0.6 * infant))
    hemato = bern(rng, expit(-4.6 + 0.5 * frail + 1.5 * immuno
                             + 0.6 * np.isin(race, [2, 4]) + 0.4 * (age >= 1)))
    renal = bern(rng, expit(-4.8 + 0.7 * frail + 0.9 * immuno + 0.3 * (age >= 5)))
    hepat = bern(rng, expit(-5.4 + 0.6 * frail + 0.8 * immuno + 0.3 * infant))
    asthma = bern(rng, expit(-3.7 + 0.15 * frail + 0.9 * ((age >= 2) & (age <= 14))
                             - 1.6 * infant))
    diab = bern(rng, expit(-6.2 + 0.3 * frail + 1.8 * (age >= 10) + 0.4 * (age >= 15)))
    obes = bern(rng, expit(-5.6 + 0.3 * frail + 2.2 * (age >= 10) + 0.3 * ses
                           + 0.9 * down + 0.6 * diab))
    puerp = np.zeros(n, dtype=np.int8)
    elig = (male == 0) & (age >= 12)
    puerp[elig] = bern(rng, expit(-3.0 + 0.42 * (age[elig] - 16) - 0.3 * ses[elig]
                                  + 0.3 * (period[elig] == 2)))
    comorb = dict(cardiopati=cardio, hematologi=hemato, sind_down=down, hepatica=hepat,
                  asma=asthma, diabetes=diab, neurologic=neuro, pneumopati=pneumo,
                  imunodepre=immuno, renal=renal, obesidade=obes, puerpera=puerp)
    n_cc = sum(v for k, v in comorb.items() if k not in ("asma", "puerpera"))
    any_cc = (n_cc > 0).astype(float)

    # ---- Infeccao nosocomial (criancas cronicas, UTI neonatal, oncologia) ------------
    noso = bern(rng, expit(-4.1 + 0.5 * frail + 0.9 * immuno + 0.6 * cardio + 0.5 * renal
                           + 0.4 * neuro + 0.7 * infant + 0.3 * reference))

    # ---- Fenotipo clinico latente ----------------------------------------------------
    # 0 lactente respiratorio (tipo bronquiolite), 1 crianca respiratoria,
    # 2 inflamatorio tipo SIM-P (fever + GI + choque), 3 adolescente tipo adulto,
    # 4 internacao guiada por condicao cronica / nosocomial com poucos sintomas tipicos
    ph = np.zeros((n, 5))
    ph[:, 0] = np.where(age <= 1, 0.70, 0.0)
    ph[:, 1] = np.where((age >= 2) & (age <= 11), 0.62, np.where(age <= 1, 0.0, 0.0))
    ph[:, 2] = np.where((age >= 2) & (age <= 15), 0.13, np.where(age <= 1, 0.04, 0.03))
    ph[:, 3] = np.where(age >= 12, 0.72, 0.0)
    ph[:, 4] = 0.10 + 0.25 * any_cc + 0.40 * noso + 0.15 * puerp
    pheno = cat(rng, ph)
    misc = (pheno == 2).astype(float)
    pauci = (pheno == 4).astype(float)

    # ---- Gravidade latente -----------------------------------------------------------
    reg_sev = np.array([0, 0.20, 0.15, 0.0, -0.05, 0.05])
    sev = (rng.normal(0, 1, n)
           + 0.35 * frail
           + 0.45 * neuro + 0.40 * cardio + 0.55 * immuno + 0.45 * renal + 0.55 * hepat
           + 0.35 * pneumo + 0.40 * down + 0.30 * obes + 0.25 * diab + 0.20 * hemato
           + 0.30 * puerp - 0.25 * asthma
           + 0.25 * infant - 0.25 * ((age >= 2) & (age <= 11)) + 0.15 * adol
           + 0.15 * (period == 2) - 0.10 * (period == 1)
           + reg_sev[region] - 0.12 * ses + 0.30 * indig + 0.15 * rural
           + 0.50 * misc + 0.35 * noso - 0.15 * pauci)

    # ---- Sinais e sintomas na admissao ----------------------------------------------
    gi = rng.normal(0, 1, n)  # eixo gastrointestinal compartilhado
    def by_ph(vals):
        return np.asarray(vals)[pheno]

    febre = bern(rng, expit(by_ph([1.1, 1.3, 3.2, 1.2, -0.3]) + 0.10 * sev - 0.25 * frail))
    tosse = bern(rng, expit(by_ph([1.3, 0.8, -0.6, 1.4, -0.4]) + 0.15 * sev))
    garg_age = np.select([age <= 2, age <= 6, age <= 11], [-3.2, -1.7, -1.0], -0.2)
    garganta = bern(rng, expit(garg_age + by_ph([0, 0, -0.6, 0, -1.0]) - 0.10 * sev))
    dispneia = bern(rng, expit(by_ph([0.9, 0.3, -0.2, 0.4, -0.3]) + 0.75 * sev
                               + 0.6 * asthma + 0.4 * pneumo + 0.3 * cardio))
    desc_resp = bern(rng, expit(by_ph([-0.2, -1.1, -1.0, -1.3, -1.1]) + 0.8 * sev
                                + 0.9 * dispneia + 0.4 * pneumo + 0.3 * neuro))
    saturacao = bern(rng, expit(by_ph([-0.9, -1.4, -1.3, -1.0, -1.0]) + 0.85 * sev
                                + 0.7 * desc_resp + 0.3 * dispneia + 0.4 * pneumo))
    diarreia = bern(rng, expit(by_ph([-1.3, -1.6, 0.2, -1.8, -2.0]) + 0.7 * gi))
    vomito = bern(rng, expit(by_ph([-1.0, -1.0, 0.4, -1.7, -1.6]) + 0.7 * gi + 0.4 * diab))
    dabd_age = np.where(age <= 2, -2.5, 0.0)
    dor_abd = bern(rng, expit(by_ph([-1.5, -1.5, 0.4, -1.4, -2.0]) + dabd_age + 0.7 * gi))
    fad_age = np.where(age <= 2, -1.8, 0.0)
    fadiga = bern(rng, expit(by_ph([-1.0, -1.4, -0.4, -0.4, -1.5]) + fad_age + 0.3 * sev))
    olf_age = np.select([age <= 4, age <= 11], [-5.0, -2.9], -1.5)
    perd_olft = bern(rng, expit(olf_age + by_ph([0, 0, -0.8, 0, -1.3]) - 0.30 * sev))
    perd_pala = np.where(perd_olft == 1, bern(rng, np.full(n, 0.78)),
                         bern(rng, expit(olf_age - 1.6)))
    sympt = dict(febre=febre, tosse=tosse, garganta=garganta, dispneia=dispneia,
                 desc_resp=desc_resp, saturacao=saturacao, diarreia=diarreia,
                 vomito=vomito, dor_abd=dor_abd, fadiga=fadiga, perd_olft=perd_olft,
                 perd_pala=perd_pala.astype(np.int8))

    # ---- Escolaridade verdadeira (nao se aplica < 7 anos) -----------------------------
    esc = np.full(n, -1)
    u = rng.normal(0, 1, n) + 0.5 * ses - 0.3 * rural
    esc = np.where((age >= 7) & (age <= 10), np.where(u < -2.0, 0, 1), esc)
    esc = np.where((age >= 11) & (age <= 14),
                   np.where(u < -2.2, 0, np.where(u < -0.4 + 0.45 * (12 - age), 1, 2)), esc)
    esc = np.where((age >= 15) & (age <= 17),
                   np.where(u < -2.3, 1, np.where(u < 0.2 + 0.4 * (16 - age), 2, 3)), esc)
    esc = np.where(age >= 18,
                   np.where(u < -1.8, 1, np.where(u < -0.5, 2,
                            np.where(u < 1.3 - 0.4 * (age - 18), 3, 4))), esc)

    # ---- Desfecho: obito hospitalar ---------------------------------------------------
    reg_death = np.array([0, 0.40, 0.35, 0.0, -0.10, 0.10])
    age_death = np.select([age == 0, age <= 4, age <= 11], [0.25, 0.0, -0.30], 0.20)
    lp = (1.55 * sev
          + age_death + reg_death[region]
          + 0.20 * (period == 2) - 0.10 * (period == 1)
          - 0.40 * private + 0.20 * (1 - reference) * (1 - private)
          + 0.35 * indig - 0.12 * ses + 0.15 * rural
          + 0.45 * noso + 0.45 * saturacao + 0.35 * desc_resp
          + 0.45 * immuno + 0.35 * neuro + 0.25 * cardio + 0.45 * renal + 0.45 * hepat
          + 0.30 * down + 0.20 * hemato + 0.25 * obes - 0.30 * asthma
          + 0.25 * misc + 0.30 * pauci * any_cc)
    lo, hi = -15.0, 5.0
    for _ in range(60):  # intercepto que entrega a letalidade-alvo
        mid = (lo + hi) / 2
        if expit(mid + lp).mean() > TARGET_DEATH_RATE:
            hi = mid
        else:
            lo = mid
    death = bern(rng, expit((lo + hi) / 2 + lp))

    d.update(idade=age, sexo_masc=male, raca=race, escolaridade=esc, regiao=region,
             zona_urbana=(1 - rural).astype(np.int8), nosocomial=noso, outcome=death)
    d.update(comorb)
    d.update(sympt)
    lat = dict(period=period, private=private, reference=reference, sev=sev,
               any_cc=any_cc, ses=ses)
    return d, lat


# --------------------------------------------------------------------------------------
# 4. Modelo de registro (fluxo aleatorio separado)
# --------------------------------------------------------------------------------------
def apply_recording(d, lat, rng):
    n = len(d["idade"])
    region, period = d["regiao"], lat["period"]
    private, reference = lat["private"], lat["reference"]
    death, age = d["outcome"], d["idade"]
    miss = {c: np.zeros(n, dtype=bool) for c in COLUMNS}

    # Diligencia da ficha: unidade/regiao/periodo; obitos sao investigados e completados
    reg_q = np.array([0, -0.35, -0.20, 0.05, 0.40, 0.0])
    per_q = np.array([-0.45, 0.0, 0.10])
    q = (rng.normal(0, 1, n) + reg_q[region] + per_q[period] + 0.15 * private
         + 0.25 * reference + 0.35 * death)

    # Bloco identificacao/residencia
    qd = q + rng.normal(0, 0.6, n)
    miss["raca"] = rng.random(n) < expit(-1.7 - 0.65 * qd + 0.45 * private
                                         + 0.35 * (region == 3))
    esc_true = d["escolaridade"]
    p_esc = expit(0.35 - 0.6 * qd + 0.5 * (age <= 11) - 0.4 * (age >= 18))
    miss["escolaridade"] = (esc_true < 0) | (rng.random(n) < p_esc)
    miss["zona_urbana"] = rng.random(n) < expit(-2.3 - 0.65 * qd + 0.2 * (d["zona_urbana"] == 0))

    # Bloco dados clinicos / epidemiologicos
    qc = q + rng.normal(0, 0.6, n)
    miss["nosocomial"] = rng.random(n) < expit(-1.4 - 0.7 * qc - 1.0 * (d["nosocomial"] == 1))

    # Bloco fatores de risco: campo-filtro "possui fator de risco?" -> se nao, os campos
    # individuais ficam em branco; se sim, assinala-se o positivo e os negativos as vezes.
    qr = q + rng.normal(0, 0.6, n)
    any_true = np.zeros(n, dtype=bool)
    for c in COMORB:
        any_true |= d[c] == 1
    flag_yes = np.where(any_true, rng.random(n) < expit(1.7 + 0.6 * qr), False)
    blank_all_neg = rng.random(n) < expit(1.3 - 0.5 * qr)  # ficha sem FR: tudo em branco
    for c in COMORB:
        v = d[c]
        p_neg_blank = expit(-0.1 - 0.7 * qr)  # FR=sim, mas os "nao" ficam em branco
        m = np.where(
            flag_yes,
            np.where(v == 1, rng.random(n) < 0.06, rng.random(n) < p_neg_blank),
            np.where(any_true, True, blank_all_neg | (rng.random(n) < 0.05)),
        )
        if c == "puerpera":  # quase sempre em branco quando nao se aplica
            na = (d["sexo_masc"] == 1) | (age < 10)
            m = m | (na & (rng.random(n) < 0.85))
        miss[c] = m

    # Bloco sinais e sintomas: "sim" quase sempre marcado; "nao" com frequencia em branco;
    # campos da versao nova da ficha (dor abd., fadiga, olfato, paladar) piores no inicio;
    # sintomas subjetivos sem como avaliar em criancas pequenas.
    qs = q + rng.normal(0, 0.6, n)
    block_blank = rng.random(n) < expit(-3.4 - 0.5 * qs)
    base = dict(febre=-2.9, tosse=-2.8, garganta=-1.9, dispneia=-2.6, desc_resp=-2.2,
                saturacao=-2.0, diarreia=-1.8, vomito=-1.8, dor_abd=-1.4, fadiga=-1.4,
                perd_olft=-1.2, perd_pala=-1.2)
    newfields = ("dor_abd", "fadiga", "perd_olft", "perd_pala")
    subjective = ("garganta", "dor_abd", "fadiga", "perd_olft", "perd_pala")
    for c in SYMPT:
        v = d[c]
        lp = base[c] - 0.8 * qs + 1.3 * (v == 0) - 0.8 * (v == 1)
        if c in newfields:
            lp = lp + 1.1 * (period == 0) + 0.3 * (period == 1)
        if c in subjective:
            lp = lp + 0.9 * (age <= 3)
        if c == "saturacao":
            lp = lp - 0.3 * death - 0.2 * reference
        miss[c] = block_blank | (rng.random(n) < expit(lp))
    return miss


def main():
    if len(sys.argv) != 3:
        sys.exit("uso: python simulador.py N saida.csv")
    n = int(sys.argv[1])
    out = sys.argv[2]
    ss = np.random.SeedSequence(SEED)
    s_clin, s_rec = ss.spawn(2)
    d, lat = simulate_clinical(n, np.random.default_rng(s_clin))
    miss = apply_recording(d, lat, np.random.default_rng(s_rec))
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        cols = [(np.asarray(d[c]).astype(int), miss[c]) for c in COLUMNS]
        for i in range(n):
            w.writerow(["" if m[i] else str(v[i]) for v, m in cols])


if __name__ == "__main__":
    main()
