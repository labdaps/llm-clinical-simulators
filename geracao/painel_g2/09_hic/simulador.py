"""Simulador knowledge-only: hemorragia intracerebral nao traumatica em UTI.

Coorte: adultos, UTI de hospital academico terciario (EUA), diagnostico principal de
HIC nao traumatica, ainda na UTI 30 h apos a admissao. Labs = valor mais anormal nas
primeiras 24 h. Desfecho = obito intra-hospitalar.

Tudo aqui vem de conhecimento clinico (fisiopatologia, escores ICH/FUNC, pratica de
pedidos de exame). Nenhum dado de paciente foi consultado.

Uso: python simulador.py N saida.csv
"""
import csv
import sys

import numpy as np

SEED = 20261016
TARGET_MORTALITY = 0.24   # obito intra-hospitalar na coorte selecionada (>30 h na UTI)

COLUMNS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
    "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
    "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome",
]

# casas decimais de cada coluna na saida
DECIMALS = {
    "age": 0, "male": 0, "wbc_max": 1, "hematocrit_min": 1, "platelets_min": 0,
    "bun_max": 0, "creatinine_max": 1, "glucose_max": 0, "calcium_min": 1,
    "sodium_min": 0, "potassium_max": 1, "bicarbonate_min": 0, "aniongap_max": 0,
    "lactate_max": 1, "ast_max": 0, "alt_max": 0, "bilirubin_max": 1,
    "albumin_min": 1, "ldh_max": 0, "inr_max": 1, "lipase_max": 0, "outcome": 0,
}

# limites fisiologicos plausiveis (apos o arredondamento continuam validos)
BOUNDS = {
    "wbc_max": (0.5, 60.0), "hematocrit_min": (12.0, 60.0), "platelets_min": (5.0, 900.0),
    "bun_max": (2.0, 180.0), "creatinine_max": (0.2, 14.0), "glucose_max": (50.0, 1000.0),
    "calcium_min": (5.0, 12.0), "sodium_min": (112.0, 165.0), "potassium_max": (2.6, 7.8),
    "bicarbonate_min": (5.0, 40.0), "aniongap_max": (4.0, 40.0), "lactate_max": (0.3, 20.0),
    "ast_max": (5.0, 8000.0), "alt_max": (4.0, 6000.0), "bilirubin_max": (0.1, 30.0),
    "albumin_min": (1.0, 5.4), "ldh_max": (80.0, 5000.0), "inr_max": (0.8, 12.0),
    "lipase_max": (3.0, 4000.0),
}

# subtipos etiologicos
HTN_DEEP, LOBAR, ANTICOAG, SECONDARY = 0, 1, 2, 3


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# 1. Fatores latentes (com selecao: sobreviveu e continuou na UTI ate 30 h)
# ---------------------------------------------------------------------------
def draw_candidates(rng, m):
    sub = rng.choice(4, size=m, p=[0.50, 0.20, 0.17, 0.13])
    age_mu = np.array([63.0, 75.0, 76.0, 52.0])[sub]
    age_sd = np.array([13.0, 9.0, 9.0, 17.0])[sub]
    age = np.clip(rng.normal(age_mu, age_sd), 18, 99)

    p_male = np.array([0.60, 0.47, 0.55, 0.52])[sub]
    male = (rng.random(m) < p_male).astype(int)
    a10 = (age - 65.0) / 10.0

    diabetes = rng.random(m) < sigmoid(-1.1 + 0.15 * a10 + 0.35 * (sub == HTN_DEEP))
    ckd = rng.random(m) < sigmoid(-2.0 + 0.45 * a10 + 0.5 * (sub == HTN_DEEP) + 0.5 * diabetes)
    esrd = ckd & (rng.random(m) < 0.12)                      # dialise cronica
    alcohol = rng.random(m) < sigmoid(-2.6 + 0.8 * male - 0.25 * a10 + 0.5 * (sub == SECONDARY))
    cirrhosis = rng.random(m) < sigmoid(-4.0 + 1.8 * alcohol + 1.6 * (sub == SECONDARY))
    warfarin = (sub == ANTICOAG) & (rng.random(m) < 0.55)    # resto do subgrupo: DOAC
    # trombocitopenia primaria (neoplasia hematologica, PTI, quimioterapia)
    heme = (sub == SECONDARY) & (rng.random(m) < 0.15)

    # gravidade neurologica (volume, GCS, IVH, desvio de linha media), escala ~N(0,1)
    sev = (rng.normal(0.0, 1.0, m) + 0.35 * (sub == ANTICOAG) + 0.10 * (sub == LOBAR)
           + 0.10 * a10 + 0.25 * cirrhosis + 0.30 * heme)
    infratent = rng.random(m) < np.where(sub == HTN_DEEP, 0.16, np.where(sub == LOBAR, 0.03, 0.12))
    ivh = rng.random(m) < sigmoid(-0.7 + 0.9 * sev + 0.4 * (sub == HTN_DEEP) + 0.3 * infratent)

    # selecao da coorte: obito/limitacao precoce (<30 h) remove os mais graves;
    # alta precoce da UTI (<30 h) remove os mais leves
    p_early_death = sigmoid(-3.6 + 1.7 * sev + 0.25 * a10)
    p_early_out = sigmoid(-0.4 - 1.3 * sev - 0.8 * ivh - 0.5 * (sub == ANTICOAG))
    keep = rng.random(m) > (p_early_death + (1 - p_early_death) * p_early_out)

    lat = dict(sub=sub, age=age, male=male, a10=a10, diabetes=diabetes, ckd=ckd, esrd=esrd,
               alcohol=alcohol, cirrhosis=cirrhosis, warfarin=warfarin, heme=heme, sev=sev,
               infratent=infratent, ivh=ivh)
    return {k: v[keep] for k, v in lat.items()}


def draw_cohort(rng, n):
    parts = []
    got = 0
    while got < n:
        c = draw_candidates(rng, max(4 * n, 2000))
        parts.append(c)
        got += len(c["age"])
    lat = {k: np.concatenate([p[k] for p in parts])[:n] for k in parts[0]}

    # disfuncoes organicas nas primeiras 24 h, condicionais ao estado acima
    m = n
    sev, a10 = lat["sev"], lat["a10"]
    # resposta sistemica ao insulto (catecolaminas, inflamacao, aspiracao precoce)
    lat["stress"] = 0.6 * sev + rng.normal(0, 0.8, m)
    lat["shock"] = rng.random(m) < sigmoid(-3.6 + 0.7 * sev + 1.2 * lat["cirrhosis"]
                                           + 0.4 * lat["esrd"])
    lat["seizure"] = rng.random(m) < sigmoid(-2.6 + 0.9 * (lat["sub"] == LOBAR) + 0.3 * sev)
    # carga renal (log-creatinina acima do basal): DRC, idade, choque, AKI aleatoria
    renal = (np.where(lat["ckd"], rng.normal(0.65, 0.30, m), 0.0)
             + np.where(lat["esrd"], rng.normal(1.2, 0.35, m), 0.0)
             + 0.05 * a10 + 0.35 * lat["shock"] + 0.05 * sev
             + np.abs(rng.normal(0, 0.12, m)) * (rng.random(m) < 0.15) * 4)
    lat["renal"] = renal
    # carga hepatica
    lat["hepatic"] = (1.0 * lat["cirrhosis"] + 0.35 * lat["alcohol"]
                      + 0.8 * lat["shock"] * rng.random(m))
    return lat


# ---------------------------------------------------------------------------
# 2. Laboratorio condicional aos latentes
# ---------------------------------------------------------------------------
def draw_labs(rng, lat):
    n = len(lat["age"])
    sev, a10, male = lat["sev"], lat["a10"], lat["male"]
    stress, shock, renal, hep = lat["stress"], lat["shock"], lat["renal"], lat["hepatic"]
    cirr, alc, ckd, esrd = lat["cirrhosis"], lat["alcohol"], lat["ckd"], lat["esrd"]
    N = lambda s: rng.normal(0.0, s, n)
    L = {}

    L["wbc_max"] = np.exp(np.log(9.0) + 0.10 * stress + 0.06 * sev + 0.20 * shock
                          + 0.15 * lat["seizure"] - 0.30 * cirr - 0.6 * lat["heme"] + N(0.28))

    L["hematocrit_min"] = (37.0 + 3.5 * male - 3.0 * ckd - 3.5 * esrd - 4.5 * cirr
                           - 0.6 * a10 - 0.8 * sev - 1.5 * shock - 4.0 * lat["heme"] + N(4.2))

    L["platelets_min"] = np.exp(np.log(215.0) - 0.06 * a10 - 0.75 * cirr - 0.15 * alc
                                - 0.10 * shock - 1.8 * lat["heme"] - 0.05 * sev + N(0.30))

    creat = np.exp(np.log(0.82) + 0.18 * male + renal + N(0.18))
    L["creatinine_max"] = creat
    L["bun_max"] = np.exp(np.log(15.0) + 0.85 * np.log(creat / 0.9) + 0.06 * a10
                          + 0.10 * shock + N(0.25))

    gluc_dm = np.exp(np.log(205.0) + 0.10 * sev + 0.06 * stress + N(0.33))
    gluc_nd = np.exp(np.log(132.0) + 0.09 * sev + 0.07 * stress + 0.15 * shock + N(0.18))
    glucose = np.where(lat["diabetes"], gluc_dm, gluc_nd)
    L["glucose_max"] = glucose

    alb = 3.75 - 0.75 * cirr - 0.20 * ckd - 0.10 * a10 - 0.12 * sev - 0.25 * shock - 0.15 * alc + N(0.40)
    L["albumin_min"] = alb
    L["calcium_min"] = (8.75 + 0.75 * (alb - 3.75) - 0.10 * sev - 0.15 * shock
                        - 0.12 * np.clip(renal - 0.5, 0, None) + N(0.33))

    L["sodium_min"] = (138.5 - 3.0 * cirr - 0.8 * alc - 0.012 * (glucose - 130)
                       - 0.4 * a10 + N(3.0)
                       - np.abs(N(4.0)) * (rng.random(n) < 0.07))   # SIADH/cerebral salt wasting

    L["potassium_max"] = (4.15 + 0.45 * np.clip(renal, 0, None) + 0.20 * esrd + 0.15 * shock
                          + 0.10 * (glucose > 300) + N(0.35))

    lactate = np.exp(np.log(1.6) + 0.15 * sev + 0.08 * stress + 0.75 * shock + 0.35 * cirr
                     + 0.35 * lat["seizure"] + 0.10 * alc + N(0.38))
    L["lactate_max"] = lactate
    lac_excess = np.clip(lactate - 1.5, 0, None)
    L["bicarbonate_min"] = (24.0 - 1.1 * lac_excess - 1.6 * np.clip(renal, 0, None)
                            - 0.3 * sev + N(2.2))
    L["aniongap_max"] = (12.5 + 0.9 * lac_excess + 1.5 * np.clip(renal, 0, None)
                         + 0.25 * sev + 0.08 * (glucose > 300) * 10 + N(2.0))

    log_ast = (np.log(25.0) + 0.9 * hep + 0.45 * alc + 0.6 * shock + 0.05 * sev
               + 0.12 * lat["seizure"] + N(0.42))
    L["ast_max"] = np.exp(log_ast)
    L["alt_max"] = np.exp(np.log(22.0) + 0.75 * (log_ast - np.log(25.0)) - 0.35 * alc
                          - 0.10 * a10 + N(0.32))
    L["bilirubin_max"] = np.exp(np.log(0.6) + 0.9 * cirr + 0.25 * shock + 0.10 * male
                                + 0.15 * alc + N(0.40))
    L["ldh_max"] = np.exp(np.log(235.0) + 0.06 * sev + 0.35 * shock + 0.25 * cirr
                          + 0.30 * (log_ast - np.log(25.0)) + 0.5 * lat["heme"] + N(0.25))

    inr_base = np.exp(np.log(1.08) + 0.30 * cirr + 0.10 * shock + 0.04 * a10 + N(0.06))
    inr_warf = np.exp(np.log(2.6) + N(0.35))                       # pre-reversao
    inr_doac = np.exp(np.log(1.25) + N(0.12))
    sub = lat["sub"]
    inr = np.where(lat["warfarin"], inr_warf,
                   np.where(sub == ANTICOAG, inr_doac, inr_base))
    L["inr_max"] = inr

    L["lipase_max"] = np.exp(np.log(30.0) + 0.35 * np.clip(renal, 0, None) + 0.30 * alc
                             + 0.10 * shock + N(0.50)
                             + 2.0 * (rng.random(n) < 0.01 + 0.03 * alc))   # pancreatite

    for k, (lo, hi) in BOUNDS.items():
        L[k] = np.clip(L[k], lo, hi)
    return L


# ---------------------------------------------------------------------------
# 3. Desfecho: obito intra-hospitalar
# ---------------------------------------------------------------------------
def outcome_logit_no_intercept(lat, L):
    sub = lat["sub"]
    z = (1.25 * lat["sev"]
         + 0.38 * lat["a10"]
         + 0.55 * lat["ivh"]
         + 0.40 * lat["infratent"]
         + 0.30 * (sub == ANTICOAG)
         + 0.20 * (sub == SECONDARY)
         + 0.60 * lat["cirrhosis"]
         + 0.70 * lat["shock"]
         + 0.25 * lat["esrd"]
         # efeitos diretos/marcadores laboratoriais
         + 0.55 * np.log(L["glucose_max"] / 130.0)
         + 0.45 * np.log(L["wbc_max"] / 9.0)
         + 0.30 * np.log(L["inr_max"] / 1.1)
         + 0.20 * np.log(L["bun_max"] / 15.0)
         + 0.25 * np.log(L["lactate_max"] / 1.5)
         - 0.30 * (L["albumin_min"] - 3.7)
         + 0.04 * np.clip(135.0 - L["sodium_min"], 0, None)      # hiponatremia
         + 0.25 * np.clip(8.4 - L["calcium_min"], 0, None)       # hipocalcemia
         - 0.03 * (L["hematocrit_min"] - 36.0)
         + 0.25 * (L["platelets_min"] < 100)
         + 0.04 * np.clip(L["aniongap_max"] - 14.0, 0, None)
         + 0.20 * np.log(L["bilirubin_max"] / 0.6))
    return z


def calibrate_intercept(z, target):
    lo, hi = -15.0, 15.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sigmoid(mid + z).mean() < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# 4. Modelo de pedido de exames (fluxo aleatorio separado)
# ---------------------------------------------------------------------------
def draw_ordering(rng_ord, lat, L):
    n = len(lat["age"])
    sev, shock = lat["sev"], lat["shock"]
    cirr, alc, sub = lat["cirrhosis"], lat["alcohol"], lat["sub"]
    # numero fixo de sorteios por paciente -> determinismo independente dos valores
    u = rng_ord.random((n, 12))
    measured = {}

    # hemograma (CBC): rotina na admissao, quase sempre; componentes saem juntos
    cbc = u[:, 0] < 0.993
    for k in ("wbc_max", "hematocrit_min", "platelets_min"):
        measured[k] = cbc.copy()

    # BMP / chem-7: rotina, juntos. Calcio as vezes nao faz parte do painel local.
    bmp = u[:, 1] < 0.992
    for k in ("bun_max", "creatinine_max", "glucose_max", "sodium_min",
              "potassium_max", "bicarbonate_min", "aniongap_max"):
        measured[k] = bmp.copy()
    measured["calcium_min"] = bmp & (u[:, 2] < 0.94)

    # coagulograma: protocolo de HIC (reversao), quase universal; maior em anticoagulado
    p_coag = np.where(sub == ANTICOAG, 0.995, sigmoid(2.4 + 0.3 * sev + 1.5 * cirr))
    measured["inr_max"] = u[:, 3] < p_coag

    # painel hepatico (AST, ALT, bilirrubina, albumina): metade a pedido, mais nos graves,
    # hepatopatas, etilistas, choque, anticoagulados
    p_hep = sigmoid(-0.25 + 0.35 * sev + 2.0 * cirr + 1.0 * alc + 1.0 * shock
                    + 0.3 * (sub == ANTICOAG) + 0.3 * (sub == SECONDARY))
    hep = u[:, 4] < p_hep
    measured["ast_max"] = hep & (u[:, 5] < 0.985)
    measured["alt_max"] = hep & (u[:, 5] < 0.985)
    measured["bilirubin_max"] = hep & (u[:, 6] < 0.97)
    measured["albumin_min"] = np.where(hep, u[:, 7] < 0.93, u[:, 7] < 0.08)

    # lactato: so na suspeita de hipoperfusao/sepse/convulsao
    p_lac = sigmoid(-1.0 + 0.45 * sev + 2.2 * shock + 0.8 * cirr + 0.7 * lat["seizure"]
                    + 0.3 * (L["wbc_max"] > 14))
    measured["lactate_max"] = u[:, 8] < p_lac

    # LDH: hemolise/MAT, trombocitopenia, neoplasia; costuma ir junto com o hepatico
    p_ldh = sigmoid(-2.9 + 0.3 * sev + 1.6 * (L["platelets_min"] < 100) + 0.8 * cirr
                    + 0.8 * hep + 0.7 * (sub == SECONDARY) + 0.6 * shock)
    measured["ldh_max"] = u[:, 9] < p_ldh

    # lipase: etilismo, dor abdominal, hepatopatia; pedida quase sempre com hepatico
    p_lip = sigmoid(-3.3 + 1.4 * alc + 1.3 * hep + 0.6 * cirr + 0.2 * sev)
    measured["lipase_max"] = u[:, 10] < p_lip
    return measured


# ---------------------------------------------------------------------------
def simulate(n, seed=SEED):
    ss = np.random.SeedSequence(seed)
    s_main, s_out, s_ord = ss.spawn(3)
    rng = np.random.default_rng(s_main)
    rng_out = np.random.default_rng(s_out)
    rng_ord = np.random.default_rng(s_ord)

    lat = draw_cohort(rng, n)
    L = draw_labs(rng, lat)
    z = outcome_logit_no_intercept(lat, L)
    b0 = calibrate_intercept(z, TARGET_MORTALITY)
    y = (rng_out.random(n) < sigmoid(b0 + z)).astype(int)
    measured = draw_ordering(rng_ord, lat, L)
    return lat, L, y, measured


def fmt(v, d):
    if d == 0:
        return str(int(round(float(v))))
    return f"{float(v):.{d}f}"


def main():
    if len(sys.argv) != 3:
        sys.exit("uso: python simulador.py N saida.csv")
    n = int(sys.argv[1])
    out = sys.argv[2]
    lat, L, y, measured = simulate(n)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(n):
            row = []
            for c in COLUMNS:
                if c == "age":
                    row.append(fmt(np.floor(lat["age"][i]), 0))
                elif c == "male":
                    row.append(str(int(lat["male"][i])))
                elif c == "outcome":
                    row.append(str(int(y[i])))
                elif measured[c][i]:
                    row.append(fmt(L[c][i], DECIMALS[c]))
                else:
                    row.append("")
            w.writerow(row)


if __name__ == "__main__":
    main()
