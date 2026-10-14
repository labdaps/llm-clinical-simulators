"""Funcoes compartilhadas pelos notebooks do projeto Sintetico_LLM_Tabular.

Tres blocos:
  1. extracao das coortes reais do MIMIC-IV (so quem tem acesso credenciado consegue rodar);
  2. metricas e modelos (numpy + XGBoost; sem scikit-learn);
     hiperparametros escolhidos por validacao interna;
  3. avaliacao de uma tarefa: real, sintetico e transferencia, com teste sempre em real.

Linha de comando (opcional, para rodar as tarefas em paralelo):
    python src/sintllm.py extrai
    python src/sintllm.py avalia 01_sepse
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

RAIZ = Path(__file__).resolve().parents[1]
GERACAO = RAIZ / "geracao"
RESULTADOS = RAIZ / "resultados"
# Dados reais ficam FORA do repositorio. Ajuste pelas variaveis de ambiente.
MIMIC = Path(os.environ.get("MIMIC_IV_DIR", RAIZ / "../../05_Dados_e_Modelos/MIMIC_IV/3.1")).resolve()
REAL = Path(os.environ.get("SINT_LLM_REAL_DIR",
                           RAIZ / "../../05_Dados_e_Modelos/MIMIC_IV/derivados/sintetico_llm")).resolve()

# --------------------------------------------------------------------------------------
# 1. Definicoes das coortes e extracao
# --------------------------------------------------------------------------------------

# itemid do labevents -> (coluna, agregacao na janela de -6h a +24h da entrada na UTI)
EXAMES = {
    51301: ("wbc_max", "max"), 51300: ("wbc_max", "max"), 51221: ("hematocrit_min", "min"),
    51265: ("platelets_min", "min"), 51006: ("bun_max", "max"), 50912: ("creatinine_max", "max"),
    50931: ("glucose_max", "max"), 50893: ("calcium_min", "min"), 50983: ("sodium_min", "min"),
    50971: ("potassium_max", "max"), 50882: ("bicarbonate_min", "min"), 50868: ("aniongap_max", "max"),
    50813: ("lactate_max", "max"), 50878: ("ast_max", "max"), 50861: ("alt_max", "max"),
    50885: ("bilirubin_max", "max"), 50862: ("albumin_min", "min"), 50954: ("ldh_max", "max"),
    51237: ("inr_max", "max"), 50956: ("lipase_max", "max"),
}
AGG = dict(EXAMES.values())
VARS = ["age", "male"] + list(AGG)

# Regras de coorte.
#   BENCH: as do benchmark de UTI (Rockenschaub et al. 2023; YAIB, van de Water et al. 2024):
#          predicao 24 h apos a entrada na UTI, usando so as primeiras 24 h, e exclusao de
#          quem morreu ou saiu da UTI antes de 30 h. Vale para todo o painel.
#   V1:    regra do piloto de pancreatite (janela de -6 h a +24 h, sem exclusao por tempo).
#          Deixa entrar obitos ocorridos dentro da janela das variaveis; mantida so para
#          reproduzir o notebook 02.
BENCH = dict(h0=0, los_min_h=30)
V1 = dict(h0=-6, los_min_h=0)

# Coortes por doenca: desfecho = obito hospitalar; uma linha por paciente (primeira estadia
# elegivel em internacao com o diagnostico). "posicao" diz se o CID precisa ser o principal.
DOENCAS = {
    "00_pancreatite": dict(nome="Pancreatite aguda (desenvolvimento)", cid9=r"^5770", cid10=r"^K85", posicao="qualquer", regra=V1),
    "01_sepse": dict(nome="Sepse", cid9=r"^(99591|99592|78552)", cid10=r"^(A40|A41|R652)", posicao="principal", regra=BENCH),
    "02_iam": dict(nome="Infarto agudo do miocárdio", cid9=r"^410", cid10=r"^I21", posicao="principal", regra=BENCH),
    "03_ic": dict(nome="Insuficiência cardíaca", cid9=r"^428", cid10=r"^I50", posicao="principal", regra=BENCH),
    "04_pneumonia": dict(nome="Pneumonia", cid9=r"^48[0-6]", cid10=r"^J1[2-8]", posicao="principal", regra=BENCH),
    "05_hda": dict(nome="Hemorragia digestiva", cid9=r"^578", cid10=r"^K92[012]", posicao="principal", regra=BENCH),
    "06_tep": dict(nome="Embolia pulmonar", cid9=r"^4151", cid10=r"^I26", posicao="principal", regra=BENCH),
    "07_cirrose": dict(nome="Cirrose", cid9=r"^571[256]", cid10=r"^(K703|K74)", posicao="principal", regra=BENCH),
    "08_avci": dict(nome="AVC isquêmico", cid9=r"^43[34]\d1", cid10=r"^I63", posicao="principal", regra=BENCH),
    "09_hic": dict(nome="Hemorragia intracerebral", cid9=r"^431", cid10=r"^I61", posicao="principal", regra=BENCH),
    "10_tce": dict(nome="Trauma cranioencefálico", cid9=r"^85[0-4]", cid10=r"^S06", posicao="principal", regra=BENCH),
}
# Coortes sem filtro de diagnostico (primeira estadia elegivel de cada paciente, regra BENCH)
GERAIS = {
    "13_uti_geral": "UTI geral: óbito na UTI (tarefa do benchmark)",
    "11_readm30": "Controle: readmissão em 30 dias",
    "12_los7": "Controle: UTI > 7 dias",
}
NOMES = {k: v["nome"] for k, v in DOENCAS.items()} | GERAIS
PAINEL = ["13_uti_geral"] + [t for t in DOENCAS if t != "00_pancreatite"] + ["11_readm30", "12_los7"]
N_CONTROLE = 5000  # pacientes amostrados em cada controle negativo


def caminho_real(tarefa: str, real: Path = REAL) -> Path:
    return real / "pancreatite.csv" if tarefa == "00_pancreatite" else real / "painel" / f"{tarefa}.csv"


def extrai_coortes(mimic: Path = MIMIC, destino: Path = REAL) -> pd.DataFrame:
    """Monta as coortes reais e grava um CSV por tarefa, sem identificadores.

    Devolve so um resumo agregado (pacientes, eventos, taxa, % de linhas completas).
    """
    dx = pd.read_csv(mimic / "hosp/diagnoses_icd.csv.gz", dtype={"icd_code": str})
    cod = dx["icd_code"].str.strip()
    uti = pd.read_csv(mimic / "icu/icustays.csv.gz", parse_dates=["intime", "outtime"],
                      usecols=["subject_id", "hadm_id", "stay_id", "intime", "outtime", "los"]).sort_values("intime")
    adm = pd.read_csv(mimic / "hosp/admissions.csv.gz", parse_dates=["admittime", "dischtime", "deathtime"],
                      usecols=["subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "hospital_expire_flag"])
    pac = pd.read_csv(mimic / "hosp/patients.csv.gz", usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    uti = uti.merge(adm[["hadm_id", "dischtime", "deathtime", "hospital_expire_flag"]], on="hadm_id")

    def elegiveis(regra):  # estadias que duraram pelo menos los_min_h horas
        return uti[uti["los"] * 24 >= regra["los_min_h"]]

    coortes, regras = {}, {}
    for tarefa, d in DOENCAS.items():
        m = ((dx["icd_version"] == 9) & cod.str.match(d["cid9"])) | ((dx["icd_version"] == 10) & cod.str.match(d["cid10"]))
        if d["posicao"] == "principal":
            m &= dx["seq_num"] == 1
        e = elegiveis(d["regra"])
        c = e[e["hadm_id"].isin(set(dx.loc[m, "hadm_id"]))].drop_duplicates("subject_id")
        coortes[tarefa], regras[tarefa] = c.assign(outcome=c["hospital_expire_flag"]), d["regra"]

    primeira = elegiveis(BENCH).drop_duplicates("subject_id")
    na_uti = primeira["deathtime"].between(primeira["intime"], primeira["outtime"])
    coortes["13_uti_geral"] = primeira.assign(outcome=na_uti.astype(int))
    vivos = primeira[primeira["hospital_expire_flag"] == 0].sample(N_CONTROLE, random_state=0)
    prox = adm[["subject_id", "admittime"]].merge(vivos[["subject_id", "dischtime"]], on="subject_id")
    dias = (prox["admittime"] - prox["dischtime"]).dt.total_seconds() / 86400
    readm = set(prox.loc[(dias > 0) & (dias <= 30), "subject_id"])
    coortes["11_readm30"] = vivos.assign(outcome=vivos["subject_id"].isin(readm).astype(int))
    longa = primeira.sample(N_CONTROLE, random_state=1)
    coortes["12_los7"] = longa.assign(outcome=(longa["los"] > 7).astype(int))
    regras |= {t: BENCH for t in GERAIS}

    # uma unica passada pelo labevents, guardando as horas desde a entrada na UTI
    estadias = pd.concat([c[["stay_id", "subject_id", "intime"]] for c in coortes.values()]).drop_duplicates("stay_id")
    ids = set(estadias["subject_id"])
    partes = []
    for bloco in pd.read_csv(mimic / "hosp/labevents.csv.gz", chunksize=5_000_000,
                             usecols=["subject_id", "itemid", "charttime", "valuenum"]):
        bloco = bloco[bloco["itemid"].isin(EXAMES) & bloco["subject_id"].isin(ids) & (bloco["valuenum"] > 0)]
        if len(bloco):
            bloco = bloco.merge(estadias, on="subject_id")
            bloco["h"] = (pd.to_datetime(bloco["charttime"]) - bloco["intime"]).dt.total_seconds() / 3600
            partes.append(bloco.loc[(bloco["h"] >= -6) & (bloco["h"] <= 24), ["stay_id", "itemid", "valuenum", "h"]])
    lab = pd.concat(partes)
    lab["col"] = lab["itemid"].map(lambda i: EXAMES[i][0])

    resumo = []
    for tarefa, c in coortes.items():
        na_janela = lab[lab["stay_id"].isin(set(c["stay_id"])) & (lab["h"] >= regras[tarefa]["h0"])]
        largo = pd.DataFrame({col: na_janela[na_janela["col"] == col].groupby("stay_id")["valuenum"].agg(como)
                              for col, como in AGG.items()})
        c = c.merge(pac, on="subject_id")
        c["age"] = c["anchor_age"] + c["intime"].dt.year - c["anchor_year"]
        c["male"] = (c["gender"] == "M").astype(int)
        final = c.set_index("stay_id")[["age", "male", "outcome"]].join(largo)[VARS + ["outcome"]]
        saida = caminho_real(tarefa, destino)
        saida.parent.mkdir(parents=True, exist_ok=True)
        final.to_csv(saida, index=False)
        resumo.append({"tarefa": tarefa, "coorte": NOMES[tarefa], "pacientes": len(final),
                       "eventos": int(final["outcome"].sum()), "taxa_%": round(100 * final["outcome"].mean(), 1),
                       "linhas_completas_%": round(100 * final.notna().all(axis=1).mean(), 1)})
    return pd.DataFrame(resumo).set_index("tarefa").loc[["00_pancreatite"] + PAINEL]


def carrega_tarefa(tarefa: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Devolve (real, sintetico, sinais de livro-texto) de uma tarefa."""
    pasta = GERACAO / "pancreatite" if tarefa == "00_pancreatite" else GERACAO / "painel" / tarefa
    arquivo = "sint_simulador_v2.csv" if tarefa == "00_pancreatite" else "sint.csv"
    real = pd.read_csv(caminho_real(tarefa)).rename(columns={"died": "outcome"})
    sint = pd.read_csv(pasta / arquivo).rename(columns={"died": "outcome"})
    sinais = pd.Series(json.loads((pasta / "sinais.json").read_text()))[VARS].astype(float)
    return real, sint, sinais


# --------------------------------------------------------------------------------------
# 2. Metricas e modelos
# --------------------------------------------------------------------------------------

def sigmoide(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def auroc(y, p) -> float:
    """Area sob a curva ROC pela estatistica de postos (empates recebem posto medio)."""
    y, p = np.asarray(y), np.asarray(p, float)
    k = pd.Series(p).rank().to_numpy()
    n1 = y.sum()
    return float((k[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def auprc(y, p) -> float:
    """Precisao media (area sob a curva precisao-sensibilidade, em degraus)."""
    y, p = np.asarray(y), np.asarray(p, float)
    o = np.argsort(-p, kind="mergesort")
    y, p = y[o], p[o]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    ult = np.r_[np.where(np.diff(p))[0], len(p) - 1]  # ultimo indice de cada limiar distinto
    return float(np.sum(np.diff(np.r_[0, tp[ult] / tp[-1]]) * tp[ult] / (tp[ult] + fp[ult])))


def newton_logistico(X, y, w=None, l2=0.0, centro=None):
    """Regressao logistica ponderada por Newton-Raphson; penalidade l2 nas inclinacoes."""
    Xb = np.column_stack([np.ones(len(X)), X])
    w = np.ones(len(y)) if w is None else w
    centro = np.zeros(Xb.shape[1]) if centro is None else centro
    beta = centro.astype(float).copy()
    pen = np.full(Xb.shape[1], float(l2))
    pen[0] = 0
    for _ in range(60):
        p = sigmoide(Xb @ beta)
        grad = Xb.T @ (w * (p - y)) + pen * (beta - centro)
        H = (Xb * (w * p * (1 - p))[:, None]).T @ Xb + np.diag(pen) + 1e-8 * np.eye(len(beta))
        passo = np.linalg.solve(H, grad)
        beta -= passo
        if np.abs(passo).max() < 1e-7:
            break
    return beta


def recalibra(logito_treino, y_treino):
    """Intercepto e inclinacao (recalibracao logistica) estimados em poucos pacientes reais."""
    return newton_logistico(np.asarray(logito_treino)[:, None], y_treino)


def metricas(y, p) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"auroc": auroc(y, p), "auprc": auprc(y, p), "brier": float(np.mean((p - y) ** 2)),
            "media_pred": float(p.mean()), "slope": float(recalibra(np.log(p / (1 - p)), y)[1])}


def escore_sinais(real: pd.DataFrame, sint: pd.DataFrame, sinais: pd.Series) -> np.ndarray:
    """Soma de z-scores com o sinal de livro-texto. Nenhum parametro vem do dado real:
    mediana, media e desvio-padrao sao os do sintetico."""
    med = sint[VARS].median()
    Zs = np.log1p(sint[VARS].fillna(med))
    Zr = (np.log1p(real[VARS].fillna(med)) - Zs.mean()) / (Zs.std() + 1e-9)
    return (Zr * sinais).sum(axis=1).to_numpy()


# --------------------------------------------------------------------------------------
# 3. Avaliacao de uma tarefa
# --------------------------------------------------------------------------------------

BRACOS = {
    "S": "Escore de sinais (sem dado)",
    "B": "Só sintético",
    "A": "Só real",
    "T1": "Sintético + recalibração",
    "T2": "Sintético + continuação de treino",
}
TAMANHOS = [25, 50, 100, 200, 400, 800, 1600, None]  # None = todo o fold de treino

# Hiperparametros fixos: usados so no notebook 02, para comparar as versoes do sintetico.
PARAMS = {"objective": "binary:logistic", "eta": 0.05, "max_depth": 3, "min_child_weight": 1,
          "subsample": 0.8, "colsample_bytree": 0.8, "lambda": 1.0, "nthread": 2, "verbosity": 0, "seed": 0}
RODADAS = 200

# Busca de hiperparametros. Cada braco escolhe a configuracao e o numero de arvores em
# validacao interna (criterio em CRITERIO), feita so com os dados de treino daquele braco:
#   so real          -> validacao interna nos n pacientes reais
#   so sintetico     -> validacao interna no proprio sintetico (nenhum paciente real)
#   continuacao      -> validacao interna nos n pacientes reais, partindo do modelo sintetico;
#                       "0 arvores a mais" e uma opcao, isto e, ficar com o modelo sintetico.
BASE = {"objective": "binary:logistic", "subsample": 0.8, "colsample_bytree": 0.8,
        "nthread": 1, "verbosity": 0, "seed": 0}
GRADE = [
    {"max_depth": 1, "eta": 0.10, "min_child_weight": 1, "lambda": 1},
    {"max_depth": 2, "eta": 0.10, "min_child_weight": 1, "lambda": 1},
    {"max_depth": 2, "eta": 0.05, "min_child_weight": 5, "lambda": 10},
    {"max_depth": 3, "eta": 0.05, "min_child_weight": 1, "lambda": 1},
    {"max_depth": 3, "eta": 0.10, "min_child_weight": 5, "lambda": 10},
    {"max_depth": 5, "eta": 0.05, "min_child_weight": 5, "lambda": 1},
]
ARVORES = [25, 50, 100, 200, 400]              # so real
ARVORES_SINT = [50, 100, 200, 400, 800]        # so sintetico
ARVORES_EXTRA = [0, 10, 25, 50, 100, 200, 400]  # continuacao de treino


def _dm(X, y=None):
    return xgb.DMatrix(X, label=y, feature_names=VARS)


def logloss(y, p) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# Criterio da busca. "auroc" e o padrao, por ser a metrica principal do estudo. "logloss" fica
# como analise de sensibilidade: com poucos pacientes ele prefere modelos quase constantes,
# o que derruba a discriminacao (ver resultados/v3_ajuste_por_logloss).
CRITERIO = os.environ.get("SINT_LLM_CRITERIO", "auroc")


def _divisoes(y, rng):
    """Validacao interna estratificada: 3 folds (repetidos 3 vezes ate 400 linhas), ou um
    unico holdout de 20% acima de 5.000 linhas."""
    k = 5 if len(y) > 5000 else 3
    repeticoes = 3 if len(y) <= 400 else 1
    divisoes = []
    for _ in range(repeticoes):
        fold = np.empty(len(y), int)
        for g in (np.where(y == 1)[0], np.where(y == 0)[0]):
            fold[rng.permutation(g)] = np.arange(len(g)) % k
        divisoes += [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(1 if k == 5 else k)]
    return divisoes


def busca(X, y, rng, pontos, base=None):
    """Escolhe (configuracao, numero de arvores) pelo CRITERIO em validacao interna.

    Com `base`, as arvores sao acrescentadas a esse modelo (continuacao de treino) e `pontos`
    conta so as arvores novas. Empates ficam com a primeira opcao (menos arvores).
    """
    n_base = base.num_boosted_rounds() if base is not None else 0
    divisoes = _divisoes(y, rng)
    melhor = (np.inf, None, None)
    for g in GRADE:
        perda = np.zeros(len(pontos))
        for tr, va in divisoes:
            modelo = xgb.train({**BASE, **g}, _dm(X[tr], y[tr]), max(pontos), xgb_model=base)
            dva = _dm(X[va])
            for j, k in enumerate(pontos):
                pred = modelo.predict(dva, iteration_range=(0, n_base + k))
                if CRITERIO == "logloss":
                    perda[j] += logloss(y[va], pred) * len(va)
                elif 0 < y[va].sum() < len(va):
                    perda[j] -= auroc(y[va], pred)
        j = int(np.argmin(perda))
        if perda[j] < melhor[0]:
            melhor = (perda[j], g, pontos[j])
    return melhor[1], melhor[2]


def treina(X, y, g, k, base=None):
    if base is not None and k == 0:
        return base
    return xgb.train({**BASE, **g}, _dm(X, y), k, xgb_model=base)


def avalia_tarefa(real: pd.DataFrame, sint: pd.DataFrame, sinais: pd.Series | None = None,
                  tamanhos=TAMANHOS, repeticoes: int = 5, k: int = 5, semente: int = 0) -> pd.DataFrame:
    """Validacao cruzada estratificada repetida; devolve uma linha por (fold, braco, n).

    O sintetico e fixo e fica fora do laco. Em cada fold de teste (sempre pacientes reais):
      S   escore de sinais           B   XGBoost treinado so no sintetico
      A   XGBoost so em n reais
      T1  B recalibrado em n reais   T2  B com mais arvores treinadas em n reais
    Os hiperparametros de B, A e T2 sao escolhidos por `busca`; o fold de teste nunca participa.
    """
    Xs, ys = sint[VARS].to_numpy(float), sint["outcome"].to_numpy()
    X, y = real[VARS].to_numpy(float), real["outcome"].to_numpy()
    rng_int = np.random.default_rng(semente + 1)  # so para as divisoes da validacao interna
    g_s, k_s = busca(Xs, ys, rng_int, ARVORES_SINT)
    booster_s = treina(Xs, ys, g_s, k_s)
    escore = escore_sinais(real, sint, sinais) if sinais is not None else None

    rng = np.random.default_rng(semente)
    pos_all, neg_all = np.where(y == 1)[0], np.where(y == 0)[0]
    linhas = []
    for rep in range(repeticoes):
        fold = np.empty(len(y), int)
        for g in (pos_all, neg_all):
            fold[rng.permutation(g)] = np.arange(len(g)) % k
        for kf in range(k):
            f = rep * k + kf
            te, tr = np.where(fold == kf)[0], np.where(fold != kf)[0]
            dte, yte = _dm(X[te]), y[te]
            lp_te = booster_s.predict(dte, output_margin=True)
            if escore is not None:
                linhas.append({"fold": f, "braco": "S", "n": "0", "auroc": auroc(yte, escore[te]),
                               "auprc": auprc(yte, escore[te])})
            linhas.append({"fold": f, "braco": "B", "n": "0", "prof": g_s["max_depth"], "arvores": k_s,
                           **metricas(yte, sigmoide(lp_te))})
            for n in tamanhos:
                if n is not None and n >= len(tr):
                    continue
                if n is None:
                    idx = tr
                else:  # subamostra estratificada do fold de treino
                    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
                    n_pos = min(len(pos), max(3, round(n * len(pos) / len(tr))))
                    idx = np.concatenate([rng.choice(pos, n_pos, replace=False),
                                          rng.choice(neg, n - n_pos, replace=False)])
                rot = "todos" if n is None else str(n)
                Xn, yn = X[idx], y[idx]

                g_a, k_a = busca(Xn, yn, rng_int, ARVORES)
                linhas.append({"fold": f, "braco": "A", "n": rot, "prof": g_a["max_depth"], "arvores": k_a,
                               **metricas(yte, treina(Xn, yn, g_a, k_a).predict(dte))})

                ab = recalibra(booster_s.predict(_dm(Xn), output_margin=True), yn)
                linhas.append({"fold": f, "braco": "T1", "n": rot,
                               **metricas(yte, sigmoide(ab[0] + ab[1] * lp_te))})

                g_t, k_t = busca(Xn, yn, rng_int, ARVORES_EXTRA, base=booster_s)
                linhas.append({"fold": f, "braco": "T2", "n": rot, "prof": g_t["max_depth"], "arvores": k_t,
                               **metricas(yte, treina(Xn, yn, g_t, k_t, base=booster_s).predict(dte))})
    return pd.DataFrame(linhas)


def resume(por_fold: pd.DataFrame) -> pd.DataFrame:
    """Agrega os folds: media (e desvio-padrao do AUROC); mediana para o slope e para o numero
    de arvores escolhido; profundidade media escolhida."""
    return por_fold.groupby(["braco", "n"], sort=False).agg(
        auroc=("auroc", "mean"), auroc_dp=("auroc", "std"), auprc=("auprc", "mean"),
        brier=("brier", "mean"), slope=("slope", "median"), media_pred=("media_pred", "mean"),
        prof=("prof", "mean"), arvores=("arvores", "median"), folds=("fold", "count")).reset_index()


def avalia_e_grava(tarefa: str) -> pd.DataFrame:
    real, sint, sinais = carrega_tarefa(tarefa)
    tab = resume(avalia_tarefa(real, sint, sinais))
    tab.insert(0, "tarefa", tarefa)
    y = real["outcome"]
    tab["n_real"], tab["eventos"] = len(y), int(y.sum())
    tab["taxa_real"], tab["taxa_sint"] = y.mean(), sint["outcome"].mean()
    tab["falt_real"], tab["falt_sint"] = real[VARS].isna().mean().mean(), sint[VARS].isna().mean().mean()
    pasta = RESULTADOS / ("pancreatite" if tarefa == "00_pancreatite" else "painel")
    pasta.mkdir(parents=True, exist_ok=True)
    tab.to_csv(pasta / f"{tarefa}.csv", index=False)
    return tab


ORDEM_N = ["0", "25", "50", "100", "200", "400", "800", "1600", "todos"]
CORES = {"A": "#0072B2", "T2": "#D55E00", "B": "#009E73", "S": "#7F7F7F"}


def tabela(res: pd.DataFrame, braco: str, metrica: str = "auroc") -> pd.DataFrame:
    """Tarefas nas linhas e n de pacientes reais nas colunas, para um braco."""
    t = res[res["braco"] == braco].pivot(index="tarefa", columns="n", values=metrica)
    t = t[[c for c in ORDEM_N if c in t.columns]]
    return t.rename(index=NOMES)


def grafico_curva(ax, r: pd.DataFrame, titulo: str) -> None:
    """AUROC por n de pacientes reais: so real contra transferencia;
    linhas horizontais para o que nao usa paciente real (so sintetico e escore de sinais)."""
    n_treino = 0.8 * r["n_real"].iloc[0]  # tamanho do fold de treino quando n = "todos"
    for b, estilo in [("A", "-"), ("T2", "-")]:
        d = r[r["braco"] == b]
        x = [n_treino if n == "todos" else float(n) for n in d["n"]]
        ax.plot(x, d["auroc"], estilo, marker="o", ms=3, color=CORES[b], label=BRACOS[b])
    for b, estilo in [("B", "-"), ("S", ":")]:
        d = r[r["braco"] == b]
        if len(d):
            ax.axhline(d["auroc"].iloc[0], ls=estilo, lw=1.2, color=CORES[b], label=BRACOS[b])
    ax.set_xscale("log")
    ax.set_title(titulo, fontsize=10)
    ax.grid(alpha=0.3)


def carrega_resultados(tarefas=None) -> pd.DataFrame:
    """Le os resultados ja calculados (agregados; nao exige acesso ao MIMIC)."""
    tarefas = tarefas or PAINEL
    arqs = [RESULTADOS / ("pancreatite" if t == "00_pancreatite" else "painel") / f"{t}.csv" for t in tarefas]
    return pd.concat([pd.read_csv(a, dtype={"n": str}) for a in arqs], ignore_index=True)


if __name__ == "__main__":
    if sys.argv[1] == "extrai":
        print(extrai_coortes().to_string())
    elif sys.argv[1] == "avalia":
        avalia_e_grava(sys.argv[2])
        print(sys.argv[2], "ok")
