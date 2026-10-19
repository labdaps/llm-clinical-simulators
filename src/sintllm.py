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
NOMES = {k: v["nome"] for k, v in DOENCAS.items()} | GERAIS | {
    "14_uti_geral_yaib": "UTI geral com as variáveis do YAIB"}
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


# --------------------------------------------------------------------------------------
# Tarefa 14: UTI geral com o conjunto de variaveis do YAIB (48 dinamicas + 4 estaticas)
# --------------------------------------------------------------------------------------
# Mesma coorte e desfecho da tarefa 13. Cada variavel dinamica vira um unico valor das
# primeiras 24 h (o pior, ou a media nos indices hematimetricos; a diurese e a soma).
# O YAIB usa a serie horaria e, nos modelos tabulares, min/max/media/contagem: aqui ha um
# resumo por variavel, para que a LLM consiga gerar o mesmo conjunto de colunas.
# (coluna, agregacao, significado, unidade)
YAIB_LAB = {
    50862: ("alb_min", "min", "lowest serum albumin", "g/dL"),
    50863: ("alp_max", "max", "highest alkaline phosphatase", "IU/L"),
    50861: ("alt_max", "max", "highest alanine aminotransferase", "IU/L"),
    50878: ("ast_max", "max", "highest aspartate aminotransferase", "IU/L"),
    50802: ("be_min", "min", "lowest base excess (blood gas)", "mEq/L"),
    50882: ("bicar_min", "min", "lowest serum bicarbonate", "mEq/L"),
    50885: ("bili_max", "max", "highest total bilirubin", "mg/dL"),
    50883: ("bili_dir_max", "max", "highest direct bilirubin", "mg/dL"),
    51144: ("bnd_max", "max", "highest band neutrophils", "% of white cells"),
    51006: ("bun_max", "max", "highest blood urea nitrogen", "mg/dL"),
    50893: ("ca_min", "min", "lowest total serum calcium", "mg/dL"),
    50808: ("cai_min", "min", "lowest ionized calcium (blood gas)", "mmol/L"),
    50910: ("ck_max", "max", "highest creatine kinase", "IU/L"),
    50911: ("ckmb_max", "max", "highest creatine kinase MB", "ng/mL"),
    50902: ("cl_max", "max", "highest serum chloride", "mEq/L"),
    50912: ("crea_max", "max", "highest serum creatinine", "mg/dL"),
    50889: ("crp_max", "max", "highest C-reactive protein", "mg/L"),
    51214: ("fgn_min", "min", "lowest fibrinogen", "mg/dL"),
    50931: ("glu_max", "max", "highest serum glucose", "mg/dL"),
    51222: ("hgb_min", "min", "lowest hemoglobin", "g/dL"),
    51237: ("inr_max", "max", "highest INR", "ratio"),
    50971: ("k_max", "max", "highest serum potassium", "mEq/L"),
    50813: ("lact_max", "max", "highest blood lactate", "mmol/L"),
    51244: ("lymph_min", "min", "lowest lymphocytes", "% of white cells"),
    51248: ("mch_mean", "mean", "mean MCH", "pg"),
    51249: ("mchc_mean", "mean", "mean MCHC", "g/dL"),
    51250: ("mcv_mean", "mean", "mean MCV", "fL"),
    50814: ("methb_max", "max", "highest methemoglobin (blood gas)", "%"),
    50960: ("mg_min", "min", "lowest serum magnesium", "mg/dL"),
    50983: ("na_min", "min", "lowest serum sodium", "mEq/L"),
    51256: ("neut_max", "max", "highest neutrophils", "% of white cells"),
    50818: ("pco2_max", "max", "highest pCO2 (blood gas)", "mmHg"),
    50820: ("ph_min", "min", "lowest pH (blood gas)", "pH units"),
    50970: ("phos_max", "max", "highest serum phosphate", "mg/dL"),
    51265: ("plt_min", "min", "lowest platelet count", "10^3/uL"),
    50821: ("po2_min", "min", "lowest pO2 (blood gas)", "mmHg"),
    51275: ("ptt_max", "max", "highest partial thromboplastin time", "seconds"),
    51003: ("tnt_max", "max", "highest troponin T", "ng/mL"),
    51301: ("wbc_max", "max", "highest white blood cell count", "10^3/uL"),
    51300: ("wbc_max", "max", "highest white blood cell count", "10^3/uL"),
}
# sinais vitais no chartevents: (coluna, agregacao, significado, unidade, faixa plausivel)
YAIB_CHART = {
    220045: ("hr_max", "max", "highest heart rate", "beats/min", (20, 300)),
    220179: ("sbp_min", "min", "lowest systolic blood pressure", "mmHg", (30, 300)),
    220050: ("sbp_min", "min", "lowest systolic blood pressure", "mmHg", (30, 300)),
    220180: ("dbp_min", "min", "lowest diastolic blood pressure", "mmHg", (10, 250)),
    220051: ("dbp_min", "min", "lowest diastolic blood pressure", "mmHg", (10, 250)),
    220181: ("map_min", "min", "lowest mean arterial pressure", "mmHg", (20, 300)),
    220052: ("map_min", "min", "lowest mean arterial pressure", "mmHg", (20, 300)),
    220210: ("resp_max", "max", "highest respiratory rate", "breaths/min", (2, 80)),
    224690: ("resp_max", "max", "highest respiratory rate", "breaths/min", (2, 80)),
    223762: ("temp_max", "max", "highest body temperature", "degrees Celsius", (25, 45)),
    223761: ("temp_max", "max", "highest body temperature", "degrees Celsius", (25, 45)),  # F convertido
    220277: ("o2sat_min", "min", "lowest peripheral oxygen saturation", "%", (40, 100)),
    223835: ("fio2_max", "max", "highest inspired oxygen fraction", "%", (21, 100)),
}
ESTATICAS = {226730: ("height", "height", "cm", (100, 250)), 226512: ("weight", "weight at admission", "kg", (20, 400))}
URINA = [226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557, 226558, 227489]
URINA_IRRIGANTE = 227488
VARS_YAIB = (["age", "male", "height", "weight"]
             + list(dict.fromkeys(c for c, *_ in YAIB_LAB.values()))
             + list(dict.fromkeys(c for c, *_ in YAIB_CHART.values())) + ["urine_24h"])


def extrai_yaib(mimic: Path = MIMIC, destino: Path = REAL) -> pd.DataFrame:
    """Coorte da tarefa 13 com as 52 variaveis do YAIB. Imprime so agregados."""
    uti = pd.read_csv(mimic / "icu/icustays.csv.gz", parse_dates=["intime", "outtime"],
                      usecols=["subject_id", "hadm_id", "stay_id", "intime", "outtime", "los"]).sort_values("intime")
    adm = pd.read_csv(mimic / "hosp/admissions.csv.gz", parse_dates=["deathtime"], usecols=["hadm_id", "deathtime"])
    pac = pd.read_csv(mimic / "hosp/patients.csv.gz", usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    c = uti[uti["los"] * 24 >= BENCH["los_min_h"]].drop_duplicates("subject_id").merge(adm, on="hadm_id")
    c["outcome"] = c["deathtime"].between(c["intime"], c["outtime"]).astype(int)
    c = c.merge(pac, on="subject_id")
    c["age"] = c["anchor_age"] + c["intime"].dt.year - c["anchor_year"]
    c["male"] = (c["gender"] == "M").astype(int)
    entrada = c.set_index("stay_id")["intime"]
    por_paciente = c.set_index("subject_id")[["stay_id", "intime"]]

    def janela(df, chave):
        if chave == "subject_id":
            df = df.join(por_paciente, on="subject_id", how="inner")
        else:
            df = df.assign(intime=df["stay_id"].map(entrada)).dropna(subset=["intime"])
        h = (pd.to_datetime(df["charttime"]) - df["intime"]).dt.total_seconds() / 3600
        return df[(h >= 0) & (h <= 24)]

    partes = []
    ids = set(c["subject_id"])
    for bloco in pd.read_csv(mimic / "hosp/labevents.csv.gz", chunksize=5_000_000,
                             usecols=["subject_id", "itemid", "charttime", "valuenum"]):
        bloco = bloco[bloco["itemid"].isin(YAIB_LAB) & bloco["subject_id"].isin(ids) & bloco["valuenum"].notna()]
        if len(bloco):
            partes.append(janela(bloco, "subject_id")[["stay_id", "itemid", "valuenum"]])
    lab = pd.concat(partes)
    lab["col"] = lab["itemid"].map(lambda i: YAIB_LAB[i][0])

    estadias = set(c["stay_id"])
    itens = set(YAIB_CHART) | set(ESTATICAS)
    partes, estat = [], []
    for bloco in pd.read_csv(mimic / "icu/chartevents.csv.gz", chunksize=10_000_000,
                             usecols=["stay_id", "itemid", "charttime", "valuenum"]):
        bloco = bloco[bloco["itemid"].isin(itens) & bloco["stay_id"].isin(estadias) & bloco["valuenum"].notna()]
        if not len(bloco):
            continue
        bloco = janela(bloco, "stay_id")
        f = bloco["itemid"] == 223761
        bloco.loc[f, "valuenum"] = (bloco.loc[f, "valuenum"] - 32) / 1.8
        f = (bloco["itemid"] == 223835) & (bloco["valuenum"] <= 1)
        bloco.loc[f, "valuenum"] = bloco.loc[f, "valuenum"] * 100
        partes.append(bloco[bloco["itemid"].isin(YAIB_CHART)][["stay_id", "itemid", "valuenum"]])
        estat.append(bloco[bloco["itemid"].isin(ESTATICAS)][["stay_id", "itemid", "valuenum"]])
    vit = pd.concat(partes)
    vit["col"] = vit["itemid"].map(lambda i: YAIB_CHART[i][0])
    lim = vit["itemid"].map(lambda i: YAIB_CHART[i][4])
    vit = vit[(vit["valuenum"] >= lim.str[0]) & (vit["valuenum"] <= lim.str[1])]
    est = pd.concat(estat)
    lim = est["itemid"].map(lambda i: ESTATICAS[i][3])
    est = est[(est["valuenum"] >= lim.str[0]) & (est["valuenum"] <= lim.str[1])]

    sai = pd.read_csv(mimic / "icu/outputevents.csv.gz", usecols=["stay_id", "itemid", "charttime", "value"])
    sai = janela(sai[sai["itemid"].isin(URINA + [URINA_IRRIGANTE]) & sai["stay_id"].isin(estadias)], "stay_id")
    sai["v"] = np.where(sai["itemid"] == URINA_IRRIGANTE, -sai["value"], sai["value"])

    agg = {col: a for col, a, *_ in YAIB_LAB.values()} | {col: a for col, a, *_ in YAIB_CHART.values()}
    largo = pd.DataFrame(index=c["stay_id"])
    for col, como in agg.items():
        fonte = lab if col in set(lab["col"]) else vit
        largo[col] = fonte[fonte["col"] == col].groupby("stay_id")["valuenum"].agg(como)
    for item, (col, *_) in ESTATICAS.items():
        largo[col] = est[est["itemid"] == item].groupby("stay_id")["valuenum"].first()
    largo["urine_24h"] = sai.groupby("stay_id")["v"].sum().clip(lower=0)
    final = c.set_index("stay_id")[["age", "male", "outcome"]].join(largo)[VARS_YAIB + ["outcome"]]
    saida = caminho_real("14_uti_geral_yaib", destino)
    final.to_csv(saida, index=False)
    return pd.DataFrame({"faltante_%": (100 * final.isna().mean()).round(1),
                         "mediana": final.median().round(2)})


def dicionario_yaib() -> str:
    """Tabela de colunas do dicionario dado a LLM para a tarefa 14."""
    linhas = ["| age | age at admission | years |", "| male | sex, 1 = male, 0 = female | 0/1 |",
              "| height | height | cm |", "| weight | weight at admission | kg |"]
    vistos = set()
    for col, _, sig, uni, *_ in list(YAIB_LAB.values()) + list(YAIB_CHART.values()):
        if col not in vistos:
            vistos.add(col)
            linhas.append(f"| {col} | {sig} | {uni} |")
    linhas.append("| urine_24h | total urine output | mL |")
    return "\n".join(linhas)


def pasta_geracao(tarefa: str, geracao: int = 1) -> Path:
    """Geracao 1 (exploratoria) em geracao/painel; 2 e 3 (confirmatorias) em painel_g2 e painel_g3."""
    if tarefa == "00_pancreatite":
        return GERACAO / "pancreatite"
    return GERACAO / ("painel" if geracao == 1 else f"painel_g{geracao}") / tarefa


def carrega_tarefa(tarefa: str, geracao: int = 1) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Devolve (real, sintetico, sinais de livro-texto) de uma tarefa."""
    pasta = pasta_geracao(tarefa, geracao)
    arquivo = "sint_simulador_v2.csv" if tarefa == "00_pancreatite" else "sint.csv"
    real = pd.read_csv(caminho_real(tarefa)).rename(columns={"died": "outcome"})
    sint = pd.read_csv(pasta / arquivo).rename(columns={"died": "outcome"})
    cols = [c for c in real.columns if c != "outcome"]
    sinais = pd.Series(json.loads((pasta / "sinais.json").read_text()))[cols].astype(float)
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
    pen = np.r_[0.0, np.broadcast_to(np.asarray(l2, float), (Xb.shape[1] - 1,))]

    def objetivo(b):  # log-verossimilhanca negativa penalizada
        eta = Xb @ b
        return float(np.sum(w * (np.logaddexp(0, eta) - y * eta)) + 0.5 * np.sum(pen * (b - centro) ** 2))

    atual = objetivo(beta)
    for _ in range(100):
        p = sigmoide(Xb @ beta)
        grad = Xb.T @ (w * (p - y)) + pen * (beta - centro)
        H = (Xb * (w * p * (1 - p))[:, None]).T @ Xb + np.diag(pen) + 1e-8 * np.eye(len(beta))
        passo = np.linalg.solve(H, grad)
        t = 1.0  # busca em linha: so aceita o passo se o objetivo cair (evita divergencia)
        while t > 1e-6:
            novo = objetivo(beta - t * passo)
            if novo <= atual:
                break
            t /= 2
        beta, atual = beta - t * passo, min(novo, atual)
        if np.abs(t * passo).max() < 1e-7:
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
    cols = list(sinais.index)
    med = sint[cols].median()
    neg = (sint[cols] < 0).any()  # variaveis com valores negativos ficam na escala linear

    def escala(df):
        df = df[cols].fillna(med)
        return df.where(neg, np.log1p(df.clip(lower=0)), axis=1)

    Zs = escala(sint)
    Zr = (escala(real) - Zs.mean()) / (Zs.std() + 1e-9)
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
    "P": "Prior elicitado pela LLM (adaptado)",
    "AE": "AutoElicit original",
    "C": "Real + cópula gaussiana do real",
}
TAMANHOS = [25, 50, 100, 200, 400, 800, 1600, None]  # None = todo o fold de treino
AE_TAMANHOS = {"50", "todos"}  # AutoElicit no MIMIC: n = 0, 50 e todos (desvio D4)
# AE_ESCADA=1: o resto da escada de pacientes reais para o AutoElicit (25, 100 ... 1600), sem n = 0
AE_ESCADA = os.environ.get("AE_ESCADA") == "1"
if AE_ESCADA:
    AE_TAMANHOS = {"25", "100", "200", "400", "800", "1600"}
M_TAMANHOS = {"todos"}         # real + sintetico 1:1 so com todos os pacientes (H7, desvio D6)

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
    return xgb.DMatrix(X, label=y)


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


def busca(X, y, rng, pontos, base=None, aumenta=None):
    """Escolhe (configuracao, numero de arvores) pelo CRITERIO em validacao interna.

    Com `base`, as arvores sao acrescentadas a esse modelo (continuacao de treino) e `pontos`
    conta so as arvores novas. Empates ficam com a primeira opcao (menos arvores).
    """
    n_base = base.num_boosted_rounds() if base is not None else 0
    divisoes = _divisoes(y, rng)
    # o aumento (quando houver) e feito uma vez por divisao e reaproveitado em toda a grade
    treinos = [(X[tr], y[tr]) if aumenta is None else aumenta(X[tr], y[tr]) for tr, _ in divisoes]
    melhor = (np.inf, None, None)
    for g in GRADE:
        perda = np.zeros(len(pontos))
        for (tr, va), (Xt, yt) in zip(divisoes, treinos):
            modelo = xgb.train({**BASE, **g}, _dm(Xt, yt), max(pontos), xgb_model=base)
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


# --------------------------------------------------------------------------------------
# Concorrentes
# --------------------------------------------------------------------------------------

class PriorLLM:
    """Regressao logistica com prior elicitado pela LLM, no estilo do AutoElicit (Capstick et
    al., ICML 2025). Para cada variavel a LLM informou mediana, quartis e o odds ratio do
    primeiro para o terceiro quartil, com uma faixa de incerteza. A variavel entra como
    z = (log1p(x) - log1p(mediana)) / escala, com escala = (log1p(q3) - log1p(q1)) / 1,349,
    de modo que o odds ratio elicitado vira um coeficiente com media e desvio-padrao.
    Com n = 0 o modelo e o proprio prior; com n > 0, estimativa MAP (posterior com o prior
    gaussiano). Valor faltante e imputado pela mediana elicitada (efeito nulo)."""

    def __init__(self, prior: dict, cols=None):
        c, e, mu, dp, lin = [], [], [], [], []
        for v in (cols or VARS):
            d = prior[v]
            faixa = (np.log(d["or_high"]) - np.log(d["or_low"])) / (2 * 1.96)
            if v == "male":
                c.append(0.0); e.append(1.0); mu.append(np.log(d["or_male"])); dp.append(faixa)
            else:
                t = self._t(d["q1"] <= 0)
                lq1, lq3 = t(d["q1"]), t(d["q3"])
                c.append(t(d["median"])); e.append(max((lq3 - lq1) / 1.349, 1e-3))
                mu.append(np.log(d["or_iqr"]) / 1.349); dp.append(faixa / 1.349)
                lin.append(d["q1"] <= 0)
                continue
            lin.append(True)
        self.lin = np.array(lin)
        self.c, self.e = np.array(c), np.array(e)
        self.mu, self.prec = np.array(mu), 1 / np.maximum(np.array(dp), 0.02) ** 2
        taxa = min(max(prior["outcome_rate"], 1e-3), 1 - 1e-3)
        self.b0 = np.log(taxa / (1 - taxa))

    @staticmethod
    def _t(linear):
        """Escala da variavel: log1p para as positivas; linear se o primeiro quartil e <= 0
        (por exemplo, excesso de base)."""
        return (lambda x: np.asarray(x, float)) if linear else (lambda x: np.log1p(np.clip(np.asarray(x, float), 0, None)))

    def _z(self, X):
        X = np.asarray(X, float)
        T = np.where(self.lin, X, np.log1p(np.clip(X, 0, None)))
        Z = (T - self.c) / self.e
        return np.nan_to_num(Z)  # faltante vira z = 0, isto e, a mediana elicitada

    def fit(self, X=None, y=None):
        centro = np.r_[self.b0, self.mu]
        if y is None or len(y) == 0:
            self.beta = centro
        else:
            self.beta = newton_logistico(self._z(X), y, l2=self.prec, centro=centro)
        return self

    def predict(self, X):
        return sigmoide(self.beta[0] + self._z(X) @ self.beta[1:])


def le_prior(tarefa: str) -> dict | None:
    arq = GERACAO / "painel" / tarefa / "prior.json"
    return json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else None


def copula(X, y, m, rng):
    """Copula gaussiana ajustada nos pacientes reais de treino: desfecho, indicadores de
    exame faltante e valores, com correlacao encolhida para a identidade quando ha poucos
    pacientes (fator p / (p + n)). Devolve m pacientes sinteticos."""
    from scipy.stats import norm
    n, p = X.shape
    falt = np.isnan(X)
    com_falt = [j for j in range(p) if 0 < falt[:, j].sum() < n]
    med = np.nan_to_num(np.nanmedian(X, axis=0))
    D = np.column_stack([y, falt[:, com_falt].astype(float), np.where(falt, med, X)])
    U = (pd.DataFrame(D).rank(method="average").to_numpy() - 0.5) / n
    Z = norm.ppf(U)
    R = np.nan_to_num(np.corrcoef(Z, rowvar=False))
    np.fill_diagonal(R, 1.0)
    lam = D.shape[1] / (D.shape[1] + n)
    R = (1 - lam) * R + lam * np.eye(D.shape[1])
    w, V = np.linalg.eigh(R)
    G = rng.standard_normal((m, D.shape[1])) @ (V * np.sqrt(np.clip(w, 1e-6, None))).T
    Ug = norm.cdf(G)
    S = np.column_stack([np.quantile(D[:, j], Ug[:, j]) for j in range(D.shape[1])])
    ys = (S[:, 0] >= 0.5).astype(int)
    k = len(com_falt)
    Xs = S[:, 1 + k:].copy()
    for i, j in enumerate(com_falt):
        Xs[S[:, 1 + i] >= 0.5, j] = np.nan
    return Xs, ys


N_COPULA = 2000


def _mistura(Xs, ys, rng):
    """Braco M: acrescenta ao treino o mesmo numero de pacientes do simulador (no maximo todos)."""
    def f(X, y):
        idx = rng.choice(len(ys), min(len(y), len(ys)), replace=False)
        return np.vstack([X, Xs[idx]]), np.concatenate([y, ys[idx]])
    return f


def _aumenta(rng):
    def f(X, y):
        Xs, ys = copula(X, y, N_COPULA, rng)
        return np.vstack([X, Xs]), np.concatenate([y, ys])
    return f


def avalia_tarefa(real: pd.DataFrame, sint: pd.DataFrame, sinais: pd.Series | None = None,
                  tamanhos=TAMANHOS, repeticoes: int = 5, k: int = 5, semente: int = 0,
                  bracos=("S", "B", "A", "T1", "T2"), prior: dict | None = None,
                  ae: tuple | None = None, so_folds: set | None = None,
                  pools: dict | None = None, grade: dict | None = None) -> pd.DataFrame:
    """Validacao cruzada estratificada repetida; devolve uma linha por (fold, braco, n).

    O sintetico e fixo e fica fora do laco. Em cada fold de teste (sempre pacientes reais):
      S   escore de sinais           B   XGBoost treinado so no sintetico
      A   XGBoost so em n reais
      T1  B recalibrado em n reais   T2  B com mais arvores treinadas em n reais
      P   prior elicitado pela LLM (PriorLLM, adaptacao nossa), sem dado e atualizado com n reais
      AE  AutoElicit original (autoelicit_original.py); `ae` = (priors, binarias)
      C   XGBoost em n reais + 2.000 pacientes de uma copula gaussiana ajustada nesses n
      M   XGBoost em todos os reais + o mesmo numero de pacientes do simulador (H7)
      M20k, M50k, M100k  todos os reais + 20.000/50.000/100.000 do simulador, sem peso, com os
          hiperparametros de B (H7b, desvio D7); `pools` = {rotulo: DataFrame sintetico}
    Os hiperparametros de B, A, T2 e C sao escolhidos por `busca`; o fold de teste nunca participa.
    A selecao `bracos` nao altera as dobras nem as subamostras (mesma semente).
    """
    cols = [c for c in real.columns if c != "outcome"]
    Xs, ys = sint[cols].to_numpy(float), sint["outcome"].to_numpy()
    X, y = real[cols].to_numpy(float), real["outcome"].to_numpy()
    rng_int = np.random.default_rng(semente + 1)  # so para as divisoes da validacao interna
    pools = {r: (p[cols].to_numpy(float), p["outcome"].to_numpy()) for r, p in (pools or {}).items() if r in bracos}
    # grade (figura descritiva): {n_sint: DataFrame}; cada celula = reais n + n_sint do simulador, config de B
    grade = {k: (p[cols].to_numpy(float), p["outcome"].to_numpy()) for k, p in (grade or {}).items()}
    usa_sint = bool({"B", "T1", "T2"} & set(bracos)) or bool(pools) or bool(grade)
    if usa_sint:
        g_s, k_s = busca(Xs, ys, rng_int, ARVORES_SINT)
        booster_s = treina(Xs, ys, g_s, k_s)
    rng_cop = np.random.default_rng(semente + 2)
    rng_ae = np.random.default_rng(semente + 3)
    rng_mix = np.random.default_rng(semente + 4)
    grade_modelos = {}
    if "AE" in bracos:
        from autoelicit_original import AutoElicit
        if len(ae) > 2:  # ae[2]: leva X cru ao desenho do AutoElicit (indicadoras das nominais)
            from autoelicit_original import ComDesenho
            novo_ae = lambda: ComDesenho(AutoElicit(ae[0], ae[1], rng_ae), ae[2])
        else:
            novo_ae = lambda: AutoElicit(ae[0], ae[1], rng_ae)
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
            # so_folds: so estas dobras sao avaliadas (dobras em processos paralelos). As
            # particoes e subamostras sao sorteadas igual para todas; o MCMC ganha semente por dobra.
            ativo = so_folds is None or f in so_folds
            if so_folds is not None:
                rng_ae = np.random.default_rng([semente + 3, f])
                rng_mix = np.random.default_rng([semente + 4, f])
            dte, yte = _dm(X[te]), y[te]
            lp_te = booster_s.predict(dte, output_margin=True) if usa_sint else None
            if ativo and "AE" in bracos and not AE_ESCADA:
                linhas.append({"fold": f, "braco": "AE", "n": "0",
                               **metricas(yte, novo_ae().fit(X[tr][:0], y[:0], X_ref=X[tr]).predict(X[te]))})
            if ativo and "P" in bracos and prior is not None:
                linhas.append({"fold": f, "braco": "P", "n": "0",
                               **metricas(yte, PriorLLM(prior, cols).fit().predict(X[te]))})
            if ativo and escore is not None and "S" in bracos:
                linhas.append({"fold": f, "braco": "S", "n": "0", "auroc": auroc(yte, escore[te]),
                               "auprc": auprc(yte, escore[te])})
            if ativo and grade:
                for ns, (Xp, yp) in grade.items():
                    if ns > 0:
                        if ("so_sint", ns) not in grade_modelos:
                            grade_modelos[("so_sint", ns)] = treina(Xp, yp, g_s, k_s)
                        linhas.append({"fold": f, "braco": "G", "n": "0", "n_sint": ns,
                                       **metricas(yte, grade_modelos[("so_sint", ns)].predict(dte))})
            if ativo and "B" in bracos:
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
                if not ativo:
                    continue

                if "A" in bracos:
                    g_a, k_a = busca(Xn, yn, rng_int, ARVORES)
                    linhas.append({"fold": f, "braco": "A", "n": rot, "prof": g_a["max_depth"], "arvores": k_a,
                                   **metricas(yte, treina(Xn, yn, g_a, k_a).predict(dte))})
                if "T1" in bracos:
                    ab = recalibra(booster_s.predict(_dm(Xn), output_margin=True), yn)
                    linhas.append({"fold": f, "braco": "T1", "n": rot,
                                   **metricas(yte, sigmoide(ab[0] + ab[1] * lp_te))})
                if "T2" in bracos:
                    g_t, k_t = busca(Xn, yn, rng_int, ARVORES_EXTRA, base=booster_s)
                    linhas.append({"fold": f, "braco": "T2", "n": rot, "prof": g_t["max_depth"], "arvores": k_t,
                                   **metricas(yte, treina(Xn, yn, g_t, k_t, base=booster_s).predict(dte))})
                if "P" in bracos and prior is not None:
                    linhas.append({"fold": f, "braco": "P", "n": rot,
                                   **metricas(yte, PriorLLM(prior, cols).fit(Xn, yn).predict(X[te]))})
                if "AE" in bracos and rot in AE_TAMANHOS:
                    linhas.append({"fold": f, "braco": "AE", "n": rot,
                                   **metricas(yte, novo_ae().fit(Xn, yn).predict(X[te]))})
                for ns, (Xp, yp) in grade.items():
                    Xg, yg = (np.vstack([Xn, Xp]), np.concatenate([yn, yp])) if ns > 0 else (Xn, yn)
                    linhas.append({"fold": f, "braco": "G", "n": rot, "n_sint": ns,
                                   **metricas(yte, treina(Xg, yg, g_s, k_s).predict(dte))})
                if rot == "todos":
                    for rot_m, (Xp, yp) in pools.items():
                        Xm, ym = np.vstack([Xn, Xp]), np.concatenate([yn, yp])
                        linhas.append({"fold": f, "braco": rot_m, "n": rot, "prof": g_s["max_depth"], "arvores": k_s,
                                       "n_sint": len(yp), **metricas(yte, treina(Xm, ym, g_s, k_s).predict(dte))})
                if "M" in bracos and rot in M_TAMANHOS:
                    mistura = _mistura(Xs, ys, rng_mix)
                    g_m, k_m = busca(Xn, yn, rng_int, ARVORES_SINT, aumenta=mistura)
                    Xm, ym = mistura(Xn, yn)
                    linhas.append({"fold": f, "braco": "M", "n": rot, "prof": g_m["max_depth"], "arvores": k_m,
                                   **metricas(yte, treina(Xm, ym, g_m, k_m).predict(dte))})
                if "C" in bracos:
                    aumenta = _aumenta(rng_cop)
                    g_c, k_c = busca(Xn, yn, rng_int, ARVORES, aumenta=aumenta)
                    Xc, yc = aumenta(Xn, yn)
                    linhas.append({"fold": f, "braco": "C", "n": rot, "prof": g_c["max_depth"], "arvores": k_c,
                                   **metricas(yte, treina(Xc, yc, g_c, k_c).predict(dte))})
    return pd.DataFrame(linhas)


def resume(por_fold: pd.DataFrame) -> pd.DataFrame:
    por_fold = por_fold.copy()
    for col in ("prof", "arvores", "brier", "slope", "media_pred", "auprc"):
        if col not in por_fold:
            por_fold[col] = np.nan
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
    cols = [c for c in real.columns if c != "outcome"]
    tab["falt_real"], tab["falt_sint"] = real[cols].isna().mean().mean(), sint[cols].isna().mean().mean()
    pasta = RESULTADOS / ("pancreatite" if tarefa == "00_pancreatite" else "painel")
    pasta.mkdir(parents=True, exist_ok=True)
    tab.to_csv(pasta / f"{tarefa}.csv", index=False)
    return tab


ORDEM_N = ["0", "25", "50", "100", "200", "400", "800", "1600", "todos"]
CORES = {"A": "#2a78d6", "T2": "#eb6834", "B": "#1baf7a", "S": "#8a8984"}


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


def acrescenta_bracos(tarefa: str, bracos=("P", "C")) -> pd.DataFrame:
    """Calcula so os bracos pedidos (mesmas dobras e subamostras) e os junta ao resultado gravado."""
    real, sint, sinais = carrega_tarefa(tarefa)
    ae = None
    if "AE" in bracos:
        from autoelicit_original import le_priors, variaveis
        cols, _, binaria = variaveis(tarefa)
        assert cols == [c for c in real.columns if c != "outcome"]
        ae = (le_priors(tarefa), binaria)
    novo = resume(avalia_tarefa(real, sint, sinais, bracos=bracos, prior=le_prior(tarefa), ae=ae))
    pasta = RESULTADOS / ("pancreatite" if tarefa == "00_pancreatite" else "painel")
    antigo = pd.read_csv(pasta / f"{tarefa}.csv", dtype={"n": str})
    meta = antigo.iloc[0][["n_real", "eventos", "taxa_real", "taxa_sint", "falt_real", "falt_sint"]]
    novo.insert(0, "tarefa", tarefa)
    for col, val in meta.items():
        novo[col] = val
    tab = pd.concat([antigo[~antigo["braco"].isin(bracos)], novo], ignore_index=True)
    tab.to_csv(pasta / f"{tarefa}.csv", index=False)
    return tab


def carrega_resultados(tarefas=None) -> pd.DataFrame:
    """Le os resultados ja calculados (agregados; nao exige acesso ao MIMIC)."""
    tarefas = tarefas or PAINEL
    arqs = [RESULTADOS / ("pancreatite" if t == "00_pancreatite" else "painel") / f"{t}.csv" for t in tarefas]
    return pd.concat([pd.read_csv(a, dtype={"n": str}) for a in arqs], ignore_index=True)


CONFIRMATORIO = RESULTADOS / "confirmatorio"


def confirma(tarefa: str, geracao: int, bracos: tuple, so_folds: set | None = None) -> pd.DataFrame:
    """Rodada confirmatoria (docs/02_plano_confirmatorio.md): grava as metricas POR DOBRA,
    para os testes pareados. Mesmas dobras e subamostras de sempre (semente 0)."""
    real, sint, sinais = carrega_tarefa(tarefa, geracao)
    ae = None
    if "AE" in bracos:
        from autoelicit_original import le_priors, variaveis
        cols, _, binaria = variaveis(tarefa)
        assert cols == [c for c in real.columns if c != "outcome"]
        ae = (le_priors(tarefa), binaria)
    por_fold = avalia_tarefa(real, sint, sinais, bracos=bracos, prior=le_prior(tarefa), ae=ae, so_folds=so_folds)
    por_fold.insert(0, "geracao", geracao)
    por_fold.insert(0, "tarefa", tarefa)
    por_fold["fonte_real"] = REAL.name  # rastreabilidade: qual extracao (versao do MIMIC) foi usada
    pasta = CONFIRMATORIO / f"g{geracao}"
    pasta.mkdir(parents=True, exist_ok=True)
    sufixo = "" if so_folds is None else f"__folds_{min(so_folds)}-{max(so_folds)}"
    nome = "_".join(bracos) + ("_escada" if AE_ESCADA else "")
    por_fold.to_csv(pasta / f"{tarefa}__{nome}{sufixo}.csv", index=False)
    return por_fold


def avalia_linhas(real: pd.DataFrame, sint: pd.DataFrame, linhas: pd.DataFrame) -> pd.DataFrame:
    """H8: R = XGBoost nas linhas escritas pela LLM; B_R = o mesmo numa subamostra do simulador
    do mesmo tamanho (semente 0). So n = 0; mesmas dobras dos outros bracos."""
    cols = [c for c in real.columns if c != "outcome"]
    r = avalia_tarefa(real, linhas[cols + ["outcome"]], None, bracos=("B",)).assign(braco="R")
    sub = sint[cols + ["outcome"]].sample(len(linhas), random_state=0)
    b = avalia_tarefa(real, sub, None, bracos=("B",)).assign(braco="B_R")
    out = pd.concat([r, b], ignore_index=True)
    out["n_linhas"] = len(linhas)
    return out


MN = {"M20k": "sint.csv", "M50k": "sint_50k.csv", "M100k": "sint_100k.csv"}


def confirma_mn(tarefa: str, geracao: int, so_folds: set | None = None) -> pd.DataFrame:
    """H7b (desvio D7): todos os reais + 20.000, 50.000 ou 100.000 pacientes do simulador."""
    real, sint, _ = carrega_tarefa(tarefa, geracao)
    pasta = pasta_geracao(tarefa, geracao)
    pools = {r: pd.read_csv(pasta / a) for r, a in MN.items()}
    por_fold = avalia_tarefa(real, sint, None, bracos=tuple(MN), pools=pools, so_folds=so_folds)
    por_fold.insert(0, "geracao", geracao)
    por_fold.insert(0, "tarefa", tarefa)
    por_fold["fonte_real"] = REAL.name
    sufixo = "" if so_folds is None else f"__folds_{min(so_folds)}-{max(so_folds)}"
    por_fold.to_csv(CONFIRMATORIO / f"g{geracao}" / f"{tarefa}__MN{sufixo}.csv", index=False)
    return por_fold


GRADE_SINT = (0, 1000, 5000, 20000, 100000)


def confirma_grade(tarefa: str, geracao: int) -> pd.DataFrame:
    """Figura descritiva (grade reais x sinteticos): primeira repeticao da validacao cruzada (5 dobras)."""
    real, sint, _ = carrega_tarefa(tarefa, geracao)
    p100 = pd.read_csv(pasta_geracao(tarefa, geracao) / "sint_100k.csv")
    rng = np.random.default_rng(0)
    grade = {0: sint.iloc[:0], 20000: sint, 100000: p100}
    for ns in (1000, 5000):
        grade[ns] = sint.iloc[np.sort(rng.choice(len(sint), ns, replace=False))]
    grade = {k: grade[k] for k in GRADE_SINT}
    por_fold = avalia_tarefa(real, sint, None, bracos=("G",), grade=grade, so_folds=set(range(5)))
    por_fold.insert(0, "geracao", geracao)
    por_fold.insert(0, "tarefa", tarefa)
    por_fold.to_csv(CONFIRMATORIO / f"g{geracao}" / f"{tarefa}__GRADE.csv", index=False)
    return por_fold


def confirma_linhas(tarefa: str, geracao: int) -> pd.DataFrame:
    real, sint, _ = carrega_tarefa(tarefa, geracao)
    # geracoes pela API (D8) reaproveitam as linhas R ja escritas: g4 <- g2, g5 <- g3
    g_linhas = {4: 2, 5: 3}.get(geracao, geracao)
    linhas = pd.read_csv(GERACAO / "linhas_llm" / "mimic" / f"g{g_linhas}" / f"{tarefa}.csv")
    por_fold = avalia_linhas(real, sint, linhas)
    por_fold.insert(0, "geracao", geracao)
    por_fold.insert(0, "tarefa", tarefa)
    por_fold["fonte_real"] = REAL.name
    por_fold.to_csv(CONFIRMATORIO / f"g{geracao}" / f"{tarefa}__R.csv", index=False)
    return por_fold


if __name__ == "__main__":
    if sys.argv[1] == "grade":
        confirma_grade(sys.argv[2], int(sys.argv[3]))
        print(sys.argv[2], "g" + sys.argv[3], "grade ok")
    elif sys.argv[1] == "mn":
        so = None
        if len(sys.argv) > 4:
            a, b = map(int, sys.argv[4].split("-"))
            so = set(range(a, b + 1))
        confirma_mn(sys.argv[2], int(sys.argv[3]), so)
        print(sys.argv[2], "g" + sys.argv[3], "MN ok")
    elif sys.argv[1] == "linhas":
        confirma_linhas(sys.argv[2], int(sys.argv[3]))
        print(sys.argv[2], "g" + sys.argv[3], "R ok")
    elif sys.argv[1] == "extrai_yaib":
        print(extrai_yaib().to_string())
    elif sys.argv[1] == "extrai":
        print(extrai_coortes().to_string())
    elif sys.argv[1] == "acrescenta":
        acrescenta_bracos(sys.argv[2], tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("P", "C"))
        print(sys.argv[2], "ok")
    elif sys.argv[1] == "confirma":
        so = None
        if len(sys.argv) > 5:  # dobras a-b, para dividir uma tarefa entre processos
            a, b = map(int, sys.argv[5].split("-"))
            so = set(range(a, b + 1))
        confirma(sys.argv[2], int(sys.argv[3]), tuple(sys.argv[4].split(",")), so)
        print(sys.argv[2], "g" + sys.argv[3], sys.argv[4], "ok")
    elif sys.argv[1] == "avalia":
        avalia_e_grava(sys.argv[2])
        print(sys.argv[2], "ok")
