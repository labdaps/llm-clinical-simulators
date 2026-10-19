"""AutoElicit nas tarefas brasileiras (docs/04_plano_brasil.md, desvio B2).

Mesmo molde de prompt do MIMIC (`autoelicit_original.textos`) e mesmo cliente de lotes
(`autoelicit_lote.py --brasil`). Os nomes das variaveis vem do `dicionario.md` que a LLM do
simulador recebeu. Como no `datasets.py` dos autores, so entram variaveis numericas e binarias
com a codificacao no nome; cada variavel nominal (raca, regiao, UF, grupo diagnostico, CID,
estado civil) vira indicadoras 0/1, com a primeira categoria como referencia.
"""
from __future__ import annotations

import re

import numpy as np

import autoelicit_original as ao

TAREFAS_BR = ["sivep_covid_obito", "sivep_covid_obito_pediatrico", "sivep_influenza_obito_2024",
              "sinasc_baixo_peso", "sih_obito_idoso_cardiovascular", "sinan_tb_abandono", "sinan_lv_obito"]

OBITO = {"survived": 0, "died": 1}
SARI = "demographics, symptoms and comorbidities recorded on the severe acute respiratory illness notification form at admission"
DESCR = {
    "sivep_covid_obito": dict(
        evento="death in hospital",
        quem="patients of all ages hospitalised in Brazil in 2020 with severe acute respiratory illness and confirmed COVID-19",
        entradas=SARI, alvo=OBITO),
    "sivep_covid_obito_pediatrico": dict(
        evento="death in hospital",
        quem="children and adolescents (0 to 19 years) hospitalised in Brazil in 2020 and 2021 with severe acute respiratory illness and confirmed COVID-19",
        entradas=SARI, alvo=OBITO),
    "sivep_influenza_obito_2024": dict(
        evento="death",
        quem="patients of all ages in Brazil in 2024 with severe acute respiratory illness and confirmed influenza",
        entradas=SARI, alvo=OBITO),
    "sinasc_baixo_peso": dict(
        evento="low birth weight (below 2,500 g)",
        quem="live births to mothers resident in the state of São Paulo, Brazil",
        entradas="maternal characteristics, obstetric history, multiple pregnancy and antenatal care known before delivery",
        alvo={"normal birth weight": 0, "low birth weight": 1}),
    "sih_obito_idoso_cardiovascular": dict(
        evento="death in hospital",
        quem=("patients aged 60 years or older admitted to public (SUS) hospitals in Southeast Brazil with a "
              "principal diagnosis of hypertensive disease, ischaemic heart disease, heart failure or stroke"),
        entradas="age, sex, race, principal diagnosis, type of admission, state and the secondary diagnosis recorded on the admission record",
        alvo=OBITO),
    "sinan_tb_abandono": dict(
        evento="loss to follow-up (treatment abandonment)",
        quem="adults with new, drug-susceptible pulmonary tuberculosis notified in Brazil",
        entradas="demographic, social and clinical information recorded on the notification form at diagnosis",
        alvo={"cured": 0, "lost to follow-up": 1}),
    "sinan_lv_obito": dict(
        evento="death from visceral leishmaniasis",
        quem="confirmed cases of visceral leishmaniasis notified in Brazil",
        entradas="demographics and clinical signs recorded on the notification form at diagnosis",
        alvo={"cured": 0, "died": 1}),
}
NOMINAIS = {"raca", "regiao", "uf", "grupo_dx", "estado_civil", "dx_cid"}
NUMERICAS = {"idade", "idade_mae", "escolaridade", "qtdfilvivo", "qtdfilmort", "qtdgestant", "qtdpartnor",
             "qtdpartces", "consultas_prenatal", "mes_inicio_prenatal"}
# CID do diagnostico principal: os codigos dos quatro grupos do dicionario
CID = [10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 50, 60, 61, 62, 63, 64]


def descricao(tarefa: str) -> dict:
    return ao.textos(**DESCR[tarefa])


def pasta(tarefa: str):
    p = ao.GERACAO / "brasil" / "autoelicit" / tarefa
    p.mkdir(parents=True, exist_ok=True)
    return p


def _dicionario(tarefa: str):
    for linha in (ao.GERACAO / "brasil" / "g1" / tarefa / "dicionario.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| ([a-z0-9_]+) \| (.+?) \| (.+?) \|$", linha)
        if m and m.group(1) not in ("column", "outcome"):
            yield m.groups()


def _limpa(codif: str) -> str:
    """Tira da codificacao o que fala de celula vazia ('empty = ...', 'never empty')."""
    partes = [p.strip() for p in re.split(r"[;,]\s*(?=empty|never empty)", codif)]
    return partes[0].rstrip(";, ")


def variaveis(tarefa: str):
    """(especificacao das colunas do desenho, nomes legiveis, binaria). Especificacao: (coluna,
    None) para numerica/binaria, (coluna, codigo) para a indicadora de uma categoria nominal."""
    espec, nomes, binaria = [], [], []
    for col, sig, codif in _dicionario(tarefa):
        if col in NOMINAIS:
            if col == "dx_cid":
                niveis = [(c, f"ICD-10 I{c}") for c in CID]
                sig = "principal diagnosis code"
            else:
                niveis = [(int(c), r.strip()) for c, r in re.findall(r"(\d+) ([^,;]+)", codif.split("; empty")[0])]
            for c, rot in niveis[1:]:  # primeira categoria = referencia
                espec.append((col, c))
                nomes.append(f"{sig}: {rot} (1 = yes, 0 = no)")
                binaria.append(True)
        else:
            espec.append((col, None))
            nomes.append(f"{sig} ({_limpa(codif)})")
            binaria.append(col not in NUMERICAS)
    return espec, nomes, binaria


def desenho(tarefa: str, colunas: list[str]):
    """Funcao que leva X cru (colunas da coorte) ao desenho do AutoElicit; NaN fica NaN."""
    espec, _, _ = variaveis(tarefa)
    pos = {c: i for i, c in enumerate(colunas)}
    falta = {c for c, _ in espec} - set(pos)
    assert not falta, (tarefa, falta)

    def f(X):
        X = np.asarray(X, float)
        out = np.empty((len(X), len(espec)))
        for j, (c, nivel) in enumerate(espec):
            v = X[:, pos[c]]
            out[:, j] = v if nivel is None else np.where(np.isnan(v), np.nan, (v == nivel).astype(float))
        return out
    return f
