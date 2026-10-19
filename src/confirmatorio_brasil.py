"""Testes do plano brasileiro (docs/04_plano_brasil.md): as mesmas funcoes do MIMIC
(`confirmatorio.py`), sobre resultados/brasil e as 7 tarefas brasileiras."""
from __future__ import annotations

import pandas as pd

import confirmatorio as cf

TAREFAS_BR = ["sivep_covid_obito", "sivep_covid_obito_pediatrico", "sivep_influenza_obito_2024",
              "sinasc_baixo_peso", "sih_obito_idoso_cardiovascular", "sinan_tb_abandono", "sinan_lv_obito"]
CONF_BR = cf.RAIZ / "resultados" / "brasil"
HIPOTESES_BR = [h[:4] + (TAREFAS_BR, h[5]) for h in cf.HIPOTESES]  # H6-H8: desvios B2 e B3


def carrega(geracao: int) -> pd.DataFrame:
    antigo = cf.CONF
    cf.CONF = CONF_BR
    try:
        return cf.carrega(geracao)
    finally:
        cf.CONF = antigo


def testa(geracoes=(1, 2)) -> pd.DataFrame:
    linhas = []
    for g in geracoes:
        d = carrega(g)
        for rot, a, b, met, tarefas, regra in HIPOTESES_BR:
            r, _ = cf.dif_entre_tarefas(d, tarefas, a, b, met)
            ok = bool(regra(r)) if r.get("k") else None
            linhas.append({"hipotese": rot, "geracao": g, "metrica": met,
                           "comparacao": f"{a[0]}({a[1]}) - {b[0]}({b[1]})", **r, "passa": ok})
    t = pd.DataFrame(linhas)
    v = t.groupby("hipotese")["passa"].agg(
        lambda s: "sem dado" if s.isna().any() else
        ("confirmada" if s.all() else "parcial" if s.any() else "nao confirmada"))
    t["veredito"] = t["hipotese"].map(v)
    return t


def tabela(geracao: int) -> pd.DataFrame:
    d = carrega(geracao)
    linhas = []
    for t in TAREFAS_BR:
        if not (d["tarefa"] == t).any():
            continue
        m = lambda b, n, met="auroc": cf._serie(d, t, b, n, met).mean()
        linhas.append({"tarefa": t, "S": m("S", "0"), "B": m("B", "0"), "A_50": m("A", "50"),
                       "T2_50": m("T2", "50"), "C_50": m("C", "50"), "A_todos": m("A", "todos"),
                       "T2_todos": m("T2", "todos"), "equivalentes": cf.equivalentes(d, t)})
    return pd.DataFrame(linhas)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    for g in (1, 2):
        print(f"== geracao {g}")
        print(tabela(g).round(3).to_string(index=False))
    print(testa().round(4).to_string(index=False))
