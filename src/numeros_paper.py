"""Todos os numeros do paper unico (docs/07_manuscrito.md), calculados dos resultados.
Analise principal (D9/B6): um simulador por tarefa (primeira geracao pela API: MIMIC g4, Brasil g3)
e uma elicitacao do AutoElicit. Robustez: as outras geracoes.

    python src/numeros_paper.py      # -> resultados/tabelas/paper_*.csv e paper_numeros.json
"""
import json
import os

os.environ.setdefault("MIMIC_IV_DIR", r"D:\Labdaps\05_Dados_e_Modelos\MIMIC_IV\2.2")
os.environ.setdefault("SINT_LLM_REAL_DIR", r"D:\Labdaps\05_Dados_e_Modelos\MIMIC_IV\derivados\sintetico_llm_22")

import numpy as np
import pandas as pd

import confirmatorio as cf
import confirmatorio_brasil as cb
import figuras_brasil as fb
import figuras_confirmatorio as fc

TAB = cf.RAIZ / "resultados" / "tabelas"
G_MIMIC, G_BR = 4, 3
ROB_MIMIC, ROB_BR = (5, 2, 3), (4, 1, 2)
ESCADA = ["0", "25", "50", "100", "200", "400", "800", "1600", "todos"]
NOMES = {**fc.NOMES_EN, **fb.NOMES}


def ci(r):
    return {"dif": round(float(r["dif"]), 4), "li": round(float(r["li"]), 4), "ls": round(float(r["ls"]), 4),
            "a_favor": int(r.get("tarefas_a_favor", 0)), "k": int(r["k"])}


def comparacoes(d, T, Ttodas):
    f = lambda a, b, met="auroc", TT=T: ci(cf.dif_entre_tarefas(d, TT, a, b, met)[0])
    return {
        "so_simulador_vs_50_reais": f(("B", "0"), ("A", "50")),
        "continuado_50_vs_50_reais": f(("T2", "50"), ("A", "50")),
        "continuado_todos_vs_todos_reais": f(("T2", "todos"), ("A", "todos")),
        "continuado_50_vs_copula_50": f(("T2", "50"), ("C", "50")),
        "brier_recalibrado_50_vs_50_reais": f(("T1", "50"), ("A", "50"), "brier"),
        "brier_simulador_vs_autoelicit_0": f(("B", "0"), ("AE", "0"), "brier", Ttodas),
        "auroc_simulador_vs_autoelicit_0": f(("B", "0"), ("AE", "0")),
        "auroc_continuado_vs_autoelicit_50": f(("T2", "50"), ("AE", "50")),
        "auroc_recalibrado_vs_autoelicit_50": f(("T1", "50"), ("AE", "50")),
        "brier_recalibrado_vs_autoelicit_50": f(("T1", "50"), ("AE", "50"), "brier"),
        "auroc_continuado_vs_autoelicit_todos": f(("T2", "todos"), ("AE", "todos")),
        "mistura_1a1_vs_todos_reais": f(("M", "todos"), ("A", "todos")),
        "mistura_1a1_vs_continuado": f(("M", "todos"), ("T2", "todos")),
        "mistura_100k_vs_20k": f(("M100k", "todos"), ("M20k", "todos")),
        "mistura_100k_vs_todos_reais": f(("M100k", "todos"), ("A", "todos")),
        "regras_vs_linhas_mesmo_tamanho": f(("B_R", "0"), ("R", "0")),
        "brier_regras_vs_linhas": f(("B_R", "0"), ("R", "0"), "brier"),
        "simulador_20k_vs_linhas": f(("B", "0"), ("R", "0")),
    }


def medias(d, T):
    m = lambda b, n, met="auroc": float(np.nanmean([cf._serie(d, t, b, n, met).mean() for t in T]))
    return {"so_simulador": m("B", "0"), "escore_sinais": m("S", "0"), "autoelicit_0": m("AE", "0"),
            "reais_50": m("A", "50"), "continuado_50": m("T2", "50"), "recalibrado_50": m("T1", "50"),
            "autoelicit_50": m("AE", "50"), "copula_50": m("C", "50"),
            "reais_todos": m("A", "todos"), "continuado_todos": m("T2", "todos"), "autoelicit_todos": m("AE", "todos"),
            "mistura_1a1": m("M", "todos"), "mistura_20k": m("M20k", "todos"), "mistura_100k": m("M100k", "todos"),
            "linhas_llm": m("R", "0"), "regras_mesmo_tamanho": m("B_R", "0"),
            "brier_so_simulador": m("B", "0", "brier"), "brier_autoelicit_0": m("AE", "0", "brier"),
            "brier_recalibrado_50": m("T1", "50", "brier"), "brier_reais_50": m("A", "50", "brier")}


def tabela_tarefas(d, T, base):
    linhas = []
    for t in T:
        m = lambda b, n: cf._serie(d, t, b, n, "auroc").mean()
        linhas.append({"tarefa": NOMES.get(t, t), "sinais": m("S", "0"), "so_simulador": m("B", "0"),
                       "autoelicit_0": m("AE", "0"), "reais_50": m("A", "50"), "continuado_50": m("T2", "50"),
                       "autoelicit_50": m("AE", "50"), "reais_todos": m("A", "todos"),
                       "continuado_todos": m("T2", "todos"), "autoelicit_todos": m("AE", "todos"),
                       "equivalente_reais": cf.equivalentes(d, t)})
    out = pd.DataFrame(linhas).round(3)
    out.to_csv(TAB / f"paper_tarefas_{base}.csv", index=False)
    return out


def escada(d, T, base):
    linhas = []
    for n in ESCADA:
        tt = [t for t in T if len(cf._serie(d, t, "A" if n != "0" else "B", n, "auroc"))]
        m = lambda b, nn: float(np.nanmean([cf._serie(d, t, b, nn, "auroc").mean() for t in tt])) if tt else np.nan
        linhas.append({"n_reais": n, "tarefas": len(tt),
                       "so_reais": m("A", n) if n != "0" else np.nan,
                       "continuado": m("T2", n) if n != "0" else m("B", "0"),
                       "recalibrado": m("T1", n) if n != "0" else m("B", "0"),
                       "autoelicit": m("AE", n)})
    out = pd.DataFrame(linhas).round(3)
    out.to_csv(TAB / f"paper_escada_{base}.csv", index=False)
    return out


def robustez(testa, gs):
    t = testa(gs)
    return {f"{r.hipotese}_g{r.geracao}": (None if pd.isna(r.passa) else bool(r.passa)) for r in t.itertuples()}


if __name__ == "__main__":
    dm, db = cf.carrega(G_MIMIC), cb.carrega(G_BR)
    out = {
        "mimic": {"geracao": G_MIMIC, "comparacoes": comparacoes(dm, cf.DOENCAS, cf.TODAS), "medias": medias(dm, cf.DOENCAS),
                  "yaib52": medias(dm, ["14_uti_geral_yaib"]), "uti_geral": medias(dm, ["13_uti_geral"])},
        "brasil": {"geracao": G_BR, "comparacoes": comparacoes(db, cb.TAREFAS_BR, cb.TAREFAS_BR),
                   "medias": medias(db, cb.TAREFAS_BR)},
        "robustez_mimic": robustez(cf.testa, ROB_MIMIC),
        "robustez_brasil": robustez(cb.testa, ROB_BR),
    }
    tm = tabela_tarefas(dm, cf.TODAS, "mimic")
    tb = tabela_tarefas(db, cb.TAREFAS_BR, "brasil")
    em, eb = escada(dm, cf.DOENCAS, "mimic"), escada(db, cb.TAREFAS_BR, "brasil")
    (TAB / "paper_numeros.json").write_text(json.dumps(out, indent=1, default=float))
    pd.set_option("display.width", 220)
    print(json.dumps(out, indent=1, default=float))
    print(tm.to_string(index=False)); print(tb.to_string(index=False))
    print(em.to_string(index=False)); print(eb.to_string(index=False))
