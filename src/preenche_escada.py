"""Preenche a Tabela 4 (escada de pacientes reais) do docs/07_manuscrito.md a partir de
resultados/tabelas/paper_escada_{mimic,brasil}.csv (gerados por numeros_paper.py). Idempotente:
substitui o bloco entre os marcadores."""
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DOC = RAIZ / "docs" / "07_manuscrito.md"
INI, FIM = "<!-- ESCADA -->", "<!-- /ESCADA -->"


def fmt(x):
    return "—" if pd.isna(x) else f"{x:.3f}"


def tabela():
    m = pd.read_csv(RAIZ / "resultados" / "tabelas" / "paper_escada_mimic.csv", dtype={"n_reais": str})
    b = pd.read_csv(RAIZ / "resultados" / "tabelas" / "paper_escada_brasil.csv", dtype={"n_reais": str})
    rot = {"0": "0 (no real patient)", "todos": "all"}
    linhas = ["| Real patients | MIMIC-IV: real only | Simulator + continued training | Simulator + recalibration "
              "| AutoElicit | Brazil: real only | Simulator + continued training | Simulator + recalibration | AutoElicit |",
              "|---|---|---|---|---|---|---|---|---|"]
    for (_, x), (_, y) in zip(m.iterrows(), b.iterrows()):
        n = rot[x["n_reais"]] if x["n_reais"] in rot else f"{int(x['n_reais']):,}"
        km = "" if x["tarefas"] == 10 else f" ({int(x['tarefas'])} cohorts)"
        linhas.append(f"| {n}{km} | {fmt(x['so_reais'])} | {fmt(x['continuado'])} | {fmt(x['recalibrado'])} | "
                      f"{fmt(x['autoelicit'])} | {fmt(y['so_reais'])} | {fmt(y['continuado'])} | {fmt(y['recalibrado'])} | "
                      f"{fmt(y['autoelicit'])} |")
    nota = ("\nAt 0 real patients, both simulator columns show the simulator-only model. MIMIC-IV: ten disease "
            "cohorts (cohorts smaller than a given *n* drop out of that row). Brazil: seven tasks. Per-task values: Supplementary Figures S1 and S2.")
    return "\n".join(linhas) + "\n" + nota


if __name__ == "__main__":
    s = DOC.read_text(encoding="utf-8")
    bloco = f"{INI}\n{tabela()}\n{FIM}"
    if "<<ESCADA>>" in s:
        s = s.replace("<<ESCADA>>", bloco)
    else:
        i, j = s.index(INI), s.index(FIM) + len(FIM)
        s = s[:i] + bloco + s[j:]
    DOC.write_text(s, encoding="utf-8", newline="\n")
    print(tabela())
