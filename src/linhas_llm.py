"""H8 (desvio D6; B3 no Brasil): a LLM escreve os pacientes diretamente, em vez de escrever o
simulador. Mesmo modelo (`claude-opus-5-5`, API de lotes, parametros padrao, sem ferramentas),
mesmo `dicionario.md` e mesmas regras de so usar o proprio conhecimento. 10 chamadas
independentes de 100 pacientes por tarefa e geracao.

    python src/linhas_llm.py envia            # MIMIC g2/g3 e Brasil g1/g2
    python src/linhas_llm.py coleta <etapa>   # etapa: linhas ou repete
    python src/linhas_llm.py repete           # chamadas que falharam, uma vez
    python src/linhas_llm.py limpa            # -> geracao/linhas_llm/<base>/g<g>/<tarefa>.csv
"""
from __future__ import annotations

import csv
import io
import json
import re
import sys

import numpy as np

import autoelicit_lote as al
import autoelicit_original as ao
from autoelicit_brasil import TAREFAS_BR
from autoelicit_cliente_subagente import TAREFAS

al.BASE = ao.GERACAO / "linhas_llm"
al.LOTES = al.BASE / "lotes.json"
al.MAX_TOKENS = 32000
N_CHAMADAS, N_LINHAS = 10, 100
CONJUNTOS = [("mimic", g, t, ao.GERACAO / f"painel_g{g}" / t) for g in (2, 3) for t in TAREFAS] + \
            [("brasil", g, t, ao.GERACAO / "brasil" / f"g{g}" / t) for g in (1, 2) for t in TAREFAS_BR]

PROMPT = """You are helping with a research study on whether clinical knowledge held by a language model can be turned into synthetic tabular training data.

Below is the specification of a patient cohort.

<specification>
{dicionario}
</specification>

Using ONLY your own knowledge of medicine and epidemiology (and, for Brazilian data, of how these health information systems are filled in), write {n} synthetic patients of this cohort as CSV. Make them a realistic sample of the cohort: realistic distributions, correlations between variables and plausible bounds; the outcome as it would occur given each patient's state, with the outcome rate you expect in this cohort; and missing values (empty cells) where, in practice, the value would not be measured or recorded. This is batch {k} of {total} independent batches; make the patients varied.

Output only the CSV: the header line with the exact column names and order of the specification, then {n} data rows. Use a dot as decimal separator and an empty cell for a missing value. No code, no commentary, no code fences."""


def _cid(base, g, t, k):
    return f"{base}__g{g}__{t}__{k}"


def _colunas(pasta):
    cols = []
    for linha in (pasta / "dicionario.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| ([a-z0-9_]+) \|", linha)
        if m and m.group(1) != "column":
            cols.append(m.group(1))
    assert cols[-1] == "outcome", pasta
    return cols


def _mensagens(pasta, k):
    dic = (pasta / "dicionario.md").read_text(encoding="utf-8").strip()
    return [{"role": "user", "content": PROMPT.format(dicionario=dic, n=N_LINHAS, k=k, total=N_CHAMADAS)}]


def envia():
    al._envia("linhas", {_cid(b, g, t, k): _mensagens(p, k)
                         for b, g, t, p in CONJUNTOS for k in range(1, N_CHAMADAS + 1)})


def _ok(r):
    return r.get("tipo") == "succeeded" and r.get("stop_reason") == "end_turn" and r.get("texto", "").strip()


def repete():
    resp = al._respostas("linhas")
    falhas = {cid: None for cid, r in resp.items() if not _ok(r)}
    pedidos = {}
    for b, g, t, p in CONJUNTOS:
        for k in range(1, N_CHAMADAS + 1):
            cid = _cid(b, g, t, k)
            if cid in falhas or cid not in resp:
                pedidos[cid] = _mensagens(p, k)
    if pedidos:
        al._envia("repete", pedidos)
    else:
        print("nenhuma falha")


def _le(texto, cols):
    """Limpeza fixa do plano: descarta linha com numero errado de campos, valor nao numerico ou
    desfecho fora de 0/1. Devolve (linhas validas, descartadas)."""
    linhas = [l.strip() for l in texto.strip().splitlines() if l.strip() and not l.strip().startswith("```")]
    cab = ",".join(cols)
    ini = next((i + 1 for i, l in enumerate(linhas) if l.replace(" ", "") == cab), 0)
    validas, descartes = [], 0
    for campos in csv.reader(io.StringIO("\n".join(linhas[ini:]))):
        if len(campos) != len(cols):
            descartes += 1
            continue
        try:
            v = [np.nan if c.strip() == "" else float(c) for c in campos]
        except ValueError:
            descartes += 1
            continue
        if v[-1] not in (0.0, 1.0):
            descartes += 1
            continue
        validas.append(v)
    return validas, descartes


def limpa():
    resp = al._respostas("linhas")
    if (al.BASE / "respostas_repete.jsonl").exists():
        resp.update({k: v for k, v in al._respostas("repete").items() if _ok(v)})
    resumo = []
    for b, g, t, p in CONJUNTOS:
        cols = _colunas(p)
        todas, desc, falhas = [], 0, 0
        for k in range(1, N_CHAMADAS + 1):
            r = resp.get(_cid(b, g, t, k), {})
            if not _ok(r):
                falhas += 1
                continue
            v, d = _le(r["texto"], cols)
            todas += v
            desc += d
        X = np.array(todas)
        destino = al.BASE / b / f"g{g}"
        destino.mkdir(parents=True, exist_ok=True)
        with open(destino / f"{t}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for linha in X:
                w.writerow(["" if np.isnan(x) else (int(x) if float(x).is_integer() else x) for x in linha])
        dup = len(X) - len({tuple(np.nan_to_num(l, nan=-9e9)) for l in X})
        resumo.append({"base": b, "geracao": g, "tarefa": t, "linhas": len(X), "descartadas": desc,
                       "chamadas_sem_resposta": falhas, "duplicadas": dup,
                       "taxa_desfecho": float(X[:, -1].mean()) if len(X) else None,
                       "vazios_pct": float(np.isnan(X[:, :-1]).mean() * 100) if len(X) else None})
        print(resumo[-1])
    (al.BASE / "resumo_linhas.json").write_text(json.dumps(resumo, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "coleta":
        al.coleta(sys.argv[2])
    else:
        {"envia": envia, "repete": repete, "limpa": limpa}[cmd]()
