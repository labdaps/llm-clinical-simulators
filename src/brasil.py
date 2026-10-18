"""Pipeline do simulador nas tarefas brasileiras (docs/04_plano_brasil.md).

Mesma avaliacao do MIMIC (`sintllm.avalia_tarefa`), sobre as coortes do benchmark brasileiro
(09_Projetos_Paralelos/Benchmark_Saude_BR). Grava metricas por dobra.

    python src/brasil.py <tarefa> <geracao>    -> resultados/brasil/g<geracao>/<tarefa>.csv
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import sintllm as sl

BENCH = Path(os.environ.get("BENCH_BR", sl.RAIZ / "../Benchmark_Saude_BR")).resolve()
sys.path.insert(0, str(BENCH / "src"))
import tarefas as T  # noqa: E402

N_MAX = 20_000
SAIDA = sl.RESULTADOS / "brasil"


def coorte(tarefa: str) -> pd.DataFrame:
    """Coorte do benchmark reduzida a N_MAX por amostragem estratificada pelo desfecho (semente 0)."""
    c = T.carrega(tarefa).drop(columns=["periodo"])
    if len(c) <= N_MAX:
        return c.reset_index(drop=True)
    rng = np.random.default_rng(0)
    idx = []
    for v in (0, 1):
        g = np.where(c["outcome"].to_numpy() == v)[0]
        idx.append(rng.choice(g, round(N_MAX * len(g) / len(c)), replace=False))
    return c.iloc[np.sort(np.concatenate(idx))].reset_index(drop=True)


def roda(tarefa: str, geracao: int) -> pd.DataFrame:
    real = coorte(tarefa)
    pasta = sl.GERACAO / "brasil" / f"g{geracao}" / tarefa
    sint = pd.read_csv(pasta / "sint.csv")
    cols = [c for c in real.columns if c != "outcome"]
    sinais = pd.Series(json.loads((pasta / "sinais.json").read_text()))[cols].astype(float)
    # A e C nao dependem do simulador: rodam so na geracao 1 (mesmas dobras e subamostras)
    bracos = ("S", "B", "A", "T1", "T2", "C") if geracao == 1 else ("S", "B", "T1", "T2")
    por_fold = sl.avalia_tarefa(real, sint[cols + ["outcome"]], sinais, bracos=bracos)
    por_fold.insert(0, "geracao", geracao)
    por_fold.insert(0, "tarefa", tarefa)
    por_fold["n_coorte"] = len(real)
    (SAIDA / f"g{geracao}").mkdir(parents=True, exist_ok=True)
    por_fold.to_csv(SAIDA / f"g{geracao}" / f"{tarefa}.csv", index=False)
    return por_fold


if __name__ == "__main__":
    roda(sys.argv[1], int(sys.argv[2]))
    print(sys.argv[1], "g" + sys.argv[2], "ok")
