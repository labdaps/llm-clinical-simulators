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


def roda_ae(tarefa: str, so_folds: set | None = None) -> pd.DataFrame:
    """Braco AutoElicit (desvio B2), n = 0, 50 e todos; nao depende do simulador, entao fica na
    geracao 1. `so_folds` divide a tarefa entre processos (mesmas dobras e subamostras)."""
    import autoelicit_brasil as ab
    real = coorte(tarefa)
    cols = [c for c in real.columns if c != "outcome"]
    _, _, binaria = ab.variaveis(tarefa)
    priors = np.load(ab.pasta(tarefa) / "priors.npy")
    sint = pd.read_csv(sl.GERACAO / "brasil" / "g1" / tarefa / "sint.csv")  # nao usado pelo braco AE
    por_fold = sl.avalia_tarefa(real, sint[cols + ["outcome"]], None, bracos=("AE",),
                                ae=(priors, binaria, ab.desenho(tarefa, cols)), so_folds=so_folds)
    por_fold.insert(0, "geracao", 1)
    por_fold.insert(0, "tarefa", tarefa)
    por_fold["n_coorte"] = len(real)
    sufixo = "" if so_folds is None else f"__folds_{min(so_folds)}-{max(so_folds)}"
    (SAIDA / "g1").mkdir(parents=True, exist_ok=True)
    por_fold.to_csv(SAIDA / "g1" / f"{tarefa}__AE{'_escada' if sl.AE_ESCADA else ''}{sufixo}.csv", index=False)
    return por_fold


def roda_mr(tarefa: str, geracao: int, braco: str) -> pd.DataFrame:
    """H7 (braco M) ou H8 (bracos R e B_R), desvio B3."""
    real = coorte(tarefa)
    cols = [c for c in real.columns if c != "outcome"]
    sint = pd.read_csv(sl.GERACAO / "brasil" / f"g{geracao}" / tarefa / "sint.csv")[cols + ["outcome"]]
    if braco == "M":
        por_fold = sl.avalia_tarefa(real, sint, None, bracos=("M",))
    else:
        g_linhas = {3: 1, 4: 2}.get(geracao, geracao)  # geracoes pela API (B5) reaproveitam as linhas R
        linhas = pd.read_csv(sl.GERACAO / "linhas_llm" / "brasil" / f"g{g_linhas}" / f"{tarefa}.csv")
        por_fold = sl.avalia_linhas(real, sint, linhas)
    por_fold.insert(0, "geracao", geracao)
    por_fold.insert(0, "tarefa", tarefa)
    por_fold["n_coorte"] = len(real)
    por_fold.to_csv(SAIDA / f"g{geracao}" / f"{tarefa}__{braco}.csv", index=False)
    return por_fold


def roda_mn(tarefa: str, geracao: int, so_folds: set | None = None) -> pd.DataFrame:
    """H7b (desvio B4): todos os registros reais + 20.000, 50.000 ou 100.000 do simulador."""
    real = coorte(tarefa)
    cols = [c for c in real.columns if c != "outcome"]
    pasta = sl.GERACAO / "brasil" / f"g{geracao}" / tarefa
    pools = {r: pd.read_csv(pasta / a)[cols + ["outcome"]] for r, a in sl.MN.items()}
    por_fold = sl.avalia_tarefa(real, pools["M20k"], None, bracos=tuple(sl.MN), pools=pools, so_folds=so_folds)
    por_fold.insert(0, "geracao", geracao)
    por_fold.insert(0, "tarefa", tarefa)
    por_fold["n_coorte"] = len(real)
    sufixo = "" if so_folds is None else f"__folds_{min(so_folds)}-{max(so_folds)}"
    por_fold.to_csv(SAIDA / f"g{geracao}" / f"{tarefa}__MN{sufixo}.csv", index=False)
    return por_fold


def roda_grade(tarefa: str, geracao: int) -> pd.DataFrame:
    """Figura descritiva (grade reais x sinteticos), como sintllm.confirma_grade: 5 dobras."""
    real = coorte(tarefa)
    cols = [c for c in real.columns if c != "outcome"]
    pasta = sl.GERACAO / "brasil" / f"g{geracao}" / tarefa
    sint = pd.read_csv(pasta / "sint.csv")[cols + ["outcome"]]
    p100 = pd.read_csv(pasta / "sint_100k.csv")[cols + ["outcome"]]
    rng = np.random.default_rng(0)
    grade = {0: sint.iloc[:0], 20000: sint, 100000: p100}
    for ns in (1000, 5000):
        grade[ns] = sint.iloc[np.sort(rng.choice(len(sint), ns, replace=False))]
    grade = {k: grade[k] for k in sl.GRADE_SINT}
    por_fold = sl.avalia_tarefa(real, sint, None, bracos=("G",), grade=grade, so_folds=set(range(5)))
    por_fold.insert(0, "geracao", geracao)
    por_fold.insert(0, "tarefa", tarefa)
    por_fold.to_csv(SAIDA / f"g{geracao}" / f"{tarefa}__GRADE.csv", index=False)
    return por_fold


if __name__ == "__main__":
    if sys.argv[2] == "GRADE":
        roda_grade(sys.argv[1], int(sys.argv[3]))
        print(sys.argv[1], "GRADE ok")
    elif sys.argv[2] == "MN":
        so = None
        if len(sys.argv) > 4:
            a_, b_ = map(int, sys.argv[4].split("-"))
            so = set(range(a_, b_ + 1))
        roda_mn(sys.argv[1], int(sys.argv[3]), so)
        print(sys.argv[1], "MN g" + sys.argv[3], "ok")
    elif sys.argv[2] in ("M", "R"):
        roda_mr(sys.argv[1], int(sys.argv[3]), sys.argv[2])
        print(sys.argv[1], sys.argv[2], "g" + sys.argv[3], "ok")
    elif sys.argv[2] == "AE":
        so = None
        if len(sys.argv) > 3:
            a, b = map(int, sys.argv[3].split("-"))
            so = set(range(a, b + 1))
        roda_ae(sys.argv[1], so)
        print(sys.argv[1], "AE ok")
    else:
        roda(sys.argv[1], int(sys.argv[2]))
        print(sys.argv[1], "g" + sys.argv[2], "ok")
