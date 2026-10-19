"""Testes do plano confirmatorio (docs/02_plano_confirmatorio.md) sobre as metricas por dobra.

Le resultados/confirmatorio/g<geracao>/*.csv (gravados por `sintllm.py confirma`). Os bracos
que nao dependem da geracao do simulador (A, C, P, AE) sao rodados uma vez, na geracao 1, e
reaproveitados nas geracoes 2 e 3: as dobras e subamostras sao as mesmas.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
CONF = RAIZ / "resultados" / "confirmatorio"
DOENCAS = ["01_sepse", "02_iam", "03_ic", "04_pneumonia", "05_hda", "06_tep", "07_cirrose",
           "08_avci", "09_hic", "10_tce"]
TODAS = DOENCAS + ["11_readm30", "12_los7", "13_uti_geral", "14_uti_geral_yaib"]
INDEPENDENTES = {"A", "C", "P", "AE"}  # nao dependem da geracao do simulador
RAZAO_TESTE_TREINO = 1 / 4             # validacao cruzada 5 vezes
K_DOBRAS = 25


def carrega(geracao: int) -> pd.DataFrame:
    """Metricas por dobra de uma geracao, com os bracos independentes vindos da geracao 1."""
    partes = [pd.read_csv(a, dtype={"n": str}) for a in sorted((CONF / f"g{geracao}").glob("*.csv"))]
    d = pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()
    if geracao != 1 and (CONF / "g1").exists():
        g1 = carrega(1)
        g1 = g1[g1["braco"].isin(INDEPENDENTES)].assign(geracao=geracao)
        d = pd.concat([d[~d["braco"].isin(INDEPENDENTES)] if len(d) else d, g1], ignore_index=True)
    return d.drop_duplicates(["tarefa", "braco", "n", "fold"], keep="last")


def _serie(d, tarefa, braco, n, metrica):
    s = d[(d["tarefa"] == tarefa) & (d["braco"] == braco) & (d["n"] == n)].set_index("fold")[metrica]
    return s.sort_index()


def dif_tarefa(d, tarefa, a, b, metrica="auroc") -> dict | None:
    """Diferenca pareada (a - b) por dobra; IC 95% com a variancia corrigida de Nadeau e Bengio."""
    x, y = _serie(d, tarefa, *a, metrica), _serie(d, tarefa, *b, metrica)
    comum = x.index.intersection(y.index)
    if len(comum) < 2:
        return None
    dif = (x[comum] - y[comum]).to_numpy()
    j = len(dif)
    var = dif.var(ddof=1) * (1 / j + RAZAO_TESTE_TREINO)
    meia = stats.t.ppf(0.975, j - 1) * np.sqrt(var)
    return {"tarefa": tarefa, "dif": dif.mean(), "li": dif.mean() - meia, "ls": dif.mean() + meia, "dobras": j}


def dif_entre_tarefas(d, tarefas, a, b, metrica="auroc") -> tuple[dict, pd.DataFrame]:
    """Media das diferencas das tarefas; IC 95% pela t com k - 1 graus de liberdade."""
    por = pd.DataFrame([r for t in tarefas if (r := dif_tarefa(d, t, a, b, metrica))])
    if por.empty:
        return {"k": 0}, por
    k = len(por)
    m = por["dif"].mean()
    meia = stats.t.ppf(0.975, k - 1) * por["dif"].std(ddof=1) / np.sqrt(k) if k > 1 else np.nan
    return {"k": k, "dif": m, "li": m - meia, "ls": m + meia,
            "tarefas_a_favor": int((por["dif"] > 0).sum())}, por


# hipotese: (rotulo, braco_a, braco_b, metrica, tarefas, regra(resumo) -> bool)
HIPOTESES = [
    ("H1", ("B", "0"), ("A", "50"), "auroc", DOENCAS, lambda r: r["li"] > 0),
    ("H2", ("T2", "50"), ("A", "50"), "auroc", DOENCAS, lambda r: r["li"] > 0),
    ("H3", ("T2", "todos"), ("A", "todos"), "auroc", DOENCAS, lambda r: r["li"] > -0.01),
    ("H4", ("T2", "50"), ("C", "50"), "auroc", DOENCAS, lambda r: r["li"] > 0),
    ("H5", ("T1", "50"), ("A", "50"), "brier", DOENCAS, lambda r: r["ls"] < 0.005),
    ("H6", ("B", "0"), ("AE", "0"), "brier", TODAS, lambda r: r["ls"] < 0),
    # acrescentadas depois de H1-H5 (desvio D6)
    ("H7", ("M", "todos"), ("A", "todos"), "auroc", DOENCAS, lambda r: r["li"] > 0),
    ("H7b", ("M100k", "todos"), ("M20k", "todos"), "auroc", DOENCAS, lambda r: r["li"] > 0),  # desvio D7
    ("H8", ("B_R", "0"), ("R", "0"), "auroc", DOENCAS, lambda r: r["li"] > 0),
]


def testa(geracoes=(2, 3)) -> pd.DataFrame:
    """Uma linha por hipotese e geracao, com o veredito do plano."""
    linhas = []
    for g in geracoes:
        d = carrega(g)
        for rot, a, b, met, tarefas, regra in HIPOTESES:
            r, _ = dif_entre_tarefas(d, tarefas, a, b, met)
            ok = bool(regra(r)) if r.get("k") else None
            linhas.append({"hipotese": rot, "geracao": g, "metrica": met,
                           "comparacao": f"{a[0]}({a[1]}) - {b[0]}({b[1]})", **r, "passa": ok})
    t = pd.DataFrame(linhas)
    conf = [g for g in geracoes if g != 1]
    if conf:
        v = t[t["geracao"].isin(conf)].groupby("hipotese")["passa"].agg(
            lambda s: "sem dado" if s.isna().any() else
            ("confirmada" if s.all() else "parcial" if s.any() else "nao confirmada"))
        t["veredito"] = t["hipotese"].map(v)
    return t


def equivalentes(d, tarefa) -> str:
    """Menor n em que a media de A alcanca a de B (pacientes reais equivalentes)."""
    b = _serie(d, tarefa, "B", "0", "auroc").mean()
    for n in ["25", "50", "100", "200", "400", "800", "1600", "todos"]:
        a = _serie(d, tarefa, "A", n, "auroc")
        if len(a) and a.mean() >= b:
            return n
    return "não alcança"


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(testa((1, 2, 3)).round(4).to_string())
