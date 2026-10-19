"""Mapa de calor: AUROC por numero de pacientes reais (colunas) e de pacientes do simulador (linhas),
media das 10 coortes por doenca do MIMIC-IV, simulador da primeira geracao pela API (D9).
Figura descritiva: primeira repeticao da validacao cruzada (5 dobras), mesma configuracao de
XGBoost (a do braco B) em todas as celulas.

    python src/figura_grade.py [geracao]
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import confirmatorio as cf

FIG = cf.RAIZ / "resultados" / "figuras"
ORDEM_N = ["0", "25", "50", "100", "200", "400", "800", "1600", "todos"]
ROT_N = ["0", "25", "50", "100", "200", "400", "800", "1,600", "all"]
ROT_S = {0: "0", 1000: "1,000", 5000: "5,000", 20000: "20,000", 100000: "100,000"}


def tabela(g):
    partes = [pd.read_csv(cf.CONF / f"g{g}" / f"{t}__GRADE.csv", dtype={"n": str})
              for t in cf.DOENCAS if (cf.CONF / f"g{g}" / f"{t}__GRADE.csv").exists()]
    d = pd.concat(partes, ignore_index=True)
    # linha "so reais": o braco A do paper (configuracao escolhida por dobra), mesmas 5 dobras;
    # com a configuracao de B, poucos reais nao geram nenhum corte (AUROC 0,5), um artefato
    a = cf.carrega(g)
    a = a[(a["braco"] == "A") & (a["fold"] < 5) & a["tarefa"].isin(d["tarefa"].unique())].assign(n_sint=0)
    d = pd.concat([d[d["n_sint"] > 0], a[["tarefa", "fold", "n", "n_sint", "auroc"]]], ignore_index=True)
    por_tarefa = d.groupby(["tarefa", "n_sint", "n"])["auroc"].mean().reset_index()
    # media so sobre tarefas que tem a celula (os tamanhos altos nao existem nas coortes pequenas)
    media = por_tarefa.groupby(["n_sint", "n"])["auroc"].agg(["mean", "count"]).reset_index()
    return media, por_tarefa["tarefa"].nunique()


def figura(g=4):
    media, k = tabela(g)
    linhas = sorted(media["n_sint"].unique())
    M = np.full((len(linhas), len(ORDEM_N)), np.nan)
    C = np.zeros_like(M, dtype=int)
    for _, r in media.iterrows():
        if r["n"] in ORDEM_N:
            i, j = linhas.index(r["n_sint"]), ORDEM_N.index(r["n"])
            M[i, j], C[i, j] = r["mean"], r["count"]
    ganho = M - M[0:1, :]  # contra so reais (sem sintetico), mesma coluna
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.2))
    for ax, Z, tit, cmap, fmt in ((axs[0], M, "Mean AUROC", "viridis", "{:.3f}"),
                                  (axs[1], ganho, "Gain over the real-only model (same real n)", "RdBu", "{:+.3f}")):
        lim = np.nanmax(np.abs(Z)) if cmap == "RdBu" else None
        im = ax.imshow(Z, cmap=cmap, aspect="auto", origin="lower",
                       vmin=-lim if lim else None, vmax=lim if lim else None)
        for i in range(Z.shape[0]):
            for j in range(Z.shape[1]):
                if np.isfinite(Z[i, j]):
                    txt = fmt.format(Z[i, j]) + ("" if C[i, j] == k else f"\n({C[i, j]})")
                    ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                            color="white" if cmap == "viridis" and Z[i, j] < np.nanmean(Z) else "black")
        ax.set_xticks(range(len(ORDEM_N)), ROT_N)
        ax.set_yticks(range(len(linhas)), [ROT_S.get(x, str(x)) for x in linhas])
        ax.set_xlabel("Real patients in training")
        ax.set_ylabel("Simulated patients added to training")
        ax.set_title(tit, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle(f"MIMIC-IV, {k} disease cohorts, simulator of the first API generation "
                 "(5 folds; cells with simulated patients use the XGBoost configuration of the simulator-only model,\n"
                 "the real-only row is the real-only model tuned per fold; (k) = cohorts with that real n)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "paper_grade_reais_sinteticos.png", dpi=200)
    plt.close(fig)
    return M


if __name__ == "__main__":
    g = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    print(pd.DataFrame(figura(g)).round(3).to_string())
