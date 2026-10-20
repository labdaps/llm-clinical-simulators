"""Mapas de calor da grade: pacientes reais no eixo y, pacientes do simulador somados no eixo x,
simulador principal (primeira geracao pela API, D9/B6). Figura descritiva: primeira repeticao da
validacao cruzada (5 dobras). Celulas com sintetico usam a configuracao de XGBoost do modelo
so-simulador; a coluna "0 sinteticos" e o modelo so de reais do paper (ajustado por dobra).
"all" mostra o n real do fold de treino (80% da coorte).

    python src/figura_grade.py              # MIMIC (g4) e Brasil (g3): media e por tarefa, AUROC e ganho
"""
import os

os.environ.setdefault("MIMIC_IV_DIR", r"D:\Labdaps\05_Dados_e_Modelos\MIMIC_IV\2.2")
os.environ.setdefault("SINT_LLM_REAL_DIR", r"D:\Labdaps\05_Dados_e_Modelos\MIMIC_IV\derivados\sintetico_llm_22")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import confirmatorio as cf
import confirmatorio_brasil as cb
import figuras_brasil as fb
import figuras_confirmatorio as fc

NOMES = {**fc.NOMES_EN, **fb.NOMES}
FIG = cf.RAIZ / "resultados" / "figuras"
ORDEM_N = ["0", "25", "50", "100", "200", "400", "800", "1600", "todos"]
ROT_N = ["0", "25", "50", "100", "200", "400", "800", "1,600", "all"]
ROT_S = {0: "0", 1000: "1,000", 5000: "5,000", 20000: "20,000", 100000: "100,000"}
BASES = {
    "mimic": dict(g=4, pasta=cf.CONF, carrega=cf.carrega, rotulo="MIMIC-IV",
                  grupos={"doencas": cf.DOENCAS, "uti": ["11_readm30", "12_los7", "13_uti_geral", "14_uti_geral_yaib"]}),
    "brasil": dict(g=3, pasta=cb.CONF_BR, carrega=cb.carrega, rotulo="Brazil",
                   grupos={"tarefas": cb.TAREFAS_BR}),
}
_N = {}


def n_treino(base, t):
    """Pacientes reais no fold de treino quando se usa "todos" (80% da coorte)."""
    if (base, t) not in _N:
        if base == "mimic":
            import sintllm
            n = len(sintllm.carrega_tarefa(t, 4)[0])
        else:
            import brasil
            n = len(brasil.coorte(t))
        _N[(base, t)] = int(round(n * 0.8))
    return _N[(base, t)]


def rotulo_todos(base, tarefas):
    ns = [n_treino(base, t) for t in tarefas]
    return f"all\n(n={ns[0]:,})" if len(ns) == 1 else f"all\n(n={min(ns):,}–{max(ns):,})"


def dados(base, tarefas):
    b = BASES[base]
    arqs = [b["pasta"] / f"g{b['g']}" / f"{t}__GRADE.csv" for t in tarefas]
    partes = [pd.read_csv(a, dtype={"n": str}) for a in arqs if a.exists()]
    if not partes:
        return None
    d = pd.concat(partes, ignore_index=True)
    a = b["carrega"](b["g"])
    a = a[(a["braco"] == "A") & (a["fold"] < 5) & a["tarefa"].isin(d["tarefa"].unique())].assign(n_sint=0)
    d = pd.concat([d[d["n_sint"] > 0], a[["tarefa", "fold", "n", "n_sint", "auroc"]]], ignore_index=True)
    return d.groupby(["tarefa", "n_sint", "n"])["auroc"].mean().reset_index()


def matriz(por_tarefa):
    """(reais x sinteticos): linhas = ORDEM_N, colunas = numeros de sinteticos."""
    media = por_tarefa.groupby(["n_sint", "n"])["auroc"].agg(["mean", "count"]).reset_index()
    sint = sorted(media["n_sint"].unique())
    M = np.full((len(ORDEM_N), len(sint)), np.nan)
    C = np.zeros_like(M, dtype=int)
    for _, r in media.iterrows():
        if r["n"] in ORDEM_N:
            i, j = ORDEM_N.index(r["n"]), sint.index(r["n_sint"])
            M[i, j], C[i, j] = r["mean"], r["count"]
    return M, C, sint


def painel(ax, Z, C, k, sint, tit, ganho, rot_linhas, fs=7.5):
    lim = max(np.nanmax(np.abs(Z)), 1e-3) if ganho else None
    im = ax.imshow(Z, cmap="RdBu" if ganho else "viridis", aspect="auto", origin="lower",
                   vmin=-lim if ganho else None, vmax=lim if ganho else None)
    meio = np.nanmean(Z)
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if np.isfinite(Z[i, j]):
                txt = ("{:+.3f}" if ganho else "{:.3f}").format(Z[i, j]) + ("" if C[i, j] == k else f" ({C[i, j]})")
                ax.text(j, i, txt, ha="center", va="center", fontsize=fs,
                        color="black" if ganho or Z[i, j] >= meio else "white")
    ax.set_yticks(range(len(rot_linhas)), rot_linhas, fontsize=fs)
    ax.set_xticks(range(len(sint)), [ROT_S.get(x, str(x)) for x in sint], fontsize=fs)
    ax.set_title(tit, fontsize=9)
    return im


def media(base, grupo):
    b = BASES[base]
    pt = dados(base, b["grupos"][grupo])
    if pt is None:
        return
    feitas = list(pt["tarefa"].unique())
    k = len(feitas)
    M, C, sint = matriz(pt)
    M, C = M[:-1], C[:-1]  # sem "todos": o n e diferente em cada tarefa, nao e um degrau comum
    rot = ROT_N[:-1]
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.8))
    for ax, Z, tit, ganho in ((axs[0], M, "Mean AUROC", False),
                              (axs[1], M - M[:, 0:1], "Gain over the real-only model (same real n)", True)):
        im = painel(ax, Z, C, k, sint, tit, ganho, rot)
        ax.set_ylabel("Real patients in training")
        ax.set_xlabel("Simulated patients added to training")
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle(f"{b['rotulo']}, {k} tasks, main simulator (5 folds). Cells with simulated patients use the configuration "
                 "of the simulator-only model;\nthe 0 column is the real-only model tuned per fold; (k) = tasks with that real n; "
                 "'all' omitted (a different n in each task)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / f"grade_{base}_{grupo}_media.png", dpi=200)
    plt.close(fig)


def por_tarefa(base, grupo, ganho):
    b = BASES[base]
    pt = dados(base, b["grupos"][grupo])
    if pt is None:
        return
    feitas = [t for t in b["grupos"][grupo] if (pt["tarefa"] == t).any()]
    ncol = min(4, len(feitas))
    nlin = int(np.ceil(len(feitas) / ncol))
    fig, axs = plt.subplots(nlin, ncol, figsize=(4.4 * ncol, 4.6 * nlin), squeeze=False)
    for ax, t in zip(axs.ravel(), feitas):
        M, C, sint = matriz(pt[pt["tarefa"] == t])
        Z = M - M[:, 0:1] if ganho else M
        im = painel(ax, Z, C, 1, sint, NOMES.get(t, t), ganho, ROT_N[:-1] + [rotulo_todos(base, [t])], fs=6.5)
        fig.colorbar(im, ax=ax, shrink=0.8).ax.tick_params(labelsize=6)
    for ax in axs.ravel()[len(feitas):]:
        ax.axis("off")
    fig.supylabel("Real patients in training")
    fig.supxlabel("Simulated patients added to training")
    fig.suptitle(f"{b['rotulo']}: " + ("AUROC gain over the real-only model (same real n)" if ganho else "AUROC")
                 + ", per task (main simulator, 5 folds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / f"grade_{base}_{grupo}_por_tarefa{'_ganho' if ganho else '_auc'}.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    for base, b in BASES.items():
        for grupo in b["grupos"]:
            media(base, grupo)
            por_tarefa(base, grupo, ganho=False)
            por_tarefa(base, grupo, ganho=True)
    print("ok")
