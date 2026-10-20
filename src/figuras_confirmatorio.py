"""Figuras e tabelas do paper a partir de resultados/confirmatorio (so agregados).

    python src/figuras_confirmatorio.py   ->  resultados/figuras/paper_*.png e resultados/tabelas/*.csv
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import confirmatorio as cf

FIG = cf.RAIZ / "resultados" / "figuras"
TAB = cf.RAIZ / "resultados" / "tabelas"
NOMES_EN = {
    "01_sepse": "Sepsis", "02_iam": "Acute MI", "03_ic": "Heart failure", "04_pneumonia": "Pneumonia",
    "05_hda": "GI haemorrhage", "06_tep": "Pulmonary embolism", "07_cirrose": "Cirrhosis",
    "08_avci": "Ischaemic stroke", "09_hic": "Intracerebral haemorrhage", "10_tce": "Traumatic brain injury",
    "11_readm30": "Control: 30-day readmission", "12_los7": "Control: ICU stay > 7 days",
    "13_uti_geral": "General ICU (YAIB task)", "14_uti_geral_yaib": "General ICU, YAIB variables",
}
ORDEM_N = ["25", "50", "100", "200", "400", "800", "1600", "todos"]
COR = {"A": "#2a78d6", "T2": "#eb6834", "B": "#1baf7a", "S": "#8a8984", "C": "#9b59b6", "AE": "#c0392b", "T1": "#16a085"}
ROTULO = {"A": "Real only", "T2": "Simulator + continued training", "B": "Simulator only (no real patient)",
          "S": "Sign score", "C": "Real + copula", "AE": "AutoElicit", "T1": "Simulator + recalibration"}


def geracoes_disponiveis():
    return [g for g in (1, 2, 3) if (cf.CONF / f"g{g}").exists() and any((cf.CONF / f"g{g}").glob("*.csv"))]


def tabela_principal(g: int) -> pd.DataFrame:
    """AUROC medio por tarefa e braco em pontos-chave, mais pacientes equivalentes."""
    d = cf.carrega(g)
    linhas = []
    for t in cf.TODAS:
        if not (d["tarefa"] == t).any():
            continue
        m = lambda b, n, met="auroc": cf._serie(d, t, b, n, met).mean()
        linhas.append({"task": NOMES_EN[t], "S": m("S", "0"), "B": m("B", "0"), "AE_0": m("AE", "0"),
                       "A_50": m("A", "50"), "T2_50": m("T2", "50"), "C_50": m("C", "50"), "AE_50": m("AE", "50"),
                       "A_all": m("A", "todos"), "T2_all": m("T2", "todos"),
                       "real_equivalent_n": cf.equivalentes(d, t)})
    return pd.DataFrame(linhas)


def floresta(g: int, ax, a, b, metrica, titulo, tarefas=cf.DOENCAS):
    d = cf.carrega(g)
    r, por = cf.dif_entre_tarefas(d, tarefas, a, b, metrica)
    if por.empty:
        return
    y = np.arange(len(por))[::-1]
    ax.errorbar(por["dif"], y, xerr=[por["dif"] - por["li"], por["ls"] - por["dif"]], fmt="o", ms=4,
                color="#333", ecolor="#999", capsize=2)
    ax.errorbar([r["dif"]], [-1.5], xerr=[[r["dif"] - r["li"]], [r["ls"] - r["dif"]]], fmt="D", ms=6,
                color="#c0392b", ecolor="#c0392b", capsize=3)
    ax.axvline(0, color="#555", lw=0.8)
    ax.set_yticks(list(y) + [-1.5])
    ax.set_yticklabels([NOMES_EN[t] for t in por["tarefa"]] + ["Mean (95% CI)"], fontsize=8)
    ax.set_title(titulo, fontsize=9)
    ax.grid(axis="x", alpha=0.3)


def fig_hipoteses(g: int):
    fig, axs = plt.subplots(3, 3, figsize=(16, 13))
    for ax, (rot, a, b, met, tarefas, _) in zip(axs.ravel(), cf.HIPOTESES):
        floresta(g, ax, a, b, met, f"{rot}: {met.upper()} {a[0]}({a[1]}) − {b[0]}({b[1]})", tarefas)
    fig.suptitle(f"Hypotheses H1–H6 (pre-specified) and H7, H7b, H8 (added), generation {g} "
                 "(paired differences, Nadeau–Bengio 95% CI)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / f"paper_hipoteses_g{g}.png", dpi=200)
    plt.close(fig)


def fig_curvas(gs, arquivo="paper_curvas.png"):
    d = {g: cf.carrega(g) for g in gs}
    tarefas = [t for t in cf.TODAS if (d[gs[0]]["tarefa"] == t).any()]
    ncol = 4
    fig, axs = plt.subplots(int(np.ceil(len(tarefas) / ncol)), ncol, figsize=(16, 3.2 * np.ceil(len(tarefas) / ncol)),
                            squeeze=False)
    for ax, t in zip(axs.ravel(), tarefas):
        n_todos = len(cf._serie(d[gs[0]], t, "A", "todos", "auroc"))
        for b in ("A", "T2", "AE"):
            for g in gs if b == "T2" else gs[:1]:
                xs, ys = [], []
                for n in ORDEM_N:
                    s = cf._serie(d[g], t, b, n, "auroc")
                    if len(s):
                        xs.append(ORDEM_N.index(n)); ys.append(s.mean())
                if len(xs) < 2:
                    continue
                ax.plot(xs, ys, "-o", ms=2.5, color=COR[b], alpha=1 if g == gs[0] or b == "A" else 0.55,
                        label=ROTULO.get(b, "AutoElicit (prior updated with n real)") if g == gs[0] else None)
        for g in gs:
            s = cf._serie(d[g], t, "B", "0", "auroc")
            if len(s):
                ax.axhline(s.mean(), color=COR["B"], lw=1, ls="--", alpha=0.8, label=ROTULO["B"] if g == gs[0] else None)
        s = cf._serie(d[gs[0]], t, "AE", "0", "auroc")
        if len(s):
            ax.axhline(s.mean(), color=COR["AE"], lw=1, ls=":", label="AutoElicit, no real patient")
        ax.set_xticks(range(len(ORDEM_N)))
        ax.set_xticklabels(ORDEM_N[:-1] + ["all"], fontsize=7)
        ax.set_title(NOMES_EN[t], fontsize=9)
        ax.grid(alpha=0.3)
    for ax in axs.ravel()[len(tarefas):]:
        ax.axis("off")
    axs[0, 0].legend(fontsize=7, loc="lower right")
    fig.supxlabel("Real patients in training (n)")
    fig.supylabel("AUROC on real patients")
    fig.tight_layout()
    fig.savefig(FIG / arquivo, dpi=200)
    plt.close(fig)


def fig_geracoes(gs):
    """AUROC do so-sintetico por tarefa e geracao: estabilidade entre execucoes da LLM."""
    linhas = []
    for g in gs:
        d = cf.carrega(g)
        for t in cf.TODAS:
            s = cf._serie(d, t, "B", "0", "auroc")
            if len(s):
                linhas.append({"tarefa": t, "geracao": g, "auroc": s.mean()})
    df = pd.DataFrame(linhas)
    if df.empty:
        return df
    fig, ax = plt.subplots(figsize=(8, 5))
    piv = df.pivot(index="tarefa", columns="geracao", values="auroc").reindex([t for t in cf.TODAS if t in set(df["tarefa"])])
    y = np.arange(len(piv))[::-1]
    for g, mk in zip(piv.columns, ["o", "s", "^"]):
        ax.scatter(piv[g], y, marker=mk, label=f"generation {g}" + (" (exploratory)" if g == 1 else ""), s=28)
    ax.set_yticks(y)
    ax.set_yticklabels([NOMES_EN[t] for t in piv.index], fontsize=8)
    ax.set_xlabel("AUROC of the simulator-only model on real patients")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "paper_geracoes.png", dpi=200)
    plt.close(fig)
    return piv


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    gs = geracoes_disponiveis()
    print("geracoes:", gs)
    cf.testa(gs).round(4).to_csv(TAB / "hipoteses.csv", index=False)
    for g in gs:
        tabela_principal(g).round(3).to_csv(TAB / f"principal_g{g}.csv", index=False)
        fig_hipoteses(g)
    fig_curvas(gs)
    piv = fig_geracoes(gs)
    if len(piv):
        piv.round(3).to_csv(TAB / "auroc_sintetico_por_geracao.csv")
    print("ok")
