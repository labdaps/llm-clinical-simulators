"""Figuras e tabelas do paper brasileiro (so agregados).

    python src/figuras_brasil.py  -> resultados/figuras/brasil_*.png e resultados/tabelas/brasil_*.csv
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import confirmatorio as cf
import confirmatorio_brasil as cb
import figuras_confirmatorio as fc

NOMES = {"sivep_covid_obito": "COVID-19 death, adults (SIVEP)", "sivep_covid_obito_pediatrico": "COVID-19 death, under 20 (SIVEP)",
         "sivep_influenza_obito_2024": "Influenza death 2024 (SIVEP)", "sinasc_baixo_peso": "Low birth weight (SINASC)",
         "sih_obito_idoso_cardiovascular": "Death, 60+ cardiovascular (SIH)", "sinan_tb_abandono": "TB loss to follow-up (SINAN)",
         "sinan_lv_obito": "Visceral leishmaniasis death (SINAN)"}


def curvas():
    d = {g: cb.carrega(g) for g in (1, 2)}
    tarefas = [t for t in cb.TAREFAS_BR if (d[1]["tarefa"] == t).any()]
    fig, axs = plt.subplots(2, 4, figsize=(17, 7.5), squeeze=False)
    for ax, t in zip(axs.ravel(), tarefas):
        for b, gs in (("A", (1,)), ("T2", (1, 2))):
            for g in gs:
                xs, ys = [], []
                for i, n in enumerate(fc.ORDEM_N):
                    s = cf._serie(d[g], t, b, n, "auroc")
                    if len(s):
                        xs.append(i); ys.append(s.mean())
                ax.plot(xs, ys, "-o", ms=2.5, color=fc.COR[b], alpha=1 if g == 1 else 0.55,
                        label=fc.ROTULO[b] + ("" if b == "A" else f", generation {g}"))
        for g, ls in ((1, "--"), (2, ":")):
            s = cf._serie(d[g], t, "B", "0", "auroc")
            if len(s):
                ax.axhline(s.mean(), color=fc.COR["B"], ls=ls, lw=1.1, label=f"Simulator only, generation {g}")
        ax.set_xticks(range(len(fc.ORDEM_N))); ax.set_xticklabels(fc.ORDEM_N[:-1] + ["all"], fontsize=7)
        ax.set_title(NOMES[t], fontsize=9); ax.grid(alpha=0.3)
    for ax in axs.ravel()[len(tarefas):]:
        ax.axis("off")
    axs[0, 0].legend(fontsize=6.5, loc="lower right")
    fig.supxlabel("Real records in training (n)"); fig.supylabel("AUROC on real records")
    fig.tight_layout(); fig.savefig(fc.FIG / "brasil_curvas.png", dpi=200); plt.close(fig)


def hipoteses():
    fig, axs = plt.subplots(3, 3, figsize=(18, 13))
    for ax, (rot, a, b, met, tarefas, _) in zip(axs.ravel(), cb.HIPOTESES_BR):
        for g, mk, cor in ((3, "o", "#333"), (4, "s", "#888")):  # geracoes pela API (principal = 3)
            d = cb.carrega(g)
            r, por = cf.dif_entre_tarefas(d, tarefas, a, b, met)
            if por.empty:
                continue
            y = np.arange(len(por))[::-1] + (0.15 if g == 3 else -0.15)
            ax.errorbar(por["dif"], y, xerr=[por["dif"] - por["li"], por["ls"] - por["dif"]], fmt=mk, ms=3.5,
                        color=cor, ecolor=cor, capsize=2, label=f"generation {g}")
            ax.errorbar([r["dif"]], [-1.5 + (0.15 if g == 3 else -0.15)], xerr=[[r["dif"] - r["li"]], [r["ls"] - r["dif"]]],
                        fmt="D", color="#c0392b" if g == 3 else "#e8a19a", capsize=3)
        ax.axvline(0, color="#555", lw=0.8)
        ax.set_yticks(list(range(len(tarefas)))[::-1] + [-1.5])
        ax.set_yticklabels([NOMES[t] for t in tarefas] + ["Mean (95% CI)"], fontsize=7)
        ax.set_title(f"{rot}: {met.upper()} {a[0]}({a[1]}) − {b[0]}({b[1]})", fontsize=9); ax.grid(axis="x", alpha=0.3)
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fc.FIG / "brasil_hipoteses.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    fc.FIG.mkdir(parents=True, exist_ok=True); fc.TAB.mkdir(parents=True, exist_ok=True)
    cb.testa().round(4).to_csv(fc.TAB / "brasil_hipoteses.csv", index=False)
    for g in (1, 2):
        cb.tabela(g).round(3).to_csv(fc.TAB / f"brasil_principal_g{g}.csv", index=False)
    curvas(); hipoteses()
    print("ok")
