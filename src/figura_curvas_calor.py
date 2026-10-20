"""Curvas de aprendizado em mapa de calor: para cada tarefa, linhas = metodos, colunas = numero de
pacientes reais no treino (0 a todos), celula = AUROC medio nas 25 dobras. Simulador principal
(primeira geracao pela API, D9/B6). Na coluna 0: simulador sozinho e AutoElicit so com o prior.

    python src/figura_curvas_calor.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import confirmatorio as cf
import confirmatorio_brasil as cb
import figuras_brasil as fb
import figuras_confirmatorio as fc
from figura_grade import rotulo_todos

FIG = cf.RAIZ / "resultados" / "figuras"
ORDEM_N = ["0", "25", "50", "100", "200", "400", "800", "1600", "todos"]
ROT_N = ["0", "25", "50", "100", "200", "400", "800", "1,600", "all"]
METODOS = [("A", "Real only"), ("T2", "Simulator +\ncontinued training"),
           ("T1", "Simulator +\nrecalibration"), ("AE", "AutoElicit")]
NOMES = {**fc.NOMES_EN, **fb.NOMES}


def valores(d, t):
    M = np.full((len(METODOS), len(ORDEM_N)), np.nan)
    for i, (b, _) in enumerate(METODOS):
        for j, n in enumerate(ORDEM_N):
            braco = "B" if (n == "0" and b in ("T2", "T1")) else b
            s = cf._serie(d, t, braco, n, "auroc")
            if len(s):
                M[i, j] = s.mean()
    return M


def figura(d, tarefas, titulo, arquivo, base, ncol=4, ganho=False):
    nlin = int(np.ceil(len(tarefas) / ncol))
    fig, axs = plt.subplots(nlin, ncol, figsize=(5.3 * ncol, 2.9 * nlin), squeeze=False)
    for ax, t in zip(axs.ravel(), tarefas):
        M = valores(d, t)
        rotulos = [r for _, r in METODOS]
        if ganho:  # contra o modelo so de reais com o mesmo n (linha 0); sem a propria linha
            M, rotulos = M[1:] - M[0:1], rotulos[1:]
            lim = max(np.nanmax(np.abs(M)), 1e-3)
            im = ax.imshow(M, cmap="RdBu", aspect="auto", vmin=-lim, vmax=lim)
        else:
            im = ax.imshow(M, cmap="viridis", aspect="auto", vmin=np.nanmin(M), vmax=np.nanmax(M))
        meio = (np.nanmin(M) + np.nanmax(M)) / 2
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:+.3f}" if ganho else f"{M[i, j]:.3f}", ha="center", va="center",
                            fontsize=6.2, color="black" if (ganho or M[i, j] >= meio) else "white")
        ax.set_xticks(range(len(ORDEM_N)), ROT_N[:-1] + [rotulo_todos(base, [t])], fontsize=6.5)
        ax.set_yticks(range(len(rotulos)), rotulos, fontsize=6.5)
        ax.set_title(NOMES.get(t, t), fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.8).ax.tick_params(labelsize=6)
    for ax in axs.ravel()[len(tarefas):]:
        ax.axis("off")
    fig.supxlabel("Real patients in training (0 = no real patient: simulator alone, AutoElicit prior alone)")
    fig.suptitle(titulo, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / arquivo, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    for base, d, tarefas, quem in (("paper", cf.carrega(4), cf.TODAS, "MIMIC-IV"),
                                   ("brasil", cb.carrega(3), cb.TAREFAS_BR, "Brazil")):
        tarefas = [t for t in tarefas if (d["tarefa"] == t).any()]
        figura(d, tarefas, f"{quem}: AUROC by number of real patients and method (main simulator, mean of 25 folds)",
               f"{base}_curvas_calor.png", "mimic" if base == "paper" else "brasil")
        figura(d, tarefas, f"{quem}: AUROC gain over the real-only model with the same number of real patients "
               "(main simulator, mean of 25 folds)", f"{base}_curvas_calor_ganho.png", "mimic" if base == "paper" else "brasil",
               ganho=True)
    print("ok")
