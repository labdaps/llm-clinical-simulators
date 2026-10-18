"""Comparacao no benchmark do proprio AutoElicit (docs/02_plano_confirmatorio.md, desvio D2a).

Usa o codigo dos autores (commit 568bdc9 de alexcapstick/llm-elicited-priors) para carregar as
bases e para reproduzir as particoes e subamostras de `llm_prior_vs_no_prior.py`, e le os
resultados que eles publicaram. Do nosso lado roda os bracos B, T1, T2 e A com os simuladores
escritos pela LLM em geracao/autoelicit_bench/<base>/.

    python src/autoelicit_benchmark.py            -> resultados/autoelicit_bench/*.csv
"""
from __future__ import annotations

import json
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

import sintllm as sl

AE = Path(os.environ.get("AUTOELICIT_DIR", sl.RAIZ / "../../05_Dados_e_Modelos/AutoElicit_benchmark")).resolve()
sys.path.insert(0, str(AE / "src"))
from llm_elicited_priors import datasets as D  # noqa: E402
import sklearn.model_selection as skms  # noqa: E402
from sklearn.utils import resample  # noqa: E402

GER = sl.GERACAO / "autoelicit_bench"
SAIDA = sl.RESULTADOS / "autoelicit_bench"
BASES = {
    "breast_cancer": D.load_breast_cancer,
    "heart_disease": partial(D.load_heart_disease, path=AE / "dados"),
    "hypothyroid": partial(D.load_hypothyroid, path=AE / "dados"),
}
ALINHA = {"hypothyroid"}          # escala do arquivo sem fator documentado: z separado (D2a)
N_SEEN = [2, 5, 10, 20, 30, 40, 50]
N_SPLITS, TEST_SIZE, RANDOM_SEED = 10, 0.5, 2


def _z(X, m, s):
    return (X - m) / np.where(s > 0, s, 1.0)


def _viavel(y):
    return min(int(y.sum()), int(len(y) - y.sum())) >= 3


def roda_base(base: str) -> pd.DataFrame:
    b = BASES[base](as_frame=True)
    cols = [str(c) for c in b.feature_names]
    X, y = b.data.to_numpy(float), b.target.to_numpy().astype(int)
    sint = pd.read_csv(GER / base / "sint.csv")
    Xs, ys = sint[cols].to_numpy(float), sint["outcome"].to_numpy().astype(int)
    if base in ALINHA:
        Xs = _z(Xs, Xs.mean(0), Xs.std(0))
    rng_int = np.random.default_rng(1)
    g_s, k_s = sl.busca(Xs, ys, rng_int, sl.ARVORES_SINT)
    booster_s = sl.treina(Xs, ys, g_s, k_s)

    # particoes e subamostras exatamente como em llm_prior_vs_no_prior.py
    rng = np.random.default_rng(RANDOM_SEED)
    splits = skms.StratifiedShuffleSplit(n_splits=N_SPLITS, test_size=TEST_SIZE,
                                         random_state=rng.integers(1e6)).split(X, y)
    linhas, i = [], 1
    for ns, (tr, te) in enumerate(splits):
        Xtr, Xte = X[tr], X[te]
        if base in ALINHA:  # so as variaveis do treino, sem rotulo
            m, s = Xtr.mean(0), Xtr.std(0)
            Xtr, Xte = _z(Xtr, m, s), _z(Xte, m, s)
        dte = sl._dm(Xte)
        lp_te = booster_s.predict(dte, output_margin=True)
        aval = lambda braco, n, p: linhas.append({"base": base, "split": ns, "n": n, "braco": braco,
                                                  "auc": sl.auroc(y[te], p),
                                                  "acc": float(np.mean((p >= 0.5) == y[te]))})
        aval("B", 0, sl.sigmoide(lp_te))
        for nps in N_SEEN:
            rng = np.random.default_rng(RANDOM_SEED * i)
            i += 1
            Xn, yn = resample(Xtr, y[tr], n_samples=nps, random_state=rng.integers(1e6),
                              replace=False, stratify=y[tr])
            if _viavel(yn):
                g_a, k_a = sl.busca(Xn, yn, rng_int, sl.ARVORES)
                a = sl.treina(Xn, yn, g_a, k_a)
                g_t, k_t = sl.busca(Xn, yn, rng_int, sl.ARVORES_EXTRA, base=booster_s)
                t2 = sl.treina(Xn, yn, g_t, k_t, base=booster_s)
                ab = sl.recalibra(booster_s.predict(sl._dm(Xn), output_margin=True), yn)
                t1 = sl.sigmoide(ab[0] + ab[1] * lp_te)
            else:
                a = xgb.train(sl.PARAMS, sl._dm(Xn, yn), 50)
                t2, t1 = booster_s, sl.sigmoide(lp_te)
            aval("A", nps, a.predict(dte))
            aval("T2", nps, t2.predict(dte))
            aval("T1", nps, t1)
    return pd.DataFrame(linhas)


def publicados(base: str) -> pd.DataFrame:
    """AUC e acuracia publicadas pelos autores, por modelo, particao e n."""
    import zipfile
    linhas = []
    pasta = AE / "src" / "results" / "elicitation"
    zf = None if pasta.exists() else zipfile.ZipFile(AE / "src" / "results_elicitation.zip")
    modelos = (sorted(p.name for p in pasta.iterdir()) if zf is None else
               sorted({n.split("/")[2] for n in zf.namelist() if n.count("/") == 3}))
    for modelo in modelos:
        for ns in range(N_SPLITS):
            nome = f"results/elicitation/{modelo}/prior_no_prior_results_{base}_{ns}.json"
            if zf is None:
                arq = pasta / modelo / nome.split("/")[-1]
                if not arq.exists():
                    continue
                texto = arq.read_text()
            else:
                if nome not in zf.namelist():
                    continue
                texto = zf.read(nome).decode()
            d = type("M", (), {"name": modelo})
            r = json.loads(texto)[base][str(ns)]
            for nps, v in r.items():
                for chave, m in v.items():
                    linhas.append({"base": base, "split": ns, "n": int(nps), "modelo": d.name,
                                   "tipo": chave, "auc": m.get("average_auc"),
                                   "acc": m.get("average_accuracy")})
    return pd.DataFrame(linhas)


def compara(nosso: pd.DataFrame, pub: pd.DataFrame, braco="T2", modelo="gpt-4-turbo-2024-04-09",
            metrica="auc") -> pd.DataFrame:
    """Diferenca pareada por particao (nosso - publicado) por n, IC 95% Nadeau-Bengio (teste/treino = 1)."""
    from scipy import stats
    a = nosso[nosso["braco"] == braco].set_index(["split", "n"])[metrica]
    if braco == "B":  # n = 0, comparado com o publicado em cada n
        a = pd.concat({n: nosso[nosso["braco"] == "B"].set_index("split")[metrica] for n in N_SEEN},
                      names=["n"]).swaplevel().sort_index()
    p = pub[pub["modelo"] == modelo].set_index(["split", "n"])[metrica]
    d = (a - p).dropna()
    out = []
    for n, s in d.groupby(level="n"):
        j = len(s)
        meia = stats.t.ppf(0.975, j - 1) * np.sqrt(s.var(ddof=1) * (1 / j + 1)) if j > 1 else np.nan
        out.append({"n": n, "dif": s.mean(), "li": s.mean() - meia, "ls": s.mean() + meia, "splits": j})
    return pd.DataFrame(out)


if __name__ == "__main__":
    SAIDA.mkdir(parents=True, exist_ok=True)
    for base in sys.argv[1:] or BASES:
        if not (GER / base / "sint.csv").exists():
            print(base, "sem simulador ainda")
            continue
        nosso = roda_base(base)
        nosso.to_csv(SAIDA / f"{base}_nosso.csv", index=False)
        pub = publicados(base)
        pub.to_csv(SAIDA / f"{base}_publicado.csv", index=False)
        tab = pd.concat([
            nosso.groupby(["braco", "n"])[["auc", "acc"]].mean().reset_index().rename(columns={"braco": "metodo"}),
            pub.groupby(["modelo", "n"])[["auc", "acc"]].mean().reset_index().rename(columns={"modelo": "metodo"}),
        ])
        print("==", base)
        print(tab.pivot(index="metodo", columns="n", values="auc").round(3).to_string())
