"""Desvio D11 (exploratorio, pos-hoc): conjunto simulado meio a meio de dois simuladores escritos por
LLMs diferentes. g7 = 10.000 pacientes da g4 (Claude) + 10.000 da g6 (Gemma 4 12B), sorteados com
semente 0 e embaralhados. Nenhuma chamada de LLM.

    python src/mistura_llms.py
"""
import json
import shutil

import pandas as pd

import sintllm as sl

METADE = 10_000

for t in sl.TAREFAS_PAINEL if hasattr(sl, "TAREFAS_PAINEL") else sorted(p.name for p in (sl.GERACAO / "painel_g6").iterdir()):
    a, b = sl.pasta_geracao(t, 4), sl.pasta_geracao(t, 6)
    sa, sb = pd.read_csv(a / "sint.csv"), pd.read_csv(b / "sint.csv")
    assert list(sa.columns) == list(sb.columns), t
    mist = pd.concat([sa.sample(METADE, random_state=0), sb.sample(METADE, random_state=0)])
    mist = mist.sample(frac=1, random_state=0).reset_index(drop=True)
    dest = sl.pasta_geracao(t, 7)
    dest.mkdir(parents=True, exist_ok=True)
    mist.to_csv(dest / "sint.csv", index=False)
    shutil.copy2(a / "sinais.json", dest / "sinais.json")
    shutil.copy2(a / "dicionario.md", dest / "dicionario.md")
    (dest / "origem.json").write_text(json.dumps({"g4_claude": METADE, "g6_gemma": METADE, "semente": 0}))
    col = "outcome" if "outcome" in mist.columns else "died"
    print(f"{t}: desfecho Claude {sa[col].mean():.3f}  Gemma {sb[col].mean():.3f}  mistura {mist[col].mean():.3f}")
