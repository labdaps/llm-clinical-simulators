"""Segunda LLM (desvios D10 e B7): simuladores escritos pelo Gemma 4 12B (QAT, Q4_0) servido por
llama.cpp no servidor do laboratorio. Mesmo pedido, mesmo esquema e mesma validacao do gera_api.py;
ate 2 correcoes com so a mensagem de erro; o primeiro simulador valido fica. Raciocinio desligado,
temperatura 0,2, semente 0.

    python src/gera_gemma.py            # gera e valida as 21 tarefas (MIMIC g6, Brasil g5)
    python src/gera_gemma.py publica    # copia os validos para geracao/painel_g6 e geracao/brasil/g5
"""
from __future__ import annotations

import json
import shutil
import sys
import time
import urllib.request

import gera_api as G

URL = "http://10.60.100.7:8888"
BASE = G.GER / "gemma"
PARAMS = {"temperature": 0.2, "seed": 0, "max_tokens": 32000, "chat_template_kwargs": {"enable_thinking": False}}
CONJ = ([("mimic", 6, t, G.GER / "painel_g2" / t, G.GER / "painel_g6" / t) for t in G.MIMIC] +
        [("brasil", 5, t, G.GER / "brasil" / "g1" / t, G.GER / "brasil" / "g5" / t) for t in G.BRASIL])


def _post(caminho, corpo, timeout=3600):
    req = urllib.request.Request(URL + caminho, data=json.dumps(corpo).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def modelo():
    with urllib.request.urlopen(URL + "/v1/models", timeout=30) as r:
        m = json.loads(r.read())["data"][0]
    return {"id": m["id"], "n_params": m["meta"]["n_params"], "ftype": m["meta"]["ftype"], "n_ctx": m["meta"]["n_ctx"]}


def chama(texto, cols):
    corpo = {"messages": [{"role": "user", "content": texto}], **PARAMS,
             "response_format": {"type": "json_schema", "json_schema": {"name": "simulador", "schema": G.esquema(cols)["schema"]}}}
    t0 = time.time()
    d = _post("/v1/chat/completions", corpo)
    return d, time.time() - t0


def correcao(original, programa, erros):
    return (original + "\n\nYou already answered this request once. We ran the program from your answer and "
            "the checks below failed. Return the full corrected JSON object (all three fields).\n\n"
            f"<previous_program>\n{programa}\n</previous_program>\n\n<failed_checks>\n" + "\n\n".join(erros)
            + "\n</failed_checks>")


def gera():
    BASE.mkdir(parents=True, exist_ok=True)
    info_modelo = modelo()
    (BASE / "modelo.json").write_text(json.dumps({**info_modelo, "params": PARAMS, "consultado_em": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    print(info_modelo, flush=True)
    for base, g, t, origem, _ in CONJ:
        dest = BASE / base / f"g{g}" / t
        if (dest / "validacao.json").exists() and json.loads((dest / "validacao.json").read_text())["estado"] in ("valido", "falha_final"):
            continue
        dest.mkdir(parents=True, exist_ok=True)
        cols = G.colunas(origem)
        original = G.pedido(origem)
        texto, erros, resp = original, None, None
        for rodada in range(G.MAX_CORRECOES + 1):
            (dest / f"pedido_{rodada}.txt").write_text(texto, encoding="utf-8")
            d, seg = chama(texto, cols)
            msg = d["choices"][0]["message"]
            conteudo = msg.get("content") or ""
            reg = {"rodada": rodada, "segundos": round(seg), "fim": d["choices"][0].get("finish_reason"),
                   "uso": d.get("usage"), "modelo": d.get("model"), "texto": conteudo}
            try:
                resp = json.loads(conteudo)
                erros = G.valida(base, origem, dest, resp)
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                erros = [f"The response was not the requested JSON object ({e})."]
            reg["erros"] = erros
            with open(dest / "respostas.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(reg, ensure_ascii=False) + "\n")
            if not erros:
                break
            programa = (resp or {}).get("simulador_py", "(no program could be read from your previous response)")
            texto = correcao(original, programa, erros)
        estado = "valido" if not erros else "falha_final"
        info = {"estado": estado, "rodadas": rodada + 1, "erros": erros}
        if estado == "valido":
            (dest / "sinais.json").write_text(json.dumps({s["coluna"]: s["sinal"] for s in resp["sinais"]}, indent=1))
            (dest / "relato.md").write_text(resp["relato"], encoding="utf-8")
            info["sha256_sint"] = G._sha(dest / "sint.csv")
        (dest / "validacao.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
        print(f"{time.strftime('%H:%M')} {base} {t}: {estado} em {rodada + 1} rodada(s)", flush=True)


def publica():
    for base, g, t, origem, final in CONJ:
        dest = BASE / base / f"g{g}" / t
        if json.loads((dest / "validacao.json").read_text())["estado"] != "valido":
            print("sem simulador valido:", base, t)
            continue
        final.mkdir(parents=True, exist_ok=True)
        for arq in ("simulador.py", "sinais.json", "sint.csv", "relato.md"):
            shutil.copy2(dest / arq, final / arq)
        shutil.copy2(origem / "dicionario.md", final / "dicionario.md")
    print("publicado")


if __name__ == "__main__":
    publica() if len(sys.argv) > 1 and sys.argv[1] == "publica" else gera()
