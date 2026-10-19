"""AutoElicit no MIMIC-IV pela API de lotes da Anthropic (docs/02_plano_confirmatorio.md, desvio D5).

As mensagens de cada chamada sao as que o proprio pacote `autoelicit` monta: a funcao
`get_llm_elicitation_for_dataset` roda uma vez com um cliente que so grava as mensagens (e
devolve um JSON neutro), e essas mensagens vao, sem alteracao, para a API de lotes. Depois a
mesma funcao roda de novo com um cliente que devolve as respostas da API, na mesma ordem; se a
funcao pedir de novo (resposta ilegivel, `try_again_on_error`), a nova chamada vai direto para a
API. Modelo `claude-opus-5-5`, parametros padrao (o modelo nao aceita `temperature`).

    python src/autoelicit_lote.py envia_reformulacao     # 28 pedidos (2 por tarefa)
    python src/autoelicit_lote.py coleta <etapa>         # baixa um lote terminado
    python src/autoelicit_lote.py prompts                # le as reformulacoes -> system/user_roles.txt
    python src/autoelicit_lote.py envia_elicitacao       # 14 x 100 pedidos
    python src/autoelicit_lote.py priors                 # priors.npy por tarefa
"""
from __future__ import annotations

import json
import re
import sys
import time
from types import SimpleNamespace

import numpy as np

import autoelicit_original as ao
from autoelicit_cliente_subagente import SIS_REFORMULA, TAREFAS

BASE = ao.GERACAO / "autoelicit_mimic_api"
LOTES = BASE / "lotes.json"
FONTE = SimpleNamespace(descricao=ao.descricao, nomes=lambda t: ao.variaveis(t)[1], pasta=ao._pasta)


def usa_brasil():
    """As mesmas etapas para as tarefas brasileiras (docs/04_plano_brasil.md, desvio B2)."""
    global BASE, LOTES, TAREFAS, FONTE
    import autoelicit_brasil as ab
    BASE = ao.GERACAO / "autoelicit_brasil_api"
    LOTES = BASE / "lotes.json"
    TAREFAS = ab.TAREFAS_BR
    FONTE = SimpleNamespace(descricao=ab.descricao, nomes=lambda t: ab.variaveis(t)[1], pasta=ab.pasta)
MAX_TOKENS = 16000


def _cliente():
    import anthropic
    return anthropic.Anthropic(api_key=ao._chave())


def _params(messages):
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    p = {"model": ao.MODELO_LLM, "max_tokens": MAX_TOKENS,
         "messages": [m for m in messages if m["role"] != "system"]}
    if system:
        p["system"] = system
    return p


def _texto(msg) -> str:
    return "".join(b.text for b in msg.content if b.type == "text")


def _registra_lote(etapa, lote_id):
    d = json.loads(LOTES.read_text()) if LOTES.exists() else {}
    d[etapa] = lote_id
    LOTES.write_text(json.dumps(d, indent=1))


def _envia(etapa, pedidos):
    """pedidos: {custom_id: messages}. Grava os pedidos e o id do lote."""
    BASE.mkdir(parents=True, exist_ok=True)
    with open(BASE / f"pedidos_{etapa}.jsonl", "w", encoding="utf-8") as f:
        for cid, msgs in pedidos.items():
            f.write(json.dumps({"custom_id": cid, "messages": msgs}, ensure_ascii=False) + "\n")
    lote = _cliente().messages.batches.create(
        requests=[{"custom_id": cid, "params": _params(m)} for cid, m in pedidos.items()])
    _registra_lote(etapa, lote.id)
    print(etapa, lote.id, len(pedidos), "pedidos")


def coleta(etapa):
    cli = _cliente()
    lote_id = json.loads(LOTES.read_text())[etapa]
    while (lote := cli.messages.batches.retrieve(lote_id)).processing_status != "ended":
        print(etapa, lote.processing_status, lote.request_counts, flush=True)
        time.sleep(120)
    n_ok = 0
    with open(BASE / f"respostas_{etapa}.jsonl", "w", encoding="utf-8") as f:
        for r in cli.messages.batches.results(lote_id):
            reg = {"custom_id": r.custom_id, "tipo": r.result.type}
            if r.result.type == "succeeded":
                m = r.result.message
                reg.update(texto=_texto(m), modelo=m.model, stop_reason=m.stop_reason,
                           uso=m.usage.model_dump())
                n_ok += 1
            f.write(json.dumps(reg, ensure_ascii=False) + "\n")
    print(etapa, "ok", n_ok, "de", lote.request_counts)


def _respostas(etapa) -> dict:
    out = {}
    for linha in open(BASE / f"respostas_{etapa}.jsonl", encoding="utf-8"):
        r = json.loads(linha)
        out[r["custom_id"]] = r
    return out


# ---------------------------------------------------------------- reformulacao

def _msgs_reformula(texto):
    """Identico ao `_reformula` de autoelicit_original.py (prompt de `rephrase_task.py`)."""
    return [{"role": "system", "content": SIS_REFORMULA},
            {"role": "user", "content": "Please rephrase the following text 9 times: \n\n"
             + texto.replace("\n", " ") + "\n\nOnly rephrase the text."}]


MARCADORES = {"sistema": ["{unique_targets}", "{target_map}"],
              "usuario": ["{feature_names}", "{unique_targets}", "{target_map}"]}


def envia_reformulacao():
    pedidos = {}
    for t in TAREFAS:
        d = FONTE.descricao(t)
        for chave in ("sistema", "usuario"):
            pedidos[f"{t}__{chave}"] = _msgs_reformula(d[chave])
    _envia("reformulacao", pedidos)


def _partes(texto, marc):
    partes = [p.strip() for p in re.split(r"(?m)^\s*(?:\*\*)?\d+[.)]\s*(?:\*\*)?", texto) if p.strip()]
    return [" ".join(p.split()) for p in partes if all(mk in p for mk in marc)]


def prompts():
    """Texto-base + 9 reformulacoes. Se uma resposta do lote nao trouxer 9 reformulacoes com
    todos os marcadores, pede de novo pela API (como o `_reformula` original, ate 4 vezes)."""
    resp = _respostas("reformulacao")
    cli = ao.ClaudeOutputs(temperature=None, max_tokens=MAX_TOKENS, log=BASE / "chamadas_extra.jsonl")
    for t in TAREFAS:
        d = FONTE.descricao(t)
        pasta = FONTE.pasta(t)
        for chave, nome in (("sistema", "system_roles.txt"), ("usuario", "user_roles.txt")):
            r = resp.get(f"{t}__{chave}", {})
            p = _partes(r.get("texto", ""), MARCADORES[chave])
            tentativas = 1
            while len(p) < 9 and tentativas < 4:
                p = _partes(cli.get_result(_msgs_reformula(d[chave])), MARCADORES[chave])
                tentativas += 1
            if len(p) < 9:
                raise RuntimeError(f"{t} {chave}: reformulacoes sem os marcadores")
            (pasta / nome).write_text("\n\n".join([d[chave].strip()] + p[:9]) + "\n", encoding="utf-8")
        print(t, "prompts ok")


# ---------------------------------------------------------------- elicitacao

class _Grava:
    """Cliente que grava as mensagens montadas pelo pacote e devolve um JSON neutro valido."""

    def __init__(self, nomes):
        self.msgs = []
        self.neutro = json.dumps({n: {"mean": 0.0, "std": 1.0} for n in nomes})

    def get_result(self, messages):
        self.msgs.append(json.loads(json.dumps(messages)))
        return self.neutro


def _roles(t):
    pasta = FONTE.pasta(t)
    ler = lambda n: [p for p in (pasta / n).read_text(encoding="utf-8").split("\n\n") if p.strip()]
    return ler("system_roles.txt"), ler("user_roles.txt")


def _mensagens(t):
    get = ao._importa_autoelicit()
    nomes = FONTE.nomes(t)
    sist, usu = _roles(t)
    assert len(sist) == 10 and len(usu) == 10, (t, len(sist), len(usu))
    g = _Grava(nomes)
    get(client=g, system_roles=sist, user_roles=usu, feature_names=nomes,
        target_map=FONTE.descricao(t)["alvo"], verbose=False, std_lower_clip=1e-3)
    assert len(g.msgs) == 100, (t, len(g.msgs))
    return g.msgs


def envia_elicitacao():
    pedidos = {}
    for t in TAREFAS:
        for i, m in enumerate(_mensagens(t)):
            pedidos[f"{t}__{i:03d}"] = m
    _envia("elicitacao", pedidos)


MAX_TENTATIVAS = 10


INTERCEPTOS = {"intercept", "bias", "(intercept)"}


def sem_intercepto(texto: str) -> tuple[str, bool]:
    """Retira do JSON da resposta uma chave de intercepto. O AutoElicit nao usa o intercepto da
    LLM (o dele e N(0, 1)), mas a chave a mais quebra o casamento de nomes do pacote. Se o texto
    nao for um JSON legivel, volta como veio e o pacote decide."""
    try:
        d = json.loads(texto[texto.index("{"):texto.rindex("}") + 1])
    except ValueError:
        return texto, False
    if not isinstance(d, dict):
        return texto, False
    chaves = [k for k in d if k.strip().lower() in INTERCEPTOS]
    if not chaves:
        return texto, False
    for k in chaves:
        d.pop(k)
    return json.dumps(d), True


class _Uma:
    """Cliente de uma chamada so: devolve um texto ja obtido (sem a chave de intercepto)."""

    def __init__(self, texto, esperada):
        self.texto, self.esperada = sem_intercepto(texto)[0], esperada

    def get_result(self, messages):
        assert messages == self.esperada, "mensagens diferentes das enviadas"
        texto, self.texto = self.texto, None
        if texto is None:  # o pacote pediu de novo dentro da mesma chamada
            raise RuntimeError("repeticao")
        return texto


class _AoVivo:
    """Chamadas fora do lote. Reaproveita, na ordem, respostas ja registradas para as mesmas
    mensagens (rodar de novo nao gasta nem muda nada); so chama a API quando acabam."""

    def __init__(self):
        self.arq = BASE / "chamadas_extra.jsonl"
        self.cache = {}
        if self.arq.exists():
            for linha in open(self.arq, encoding="utf-8"):
                r = json.loads(linha)
                self.cache.setdefault(json.dumps(r["messages"]), []).append(r["resposta"])
        self.api = ao.ClaudeOutputs(temperature=None, max_tokens=MAX_TOKENS, log=self.arq)
        self.novas = 0

    def get_result(self, messages):
        fila = self.cache.get(json.dumps(messages), [])
        if fila:
            return fila.pop(0)
        self.novas += 1
        return self.api.get_result(messages)


def priors():
    """Um par por vez, pela funcao do pacote. Primeira tentativa: a resposta do lote. Se o pacote
    nao conseguir ler a resposta, a chamada e repetida (fora do lote) ate ser lida, no maximo
    MAX_TENTATIVAS por par. Um par por vez evita o bug do pacote que duplica priors nas
    repeticoes (`priors.append(prior)` dentro do laco)."""
    get = ao._importa_autoelicit()
    resp = _respostas("elicitacao")
    vivo = _AoVivo()
    resumo = {}
    for t in TAREFAS:
        nomes = FONTE.nomes(t)
        sist, usu = _roles(t)
        alvo = FONTE.descricao(t)["alvo"]
        esperadas = _mensagens(t)
        lista, tent = [], []
        for k, (sr, ur) in enumerate((a, b) for a in sist for b in usu):  # ordem do itertools.product
            r = resp[f"{t}__{k:03d}"]
            texto = r["texto"] if r["tipo"] == "succeeded" and r["stop_reason"] == "end_turn" else None
            for n in range(1, MAX_TENTATIVAS + 1):
                if texto is None:
                    texto = vivo.get_result(esperadas[k])
                try:
                    pr = get(client=_Uma(texto, esperadas[k]), system_roles=[sr], user_roles=[ur],
                             feature_names=nomes, target_map=alvo, verbose=False, std_lower_clip=1e-3)
                    break
                except Exception:
                    texto = None
            else:
                raise RuntimeError(f"{t} par {k}: {MAX_TENTATIVAS} respostas ilegiveis")
            assert len(pr) == 1
            lista.append(pr[0])
            tent.append(n)
        arr = np.stack(lista)
        np.save(FONTE.pasta(t) / "priors.npy", arr)
        n_int = sum(sem_intercepto(resp[f"{t}__{k:03d}"].get("texto", ""))[1] for k in range(100))
        resumo[t] = {"pares": len(tent), "respostas_do_lote_com_intercepto": n_int,
                     "tentativas_extras": sum(tent) - len(tent),
                     "max_tentativas_num_par": max(tent)}
        print(t, arr.shape, resumo[t], flush=True)
    (BASE / "resumo_priors.json").write_text(json.dumps(resumo, indent=1))
    print("chamadas novas pela API:", vivo.novas)


if __name__ == "__main__":
    if "--brasil" in sys.argv:
        sys.argv.remove("--brasil")
        usa_brasil()
    cmd = sys.argv[1]
    if cmd == "coleta":
        coleta(sys.argv[2])
    else:
        {"envia_reformulacao": envia_reformulacao, "prompts": prompts,
         "envia_elicitacao": envia_elicitacao, "priors": priors}[cmd]()
