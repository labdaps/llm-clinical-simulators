"""Geracao dos simuladores pela API, versao fixada (docs/06_protocolo_geracao_api.md).

    python src/gera_api.py confere_modelo        # API de modelos (sem custo)
    python src/gera_api.py envia <rodada>        # rodada 0: pedidos iniciais; 1 e 2: correcoes
    python src/gera_api.py coleta <rodada>       # baixa as respostas, grava e valida
    python src/gera_api.py estado                # tabela de validacao e custo

Saidas: geracao/api/<base>/g<g>/<tarefa>/ com pedido.json, respostas.jsonl, simulador.py,
sinais.json, sint.csv, validacao.json. Depois de fechadas, as geracoes sao copiadas para as pastas
usadas pela avaliacao (geracao/painel_g4|g5 e geracao/brasil/g3|g4).
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
GER = RAIZ / "geracao"
BASE = GER / "api"
MODELO = "claude-opus-5-5"
MAX_TOKENS = 64000
ESFORCO = "high"
MAX_CORRECOES = 2
N = 20000
TETO_USD = 40.0
PRECO = {"entrada": 4.0, "saida": 20.0}  # US$ por milhao; lote = metade

MIMIC = ["01_sepse", "02_iam", "03_ic", "04_pneumonia", "05_hda", "06_tep", "07_cirrose", "08_avci",
         "09_hic", "10_tce", "11_readm30", "12_los7", "13_uti_geral", "14_uti_geral_yaib"]
BRASIL = ["sivep_covid_obito", "sivep_covid_obito_pediatrico", "sivep_influenza_obito_2024",
          "sinasc_baixo_peso", "sih_obito_idoso_cardiovascular", "sinan_tb_abandono", "sinan_lv_obito"]
# (base, geracao nova, pasta de onde vem o tarefa.md e o dicionario.md, pasta final da avaliacao)
CONJUNTOS = ([("mimic", g, t, GER / "painel_g2" / t, GER / f"painel_g{g}" / t) for g in (4, 5) for t in MIMIC] +
             [("brasil", g, t, GER / "brasil" / "g1" / t, GER / "brasil" / f"g{g}" / t) for g in (3, 4) for t in BRASIL])


def _cliente():
    import anthropic
    return anthropic.Anthropic()


def pasta(base, g, t) -> Path:
    p = BASE / base / f"g{g}" / t
    p.mkdir(parents=True, exist_ok=True)
    return p


def _cid(base, g, t):
    return f"{base}__g{g}__{t}"


# ---------------------------------------------------------------- pedido

def colunas(origem: Path) -> list[str]:
    cols = []
    for linha in (origem / "dicionario.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| ([a-z0-9_]+) \|", linha)
        if m and m.group(1) != "column":
            cols.append(m.group(1))
    return cols


def nunca_vazias(base, origem: Path) -> list[str]:
    if base == "mimic":
        return ["age", "male", "outcome"]
    out = []
    for linha in (origem / "dicionario.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| ([a-z0-9_]+) \|.*never empty", linha)
        if m:
            out.append(m.group(1))
    return out


def pedido(origem: Path) -> str:
    """tarefa.md das geracoes anteriores com as tres mudancas do protocolo (secao 2)."""
    tarefa = (origem / "tarefa.md").read_text(encoding="utf-8")
    dic = (origem / "dicionario.md").read_text(encoding="utf-8").strip()
    linhas = tarefa.splitlines()
    intro = linhas[0]
    i_task = next(i for i, l in enumerate(linhas) if l.startswith("Task:"))
    i_hard = next(i for i, l in enumerate(linhas) if l.startswith("Hard rules:"))
    i_deliv = next(i for i, l in enumerate(linhas) if l.startswith("Deliverables"))
    task = "\n".join(linhas[i_task:i_hard]).strip()
    regras = [l for l in linhas[i_hard + 1:i_deliv] if l.startswith("- ")
              and "working folder" not in l and "Do NOT read" not in l]
    entregas = {int(m.group(1)): m.group(2) for l in linhas[i_deliv:]
                if (m := re.match(r"^(\d)\. `[^`]+` — (.*)$", l))}
    # sinais: lista de pares (coluna, sinal) no esquema; o resto do texto fica igual
    entregas[3] = re.sub(r"^a JSON object mapping each of the (\d+) predictor columns to 1, -1 or 0: ",
                         r"for each of the \1 predictor columns, an entry with the column name and 1, -1 or 0: ", entregas[3])
    entregas[3] = re.sub(r" Example: \{.*\}\.$", "", entregas[3])
    return f"""{intro}

Below is the specification of the cohort.

<specification>
{dic}
</specification>

{task}

Hard rules:
- Use ONLY your own knowledge. No real patient data, outcome rate, distribution or rate of missing values from the real dataset is given to you.
{chr(10).join(regras)}

Deliverables, returned as the fields of a JSON object (you cannot run code here; we will run your program and report any error back to you):
1. `simulador_py` — the complete Python program. {entregas[1]}
2. `sinais` — {entregas[3]}
3. `relato` — briefly: the latent structure, the outcome rate you expect the program to produce, and the main relationships you encoded."""


def esquema(cols):
    preditores = [c for c in cols if c != "outcome"]
    return {"type": "json_schema", "schema": {
        "type": "object",
        "properties": {
            "simulador_py": {"type": "string"},
            "sinais": {"type": "array", "items": {
                "type": "object",
                "properties": {"coluna": {"type": "string", "enum": preditores},
                               "sinal": {"type": "integer", "enum": [-1, 0, 1]}},
                "required": ["coluna", "sinal"], "additionalProperties": False}},
            "relato": {"type": "string"}},
        "required": ["simulador_py", "sinais", "relato"], "additionalProperties": False}}


def params(messages, cols):
    return {"model": MODELO, "max_tokens": MAX_TOKENS, "messages": messages,
            "output_config": {"effort": ESFORCO, "format": esquema(cols)}}


# ---------------------------------------------------------------- validacao

def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def valida(base, origem: Path, dest: Path, resposta: dict) -> list[str]:
    """Secao 3 do protocolo. Devolve a lista de erros (vazia = valido)."""
    cols = colunas(origem)
    erros = []
    sinais = {s["coluna"]: s["sinal"] for s in resposta.get("sinais", [])}
    faltam = [c for c in cols if c != "outcome" and c not in sinais]
    if faltam:
        erros.append(f"`sinais` is missing these predictor columns: {faltam}")
    (dest / "simulador.py").write_text(resposta["simulador_py"], encoding="utf-8")
    hashes = []
    for k in (1, 2):
        saida = dest / ("sint.csv" if k == 1 else "sint_repeticao.csv")
        saida.unlink(missing_ok=True)
        try:
            r = subprocess.run([sys.executable, "simulador.py", str(N), saida.name], cwd=dest,
                               capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            return erros + ["The program did not finish within 10 minutes for N = 20000."]
        if r.returncode != 0:
            return erros + ["The program failed with this error:\n" + (r.stderr or r.stdout)[-3000:]]
        if not saida.exists():
            return erros + [f"The program did not write the output file given as the second argument."]
        hashes.append(_sha(saida))
    (dest / "sint_repeticao.csv").unlink(missing_ok=True)
    if hashes[0] != hashes[1]:
        erros.append("Two runs with the same arguments produced different files; the output must be deterministic.")
    with open(dest / "sint.csv", newline="", encoding="utf-8") as f:
        leitor = csv.reader(f)
        cab = next(leitor, [])
        linhas = list(leitor)
    if cab != cols:
        erros.append(f"The header is {cab} but must be exactly {cols}.")
        return erros
    if len(linhas) != N:
        erros.append(f"The file has {len(linhas)} data rows; it must have {N}.")
    obrig = [cols.index(c) for c in nunca_vazias(base, origem) if c in cols]
    vazias, nao_num, desfecho = set(), set(), 0
    for l in linhas:
        if len(l) != len(cols):
            erros.append("Some rows do not have one field per column.")
            break
        for j in obrig:
            if l[j].strip() == "":
                vazias.add(cols[j])
        for j, v in enumerate(l):
            if v.strip():
                try:
                    float(v)
                except ValueError:
                    nao_num.add(cols[j])
        if l[-1].strip() not in ("0", "1", "0.0", "1.0"):
            desfecho += 1
    if vazias:
        erros.append(f"These columns must never be empty but have empty cells: {sorted(vazias)}")
    if nao_num:
        erros.append(f"These columns have non-numeric values: {sorted(nao_num)}")
    if desfecho:
        erros.append(f"{desfecho} rows have an outcome other than 0 or 1.")
    return erros


# ---------------------------------------------------------------- rodadas

def _conversa(dest: Path):
    """Pedido de correcao num turno so: o pedido original, o ultimo programa devolvido e as
    mensagens de erro da verificacao (nenhum dado). Um turno so evita reenviar historico sem os
    blocos de raciocinio do modelo e deixa cada pedido arquivavel tal como foi enviado."""
    original = json.loads((dest / "pedido.json").read_text(encoding="utf-8"))["messages"][0]["content"]
    ultimo = [json.loads(l) for l in open(dest / "respostas.jsonl", encoding="utf-8")][-1]
    try:
        programa = json.loads(ultimo["texto"])["simulador_py"]
    except (json.JSONDecodeError, KeyError):
        programa = "(no program could be read from your previous response)"
    texto = (original + "\n\nYou already answered this request once. We ran the program from your answer and "
             "the checks below failed. Return the full corrected JSON object (all three fields).\n\n"
             f"<previous_program>\n{programa}\n</previous_program>\n\n<failed_checks>\n"
             + "\n\n".join(ultimo["erros"]) + "\n</failed_checks>")
    (dest / f"pedido_correcao_{ultimo['rodada'] + 1}.txt").write_text(texto, encoding="utf-8")
    return [{"role": "user", "content": texto}]


def _estado(dest: Path) -> str:
    v = dest / "validacao.json"
    return json.loads(v.read_text())["estado"] if v.exists() else "pendente"


def custo() -> float:
    total = 0.0
    for p in BASE.rglob("respostas.jsonl"):
        for l in open(p, encoding="utf-8"):
            u = json.loads(l).get("uso", {})
            total += (u.get("input_tokens", 0) * PRECO["entrada"] + u.get("output_tokens", 0) * PRECO["saida"]) / 2e6
    return total


def envia(rodada: int):
    if custo() >= TETO_USD * 0.9:
        raise SystemExit(f"custo acumulado US$ {custo():.2f} perto do teto; nada enviado")
    reqs = []
    for base, g, t, origem, _ in CONJUNTOS:
        dest = pasta(base, g, t)
        if rodada == 0:
            if (dest / "respostas.jsonl").exists():
                continue
            msgs = [{"role": "user", "content": pedido(origem)}]
            (dest / "pedido.json").write_text(json.dumps({"modelo": MODELO, "max_tokens": MAX_TOKENS, "effort": ESFORCO,
                                                          "messages": msgs}, ensure_ascii=False, indent=1), encoding="utf-8")
        elif _estado(dest) != "falhou_validacao":
            continue
        else:
            msgs = _conversa(dest)
        reqs.append({"custom_id": _cid(base, g, t), "params": params(msgs, colunas(origem))})
    if not reqs:
        print("nada a enviar")
        return
    lote = _cliente().messages.batches.create(requests=reqs)
    (BASE / f"lote_rodada{rodada}.txt").write_text(lote.id)
    print("rodada", rodada, lote.id, len(reqs), "pedidos")


def coleta(rodada: int):
    cli = _cliente()
    lote_id = (BASE / f"lote_rodada{rodada}.txt").read_text().strip()
    while (lote := cli.messages.batches.retrieve(lote_id)).processing_status != "ended":
        print(lote.processing_status, lote.request_counts, flush=True)
        time.sleep(60)
    por_id = {_cid(b, g, t): (b, g, t, o) for b, g, t, o, _ in CONJUNTOS}
    for r in cli.messages.batches.results(lote_id):
        base, g, t, origem = por_id[r.custom_id]
        dest = pasta(base, g, t)
        reg = {"rodada": rodada, "tipo": r.result.type, "custom_id": r.custom_id}
        if r.result.type == "succeeded":
            m = r.result.message
            texto = "".join(b.text for b in m.content if b.type == "text")
            reg.update(texto=texto, modelo=m.model, id=m.id, stop_reason=m.stop_reason, uso=m.usage.model_dump(),
                       data=time.strftime("%Y-%m-%d %H:%M:%S"))
            try:
                resp = json.loads(texto)
                erros = valida(base, origem, dest, resp)
                if not erros:
                    (dest / "sinais.json").write_text(json.dumps({s["coluna"]: s["sinal"] for s in resp["sinais"]}, indent=1))
                    (dest / "relato.md").write_text(resp["relato"], encoding="utf-8")
            except (json.JSONDecodeError, KeyError) as e:
                erros = [f"The response was not the requested JSON object ({e})."]
            reg["erros"] = erros
            with open(dest / "respostas.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(reg, ensure_ascii=False) + "\n")
            n_corr = rodada
            est = ("valido" if not erros else
                      "falhou_validacao" if n_corr < MAX_CORRECOES else "falha_final")
            info = {"estado": est, "rodadas": rodada + 1, "erros": erros}
            if est == "valido":
                info["sha256_sint"] = _sha(dest / "sint.csv")
            (dest / "validacao.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
        else:
            with open(dest / "respostas.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(reg) + "\n")
            (dest / "validacao.json").write_text(json.dumps({"estado": "erro_api", "rodadas": rodada + 1}))
    estado()


def estado():
    linhas = [(b, g, t, _estado(pasta(b, g, t))) for b, g, t, _, _ in CONJUNTOS]
    from collections import Counter
    print(Counter(e for *_, e in linhas))
    for b, g, t, e in linhas:
        if e != "valido":
            print(" ", b, g, t, e)
    print(f"custo acumulado (lote): US$ {custo():.2f}")


def publica():
    """Copia as geracoes validas para as pastas da avaliacao (so depois de todas fechadas)."""
    abertas = [(b, g, t) for b, g, t, _, _ in CONJUNTOS if _estado(pasta(b, g, t)) in ("pendente", "falhou_validacao")]
    if abertas:
        raise SystemExit(f"ainda ha {len(abertas)} simuladores em aberto")
    for b, g, t, origem, final in CONJUNTOS:
        dest = pasta(b, g, t)
        if _estado(dest) != "valido":
            continue
        final.mkdir(parents=True, exist_ok=True)
        for arq in ("simulador.py", "sinais.json", "sint.csv", "relato.md"):
            shutil.copy2(dest / arq, final / arq)
        shutil.copy2(origem / "dicionario.md", final / "dicionario.md")
    print("publicado")


def confere_modelo():
    m = _cliente().models.retrieve(MODELO)
    info = {"id": m.id, "display_name": m.display_name, "created_at": str(m.created_at),
            "consultado_em": time.strftime("%Y-%m-%d %H:%M:%S")}
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "modelo.json").write_text(json.dumps(info, indent=1))
    print(info)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("envia", "coleta"):
        {"envia": envia, "coleta": coleta}[cmd](int(sys.argv[2]))
    else:
        {"estado": estado, "publica": publica, "confere_modelo": confere_modelo}[cmd]()
