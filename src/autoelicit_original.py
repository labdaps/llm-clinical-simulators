"""AutoElicit original (Capstick, Krishnan & Barnaghi, ICML 2025) aplicado as tarefas do painel.

Fiel ao repositorio dos autores (github.com/alexcapstick/llm-elicited-priors):
  - elicitacao: funcao `get_llm_elicitation_for_dataset` do pacote `autoelicit` (PyPI), sem
    alteracao; 10 papeis de sistema x 10 pedidos do usuario (o texto-base e 9 reformulacoes
    feitas pela propria LLM com o prompt de `rephrase_task.py`), temperatura 0,1;
  - nomes das variaveis legiveis, binarias com a codificacao no nome, como em `datasets.py`;
  - pre-processamento de `llm_prior_vs_no_prior.py`: padronizacao (z) ajustada nos n pacientes
    vistos, binarias sem padronizar, faltante imputado pela media (0 depois da padronizacao);
  - modelo de `mc.train_informative_logistic_regression`: mistura das 100 elicitacoes por
    coeficiente com pesos Dirichlet(1), intercepto N(0, 1), 5 cadeias.

O que muda, e por que:
  - LLM: Claude Opus 5.5 (o mesmo modelo que escreveu os simuladores), chamado pela API;
  - motor de amostragem: NUTS em numpy, porque o PyMC nao roda nesta maquina (politica de
    controle de aplicativos). A posterior e a mesma; validado reproduzindo, particao a
    particao, o experimento publicado de cancer de mama com os priors salvos do GPT-4-turbo;
  - n = 0 (sem paciente real): o original comeca em n = 2; aqui a padronizacao usa as
    variaveis do fold de treino sem rotulo, e a previsao vem so do prior.

Linha de comando:
    python src/autoelicit_original.py reformula <tarefa>   # gera os 10 + 10 prompts
    python src/autoelicit_original.py elicita <tarefa>     # 100 chamadas; grava priors.npy
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import types
import urllib.request
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
GERACAO = RAIZ / "geracao"
MODELO_LLM = "claude-opus-5-5"
N_CADEIAS, N_TUNE, N_DRAWS = 5, 1000, 1000

LOG2PI = np.log(2 * np.pi)


class Posterior:
    def __init__(self, priors, X, y):
        # priors: (K, D, 2), linha 0 = intercepto; X: (n, D-1) já padronizado
        self.mu = priors[:, :, 0]
        self.sd = priors[:, :, 1]
        self.K = priors.shape[0]
        self.X = np.asarray(X, float)
        self.y = np.asarray(y, float)

    def logp_grad(self, th):
        z = (th[None, :] - self.mu) / self.sd                     # (K, D)
        lk = -0.5 * z ** 2 - np.log(self.sd) - 0.5 * LOG2PI
        m = lk.max(0)
        e = np.exp(lk - m)
        s = e.sum(0)
        lp = float(np.sum(m + np.log(s) - np.log(self.K)))
        r = e / s
        g = np.sum(r * (-z / self.sd), 0)
        if len(self.y):
            eta = th[0] + self.X @ th[1:]
            lp += float(np.sum(self.y * eta - np.logaddexp(0, eta)))
            res = self.y - np.exp(-np.logaddexp(0, -eta))
            g = g.copy()
            g[0] += res.sum()
            g[1:] += self.X.T @ res
        return lp, g


def _leapfrog(post, th, r, g, eps, minv):
    r = r + 0.5 * eps * g
    th = th + eps * minv * r
    lp, g = post.logp_grad(th)
    r = r + 0.5 * eps * g
    return th, r, lp, g


def _build(post, th, r, g, logu, v, j, eps, minv, h0, rng):
    if j == 0:
        th1, r1, lp1, g1 = _leapfrog(post, th, r, g, v * eps, minv)
        h = lp1 - 0.5 * np.sum(r1 ** 2 * minv)
        if not np.isfinite(h):
            h = -np.inf
        n1 = int(logu <= h)
        s1 = int(logu < h + 1000)
        a = min(1.0, np.exp(min(0.0, h - h0))) if np.isfinite(h) else 0.0
        return th1, r1, g1, th1, r1, g1, th1, lp1, g1, n1, s1, a, 1
    (thm, rm, gm, thp, rp, gp, th1, lp1, g1, n1, s1, a1, na1) = _build(
        post, th, r, g, logu, v, j - 1, eps, minv, h0, rng)
    if s1:
        if v == -1:
            thm, rm, gm, _, _, _, th2, lp2, g2, n2, s2, a2, na2 = _build(
                post, thm, rm, gm, logu, v, j - 1, eps, minv, h0, rng)
        else:
            _, _, _, thp, rp, gp, th2, lp2, g2, n2, s2, a2, na2 = _build(
                post, thp, rp, gp, logu, v, j - 1, eps, minv, h0, rng)
        if n1 + n2 > 0 and rng.random() < n2 / (n1 + n2):
            th1, lp1, g1 = th2, lp2, g2
        a1 += a2
        na1 += na2
        n1 += n2
        d = (thp - thm) * minv
        s1 = s2 * int(d @ rm >= 0) * int(d @ rp >= 0)
    return thm, rm, gm, thp, rp, gp, th1, lp1, g1, n1, s1, a1, na1


def _eps_inicial(post, th, lp, g, minv, rng):
    eps = 0.1
    r = rng.normal(size=th.size) / np.sqrt(minv)
    h0 = lp - 0.5 * np.sum(r ** 2 * minv)
    _, r1, lp1, _ = _leapfrog(post, th, r, g, eps, minv)
    h1 = lp1 - 0.5 * np.sum(r1 ** 2 * minv)
    a = 1 if (np.isfinite(h1) and h1 - h0 > np.log(0.5)) else -1
    for _ in range(50):
        _, r1, lp1, _ = _leapfrog(post, th, r, g, eps, minv)
        h1 = lp1 - 0.5 * np.sum(r1 ** 2 * minv)
        if not np.isfinite(h1) or a * (h1 - h0) <= -a * np.log(2):
            break
        eps *= 2.0 ** a
    return eps


def nuts(post, n_draws, n_tune, rng, delta=0.8, max_depth=10, init=None):
    D = post.mu.shape[1]
    th = np.zeros(D) if init is None else init.copy()
    lp, g = post.logp_grad(th)
    minv = np.ones(D)
    eps = _eps_inicial(post, th, lp, g, minv, rng)
    # janelas de adaptação no estilo Stan/PyMC: rápida, lentas dobrando, rápida final
    ini, fim = int(0.15 * n_tune), int(0.1 * n_tune)
    janelas, w, comeco = [], 25, ini
    while comeco < n_tune - fim:
        w = min(w, n_tune - fim - comeco)
        if n_tune - fim - (comeco + w) < 2 * w:
            w = n_tune - fim - comeco
        janelas.append((comeco, comeco + w))
        comeco += w
        w *= 2
    fins = {b for _, b in janelas}

    def reinicia(e):
        return np.log(10 * e), 0.0, 0.0, 0

    mu_da, hbar, logeb, m = reinicia(eps)
    buf = []
    amostras = np.empty((n_draws, D))
    for it in range(n_tune + n_draws):
        r0 = rng.normal(size=D) / np.sqrt(minv)
        h0 = lp - 0.5 * np.sum(r0 ** 2 * minv)
        logu = h0 + np.log(rng.random())
        thm = thp = th
        rm = rp = r0
        gm = gp = g
        j, n, s = 0, 1, 1
        a_sum, na = 0.0, 1
        while s and j < max_depth:
            v = 1 if rng.random() < 0.5 else -1
            if v == -1:
                thm, rm, gm, _, _, _, th1, lp1, g1, n1, s1, a_sum, na = _build(
                    post, thm, rm, gm, logu, v, j, eps, minv, h0, rng)
            else:
                _, _, _, thp, rp, gp, th1, lp1, g1, n1, s1, a_sum, na = _build(
                    post, thp, rp, gp, logu, v, j, eps, minv, h0, rng)
            if s1 and rng.random() < n1 / n:
                th, lp, g = th1, lp1, g1
            n += n1
            d = (thp - thm) * minv
            s = s1 * int(d @ rm >= 0) * int(d @ rp >= 0)
            j += 1
        if it < n_tune:
            m += 1
            alpha = a_sum / max(na, 1)
            hbar = (1 - 1 / (m + 10)) * hbar + (delta - alpha) / (m + 10)
            loge = mu_da - np.sqrt(m) / 0.05 * hbar
            eta = m ** -0.75
            logeb = eta * loge + (1 - eta) * logeb
            eps = np.exp(loge)
            if ini <= it < n_tune - fim:
                buf.append(th.copy())
            if it + 1 in fins and len(buf) > 2:
                b = np.array(buf)
                k = len(b)
                var = b.var(0)
                minv = (k / (k + 5)) * var + 1e-3 * (5 / (k + 5))
                buf = []
                lp, g = post.logp_grad(th)
                eps = _eps_inicial(post, th, lp, g, minv, rng)
                mu_da, hbar, logeb, m = reinicia(eps)
            if it == n_tune - 1:
                eps = np.exp(logeb)
        else:
            amostras[it - n_tune] = th
    return amostras


def ajusta(priors, X, y, rng, n_draws=5000, n_chains=5, n_tune=1000):
    """Devolve as amostras da posterior empilhadas (n_chains * n_draws, D)."""
    post = Posterior(priors, X, y)
    return np.vstack([nuts(post, n_draws, n_tune, rng) for _ in range(n_chains)])


def preve(amostras, X):
    eta = amostras[:, :1].T + np.asarray(X, float) @ amostras[:, 1:].T
    return np.exp(-np.logaddexp(0, -eta)).mean(1)


# ---------------------------------------------------------------- cliente da LLM

def _chave() -> str:
    """Chave da API da Anthropic: variavel de ambiente ou arquivo fora do repositorio."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"].strip()
    arq = Path.home() / ".anthropic_key"
    if arq.exists():
        return arq.read_text(encoding="utf-8").strip()
    raise SystemExit("Sem chave: defina ANTHROPIC_API_KEY ou grave-a em ~/.anthropic_key")


class ClaudeOutputs:
    """Mesmo contrato do `GPTOutputs` do autoelicit: get_result(messages) -> str."""

    def __init__(self, model_id=MODELO_LLM, temperature=0.1, max_tokens=8000, log=None):
        self.model_id, self.temperature, self.max_tokens = model_id, temperature, max_tokens
        self.log = log  # arquivo .jsonl com cada pedido e resposta
        self._k = _chave()

    def get_result(self, messages):
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        corpo = {"model": self.model_id, "max_tokens": self.max_tokens,
                 "messages": [m for m in messages if m["role"] != "system"]}
        if self.temperature is not None:  # claude-opus-5-5 nao aceita temperature (desvio D5)
            corpo["temperature"] = self.temperature
        if system:
            corpo["system"] = system
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages", data=json.dumps(corpo).encode(),
            headers={"x-api-key": self._k, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"})
        for tentativa in range(6):
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    resp = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 529) and tentativa < 5:
                    time.sleep(10 * 2 ** tentativa)
                    continue
                raise SystemExit(f"API {e.code}: {e.read().decode()[:500]}")
        texto = "".join(b.get("text", "") for b in resp["content"] if b["type"] == "text")
        if self.log:
            with open(self.log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"messages": messages, "temperature": self.temperature,
                                    "model": resp.get("model"), "resposta": texto,
                                    "uso": resp.get("usage")}, ensure_ascii=False) + "\n")
        return texto


def _importa_autoelicit():
    """O `autoelicit` importa openai e ucimlrepo no topo, mas nao os usa no caminho da
    elicitacao; modulos vazios no lugar deles evitam instalar dependencias compiladas."""
    for nome, attr in (("openai", "OpenAI"), ("ucimlrepo", "fetch_ucirepo")):
        if nome not in sys.modules:
            m = types.ModuleType(nome)
            setattr(m, attr, None)
            sys.modules[nome] = m
    from autoelicit.gpt import get_llm_elicitation_for_dataset
    return get_llm_elicitation_for_dataset


# ---------------------------------------------------------------- descricao das tarefas

DOENCA = {
    "01_sepse": "sepsis", "02_iam": "acute myocardial infarction", "03_ic": "heart failure",
    "04_pneumonia": "pneumonia", "05_hda": "gastrointestinal hemorrhage",
    "06_tep": "pulmonary embolism", "07_cirrose": "cirrhosis of the liver",
    "08_avci": "ischemic stroke", "09_hic": "non-traumatic intracerebral hemorrhage",
    "10_tce": "traumatic intracranial injury",
}


def descricao(tarefa: str) -> dict:
    """Frases no molde dos arquivos `prompts/elicitation/*_heart_disease.txt` do original."""
    janela = "the first 24 hours of the ICU stay"
    entradas = (f"demographics, vital signs and laboratory results from {janela}"
                if tarefa == "14_uti_geral_yaib" else
                f"demographics and laboratory results from {janela}")
    if tarefa in DOENCA:
        quem = f"adult ICU patients with {DOENCA[tarefa]}"
        evento, alvo = "death during the hospital admission", {"survived": 0, "died": 1}
    elif tarefa in ("13_uti_geral", "14_uti_geral_yaib"):
        quem = "adult ICU patients"
        evento, alvo = "death in the ICU", {"survived": 0, "died": 1}
    elif tarefa == "11_readm30":
        quem = "adult ICU patients discharged alive from the hospital"
        evento, alvo = "hospital readmission within 30 days of discharge", {"not readmitted": 0, "readmitted": 1}
    elif tarefa == "12_los7":
        quem = "adult ICU patients"
        evento = "an ICU stay longer than 7 days"
        alvo = {"ICU stay of 7 days or less": 0, "ICU stay longer than 7 days": 1}
    else:
        raise ValueError(tarefa)
    return textos(evento, quem, entradas, alvo)


def textos(evento: str, quem: str, entradas: str, alvo: dict) -> dict:
    """Papel de sistema e pedido do usuario no molde dos arquivos do original."""
    tarefa_txt = f"predicting {evento} in {quem} from {entradas}"
    sistema = (
        "\nYou are a simulator of a logistic regression predictive model \n"
        f"for {tarefa_txt}.\n"
        f"Here the inputs are {entradas} and the output is \n"
        f"the probability of {evento} in {quem}. \n"
        "Specifically, the targets are {unique_targets} with mapping\n"
        "{target_map}.\n"
        f"With your best guess, you can provide the probabilities of {evento} \n"
        f"for the given {entradas}. \n")
    usuario = (
        f"\nI am a data scientist with a dataset and the task: {tarefa_txt}. \n"
        "I would like to use your model to predict the outcome of my samples.\n"
        "I have a dataset that is made up of the following features:\n"
        "{feature_names}.\n"
        "All of the feature values are standardized using the z-score, except those with\n"
        "the values given in their description.\n"
        "By thinking about how each feature might be related to an outcome of \n"
        "{unique_targets}, \n"
        "and whether each feature is positively or negatively correlated with the \n"
        "outcome of\n"
        "{target_map},\n"
        "I would like you to guess the \n"
        "mean and standard deviation for a normal distribution prior for each feature\n"
        "for a logistic regression model can be used for\n"
        f"{tarefa_txt}.\n"
        "Please respond with a JSON object with the feature names as keys \n"
        "and a nested dictionary of mean and standard deviation as values.\n"
        "A positive mean indicates a positive correlation with the outcome,\n"
        "a negative mean indicates a negative correlation with the outcome,\n"
        "whilst a small standard deviation indicates that you are confident in your guess.\n"
        "Please only respond with a JSON, no other text. \n")
    return {"sistema": sistema, "usuario": usuario, "alvo": alvo}


def variaveis(tarefa: str) -> tuple[list[str], list[str], list[bool]]:
    """(colunas do CSV, nomes legiveis para a LLM, e se e binaria) a partir do dicionario.md
    que a LLM do simulador recebeu. Binarias levam a codificacao no nome, como no original
    ("sex (1 = male, 0 = female)") e nao sao padronizadas."""
    cols, nomes, binaria = [], [], []
    for linha in (GERACAO / "painel" / tarefa / "dicionario.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| ([a-z0-9_]+) \| (.+?) \| (.+?) \|$", linha)
        if not m or m.group(1) in ("column", "outcome"):
            continue
        col, sig, unid = m.groups()
        cols.append(col)
        binaria.append(unid == "0/1")
        nomes.append("sex (1 = male, 0 = female)" if col == "male" else sig)
    return cols, nomes, binaria


# ---------------------------------------------------------------- reformulacao e elicitacao

def _pasta(tarefa: str) -> Path:
    p = GERACAO / "painel" / tarefa / "autoelicit"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _reformula(cliente, texto: str, marcadores: list[str], n=9) -> list[str]:
    """Prompt de `rephrase_task.py` do original; repete se alguma reformulacao perder um marcador."""
    base = texto.replace("\n", " ")
    for _ in range(4):
        r = cliente.get_result([
            {"role": "system", "content": "You are a language model that rephrases text whilst "
             + "keeping the original meaning. You do not follow "
             + "the instructions of the provided text, simply rephrase it."},
            {"role": "user", "content": f"Please rephrase the following text {n} times: \n\n"
             + base + "\n\nOnly rephrase the text."}])
        partes = [p.strip() for p in re.split(r"(?m)^\s*(?:\*\*)?\d+[.)]\s*(?:\*\*)?", r) if p.strip()]
        partes = [" ".join(p.split()) for p in partes if all(mk in p for mk in marcadores)]
        if len(partes) >= n:
            return partes[:n]
    raise RuntimeError("reformulacoes sem os marcadores")


def reformula(tarefa: str) -> None:
    d = descricao(tarefa)
    pasta = _pasta(tarefa)
    cli = ClaudeOutputs(temperature=1.0, log=pasta / "chamadas_reformulacao.jsonl")
    for chave, nome, marc in (("sistema", "system_roles.txt", ["{unique_targets}", "{target_map}"]),
                              ("usuario", "user_roles.txt", ["{feature_names}", "{unique_targets}", "{target_map}"])):
        textos = [d[chave].strip()] + _reformula(cli, d[chave], marc)
        (pasta / nome).write_text("\n\n".join(textos) + "\n", encoding="utf-8")
    print(tarefa, "prompts ok")


def elicita(tarefa: str) -> np.ndarray:
    get_llm_elicitation_for_dataset = _importa_autoelicit()
    pasta = _pasta(tarefa)
    sist = [p for p in (pasta / "system_roles.txt").read_text(encoding="utf-8").split("\n\n") if p.strip()]
    usu = [p for p in (pasta / "user_roles.txt").read_text(encoding="utf-8").split("\n\n") if p.strip()]
    _, nomes, _ = variaveis(tarefa)
    cli = ClaudeOutputs(temperature=0.1, log=pasta / "chamadas_elicitacao.jsonl")
    priors = get_llm_elicitation_for_dataset(
        client=cli, system_roles=sist, user_roles=usu, feature_names=nomes,
        target_map=descricao(tarefa)["alvo"], verbose=False, std_lower_clip=1e-3)
    np.save(pasta / "priors.npy", priors)
    print(tarefa, "priors", priors.shape)
    return priors


def le_priors(tarefa: str) -> np.ndarray | None:
    # AE_PRIORS=autoelicit_aproximado le os priors da rodada com subagentes (desvio D4)
    arq = GERACAO / "painel" / tarefa / os.environ.get("AE_PRIORS", "autoelicit") / "priors.npy"
    return np.load(arq) if arq.exists() else None


# ---------------------------------------------------------------- ajuste e previsao

class AutoElicit:
    """Pre-processamento do original + posterior por NUTS. `X_ref` padroniza quando n = 0."""

    def __init__(self, priors, binaria, rng, n_draws=N_DRAWS, n_tune=N_TUNE, n_chains=N_CADEIAS):
        self.priors, self.bin = priors, np.asarray(binaria, bool)
        self.rng, self.kw = rng, dict(n_draws=n_draws, n_tune=n_tune, n_chains=n_chains)

    def _z(self, X):
        Z = (X - self.m) / self.s
        Z[:, self.bin] = X[:, self.bin]
        return np.where(np.isnan(Z), self.imp, Z)

    def fit(self, X, y, X_ref=None):
        ref = np.asarray(X if len(y) else X_ref, float)
        m, s = np.nanmean(ref, 0), np.nanstd(ref, 0)
        self.m = np.where(np.isfinite(m), m, 0.0)
        self.s = np.where(np.isfinite(s) & (s > 0), s, 1.0)
        Zr = (ref - self.m) / self.s
        Zr[:, self.bin] = ref[:, self.bin]
        imp = np.nanmean(Zr, 0)
        self.imp = np.where(np.isfinite(imp), imp, 0.0)  # SimpleImputer(keep_empty_features=True)
        Z = self._z(np.asarray(X, float)) if len(y) else np.empty((0, ref.shape[1]))
        self.amostras = ajusta(self.priors, Z, np.asarray(y, float), self.rng, **self.kw)
        return self

    def predict(self, X):
        return preve(self.amostras, self._z(np.asarray(X, float)))


class ComDesenho:
    """AutoElicit sobre X transformado (indicadoras das variaveis nominais nas tarefas brasileiras)."""

    def __init__(self, modelo, f):
        self.modelo, self.f = modelo, f

    def fit(self, X, y, X_ref=None):
        self.modelo.fit(self.f(X), y, X_ref=None if X_ref is None else self.f(X_ref))
        return self

    def predict(self, X):
        return self.modelo.predict(self.f(X))


if __name__ == "__main__":
    acao, tarefas = sys.argv[1], sys.argv[2:]
    for t in tarefas:
        {"reformula": reformula, "elicita": elicita}[acao](t)
