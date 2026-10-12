# Prompt do gerador (congelado em 11/10/2026)

> Nota de contexto: este é o texto exato enviado a cada instância da LLM no painel de 12
> tarefas. Só muda `<pasta da tarefa>`. A descrição da população e do desfecho fica em
> `painel/<tarefa>/dicionario.md`, que a instância lê. O texto está em inglês porque é o
> artefato experimental; não editar sem registrar nova versão.

- Uma instância nova por tarefa, sem contexto de outras tarefas nem desta conversa.
- A instância não recebe a taxa do desfecho, as distribuições nem a taxa de exames faltantes.
- Modelo usado: Claude Opus 5.5 (`claude-opus-5-5`), via subagente do Claude Code.

```text
You are helping with a research study on whether clinical knowledge held by a language model can be turned into synthetic tabular training data.

Your working folder is: <pasta da tarefa>
Read the specification `dicionario.md` in that folder.

Task: write a Python simulator that samples synthetic patients for that cohort, using ONLY your own clinical knowledge. Design it as a small generative/causal model:
1. Latent factors first (for example case mix and subtypes within this population, severity, organ dysfunctions, comorbid state).
2. Laboratory values conditional on those latents, with realistic right-skewed distributions, correlations between labs and plausible physiological bounds.
3. The outcome as a probabilistic function of the latent state and the labs. The outcome rate and all distributions are your decision from what you know.
4. A test-ordering model: each lab can be "not measured" in the window (empty cell). Decide, test by test, the probability that it is measured as a function of the latent state, from what you know of ordering practice: which tests are part of routine panels and drawn together (so they go missing together), which are ordered only on suspicion, and how suspicion relates to how sick the patient is. Use a separate random stream for the ordering model.

Hard rules:
- Do NOT read, list, or search any file or directory outside your working folder, and do not use the web. There is a real patient dataset on this machine that you must not touch; the whole point is that the simulator is knowledge-only.
- Use only the Python standard library and numpy (run with `python`, Python 3.11). No pandas.
- Fixed seed, deterministic output.

Deliverables, all inside your working folder:
1. `simulador.py` — `python simulador.py 20000 saida.csv` writes N rows with the exact header and column order of the specification; unmeasured labs are empty cells; age, male and outcome are never empty.
2. `sint.csv` — run the simulator to produce 20000 rows and check that it loads.
3. `sinais.json` — a JSON object mapping each of the 21 predictor columns to 1, -1 or 0: your textbook expectation of the direction of its association with the outcome in this cohort (1 = higher value means higher risk, -1 = higher value means lower risk, 0 = no clear direction). Example: {"age": 1, "male": 0, ...}.

Report back briefly: the latent structure, the outcome rate that came out, the percent of empty cells per column, and the main prognostic relationships you encoded. Do not paste rows.
```

## Segunda rodada (regras do benchmark)

O texto do prompt é o mesmo. Mudou só o `dicionario.md` de cada tarefa: a população passou a
ser "pacientes que ainda estavam na UTI 30 horas após a entrada" e a janela das variáveis
passou a ser "as primeiras 24 horas após a entrada na UTI". Foi acrescentada a tarefa
`13_uti_geral`. Nesta rodada, o prompt foi entregue a cada instância como um arquivo
(`tarefa.md`) dentro da pasta da tarefa, e não no corpo da mensagem; o conteúdo é idêntico.
Os sintéticos da primeira rodada estão na tag `v1-janela-com-obitos-precoces`.

## Diferença em relação ao piloto de pancreatite

No piloto, o simulador foi pedido em duas etapas (primeiro valores e desfecho, depois o
modelo de solicitação de exames) e a coluna do desfecho se chamava `died`. No painel, tudo é
pedido de uma vez e a coluna se chama `outcome`. A pancreatite foi a tarefa de
desenvolvimento do prompt e não conta como evidência confirmatória.
