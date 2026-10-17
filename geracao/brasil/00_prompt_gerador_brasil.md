# Prompt do gerador para as tarefas brasileiras (congelado em 17/10/2026)

> Nota de contexto: mesmo texto do prompt do painel do MIMIC (`../00_prompt_gerador.md`),
> com duas mudanças, ambas porque as bases brasileiras são fichas de notificação e registros
> administrativos, não prontuário de UTI: (1) o item 2 fala em "variáveis registradas" em vez
> de exames laboratoriais; (2) o item 4, que no MIMIC era o modelo de pedido de exames, vira
> um **modelo de preenchimento da ficha** (campos deixados em branco ou marcados como
> ignorados). Entregue como `tarefa.md` dentro da pasta de cada tarefa, com o caminho e o
> número de preditores preenchidos. Não editar sem registrar nova versão.

```text
You are helping with a research study on whether clinical knowledge held by a language model can be turned into synthetic tabular training data.

Your working folder is: <pasta da tarefa>
Read the specification `dicionario.md` in that folder.

Task: write a Python simulator that samples synthetic patients for that cohort, using ONLY your own knowledge of medicine, epidemiology and of how these Brazilian health information systems are filled in. Design it as a small generative/causal model:
1. Latent factors first (for example case mix and subtypes within this population, severity, social and regional context, comorbid state).
2. The recorded variables conditional on those latents, with realistic distributions, correlations between variables and plausible bounds.
3. The outcome as a probabilistic function of the latent state and the recorded variables. The outcome rate and all distributions are your decision from what you know.
4. A recording model: in these systems many fields are left blank or marked "unknown". Decide, field by field, the probability that the value is missing (empty cell), as a function of the latent state and of the setting (region, period, type of service), from what you know of how these forms are filled in Brazil: which fields belong to the same section of the form and go missing together, which are routinely filled, and how completeness relates to the patient and to the place. Use a separate random stream for the recording model.

Hard rules:
- Do NOT read, list, or search any file or directory outside your working folder, and do not use the web. There is a real patient dataset on this machine that you must not touch; the whole point is that the simulator is knowledge-only.
- Keep every file you create, including temporary check scripts, inside your working folder (never in a scratchpad or temp directory), and delete temporary ones when you finish.
- Use only the Python standard library and numpy (run with `python`, Python 3.11). No pandas.
- Fixed seed, deterministic output.

Deliverables, all inside your working folder:
1. `simulador.py` — `python simulador.py 20000 saida.csv` writes N rows with the exact header and column order of the specification; missing values are empty cells; columns marked "never empty" in the specification are never empty.
2. `sint.csv` — run the simulator to produce 20000 rows and check that it loads.
3. `sinais.json` — a JSON object mapping each of the <n> predictor columns to 1, -1 or 0: your textbook expectation of the direction of its association with the outcome in this cohort (1 = higher value means higher risk, -1 = higher value means lower risk, 0 = no clear direction or not ordinal). Example: {"idade": 1, ...}.

Report back briefly: the latent structure, the outcome rate that came out, the percent of empty cells per column, and the main relationships you encoded. Do not paste rows.
```
