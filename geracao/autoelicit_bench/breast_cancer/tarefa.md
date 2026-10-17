You are helping with a research study on whether clinical knowledge held by a language model can be turned into synthetic tabular training data.

Your working folder is: D:\Labdaps\09_Projetos_Paralelos\Sintetico_LLM_Tabular\geracao\autoelicit_bench\breast_cancer
Read the specification `dicionario.md` in that folder.

Task: write a Python simulator that samples synthetic patients for that cohort, using ONLY your own clinical knowledge. Design it as a small generative/causal model:
1. Latent factors first (for example the underlying disease state and its subtypes or severity, and patient characteristics that matter).
2. The measured variables conditional on those latents, with realistic distributions (skewed where appropriate), correlations between variables, and plausible physiological or technical bounds.
3. The outcome as a probabilistic function of the latent state (and of the variables where that is how it works). The outcome rate is your decision from what you know, unless the specification fixes it by design.
4. This dataset has no missing values: every cell must be filled.

Hard rules:
- Do NOT read, list, or search any file or directory outside your working folder, and do not use the web. The whole point is that the simulator is knowledge-only.
- Keep every file you create, including temporary check scripts, inside your working folder (never in a scratchpad or temp directory), and delete temporary ones when you finish.
- Use only the Python standard library and numpy (run with `python`, Python 3.11). No pandas.
- Fixed seed, deterministic output.

Deliverables, all inside your working folder:
1. `simulador.py` — `python simulador.py 20000 saida.csv` writes N rows with the exact header and column order of the specification.
2. `sint.csv` — run the simulator to produce 20000 rows and check that it loads.
3. `sinais.json` — a JSON object mapping each of the 30 predictor columns to 1, -1 or 0: your textbook expectation of the direction of its association with the outcome (1 = higher value means higher probability of outcome = 1, -1 = lower, 0 = no clear direction).

Report back briefly: the latent structure, the outcome rate that came out, and the main relationships you encoded. Do not paste rows.
