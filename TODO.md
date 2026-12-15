# TODO, llm-clinical-simulators

Simuladores LLM tabulares sobre MIMIC-IV e BR-HealthBench; manuscrito único em `docs/07_manuscrito.md`, com números gerados por `src/numeros_paper.py`. Estado montado em 2026-12-15 a partir do README (status de 20/10/2026) e do histórico git; conferir antes de agir.

---

## STATUS ATUAL DO ROADMAP

### Concluido e deployado
- [x] **Manuscrito único, MIMIC-IV mais BR-HealthBench** (`docs/07_manuscrito.md`; estado de 20/10/2026 no README).
- [x] **Segunda LLM (Gemma 4 12B local) e mistura meio a meio** (commit `a318e4f`).
- [x] **Mapas de calor por tarefa vão para o suplementar, Figuras S1 e S2** (commit `ea59e72`).
- [x] **Segunda LLM e mistura saem do corpo para o Arquivo Suplementar S3** (commit `6b71987`, 2026-10-22, último da main).

### EM PROGRESSO (parado aqui, para retomar)
- [ ] **Autores do manuscrito**: o README diz que falta preencher; `docs/07_manuscrito.md` lista só uma pessoa na linha "Authors" (a conferir se é a lista final).
  - **Como retomar:** `cd ~/Projetos/llm-clinical-simulators && grep -n "Authors" docs/07_manuscrito.md`

### PROXIMOS PASSOS NA ORDEM
- [ ] **YAIB oficial no MIMIC-IV 2.2 ou extração própria**: o import do chartevents precisa de dezenas de GB de disco temporário e não coube na máquina; o paper usa a extração própria das 52 variáveis no 2.2 e o pipeline oficial rodado no 3.1. Fonte: README.md, "Próximo passo bloqueante".
- [ ] **Trazer para a main as sugestões de 25/10** (`benchmark_br/docs/03_sugestoes_2026-10-25.md`): o arquivo existe só na branch `docs/sugestoes-benchmark-2026-10-25` (commit `6af230e`). Repositório da org labdaps: só por PR, com ok do Fabiano.
- [ ] **Conferir o status do README**: ele traz a data de 20/10/2026 e os últimos commits da main são de 22/10/2026 (segunda LLM e suplementar).

---

## INFRA
- Repositório: labdaps/llm-clinical-simulators (org labdaps). Sem CI e sem deploy.
- Dados reais fora do repo; `MIMIC_IV_DIR` e `SINT_LLM_REAL_DIR` apontam, por padrão em `src/numeros_paper.py`, para pastas de Windows (a conferir no Mac).
- Geração: Claude Opus 5.5 (`claude-opus-5-5`), uma instância por tarefa, em 11/10/2026; gasto com a API de US$ 71,51 (README).

## HISTORICO
- 2026-12-15: TODO.md, BACKLOG.md e CLAUDE.md criados pela auditoria de estrutura (branch organiza/2026-12-15). Sem conteúdo anterior a preservar: o repositório não tinha TODO, BACKLOG nem CLAUDE.md.
