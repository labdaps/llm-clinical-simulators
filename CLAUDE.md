# llm-clinical-simulators

## Estado e turno da noite
- Estado: ler TODO.md (EM PROGRESSO, depois PROXIMOS PASSOS NA ORDEM) e BACKLOG.md na raiz antes de agir. A /stop atualiza o TODO.md.
- Turno da noite (/night-review): branch noite/AAAA-MM-DD, relatório NOITE-AAAA-MM-DD.md na raiz, só commit local.
- Push de branch própria e PR em rascunho, quando o Fabiano pediu o trabalho: ok. Push na main, merge, deploy, publicação e envio externo: só com ok explícito dele (no turno da noite, nada disso).
- Segredo, .env e dado de paciente nunca entram em TODO, BACKLOG, CLAUDE.md ou relatório.

## Sobre
Simuladores tabulares escritos por LLM (a LLM recebe só o dicionário de variáveis e a descrição da população e escreve um simulador em Python) para prever desfechos clínicos no MIMIC-IV e no BR-HealthBench (`benchmark_br/`, dados públicos brasileiros). Pergunta do projeto: quantos pacientes reais o conhecimento clínico da LLM vale.
- Manuscrito único em `docs/07_manuscrito.md`; os números saem de `src/numeros_paper.py`.
- Dado real (MIMIC-IV e derivados) fica fora do repositório (termo do PhysioNet); o `.gitignore` bloqueia esses arquivos. Não enviar registro do MIMIC a serviço de LLM. Os arquivos de `geracao/` são sintéticos.
- Repositório da org labdaps: mudança só por PR na org.

## Comandos
- `pip install -r requirements.txt` (numpy, pandas, xgboost, matplotlib, jupyter); `jupyter lab notebooks/`.
- `python src/sintllm.py avalia 13_uti_geral`: recalcula uma tarefa em paralelo, fora do notebook.
- `python src/numeros_paper.py`: gera `resultados/tabelas/paper_*.csv` e `paper_numeros.json`. Os caminhos padrão de `MIMIC_IV_DIR` e `SINT_LLM_REAL_DIR` apontam para uma pasta de Windows; no Mac, definir as duas variáveis antes de rodar.
- Notebooks 01 e 02 exigem o MIMIC-IV (`MIMIC_IV_DIR` e `SINT_LLM_REAL_DIR`); 03 e 04 rodam sem ele.
- Benchmark brasileiro, a partir de `benchmark_br/`: `python src/baixa_dados.py`, `python src/tarefas.py constroi`, `python src/linhas_de_base.py`, `python src/tabelas.py` (variável `BENCH_BR_DADOS`).
- Não há suíte de testes no repositório.

## Estrutura
- `src/`: código (`sintllm.py` extração, métricas e avaliação; `confirmatorio*.py`; `gera_api.py`, `gera_gemma.py`; `numeros_paper.py`).
- `geracao/`: prompt gerador congelado e o que cada instância da LLM recebeu e entregou.
- `resultados/`: só agregados (métricas, tabelas, figuras).
- `docs/`: revisão da literatura, planos (`02_plano_confirmatorio.md`, `04_plano_brasil.md`, `06_protocolo_geracao_api.md`), manuscritos (07 é o vigente; 03 e 05 são registro) e `08_suplementar_segunda_llm.md`.
- `notebooks/` e `benchmark_br/` (README próprio).
