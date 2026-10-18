# Plano de análise confirmatória

> Congelado em 16/10/2026, **antes** de gerar as gerações 2 e 3 dos simuladores e antes de
> rodar o AutoElicit original e o YAIB oficial no MIMIC-IV 2.2. O commit que introduz este
> arquivo é a prova da data. Nada aqui muda depois de ver os resultados novos; desvios vão
> registrados na seção 8 com data e motivo.

## 1. Por que este plano existe

A geração 1 (11/10/2026) foi exploratória: a regra de coorte foi corrigida no meio, quatro
formas de escolher hiperparâmetros foram testadas sobre as mesmas coortes, e o concorrente
AutoElicit foi uma adaptação nossa. As hipóteses abaixo saem dessa exploração. O teste delas
é feito em **gerações novas** dos simuladores, escritas por instâncias novas da LLM com o
prompt congelado, que ninguém viu antes de rodar.

## 2. O que é fixo

| Item | Valor |
|---|---|
| Coortes | As 14 de `src/sintllm.py` (`PAINEL` + `14_uti_geral_yaib`), MIMIC-IV 3.1, regras do benchmark (predição às 24 h, só quem ainda estava na UTI às 30 h) |
| Prompt do gerador | `geracao/00_prompt_gerador.md`, entregue como `tarefa.md` na pasta da tarefa, idêntico ao da rodada 2 |
| LLM | Claude Opus 5.5 (`claude-opus-5-5`), uma instância nova por tarefa e por geração, restrita à própria pasta |
| Gerações confirmatórias | 2 e 3, em `geracao/painel_g2/` e `geracao/painel_g3/` |
| Avaliação | Validação cruzada estratificada 5×5, semente 0; mesmas dobras e subamostras para todos os braços e todas as gerações |
| Tamanhos de amostra real | 25, 50, 100, 200, 400, 800, 1600 e todos |
| Hiperparâmetros | Busca por validação interna, critério AUROC, grade e número de árvores do código atual |
| Métricas | AUROC (primária), AUPRC, Brier, slope de calibração |

## 3. Braços

| Braço | Descrição |
|---|---|
| A | XGBoost só em *n* reais |
| B | XGBoost só no sintético (n = 0) |
| T1 | B recalibrado em *n* reais |
| T2 | B com continuação de treino em *n* reais |
| S | Escore de sinais (direção de livro-texto de cada variável, da mesma instância) |
| C | XGBoost em *n* reais + 2.000 pacientes de uma cópula gaussiana ajustada nesses *n* |
| AE | AutoElicit original (`src/autoelicit_original.py`): 10×10 prompts, temperatura 0,1, mistura dos 100 priors, NUTS |

O braço P (nossa adaptação do AutoElicit) sai da análise confirmatória e fica só no apêndice,
identificado como adaptação.

## 4. Hipóteses

Unidade: diferença pareada por dobra (25 dobras) dentro de cada tarefa. "Coortes por doença" =
as 10 tarefas `01` a `10`.

| | Hipótese | Teste | Confirmada se |
|---|---|---|---|
| H1 | O sintético puro supera o real com 50 pacientes | AUROC(B) − AUROC(A, 50) | Média das 10 coortes por doença com IC 95% inferior > 0 |
| H2 | A transferência ajuda com pouco dado | AUROC(T2, 50) − AUROC(A, 50) | Idem, IC 95% inferior > 0 |
| H3 | A transferência não prejudica com todos os dados | AUROC(T2, todos) − AUROC(A, todos) | Idem, IC 95% inferior > −0,01 (não inferioridade) |
| H4 | O ganho vem do conhecimento, não de ter mais linhas | AUROC(T2, 50) − AUROC(C, 50) | Idem, IC 95% inferior > 0 |
| H5 | Recalibrar com 50 reais dá calibração ao menos tão boa quanto o real | Brier(T1, 50) − Brier(A, 50) | Idem, IC 95% superior < 0,005 |
| H6 | O simulador calibra melhor que o AutoElicit original sem dado real | Brier(B) − Brier(AE, 0) | Média das 14 tarefas com IC 95% superior < 0 |

Sem hipótese direcional para AUROC(B) contra AUROC(AE, 0): a exploração mostrou empate, e a
diferença é reportada com IC, nas 14 tarefas.

**Controles negativos:** readmissão em 30 dias: espera-se AUROC(B) < 0,65 e H3 sem ganho. UTI
> 7 dias é reportada, mas não é controle limpo (declarado desde a exploração).

**Descritivos, sem teste:** pacientes reais equivalentes (menor *n* em que A alcança B);
variação de AUROC(B) entre as três gerações por tarefa; resultado na tarefa com as 52
variáveis do YAIB.

## 5. Estatística

- **Dentro da tarefa:** média das 25 diferenças pareadas, com variância corrigida de Nadeau e
  Bengio (2003) para validação cruzada repetida: σ² · (1/25 + n_teste/n_treino), com
  n_teste/n_treino = 1/4. IC 95% pela t com 24 graus de liberdade.
- **Entre tarefas:** média simples das diferenças das tarefas; IC 95% pela t com (k − 1)
  graus de liberdade, tratando cada tarefa como uma observação.
- **Duas gerações:** cada hipótese é testada na geração 2 e na geração 3 separadamente. É
  **confirmada** se passar nas duas; **parcial** se passar em uma; **não confirmada** se não
  passar em nenhuma. A geração 1 é reportada ao lado, como exploratória.
- Sem correção de multiplicidade entre H1 a H6: são seis perguntas distintas, cada uma com a
  sua regra declarada aqui.

## 6. Benchmark externo

O YAIB oficial (código dos autores, `ricu` e LightGBM) roda no MIMIC-IV 2.2, a versão do
artigo, para conferir a reprodução do AUROC publicado (0,877). Critério: diferença absoluta
< 0,01. Não é hipótese do método; é verificação da coorte.

## 7. O que não está coberto

- Base nunca publicada (descarta memória da LLM sobre o MIMIC): fora do escopo deste paper,
  vai como limitação principal.
- Outras LLMs: fora do escopo.

## 8. Desvios

Todos registrados antes de existir qualquer resultado confirmatório. A primeira tentativa de
avaliação por dobra (geração 1, MIMIC-IV 3.1) foi interrompida em 16/10 sem gravar nenhum
arquivo em `resultados/confirmatorio/`.

**D1 (17/10/2026): versão do MIMIC-IV.** As coortes passam a ser extraídas do MIMIC-IV
**2.2**, a versão usada no artigo do YAIB, em vez da 3.1. Motivo: comparabilidade direta com o
benchmark. Mesmo código de extração (`sintllm.extrai`, `extrai_yaib`), só muda a fonte. Os
números exploratórios da geração 1 no 3.1 continuam no README como exploratórios.

**D2 (17/10/2026): AutoElicit.** O AutoElicit original exige chamar a LLM pela API com o papel
de sistema exato e temperatura 0,1. Não há acesso de API neste estudo (os simuladores foram
escritos por subagentes do Claude Code, que não permitem fixar temperatura). Rodá-lo pelos
subagentes não seria fiel ao protocolo dos autores. Por isso:

- H6 (AE no MIMIC) fica **não executada**; o código (`src/autoelicit_original.py`) está pronto
  e validado, e a hipótese será testada se houver acesso de API.
- A comparação com o AutoElicit passa a ser feita **no benchmark do próprio AutoElicit**: as
  bases de classificação do artigo com dado público (câncer de mama, doença cardíaca,
  hipotireoidismo), as mesmas 10 partições (`StratifiedShuffleSplit`, teste de 50%, semente
  do repositório), os mesmos pacientes vistos (n = 2, 5, 10, 20, 30, 40, 50) e os resultados
  **publicados** pelos autores para cada LLM (arquivos `results/elicitation/*` do repositório
  deles), além da regressão não informativa deles. Do nosso lado, uma instância nova do
  Claude Opus 5.5 escreve um simulador para cada base, com o mesmo prompt do painel adaptado
  só no que a base exige (sem faltantes e sem janela de UTI), sem ver dado. Comparação
  **descritiva**, sem hipótese direcional: as LLMs diferem (GPT/Llama/Qwen/DeepSeek do lado
  deles, Claude do nosso), e isso vai declarado.

**D2a (17/10/2026): protocolo da comparação no benchmark do AutoElicit**, fixado antes de
gerar os simuladores dessas bases.

- **Código e dados dos autores**, commit `568bdc9` do repositório
  `alexcapstick/llm-elicited-priors`, cópia em `05_Dados_e_Modelos/AutoElicit_benchmark/src`:
  carregadores (`llm_elicited_priors/datasets.py`), partições e subamostras exatamente como em
  `llm_prior_vs_no_prior.py` (semente 2; `StratifiedShuffleSplit`, 10 partições, teste de 50%;
  n vistos 2, 5, 10, 20, 30, 40, 50 por `sklearn.utils.resample` estratificado).
- **Bases:** câncer de mama e doença cardíaca (primárias); hipotireoidismo (secundária, ver
  abaixo). A ITU em demência (privada) e as bases de regressão ficam de fora.
- **Comparadores:** os resultados publicados pelos autores para cada LLM e para a regressão não
  informativa (`results/elicitation/*`), por partição e por n: AUC (`average_auc`) e acurácia
  (`average_accuracy`).
- **Nossos braços:** B (XGBoost só no sintético, n = 0, hiperparâmetros por validação interna
  no sintético); T2 (continuação de treino nos n vistos); T1 (recalibração nos n vistos);
  A (XGBoost só nos n vistos). Quando os n vistos têm menos de 3 casos de alguma classe, a
  validação interna é impossível: T2 e T1 ficam iguais a B, e A usa os hiperparâmetros fixos
  (`PARAMS`, 50 árvores).
- **Métricas:** AUC sobre a probabilidade prevista (como eles, que usam a média da preditiva) e
  acurácia com limiar 0,5.
- **Resumo:** média nas 10 partições; diferença pareada por partição contra cada comparador,
  com IC 95% pela t corrigida de Nadeau e Bengio (razão teste/treino = 1). Descritivo.
- **Hipotireoidismo:** os exames estão na escala reescalada do arquivo `ann-train` do UCI, sem
  fator documentado; um simulador em unidades clínicas não é comparável a ela. Nessa base, e
  só nela, cada variável é padronizada (z) separadamente: no sintético, com a média e o
  desvio do próprio sintético; no real, com a média e o desvio das 75 linhas de treino da
  partição, **sem o rótulo**. É informação que o AutoElicit não usa (ele padroniza só com os n
  vistos); por isso a base é secundária e nenhuma conclusão depende dela.
- **Memória da LLM:** as três bases são públicas e muito citadas; tanto a nossa LLM quanto as
  deles podem tê-las visto. Declarado como limitação comum aos dois métodos.

**D4 (17/10/2026, antes de qualquer resultado do AutoElicit no MIMIC): H6 executada com
cliente aproximado.** Sem acesso de API, o AutoElicit roda no MIMIC-IV 2.2 com instâncias do
Claude Opus 5.5 (subagentes) no papel da LLM: cada instância recebe só o papel de sistema e o
pedido do usuário de uma elicitação e devolve a resposta, sem ver dado. Mantêm-se: os prompts
no molde dos autores, as reformulações feitas pela LLM com o prompt `rephrase_task.py`, a
função de leitura das respostas do pacote `autoelicit`, a mistura dos priors com pesos
Dirichlet(1), a padronização e imputação do original e o NUTS validado. Mudam: temperatura
(a padrão dos subagentes, não 0,1) e **10 pares de prompts por tarefa** (a diagonal da grade
10 × 10) em vez de 100. Tamanhos avaliados: n = 0, 50 e todos, nas mesmas dobras. H6 é testada
com a regra original; o resultado é rotulado "AutoElicit, cliente aproximado" e a comparação fiel
continua sendo a do benchmark dos autores (D2a). Distribuição das chamadas: uma instância por
reformulação de tarefa (2 chamadas cada) e, para a elicitação, 10 instâncias, a instância *i*
respondendo ao par *i* de todas as 14 tarefas; assim as 10 respostas de uma mesma tarefa vêm de
10 instâncias distintas.

**D3 (16 e 17/10/2026): higiene das instâncias.** Algumas instâncias das gerações 2 e 3
gravaram scripts de checagem na pasta temporária da sessão (fora da pasta de trabalho), e duas
listaram essa pasta, vendo apenas nomes de arquivos; todas relatam não ter aberto dado de
paciente nem resultados. Os arquivos com resultados do dado real foram retirados dessa pasta
em 16/10. As instâncias relançadas a partir de então recebem, além do `tarefa.md`, a instrução
de manter todo arquivo dentro da própria pasta. Sete instâncias da geração 3 caíram por falha
de comunicação com a API; os arquivos parciais foram apagados e cada uma foi relançada do zero.
A auditoria das transcrições está em `geracao/auditoria.md`.
