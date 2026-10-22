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

**D5 (18/10/2026, antes de qualquer resultado do AutoElicit pela API): H6 executada pela API,
grade completa.** Com chave de API da conta pessoal do autor, o AutoElicit roda no MIMIC-IV 2.2
com o cliente do próprio pacote reproduzido para a API da Anthropic: uma chamada por
elicitação com o papel de sistema como `system` e o pedido como única mensagem do usuário, sem
nenhum outro contexto; modelo `claude-opus-5-5` (o mesmo que escreveu os simuladores),
parâmetros padrão da API (o modelo não aceita `temperature`; o raciocínio adaptativo não pode
ser desligado; esforço padrão), `max_tokens` 16.000, via API de lotes. As reformulações (9 do
papel de sistema e 9 do pedido por tarefa) são refeitas pela API com o mesmo prompt de
reformulação, e a elicitação usa a **grade completa de 10 × 10 = 100 pares** por tarefa, na
ordem do `itertools.product` do original. Respostas que a função de leitura do pacote não
consegue ler são pedidas de novo, até 3 tentativas (como `try_again_on_error`). Tudo o mais
como em D4 (mistura, padronização, NUTS, n = 0, 50 e todos, mesmas dobras). A única diferença
que resta em relação ao protocolo dos autores é a temperatura 0,1, que o modelo não expõe.
**Esta passa a ser a análise principal da H6**; a rodada de D4 (subagentes, 10 pares) fica
como análise de sensibilidade.

*Nota de execução (18/10/2026, depois das respostas da API e antes de qualquer ajuste do
modelo):* a função `get_llm_elicitation_for_dataset` do pacote tem `priors.append(prior)` dentro
do laço de repetição; quando uma resposta não é lida e o pacote pede de novo, ela acrescenta uma
cópia do prior do par anterior (uma tarefa ficou com 101 priors). Seguimos a intenção declarada
pelos autores, um prior por par: a função do pacote é chamada um par por vez, o que elimina a
cópia. Algumas respostas trazem um prior para o intercepto além das variáveis; o casamento de
nomes do pacote (`find_best_matches`) então falha, e num par de AVC as 3 tentativas do pacote
falharam, o que no código original interrompe a rodada; repetir não resolveu (o mesmo par
trouxe o intercepto em 10 de 10 respostas). Regra adotada, igual para todas as respostas: antes
da leitura do pacote, uma chave de intercepto (`intercept`, `bias`) é retirada do JSON. O
AutoElicit não usa o intercepto da LLM (o dele é N(0, 1)), então nada do método muda; aplicar a
regra a todas evita escolher respostas por repetição. Resultado: 25 das 1.400 respostas tinham
a chave; as 1.400 foram lidas na primeira tentativa, todos os priors vêm do lote e nenhuma
repetição entrou (as chamadas extras feitas antes da regra estão em
`geracao/autoelicit_mimic_api/chamadas_extra.jsonl` e não foram usadas). Contagem por tarefa em
`resumo_priors.json`.

**D6 (18/10/2026, antes de qualquer resultado dos braços M e R): duas hipóteses acrescentadas
a pedido do autor.** Registradas depois dos resultados de H1–H5 e relatadas como hipóteses
acrescentadas, não como parte do plano original. Mesmas dobras, gerações 2 e 3, 10 coortes por
doença, IC 95% pela *t* entre tarefas com Nadeau–Bengio dentro da tarefa; confirmada se passar
nas duas gerações.

- **H7: manter o sintético quando há todos os dados reais.** Braço **M**: XGBoost treinado em
  todos os pacientes reais do fold de treino mais o mesmo número de pacientes sintéticos
  (subamostra aleatória dos 20.000 do simulador, no máximo 20.000), proporção 1:1. Hiperparâmetros
  pela mesma busca, com a validação interna feita só em pacientes reais (o sintético entra só na
  parte de treino de cada divisão, como na cópula), grade de árvores do sintético. Regra: AUROC
  M(todos) − A(todos), limite inferior do IC 95% > 0. Descritivo: M(todos) − T2(todos) e Brier.
- **H8: a LLM escreve as linhas em vez de escrever o simulador.** Braço **R**: o mesmo modelo
  (`claude-opus-5-5`, API de lotes, parâmetros padrão, sem ferramentas) recebe o mesmo
  `dicionario.md` e as mesmas regras de só usar o próprio conhecimento, e escreve os pacientes
  diretamente em CSV: 10 chamadas independentes de 100 pacientes por tarefa e geração. Limpeza
  fixa: descarta linha com número errado de campos, valor não numérico ou desfecho fora de 0/1;
  valor fora de faixa é mantido; chamada que falha é repetida uma vez (alterado em 18/10/2026, antes
  das respostas: por decisão do autor de não gastar mais com a API, chamadas que falham não são
  repetidas e o número de linhas de R é o que vier). XGBoost treinado nessas
  linhas como o braço B. Comparador **B_R**: o mesmo XGBoost treinado numa subamostra aleatória
  do simulador do mesmo tamanho que R. Regra: AUROC B_R(0) − R(0), limite inferior do IC 95% > 0
  (as regras do simulador valem mais que linhas escritas, com o mesmo número de linhas).
  Descritivos: Brier, taxa do desfecho, % de vazios por coluna e linhas duplicadas em R; e B(0)
  com as 20.000 linhas, que mostra o ganho de escala que só o simulador permite.

**D7 (19/10/2026, antes de qualquer resultado): H7b, mais sintético além dos 20.000 com todos os
reais.** O autor esclareceu que a pergunta da H7 era esta: com todos os pacientes reais, acrescentar
mais sintético que os 20.000 ajuda? A H7 1:1 (D6) continua relatada como foi feita. Braços
**M20k, M50k, M100k**: XGBoost treinado em todos os pacientes reais do fold de treino mais 20.000,
50.000 ou 100.000 pacientes do simulador, sem peso (o simulador de cada tarefa e geração roda de
novo para 50.000 e 100.000, sem nenhuma chamada à LLM). Hiperparâmetros: os do braço B, escolhidos
só no sintético (sem paciente real), para caber no tempo de máquina. Mesmas dobras, gerações 2 e 3,
10 coortes por doença. Regra: **H7b**, AUROC M100k(todos) − M20k(todos), limite inferior do IC 95%
> 0 nas duas gerações (mais sintético ajuda). Descritivos: cada M_N − A(todos), M_N − T2(todos) e
Brier.

**D8 (19/10/2026, antes de qualquer chamada): gerações confirmatórias pela API, versão fixada.**
A pedido do autor, para que a geração seja reproduzível num artigo publicado, duas novas gerações
(g4 e g5) são escritas pela API conforme `docs/06_protocolo_geracao_api.md` e passam a ser as
gerações confirmatórias, com H1–H8 e H7b e as mesmas regras; g2 e g3 (subagentes) passam a análise
de sensibilidade.

**D9 (19/10/2026): um simulador e uma elicitação na análise principal.** Por decisão do autor, a
análise principal passa a usar **um simulador por tarefa**, o da primeira geração escrita pela API
(MIMIC g4; Brasil g3), e **uma elicitação** do AutoElicit (a feita pela API, D5 e B2), em vez da
regra de duas gerações. A geração foi escolhida **pela ordem**, não pelo resultado. A decisão veio
depois de vistos os resultados das duas gerações da API no MIMIC; nelas, o veredito de todas as
hipóteses foi o mesmo, de modo que a escolha não muda nenhuma conclusão do MIMIC. No Brasil, a
decisão veio antes dos resultados finais da g3. A segunda geração da API e as gerações escritas
pela interface ficam no material suplementar como análise de robustez. O AutoElicit passa a ser
avaliado em toda a escada de pacientes reais (25, 50, 100, 200, 400, 800, 1.600 e todos), como o
simulador; os tamanhos novos usam os mesmos priors (sem nova chamada à LLM).

**D10 (22/10/2026, antes de gerar): segunda LLM, aberta e local (exploratória).** Para a limitação
"uma LLM só", os simuladores das 14 tarefas são escritos também pelo **Gemma 4 12B instruct (QAT,
Q4_0; `gemma-4-12B-it-QAT-GGUF`, 11,9 bilhões de parâmetros)**, servido por llama.cpp num servidor do
laboratório (10.60.100.7), com o mesmo pedido, a mesma validação automática, até 2 correções e sem
seleção por resultado. Diferenças fixadas: raciocínio desligado (`enable_thinking: false`; com ele, o
modelo não termina nem uma tarefa trivial), temperatura 0,2 e semente 0 (este servidor aceita), saída
estruturada pelo mesmo esquema. Geração **g6**. Antes deste registro, uma sondagem com 2 tarefas (embolia
pulmonar e leishmaniose) já tinha sido vista: os dois simuladores foram válidos e deram AUROC 0,822 e
0,675 sem dado real; um Gemma 4 E2B (cerca de 2 bilhões) não produziu nenhum simulador válido. Avaliação:
os mesmos braços que dependem do simulador (sinais, só simulador, recalibração, treino continuado) e as
comparações 1 a 6; relatada como análise exploratória, não confirmatória.

**D11 (22/10/2026, pós-hoc, depois de ver os primeiros resultados da g6): mistura de dois
simuladores (exploratória).** Pergunta do pesquisador: juntar metade dos pacientes simulados do
Claude e metade do Gemma ajuda? Geração **g7** = 10.000 pacientes sorteados (semente 0) do conjunto
da g4 + 10.000 da g6, embaralhados, mesmas 14 tarefas, nenhuma chamada nova de LLM. Sinais: os da
g4 (o braço de sinais não é relatado para a g7). Avaliação: só simulador, recalibração e treino
continuado em toda a escada, comparados com a g4 e a g6. Decidida depois de ver 7 tarefas da g6,
por isso relatada como exploratória e pós-hoc.

**D3 (16 e 17/10/2026): higiene das instâncias.** Algumas instâncias das gerações 2 e 3
gravaram scripts de checagem na pasta temporária da sessão (fora da pasta de trabalho), e duas
listaram essa pasta, vendo apenas nomes de arquivos; todas relatam não ter aberto dado de
paciente nem resultados. Os arquivos com resultados do dado real foram retirados dessa pasta
em 16/10. As instâncias relançadas a partir de então recebem, além do `tarefa.md`, a instrução
de manter todo arquivo dentro da própria pasta. Sete instâncias da geração 3 caíram por falha
de comunicação com a API; os arquivos parciais foram apagados e cada uma foi relançada do zero.
A auditoria das transcrições está em `geracao/auditoria.md`.
