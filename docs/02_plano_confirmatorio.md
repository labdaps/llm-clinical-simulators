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

**D3 (16 e 17/10/2026): higiene das instâncias.** Algumas instâncias das gerações 2 e 3
gravaram scripts de checagem na pasta temporária da sessão (fora da pasta de trabalho), e duas
listaram essa pasta, vendo apenas nomes de arquivos; todas relatam não ter aberto dado de
paciente nem resultados. Os arquivos com resultados do dado real foram retirados dessa pasta
em 16/10. As instâncias relançadas a partir de então recebem, além do `tarefa.md`, a instrução
de manter todo arquivo dentro da própria pasta. Sete instâncias da geração 3 caíram por falha
de comunicação com a API; os arquivos parciais foram apagados e cada uma foi relançada do zero.
A auditoria das transcrições está em `geracao/auditoria.md`.
