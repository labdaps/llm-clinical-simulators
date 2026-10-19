# Protocolo: geração dos simuladores pela API, com versão fixada

> **Status (19/10/2026):** registrado antes de qualquer chamada de geração. Vale para os dois papers
> (MIMIC-IV, `02_plano_confirmatorio.md`, desvio D8; Brasil, `04_plano_brasil.md`, desvio B5). O
> commit que introduz este arquivo é a prova da data.

## 1. Por que

As gerações 1 a 3 (MIMIC) e 1 e 2 (Brasil) foram escritas por subagentes do Claude Code: o modelo
era o Opus 5.5, mas o prompt de sistema, as ferramentas e a versão do ambiente não ficam
registrados nem podem ser fixados. Para um artigo publicado, a geração tem de ser reproduzível por
terceiros: mesmo modelo identificado, mesmo pedido, sem nada além do pedido no contexto, e todo o
material arquivado.

## 2. O que muda e o que não muda

- **Modelo:** `claude-opus-5-5` pela API da Anthropic (Message Batches), conta pessoal do autor. Antes
  da geração, o identificador é conferido pela API de modelos (`id`, `created_at`); cada resposta
  arquiva o campo `model`, o identificador da requisição, a data e o uso de tokens.
- **Parâmetros:** `max_tokens` 64.000; `output_config.effort` = `high`, fixado explicitamente (o
  padrão do modelo é `medium`); raciocínio adaptativo (não pode ser desligado neste modelo); sem
  `temperature` (não aceito pelo modelo); sem ferramentas; saída estruturada (JSON Schema) com três
  campos: o programa (`simulador_py`), as direções esperadas (`sinais`, uma por preditor, −1, 0 ou 1)
  e um relato curto (`relato`).
- **Pedido:** o mesmo `tarefa.md` das gerações anteriores, com só três mudanças: (a) o `dicionario.md`
  vai no próprio texto, no lugar de "leia o arquivo"; (b) saem as instruções sobre pasta e arquivos,
  que não se aplicam sem ferramentas; (c) as entregas passam a ser os campos do JSON, e a LLM não
  roda o programa. O texto da tarefa (fatores latentes, variáveis, desfecho, modelo de solicitação
  de exames ou de preenchimento, só biblioteca padrão e numpy, semente fixa, saída determinística)
  é copiado sem alteração. Nenhum número do dado real entra no pedido.
- **Não muda:** tarefas, dicionários, avaliação, braços, hipóteses e regras de decisão.

## 3. Validação automática (fixada antes)

O programa devolvido roda localmente (`python simulador.py 20000 sint.csv`, limite de 10 minutos) e
precisa: (1) terminar sem erro; (2) gravar o cabeçalho exato do dicionário, na ordem; (3) gravar
20.000 linhas; (4) desfecho só 0 ou 1; (5) nenhuma célula vazia nas colunas "never empty"
(MIMIC: `age`, `male`, `outcome`; Brasil: as marcadas assim no dicionário); (6) valores numéricos;
(7) ser determinístico (duas execuções com o mesmo SHA-256); e `sinais` tem de cobrir todos os
preditores. Se alguma falhar, a mesma conversa recebe **só a mensagem de erro** da verificação (sem
nenhum dado) e a LLM devolve o programa corrigido; no máximo **2 rodadas de correção**. Se ainda
falhar, a tarefa é relatada como falha de geração e fica fora da geração (sem substituição).

## 4. Sem seleção por resultado

Fica o primeiro simulador válido de cada tarefa e geração. Nenhum simulador é refeito, trocado ou
descartado por causa do desempenho. A avaliação só começa depois que as duas gerações estiverem
fechadas e arquivadas.

## 5. Gerações e análise

- Duas gerações independentes pela API, em chamadas separadas sem contexto compartilhado: **MIMIC
  g4 e g5** (14 tarefas cada) e **Brasil g3 e g4** (7 tarefas cada); 42 simuladores.
- Estas passam a ser as **gerações confirmatórias** dos dois papers: H1–H8 e H7b com as mesmas
  regras, confirmada se passar nas duas. Braços que dependem do simulador (S, B, T1, T2, M, M20k a
  M100k, B_R) rodam de novo; os que não dependem (A, C, AE, e as linhas R escritas pela LLM) são
  reaproveitados, nas mesmas dobras.
- As gerações escritas pela interface (MIMIC g2 e g3; Brasil g1 e g2) passam a **análise de
  sensibilidade**, relatada ao lado; a geração 1 do MIMIC continua exploratória.

## 5a. Alteração posterior (D9, B6)

Depois de geradas as duas gerações, o autor decidiu usar na análise principal só a primeira (MIMIC
g4; Brasil g3), escolhida pela ordem; a segunda fica como robustez no material suplementar.

## 6. Arquivamento e custo

Para cada simulador: pedido completo, todas as respostas (incluindo as de correção), mensagens de
erro, `simulador.py`, `sinais.json`, SHA-256 do `sint.csv` e uso de tokens, em
`geracao/api/<base>/g<g>/<tarefa>/`. Custo registrado; teto de US$ 40 autorizado pelo autor, com
parada antes de ultrapassar.

## 7. Limitações declaradas

A temperatura não é ajustável neste modelo: uma nova execução do mesmo pedido produz outro
simulador. O que se reproduz é o procedimento; os simuladores gerados ficam arquivados e são
determinísticos, então os dados sintéticos e os resultados se reproduzem exatamente a partir deles.
