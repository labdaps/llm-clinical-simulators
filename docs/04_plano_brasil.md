# Plano de análise: o pipeline do simulador nas tarefas brasileiras

> Congelado em 17/10/2026, **antes** de gerar qualquer simulador das tarefas brasileiras. O
> commit que introduz este arquivo é a prova da data. Desvios vão na seção 7, com data e motivo.

## 1. Pergunta

O resultado do MIMIC se repete em dados brasileiros de saúde pública, com outra língua de
origem do dado, outro sistema de saúde, fichas de notificação e registros administrativos em
vez de prontuário de UTI, e desfechos que não são só óbito?

## 2. Tarefas

As do benchmark brasileiro (`09_Projetos_Paralelos/Benchmark_Saude_BR`, `src/tarefas.py`), com
as coortes e os preditores definidos lá:

| Tarefa | Base | Desfecho |
|---|---|---|
| `sivep_covid_obito` | SIVEP-Gripe 2020 | Óbito hospitalar, COVID-19 confirmada por RT-PCR |
| `sivep_covid_obito_pediatrico` | SIVEP-Gripe 2020–2021 | Idem, menores de 20 anos |
| `sivep_influenza_obito_2024` | SIVEP-Gripe 2024 | Óbito, influenza confirmada por RT-PCR |
| `sinasc_baixo_peso` | SINASC SP 2019–2023 | Baixo peso ao nascer, preditores pré-parto |
| `sih_obito_idoso_cardiovascular` | SIH/SUS Sudeste 2011–2012 | Óbito hospitalar, 60+ com doença cardiovascular |
| `sinan_tb_abandono` | SINAN-TB 2015–2022 | Abandono vs. cura do tratamento da TB pulmonar |
| `sinan_lv_obito` | SINAN-LV 2007–2019 | Óbito vs. cura na leishmaniose visceral |

Se os dados do FAPESP COVID-19 Data Sharing forem liberados, a tarefa de óbito por exames da
admissão entra com as mesmas regras, registrada como desvio.

## 3. Geração

- Prompt: `geracao/brasil/00_prompt_gerador_brasil.md` (o do MIMIC com o modelo de pedido de
  exames trocado por modelo de preenchimento da ficha). Dicionário por tarefa em
  `geracao/brasil/<tarefa>/dicionario.md`, sem nenhum número do dado real.
- LLM: Claude Opus 5.5, uma instância nova por tarefa e geração, restrita à própria pasta.
- **Duas gerações independentes por tarefa (g1 e g2), ambas confirmatórias.**

## 4. Avaliação

Idêntica à do MIMIC (`sintllm.avalia_tarefa`): validação cruzada estratificada 5×5 com semente
0; subamostras de 25, 50, 100, 200, 400, 800, 1.600 pacientes e todos; braços S, B, A, T1, T2 e
C; hiperparâmetros por validação interna; AUROC, AUPRC, Brier e slope por dobra.

Por custo computacional, cada coorte é reduzida a **20.000 registros por amostragem
estratificada pelo desfecho (semente 0)** antes da avaliação; coortes menores entram inteiras.
"Todos" significa então até 16.000 pacientes no treino.

## 5. Hipóteses

As mesmas regras do plano do MIMIC (`02_plano_confirmatorio.md`), com as 7 tarefas acima no
lugar das 10 coortes por doença (média das diferenças das tarefas, IC 95% pela t com k − 1
graus de liberdade; dentro da tarefa, variância corrigida de Nadeau e Bengio):

| | Comparação | Confirmada se |
|---|---|---|
| H1 | AUROC B − A(50) | IC 95% inferior > 0 |
| H2 | AUROC T2(50) − A(50) | IC 95% inferior > 0 |
| H3 | AUROC T2(todos) − A(todos) | IC 95% inferior > −0,01 |
| H4 | AUROC T2(50) − C(50) | IC 95% inferior > 0 |
| H5 | Brier T1(50) − A(50) | IC 95% superior < 0,005 |

Confirmada se passar em g1 e em g2; parcial se em uma; não confirmada se em nenhuma.

**Descritivos:** pacientes reais equivalentes por tarefa; AUROC do só-sintético ao lado do AUROC
publicado e da linha de base do benchmark com todos os dados.

## 6. Previsão declarada antes de rodar

Espera-se ganho menor que no MIMIC: os preditores são poucos, binários e de ficha, e o
conhecimento de livro-texto sobre preenchimento de notificações brasileiras é mais raro que o
de fisiologia de UTI. Uma falha de H1 aqui não contradiz o MIMIC; delimita onde o método serve.

## 7. Desvios

**B2 (18/10/2026, depois dos resultados de H1–H5 e antes de qualquer resultado do AutoElicit no
Brasil): acrescenta a H6.** Para que o pipeline seja o mesmo do MIMIC (desvio D5 de
`02_plano_confirmatorio.md`), o AutoElicit roda nas 7 tarefas com o mesmo cliente: pacote dos
autores montando cada chamada, `claude-opus-5-5` pela API de lotes, reformulações pela própria
LLM, grade de 10 × 10 = 100 pares, retirada da chave de intercepto antes da leitura, um par por
vez, mistura com pesos Dirichlet(1), NUTS validado, n = 0, 50 e todos nas mesmas dobras. Prompts
no molde do original, com população, desfecho e momento da predição de cada `dicionario.md`.
Como no `datasets.py` dos autores, entram só variáveis numéricas e binárias com a codificação no
nome; cada variável nominal (raça, região, UF, grupo diagnóstico, CID, estado civil) vira
indicadoras 0/1 com a primeira categoria como referência, em vez de ser descartada.

| | Comparação | Confirmada se |
|---|---|---|
| H6 | Brier B − AE(0), 7 tarefas | IC 95% superior < 0 |

Mesma regra de g1 e g2. Como foi acrescentada depois dos resultados de H1–H5 (mas antes dos do
AutoElicit), é relatada como hipótese acrescentada, não como parte do plano original.

**B3 (18/10/2026, antes de qualquer resultado dos braços M e R): H7 e H8.** As mesmas duas
hipóteses acrescentadas no MIMIC (desvio D6 de `02_plano_confirmatorio.md`), com as mesmas
regras, nas 7 tarefas e nas gerações 1 e 2: H7, AUROC M(todos) − A(todos) com limite inferior
> 0; H8, AUROC B_R(0) − R(0) com limite inferior > 0, sendo R as linhas escritas diretamente
pela LLM a partir do mesmo `dicionario.md` (10 × 100 por tarefa e geração).

**B4 (19/10/2026, antes de qualquer resultado): H7b.** A mesma do MIMIC (D7 de
`02_plano_confirmatorio.md`): braços M20k, M50k e M100k (todos os registros reais + 20.000,
50.000 ou 100.000 do simulador, hiperparâmetros do braço B), regra AUROC M100k(todos) −
M20k(todos), limite inferior > 0 nas gerações 1 e 2.

**B5 (19/10/2026, antes de qualquer chamada): gerações confirmatórias pela API.** Duas novas
gerações (g3 e g4) pela API conforme `docs/06_protocolo_geracao_api.md`; passam a ser as
confirmatórias; g1 e g2 (subagentes) passam a análise de sensibilidade.

**B6 (19/10/2026, antes dos resultados finais da g3): um simulador e uma elicitação.** Como o D9 de
`02_plano_confirmatorio.md`: a análise principal usa o simulador da primeira geração pela API (g3)
e uma elicitação do AutoElicit; g4 e as gerações da interface ficam como robustez; o AutoElicit é
avaliado em toda a escada de registros reais.

**B7 (22/10/2026, antes de gerar): segunda LLM, aberta e local (exploratória).** Como o D10 de
`02_plano_confirmatorio.md`, nas 7 tarefas: Gemma 4 12B (QAT, Q4_0) por llama.cpp no servidor do
laboratório, raciocínio desligado, temperatura 0,2, semente 0, mesmo pedido e validação; geração **g5**.
A sondagem prévia incluiu a tarefa de leishmaniose (AUROC 0,675 sem dado real).
