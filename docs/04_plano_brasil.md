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

Nenhum até agora.
