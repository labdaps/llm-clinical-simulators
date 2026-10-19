# Sintetico_LLM_Tabular

Dados sintéticos gerados só com o conhecimento clínico de uma LLM treinam um modelo tabular?
E pré-treinar no sintético para depois transferir a poucos pacientes reais ganha de treinar
só nos reais?

**Status (19/10/2026):** análises concluídas nos dois papers. MIMIC-IV 2.2 (gerações 2 e 3):
H1–H6 confirmadas; nas 7 tarefas brasileiras (gerações 1 e 2): H1–H6 confirmadas. A H6 compara
com o AutoElicit rodado nas mesmas tarefas com o mesmo LLM, pelo pacote dos autores e pela API
de lotes (desvios D5 e B2); a comparação com os resultados publicados do AutoElicit está no
benchmark dos próprios autores. Duas hipóteses acrescentadas a pedido do autor (D6, B3): H7
(manter o sintético com todos os reais) confirmada no MIMIC e não no Brasil; H8 (simulador ×
linhas escritas pela LLM, mesmo tamanho) não confirmada em nenhum dos dois: empate na
discriminação, simulador melhor em calibração e escala. Planos: `docs/02_plano_confirmatorio.md`
e `docs/04_plano_brasil.md`. Manuscritos: `docs/03_manuscrito.md` (MIMIC) e
`docs/05_manuscrito_brasil.md` (Brasil). Gasto com a API (conta pessoal): cerca de US$ 55. Os
números das tabelas abaixo são da fase exploratória (geração 1, MIMIC-IV 3.1).

**Próximo passo bloqueante:** nenhum para os manuscritos (falta preencher autores). O YAIB
oficial no MIMIC-IV 2.2 não coube nesta máquina (a importação do chartevents precisa de dezenas
de GB de disco temporário); o paper usa a extração própria das 52 variáveis no 2.2 e o pipeline
oficial rodado no 3.1.

## A ideia em um parágrafo

Uma instância da LLM recebe só o dicionário de variáveis e a descrição da população (sem dado
real, sem a taxa do desfecho) e escreve um **simulador em Python**: um modelo gerador com
latentes clínicos, exames correlacionados, o desfecho e o padrão de solicitação de exames. O
simulador sorteia 20 mil pacientes. Um XGBoost treinado nesses pacientes é testado em
pacientes reais do MIMIC-IV, sozinho ou depois de continuar o treino em *n* pacientes reais.

## Regras de coorte

As da tarefa de mortalidade do benchmark de UTI (Rockenschaub et al., 2023; YAIB, van de
Water et al., 2024): predição 24 horas após a entrada na UTI, usando só as primeiras 24
horas, e só pacientes que ainda estavam na UTI às 30 horas.

A primeira versão deste repositório (tag `v1-janela-com-obitos-precoces`) não excluía quem
morria ou saía da UTI dentro da janela das variáveis, o que inflava o AUROC de todos os
braços em até 0,09. Os resultados abaixo já são os corrigidos.

**Não é uma réplica do YAIB:** usamos 21 variáveis (idade, sexo e 19 exames) em vez de cerca
de 50, extração própria em vez do pacote `ricu`, e uma estadia por paciente.

## Resultado principal

AUROC em pacientes reais (validação cruzada 5×5). Todos os modelos são XGBoost, com
hiperparâmetros escolhidos por validação interna em cada braço.

| Tarefa | Pacientes (eventos) | Escore de sinais | Só sintético | Só real, n=50 | Transfer., n=50 | Só real, todos | Transfer., todos | Real alcança o sintético com |
|---|---|---|---|---|---|---|---|---|
| **UTI geral, óbito na UTI (tarefa do benchmark)** | 48.145 (3.701) | 0,74 | 0,76 | 0,65 | 0,74 | 0,82 | 0,82 | 800 |
| Sepse | 3.576 (929) | 0,68 | 0,70 | 0,60 | 0,68 | 0,73 | 0,74 | 800 |
| Infarto agudo do miocárdio | 2.871 (273) | 0,82 | 0,85 | 0,74 | 0,83 | 0,86 | 0,87 | 800 |
| Insuficiência cardíaca | 1.059 (116) | 0,70 | 0,72 | 0,60 | 0,70 | 0,75 | 0,74 | 800 |
| Pneumonia | 813 (112) | 0,66 | 0,70 | 0,54 | 0,67 | 0,64 | 0,69 | não alcança |
| Hemorragia digestiva | 512 (51) | 0,77 | 0,81 | 0,70 | 0,80 | 0,80 | 0,81 | não alcança |
| Embolia pulmonar | 473 (59) | 0,86 | 0,85 | 0,74 | 0,83 | 0,84 | 0,85 | não alcança |
| Cirrose | 570 (114) | 0,64 | 0,73 | 0,71 | 0,75 | 0,80 | 0,83 | 100 |
| AVC isquêmico | 2.033 (290) | 0,76 | 0,79 | 0,68 | 0,78 | 0,78 | 0,79 | não alcança |
| Hemorragia intracerebral | 1.441 (303) | 0,75 | 0,77 | 0,67 | 0,75 | 0,78 | 0,78 | 800 |
| Trauma cranioencefálico | 1.604 (219) | 0,76 | 0,77 | 0,70 | 0,76 | 0,80 | 0,80 | 800 |
| *Controle: readmissão em 30 dias* | 5.000 (910) | 0,58 | 0,57 | 0,52 | 0,56 | 0,59 | 0,57 | todos |
| *Controle: UTI > 7 dias* | 5.000 (816) | 0,57 | 0,61 | 0,55 | 0,60 | 0,69 | 0,69 | 400 |

![Sintético comparado ao real](resultados/figuras/fig1_sintetico_vs_real.png)

![Ganho da transferência por número de pacientes reais](resultados/figuras/fig2_ganho_transferencia.png)

![Pacientes reais que o modelo só-real precisa para empatar com o sintético](resultados/figuras/fig3_pacientes_equivalentes.png)

![Calibração do sintético puro e recalibrado](resultados/figuras/fig4_calibracao.png)

![AUROC por número de pacientes reais no treino, por tarefa](resultados/figuras/fig5_curvas.png)

- **O sintético sozinho vale centenas de pacientes reais.** Nas dez coortes por doença,
  supera o modelo só-real de 50 pacientes em todas e o de 200 em nove. Na UTI geral,
  o real precisa de cerca de 800 pacientes para alcançá-lo.
- **A transferência ajuda com pouco dado:** de +0,04 a +0,13 de AUROC com 50 pacientes reais.
- **Com muito dado, não ajuda nem atrapalha.** Nas coortes por doença o ganho final fica entre
  zero e +0,05, quase todo dentro do ruído. Na UTI geral, com 38 mil pacientes no treino, a
  transferência empata com o só-real (0,82 nos dois).
- **O escore de sinais explica a maior parte:** somar as variáveis com o sinal de livro-texto
  já chega perto; o simulador acrescenta em geral de 0,01 a 0,05, e em embolia pulmonar nada.
- **Calibração é o ponto fraco do sintético puro;** recalibrar com 50 pacientes reais
  resolve.
- **A readmissão fica perto do acaso** com ou sem sintético: o método não fabrica sinal.

## Contra o benchmark e contra os concorrentes

**Benchmark.** Na mesma coorte de óbito na UTI, com as 52 variáveis do YAIB (um valor por
variável nas primeiras 24 horas), o modelo só-real reproduz o número publicado:

| | AUROC | AUPRC |
|---|---|---|
| YAIB, LightGBM (artigo; MIMIC-IV 2.2, série horária) | 0,877 | 0,442 |
| Nosso só-real, 52 variáveis, todos os pacientes (MIMIC-IV 3.1) | 0,880 | 0,451 |
| Nosso só-sintético, 52 variáveis, nenhum paciente real | 0,787 | 0,317 |

**Concorrentes.** Duas alternativas rodadas nas mesmas coortes, dobras e subamostras:

- **AutoElicit** (Capstick et al., ICML 2025): a mesma LLM informa, para cada variável, a
  distribuição típica e o odds ratio, que viram o prior de uma regressão logística.
- **Cópula gaussiana**: gerador treinado nos próprios *n* pacientes reais, sem conhecimento
  externo.

| AUROC médio nas 10 coortes por doença | Sem paciente real | 50 reais | Todos |
|---|---|---|---|
| Só real | – | 0,67 | 0,78 |
| Cópula + reais | – | 0,68 | 0,77 |
| AutoElicit | 0,76 | 0,76 | 0,78 |
| Simulador da LLM (+ continuação de treino) | 0,77 | 0,76 | 0,79 |

- **O conhecimento da LLM é o que vale:** a cópula quase não ajuda; o simulador e o
  AutoElicit ficam muito acima do real com poucos pacientes.
- **Em discriminação, o AutoElicit empata com o simulador nas coortes por doença.** O
  simulador ganha com as 52 variáveis do YAIB (0,787 contra 0,765 sem dado real), com
  muitos pacientes na UTI geral e, sobretudo, em **calibração**: o AutoElicit é confiante
  demais (slope de 0,2 a 0,8) mesmo depois de ver 50 pacientes reais.

Detalhes, AUPRC, calibração, a comparação com a primeira versão e as limitações estão no
notebook 03.

## Conteúdo

| Caminho | O que é |
|---|---|
| `notebooks/01_extracao_coortes.ipynb` | Monta as coortes reais a partir do MIMIC-IV. **Exige acesso ao MIMIC** |
| `notebooks/02_piloto_pancreatite.ipynb` | Tarefa de desenvolvimento, com a regra de coorte antiga e a falha declarada. **Exige as coortes reais** |
| `notebooks/03_painel.ipynb` | O painel de 13 tarefas, os concorrentes e a tarefa com as variáveis do YAIB. **Roda sem o MIMIC** |
| `notebooks/04_figuras.ipynb` | As figuras do painel, gravadas em `resultados/figuras/`. **Roda sem o MIMIC** |
| `src/sintllm.py` | Extração, métricas e avaliação usadas pelos notebooks |
| `geracao/00_prompt_gerador.md` | Prompt de geração, congelado antes do painel |
| `geracao/painel/<tarefa>/` | O que cada instância da LLM recebeu (`dicionario.md`) e entregou (`simulador.py`, `sint.csv`, `sinais.json`, e `prior.json` da elicitação do AutoElicit) |
| `docs/01_revisao_literatura.md` | Revisão estruturada da literatura, com 50 trabalhos verificados |
| `geracao/pancreatite/` | Idem para o piloto, com as três versões do sintético |
| `resultados/painel/` | Métricas por braço e tamanho de amostra (só agregados) |
| `resultados/v1_janela_com_obitos_precoces/` | Resultados da primeira versão, guardados para a comparação |
| `resultados/v2_hiperparametros_fixos/` e `v3_ajuste_por_logloss/` | As mesmas coortes com outras formas de escolher os hiperparâmetros |

Os notebooks já estão executados; dá para ler tudo no próprio GitHub sem rodar nada.

## Como rodar

```bash
pip install -r requirements.txt
jupyter lab notebooks/
```

O notebook 03 roda direto. Para os notebooks 01 e 02 é preciso ter o MIMIC-IV 3.1 (módulos
`hosp` e `icu`) e apontar duas variáveis de ambiente:

| Variável | Conteúdo |
|---|---|
| `MIMIC_IV_DIR` | pasta com `hosp/` e `icu/` do MIMIC-IV 3.1 |
| `SINT_LLM_REAL_DIR` | pasta onde as coortes extraídas serão gravadas (fora do repositório) |

Para recalcular as tarefas em paralelo, fora do notebook:

```bash
python src/sintllm.py avalia 13_uti_geral
```

O código não usa scikit-learn: as métricas são implementadas em numpy e o modelo usa a API
nativa do XGBoost.

## Dados

- **Não há dado de paciente neste repositório.** O MIMIC-IV exige credenciamento no
  [PhysioNet](https://physionet.org/content/mimiciv/) e seu termo de uso proíbe redistribuir
  os registros, inclusive tabelas derivadas. O `.gitignore` bloqueia esses arquivos como
  segunda barreira.
- **Registros do MIMIC não devem ser enviados a serviços de LLM.** A LLM geradora nunca
  recebeu dado real (as transcrições das instâncias foram auditadas), e os notebooks exibem
  só contagens e métricas.
- Os arquivos em `geracao/` são inteiramente sintéticos e podem ser compartilhados.

## Limitações

1. Segue as regras de coorte do benchmark, mas não é uma réplica dele; os AUROC não são
   diretamente comparáveis aos publicados.
2. Uma geração por tarefa, sem medida de variação entre execuções.
3. Não está descartado que a LLM reproduza o que leu em artigos sobre o MIMIC. O teste
   decisivo é validar em uma base nunca publicada.
4. A busca de hiperparâmetros é pequena (seis configurações) e ruidosa com poucos pacientes:
   com 25 ou 50, o modelo só-real ajustado não chega a superar o de hiperparâmetros fixos.
   Sem intervalos de confiança nem teste pareado.
5. Só idade, sexo e exames laboratoriais; sem sinais vitais nem escala de coma.
6. As coortes por doença são definidas pelo CID de alta, e duas delas têm menos de 60 óbitos.
7. A regra de coorte foi corrigida depois de ver os resultados da primeira versão, e quatro
   formas de avaliar foram testadas em sequência sobre as mesmas coortes. Nada foi
   pré-registrado.

## Geração

Modelo: Claude Opus 5.5 (`claude-opus-5-5`), uma instância nova por tarefa, restrita à
própria pasta, em 11/10/2026.
