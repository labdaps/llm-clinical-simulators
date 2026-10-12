# Sintetico_LLM_Tabular

Dados sintéticos gerados só com o conhecimento clínico de uma LLM treinam um modelo tabular?
E pré-treinar no sintético para depois transferir a poucos pacientes reais ganha de treinar
só nos reais?

**Status (11/10/2026):** piloto exploratório. Uma tarefa de desenvolvimento (pancreatite) e
um painel de 12 tarefas no MIMIC-IV 3.1, com uma geração por tarefa. Nada pré-registrado.

**Próximo passo bloqueante:** decidir se vira paper e, em caso positivo, escrever o protocolo
antes de rodar qualquer coisa nova (tarefas, linha de base por tamanho de amostra, número de
gerações por tarefa, validação em base externa nunca publicada).

## A ideia em um parágrafo

Uma instância da LLM recebe só o dicionário de variáveis e a descrição da população (sem dado
real, sem a taxa do desfecho) e escreve um **simulador em Python**: um modelo gerador com
latentes clínicos, exames correlacionados, o desfecho e o padrão de solicitação de exames. O
simulador sorteia 20 mil pacientes. Um XGBoost treinado nesses pacientes é testado em
pacientes reais do MIMIC-IV, sozinho ou depois de continuar o treino em *n* pacientes reais.

## Resultado principal

AUROC em pacientes reais (validação cruzada 5×5). "Só real" é o melhor entre XGBoost e
regressão logística regularizada treinados nos mesmos pacientes.

| Tarefa | Pacientes (eventos) | Escore de sinais | Só sintético | Só real, n=50 | Transfer., n=50 | Só real, todos | Transfer., todos | Real alcança o sintético com |
|---|---|---|---|---|---|---|---|---|
| Sepse | 4.473 (1.169) | 0,73 | 0,74 | 0,70 | 0,73 | 0,79 | 0,78 | 200 |
| Infarto agudo do miocárdio | 3.882 (380) | 0,85 | 0,88 | 0,81 | 0,87 | 0,90 | 0,90 | 1.600 |
| Insuficiência cardíaca | 1.399 (142) | 0,72 | 0,78 | 0,66 | 0,76 | 0,79 | 0,80 | 800 |
| Pneumonia | 1.139 (148) | 0,66 | 0,70 | 0,59 | 0,68 | 0,71 | 0,74 | 800 |
| Hemorragia digestiva | 908 (83) | 0,81 | 0,84 | 0,75 | 0,82 | 0,83 | 0,84 | não alcança |
| Embolia pulmonar | 756 (80) | 0,87 | 0,88 | 0,83 | 0,87 | 0,85 | 0,87 | não alcança |
| Cirrose | 720 (143) | 0,70 | 0,75 | 0,76 | 0,78 | 0,84 | 0,85 | 50 |
| AVC isquêmico | 2.507 (351) | 0,77 | 0,81 | 0,71 | 0,78 | 0,80 | 0,81 | não alcança |
| Hemorragia intracerebral | 1.824 (469) | 0,76 | 0,81 | 0,71 | 0,78 | 0,83 | 0,83 | 800 |
| Trauma cranioencefálico | 2.297 (315) | 0,76 | 0,79 | 0,70 | 0,78 | 0,80 | 0,82 | 1.600 |
| *Controle: readmissão em 30 dias* | 5.000 (855) | 0,56 | 0,57 | 0,52 | 0,55 | 0,57 | 0,57 | todos |
| *Controle: UTI > 7 dias* | 5.000 (566) | 0,59 | 0,65 | 0,56 | 0,63 | 0,67 | 0,67 | todos |
| Pancreatite aguda (desenvolvimento) | 1.280 (199) | 0,76 | 0,80 | 0,72 | 0,79 | 0,81 | 0,82 | 800 |

![AUROC por número de pacientes reais no treino](resultados/painel_curvas.png)

- **O sintético sozinho vale centenas de pacientes reais:** supera o melhor modelo só-real de
  50 pacientes em nove das dez tarefas de óbito e o de 200 em oito.
- **A transferência ajuda com pouco dado:** de +0,03 a +0,09 de AUROC com 50 pacientes reais.
  Com a coorte inteira, o ganho fica entre −0,01 e +0,03, dentro do ruído entre folds.
- **O escore de sinais explica a maior parte:** somar as variáveis com o sinal de livro-texto
  já chega perto; o simulador acrescenta só de 0,01 a 0,05.
- **Calibração é o ponto fraco do sintético puro;** recalibrar com 50 pacientes reais
  resolve.
- **A readmissão fica perto do acaso** com ou sem sintético: o método não fabrica sinal.

Detalhes, AUPRC, calibração e limitações estão nos notebooks.

## Conteúdo

| Caminho | O que é |
|---|---|
| `notebooks/01_extracao_coortes.ipynb` | Monta as coortes reais a partir do MIMIC-IV. **Exige acesso ao MIMIC** |
| `notebooks/02_piloto_pancreatite.ipynb` | Tarefa de desenvolvimento: fidelidade do sintético, dado faltante, curvas. **Exige as coortes reais** |
| `notebooks/03_painel_12_tarefas.ipynb` | O painel. **Roda sem o MIMIC**, a partir dos resultados agregados |
| `src/sintllm.py` | Extração, métricas e avaliação usadas pelos notebooks |
| `geracao/00_prompt_gerador.md` | Prompt de geração, congelado antes do painel |
| `geracao/painel/<tarefa>/` | O que cada instância da LLM recebeu (`dicionario.md`) e entregou (`simulador.py`, `sint.csv`, `sinais.json`) |
| `geracao/pancreatite/` | Idem para o piloto, com as três versões do sintético |
| `resultados/` | Métricas por braço e tamanho de amostra (só agregados) e a figura |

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
python src/sintllm.py avalia 01_sepse
```

O código não usa scikit-learn: as métricas são implementadas em numpy e o modelo usa a API
nativa do XGBoost.

## Dados

- **Não há dado de paciente neste repositório.** O MIMIC-IV exige credenciamento no
  [PhysioNet](https://physionet.org/content/mimiciv/) e seu termo de uso proíbe redistribuir
  os registros, inclusive tabelas derivadas. O `.gitignore` bloqueia esses arquivos como
  segunda barreira.
- **Registros do MIMIC não devem ser enviados a serviços de LLM.** A LLM geradora nunca
  recebeu dado real, e os notebooks exibem só contagens e métricas.
- Os arquivos em `geracao/` são inteiramente sintéticos e podem ser compartilhados.

## Limitações

1. Uma geração por tarefa, sem medida de variação entre execuções.
2. Não está descartado que a LLM reproduza o que leu em artigos sobre o MIMIC. O teste
   decisivo é validar em uma base nunca publicada.
3. Hiperparâmetros fixos, sem ajuste; sem intervalos de confiança nem teste pareado.
4. Só idade, sexo e exames laboratoriais; sem sinais vitais nem escala de coma.
5. A pancreatite foi a tarefa de desenvolvimento do prompt; a linha de base logística foi
   acrescentada depois dos primeiros resultados.

## Geração

Modelo: Claude Opus 5.5 (`claude-opus-5-5`), uma instância nova por tarefa, restrita à
própria pasta, em 11/10/2026.
