# Revisão estruturada da literatura: LLM como fonte de conhecimento para dado tabular clínico sintético

**Status:** primeira rodada de busca concluída em 14/10/2026. Não é revisão sistemática (sem protocolo registrado, sem dupla triagem, sem bases bibliográficas formais); é uma busca explícita e registrada para posicionar o projeto.

**Próximo passo bloqueante:** ler o texto completo dos três trabalhos mais próximos (Hod et al. 2025; Törnqvist et al. 2024/2025; Gouk & Gao 2024) e decidir quais entram como baseline no experimento antes de escrever a introdução do manuscrito.

**Regra de verificação usada aqui:** "verificado" = a página do trabalho (arXiv, PMLR, NeurIPS, OpenReview, Europe PMC, Crossref ou página do periódico) foi aberta e título, autores, ano e o que o trabalho faz foram confirmados. Na maioria dos casos foi lido o resumo, não o texto completo; quando um detalhe (dataset, código, MIMIC) não estava na página aberta, isso aparece como "não informado na página". "Não verificado" = o trabalho só apareceu em resultado de busca ou em resumo secundário.

---

## 1. Estratégia de busca

**Data de todas as buscas:** 14/10/2026.

**Ferramentas:**
- `WebSearch` (busca web geral do Claude Code, restrita aos EUA). Modo `standard` por padrão; `extended` em três consultas em que a padrão veio fraca (marcadas com [E]).
- `WebFetch` para abrir as páginas: arXiv (abs e html), proceedings.mlr.press (PMLR), proceedings.neurips.cc / papers.nips.cc, icml.cc, openreview (via mlanthology), Europe PMC (API REST), api.crossref.org, research.google, frontiersin.org e GitHub (para confirmar código). PubMed Central e nature.com bloquearam o acesso (captcha/redirecionamento de login); nesses casos os metadados foram confirmados pela API do Europe PMC ou pelo arXiv.

**Não foram usados:** PubMed, Scopus, Web of Science, Embase, Google Scholar ou Semantic Scholar como bases com sintaxe booleana; nem busca por citações (snowballing). Ver seção 5.

**Consultas exatas (na ordem em que foram rodadas):**

| # | Grupo-alvo | Consulta |
|---|---|---|
| 1 | 1 | `large language model generate synthetic tabular data without real data zero-shot clinical` |
| 2 | 2 | `AutoElicit large language models expert prior elicitation predictive modelling Capstick` |
| 3 | 1/2 | `LLM writes data-generating process simulator code synthetic data knowledge-driven tabular` |
| 4 | 3 | `EPIC imbalanced-class data synthesis tabular LLM prompting NeurIPS 2024` |
| 5 | 5 | `ClinicalBench LLMs traditional machine learning clinical prediction MIMIC mortality` |
| 6 | 6 | `synthetic EHR data MIMIC GAN train on synthetic test on real utility mortality prediction` |
| 7 | 2 | `LLM-elicited priors Bayesian logistic regression clinical prediction small data` |
| 8 | 4 | `pretraining on synthetic data fine-tuning real ICU EHR sim-to-real transfer few patients` |
| 9 | 3 | `Curated LLM CLLM synergizing LLMs data curation tabular augmentation ultra low-data regimes` |
| 10 | 4 | `EHRSHOT benchmark few-shot evaluation foundation models EHR` |
| 11 | 2 | `FeatLLM large language models engineer rules few-shot tabular learning` |
| 12 | 5 | `LLM zero-shot structured EHR prediction compared XGBoost MIMIC-IV serialization` |
| 13 | 1 | `LLM-generated synthetic patients train prediction model validate on real MIMIC no real data access` |
| 14 | 2/4 | `LLM structural causal model prior synthetic data pretraining tabular foundation model knowledge` |
| 15 | 1 | `"LLM" "data-free" OR "without real data" synthetic tabular data generation 2025 arXiv privacy knowledge-guided` |
| 16 | 2 | `LLM Processes numerical predictive distributions natural language Requeima` |
| 17 | 2 | `LLM-Select feature selection large language models Jeong Lipton` |
| 18 | 4 | `Yet Another ICU Benchmark YAIB van de Water ICLR 2024` |
| 19 | 4 | `LLM prior knowledge synthetic data pretrain gradient boosting then fine-tune small real tabular dataset` |
| 20 | 5 | `Future Querying Can LLMs Serve as Implicit Medical World Models` |
| 21 | 1 | `LLM generates Python simulation code synthetic clinical cohort latent variables missingness` |
| 22 | 4 | `TabPFN clinical prediction small sample EHR MIMIC evaluation` |
| 23 | 5 | `TabLLM few-shot classification tabular data large language models Hegselmann` |
| 24 | 6 | `multifaceted benchmarking synthetic electronic health record generation models Yan Nature Communications` |
| 25 | 2 | `Automated statistical model discovery with language models probabilistic programs Li Fox Goodman` |
| 26 | métrica | `how many real samples is synthetic data worth effective sample size synthetic data equivalent real data learning curve` |
| 27 | 4 | `LLM-Boost PFN-Boost Jayawardhana gradient boosted trees large language models transformers tabular` |
| 28 | 3 | `Language models are realistic tabular data generators GReaT Borisov ICLR 2023` |
| 29 | 3 | `REaLTabFormer relational tabular data transformers Solatorio` |
| 30 | 6 | `EHR-Safe generating high-fidelity privacy-preserving synthetic electronic health records npj Digital Medicine Yoon` |
| 31 | 1 | `text-to-tabular LLM generate synthetic patient data from database description Parkinson Alzheimer arXiv 2412.05153` |
| 32 | 5 | `prompting large language models zero-shot clinical prediction structured longitudinal EHR Zhu 2024` |
| 33 | 2 | `LLM-Lasso domain-informed feature selection regularization large language models` |
| 34 | 4 | `Accurate predictions on small data with a tabular foundation model Nature 2025 Hollmann` |
| 35 | escore | `Dawes robust beauty of improper linear models unit weights` |
| 36 | 6 | `Synthcity benchmark framework diverse use cases tabular synthetic data Qian van der Schaar` |
| 37 | 1/2 | `LLM constructs causal graph structural equations then samples synthetic tabular data evaluate downstream classifier` |
| 38 | 2 | `Had enough of experts? elicitation evaluation Bayesian priors large language models Selby` |
| 39 | 6 | `HALO synthetic patient records hierarchical autoregressive language model Theodorou Nature Communications` |
| 40 | 3 | `large language models augment small imbalanced clinical tabular dataset synthetic minority class medical prediction` |
| 41 | 4/5 | `Large language models are powerful electronic health record encoders Hegselmann` |
| 42 | 6 | `diffusion model synthetic tabular EHR MIMIC-IV train on synthetic test on real mortality TabDDPM 2024` |
| 43 | 3 | `TabuLa tabular data synthesis language model Zhao Birke Chen 2023` |
| 44 | 4 | `"Towards Synthetic Data for Fine-tuning Tabular Foundation Models" arXiv` |
| 45 | 6 | `MIMIC-IV synthetic tabular data CTGAN Gaussian copula TVAE utility in-hospital mortality XGBoost evaluation study` |
| 46 | 4 | `pretraining on simulated patients physiological simulator then fine-tuning on real ICU data sim2real clinical prediction` |
| 47 | 1/2 | `large language model construct Bayesian network clinical expert knowledge generate synthetic patients evaluate on real data` |
| E1 | 1 [E] | `LLM zero-shot synthetic data train classifier evaluate real patients sepsis mortality ICU no access to patient data 2025` |
| E2 | 2/4 [E] | `LLM-informed prior TabPFN knowledge-guided synthetic prior domain knowledge large language model generate datasets pretraining` |
| E3 | 1/6 [E] | `GPT-4 generated synthetic ICU patients MIMIC train on synthetic test on real large language model tabular mortality` |

**Critério de inclusão na tabela:** trabalho de 2019 a 2026 (exceções declaradas: Dawes 1979, fundamento do escore de sinais) que cubra pelo menos um dos seis grupos. Trabalhos só em resultado de busca entram na seção 5 como não verificados, não nas tabelas.

---

## 2. Tabelas por grupo

Legenda das colunas:
- **Dado real p/ gerar?** = o gerador (ou o prior) usa registros reais para ser construído/treinado.
- **Utilidade real?** = avalia um modelo preditivo treinado no sintético (ou com o prior) em dado real.
- **Proximidade** = com o nosso projeto (simulador escrito por LLM sem dado → XGBoost → teste e transferência em MIMIC-IV).

### Grupo 1: LLM gerando dado tabular sintético sem acesso a dado real

| Referência | O que faz | Dado real p/ gerar? | Utilidade real? | MIMIC? | Proximidade | Verif. |
|---|---|---|---|---|---|---|
| Hod S, Rosenblatt L, Stoyanovich J. 2025. *Do You Really Need Public Data? Surrogate Public Data for Differential Privacy on Tabular Data.* arXiv:2504.14368. https://arxiv.org/abs/2504.14368 | A LLM (GPT-4o, Claude 3.5 Sonnet, Llama 3.3) recebe só o esquema (nomes, tipos, faixas) e (a) escreve registros CSV ou (b) propõe DAG + equações estruturais + parâmetros, montados em código Pyro (SCM). O "surrogate" serve para pré-treinar um FT-Transformer que depois é ajustado com DP-SGD em dado real privado; compara com pré-treino em dado público real. Código: github.com/shlomihod/surrogate-public-data | Não (só esquema) | Sim (AUC em teste real, após ajuste em real) | Não (ACS, EDAD, WE; surveys) | **Alta**: é a única peça encontrada que junta "LLM escreve modelo gerador a partir de esquema" + "pré-treino no sintético e ajuste no real"; difere por não ser clínico, não modelar dado faltante e usar rede neural com DP em vez de XGBoost | Sim (html lido até ~50%) |
| Törnqvist M, Zucker J-D, Fauvel T, Lambert N, Berthelot M, Movschin A. 2024 (v2 2025). *A text-to-tabular approach to generate synthetic patient data using LLMs.* IEEE ICHI 2025; arXiv:2412.05153. https://arxiv.org/abs/2412.05153 | GPT-3.5/GPT-4 geram linhas de pacientes (JSON, 10 por chamada) a partir de uma descrição textual da base (PPMI, ADNI), sem dado original e sem fine-tuning. Avalia fidelidade, privacidade e utilidade (TSTR e TATR, AdaBoost). Pacientes com faltante foram excluídos e o prompt pede "sem faltantes". Código: github.com/quinten-health-os/synth-data-gen-from-text | Não | Sim (TSTR e treino aumentado) | Não (Parkinson, Alzheimer) | **Alta**: mesmo pressuposto (só descrição), clínico, TSTR; difere porque a LLM escreve linhas, não um simulador, não há modelo de faltante, nem curva por n, nem continuação de treino | Sim |
| Barr AA, Guo E, Sezgin E. 2025. *Zero-shot generation of synthetic neurosurgical data with large language models.* Neurosurg Focus 59(1):E17; arXiv:2502.09566. https://arxiv.org/abs/2502.09566 | GPT-4o gera dado neurocirúrgico zero-shot, sem acesso a dado real; compara com CTGAN em fidelidade, privacidade e utilidade (TSTR, F1 0,706 vs 0,705) para deterioração funcional pós-operatória | Não | Sim (TSTR) | Não | **Alta**: zero-shot clínico com TSTR; mas linhas geradas pela LLM, uma tarefa, sem transferência | Sim (resumo) |
| Barr AA, Quan J, Guo E, Sezgin E. 2025. *Large language models generating synthetic clinical datasets: a feasibility and comparative analysis with real-world perioperative data.* Front Artif Intell 8. doi:10.3389/frai.2025.1533508 | GPT-4o gera 13 variáveis perioperatórias; fase 1 só com descrição qualitativa (distribuições divergem da VitalDB em 11/13), fase 2 com estatísticas agregadas reais (12/13 sem diferença). Sem modelo preditivo | Fase 1 não; fase 2 só agregados | Não | Não (VitalDB) | Média: mostra que, sem estatísticas, marginais erram; não testa utilidade | Sim |
| Jakobsen A et al. 2026. *Knowledge-Guided Retrieval-Augmented Generation for Zero-Shot Psychiatric Data: Privacy Preserving Synthetic Data Generation.* arXiv:2603.25186 (submetido ao CBMS 2026). https://arxiv.org/abs/2603.25186 | LLM com RAG sobre DSM-5/CID-10 gera dado tabular de seis transtornos de ansiedade sem dado real; compara com CTGAN/TVAE em fidelidade e privacidade | Não | Não informado na página | Não | Média: conhecimento externo explícito, clínico; sem utilidade preditiva | Sim (resumo) |
| Nguyen A, Schafft S, Hale N, Alfaro J. 2025. *FASTGEN: Fast and Cost-Effective Synthetic Tabular Data Generation with LLMs.* arXiv:2507.15839. https://arxiv.org/abs/2507.15839 | A LLM infere a distribuição de cada campo e escreve um script de amostragem reutilizável, em vez de gerar linha a linha | Não informado na página | Não informado na página | Não | Média: "LLM escreve código gerador", mas por campo (marginais), sem latentes nem desfecho | Sim (resumo) |
| Li J et al. 2026. *Creation begins with understanding: LLMs as strategy designers for privacy-preserving tabular data synthesis (TabSSD).* arXiv:2608.29674. https://arxiv.org/abs/2608.29674 | A LLM recebe resumos de dependência derivados de árvores e escreve programas Python de síntese executados localmente; avalia fidelidade, utilidade preditiva e privacidade em 12 bases | Sim, indireto (resumos calculados do dado) | Sim | Não informado na página | Média: LLM escreve o programa gerador, mas condicionado a estatísticas do dado real | Sim (resumo) |
| Zhang C, Lin RF, Bao R, Huang S. 2026. *Team, Then Trim: An Assembly-Line LLM Framework for High-Quality Tabular Data Generation.* arXiv:2602.04785 | Várias LLMs especializadas, guiadas por conhecimento de domínio, geram partes da tabela em sequência; controle de qualidade em três estágios | Não informado na página | Não informado na página | Não informado | Baixa/média: LLM como "simulador" por papéis; detalhes não confirmados | Sim (resumo) |
| Zabaleta M, Lehman J. 2024. *Simulating Tabular Datasets through LLMs to Rapidly Explore Hypotheses about Real-World Entities.* arXiv:2411.18071 | LLM estima propriedades de entidades reais para montar tabelas e testar hipóteses com regressão | Não | Não | Não | Baixa | Sim (resumo) |
| Rabaey P, Heytens S, Demeester T. 2024 (v4 2025). *SimSUM: Simulated Benchmark with Structured and Unstructured Medical Records* (antes SynSUM). arXiv:2409.08936 | 10 mil pacientes respiratórios simulados: tabela amostrada de rede bayesiana **definida por especialistas**; GPT-4o escreve a nota clínica | Não | Não (benchmark sintético) | Não | Média: é o "simulador de conhecimento" que fazemos, mas escrito por humano, não por LLM | Sim (resumo) |

### Grupo 2: LLM como conhecimento prévio (priors, seleção, modelos estruturais)

| Referência | O que faz | Dado real p/ gerar? | Utilidade real? | MIMIC? | Proximidade | Verif. |
|---|---|---|---|---|---|---|
| Capstick A, Krishnan RG, Barnaghi P. 2025. *AutoElicit: Using Large Language Models for Expert Prior Elicitation in Predictive Modelling.* ICML 2025, PMLR 267:6746–6777. https://proceedings.mlr.press/v267/capstick25a.html | A LLM (GPT-3.5/4-turbo, DeepSeek-R1) dá média e DP gaussianos por coeficiente sob várias descrições da tarefa; mistura vira prior de regressão linear/logística bayesiana. Compara com in-context learning e com Gouk & Gao. Bases: sintética, Heart Disease, Diabetes, Hypothyroid, Breast Cancer, ITU em demência (privada). Código: github.com/alexcapstick/llm-elicited-priors | Não (prior sem dado) | Sim (erro vs nº de rótulos reais) | Não | **Alta**: mesma pergunta (quanto conhecimento da LLM poupa rótulos reais), com prior paramétrico em vez de simulador | Sim |
| Gouk H, Gao B. 2024. *Automated prior elicitation from large language models for Bayesian logistic regression.* AutoML 2024 (Paris). https://www.research.ed.ac.uk/en/publications/automated-prior-elicitation-from-large-language-models-for-bayesi/ | A LLM **gera dados sintéticos** e rotula; a distribuição dos rótulos vira prior de regressão logística bayesiana; ganhos >10 pp de acurácia em regime de dado muito escasso | Não | Sim (com poucos rótulos reais) | Não informado | **Alta**: "dado sintético da LLM como prior + poucos reais" é o análogo bayesiano da nossa transferência | Sim (resumo) |
| Selby D, Spriestersbach K, Iwashita Y, et al., Vollmer S. 2024/2025. *Had enough of experts? Quantitative knowledge retrieval from large language models.* Stat 14:e70054 (2025); arXiv:2402.07770 | LLM como fonte quantitativa para elicitar priors e imputar faltantes | Não | Sim (acurácia, menos dado) | Não informado | Média: inclui imputação por conhecimento, vizinho do nosso modelo de faltante | Sim (resumo) |
| Arai S, Selby D, Vargo A, Vollmer S. 2025. *How many patients could we save with LLM priors?* arXiv:2509.04250 | Priors elicitados por LLM para modelo bayesiano hierárquico de eventos adversos em ensaios multicêntricos | Não | Sim (validação cruzada em dado de ensaio) | Não | Média: mesma moeda (pacientes poupados) em outro desenho | Sim (resumo) |
| Requeima J, Bronskill J, Choi D, Turner RE, Duvenaud D. 2024. *LLM Processes: Numerical Predictive Distributions Conditioned on Natural Language.* NeurIPS 2024; arXiv:2405.12856 | Extrai distribuições preditivas numéricas da LLM condicionadas a texto descrevendo conhecimento prévio | Usa os dados no contexto | Sim (regressão, previsão) | Não | Baixa/média | Sim |
| Rezaeimanesh S, Thind K, Siddiqui F, Ghassemi MM. 2026. *What Language Models Know But Don't Say: Non-Generative Prior Extraction for Generalization (LoID).* arXiv:2601.17609 | Prior de regressão logística a partir dos logits da LLM sobre a **direção** do efeito de cada variável; supera AutoElicit e LLM Processes em 8/10 bases sob mudança de covariáveis | Não | Sim (AUC) | Não informado | **Alta para o escore de sinais**: é o competidor direto de "só o sinal de livro-texto" | Sim (resumo) |
| Li MY, Fox E, Goodman N. 2024. *Automated Statistical Model Discovery with Language Models.* ICML 2024, PMLR 235:27791–27807 | A LLM propõe modelos estatísticos como programas probabilísticos e os critica no laço de Box | Sim (ajusta aos dados) | Ajuste, não utilidade preditiva clínica | Não | Média: "LLM escreve o processo gerador como código", mas a partir de dados | Sim |
| Jeong DP, Lipton ZC, Ravikumar P. 2025. *LLM-Select: Feature Selection with Large Language Models.* TMLR 2025; arXiv:2407.02694 | Só com nomes das variáveis e descrição da tarefa, a LLM escolhe/pontua variáveis, competitivo com LASSO. Inclui MIMIC-IV (DRC, DPOC, IC) | Não (LLM-Score/Rank) | Sim | **Sim** (MIMIC-IV) | **Alta para o escore de sinais**: conhecimento da LLM sem dado, testado em MIMIC-IV | Sim |
| Zhang E, Goto R, Sagan N, et al., Tibshirani R. 2025. *LLM-Lasso: A Robust Framework for Domain-Informed Feature Selection and Regularization.* arXiv:2502.10648 | A LLM (com RAG) define penalidades por variável no Lasso; validação interna decide quanto confiar | Não (LLM não vê os dados) | Sim (estudos biomédicos) | Não informado | Média | Sim (resumo) |
| Han S, Yoon J, Arik SO, Pfister T. 2024. *Large Language Models Can Automatically Engineer Features for Few-Shot Tabular Learning (FeatLLM).* ICML 2024, PMLR 235:17454–17479. Código: github.com/Sungwon-Han/FeatLLM | LLM escreve regras binárias a partir de poucos exemplos; modelo linear simples em cima; supera TabLLM em ~10% | Sim (poucos exemplos) | Sim | Não informado | Média/alta: regras de conhecimento + modelo simples, baseline natural em n pequeno | Sim |
| Shaposhnyk O, Zahorska D, Yanushkevich S. 2025. *Can LLMs Assist Expert Elicitation for Probabilistic Causal Modeling?* arXiv:2504.10397 | LLM gera redes bayesianas; compara com redes de especialista e aprendidas do dado em bases de saúde | Não (estrutura) | Acurácia preditiva, entropia | Não informado | Média: LLM escrevendo o modelo causal, sem gerar pacientes | Sim (resumo) |
| Dawes RM. 1979. *The robust beauty of improper linear models in decision making.* Am Psychol 34(7):571–582. doi:10.1037/0003-066X.34.7.571 | Modelos lineares "impróprios" (pesos iguais/por intuição, com o sinal certo) predizem quase tão bem quanto os ajustados | — | — | — | **Alta para a decomposição**: fundamento clássico de "somar sinais de livro-texto"; fora da janela 2019–2026 por ser referência de base | Metadados via Crossref; texto não aberto |

### Grupo 3: LLM gerando dado tabular a partir de dado real (aumento em amostra pequena/desbalanceada)

| Referência | O que faz | Dado real p/ gerar? | Utilidade real? | MIMIC? | Proximidade | Verif. |
|---|---|---|---|---|---|---|
| Borisov V, Seßler K, Leemann T, Pawelczyk M, Kasneci G. 2023. *Language Models are Realistic Tabular Data Generators (GReaT).* ICLR 2023. https://openreview.net/forum?id=cEygmQNOeI | Fine-tuning de LLM autorregressiva em linhas serializadas como texto; amostragem condicional | Sim (fine-tuning) | Sim | Não informado | Média: baseline obrigatório de "LLM + dado real" | Sim |
| Solatorio AV, Dupriez O. 2023. *REaLTabFormer: Generating Realistic Relational and Tabular Data using Transformers.* arXiv:2302.02041. Código: github.com/avsolatorio/REaLTabFormer | GPT-2 para tabela pai + seq2seq para tabelas filhas; detecção de sobreajuste | Sim | Sim | Não informado | Baixa/média | Sim |
| Zhao Z, Birke R, Chen L. 2023 (v3 2025). *TabuLa: Harnessing Language Models for Tabular Data Synthesis.* arXiv:2310.12746. Código: github.com/zhao-zilong/Tabula | Sintetizador com arquitetura de LLM sem pesos pré-treinados, compressão de tokens | Sim | Sim | Não informado | Baixa | Sim |
| Seedat N, Huynh N, van Breugel B, van der Schaar M. 2024. *Curated LLM: Synergy of LLMs and Data Curation for tabular augmentation in low-data regimes (CLLM).* ICML 2024, PMLR 235:44060–44092. Código: github.com/seedatnabeel/CLLM | GPT-4/3.5 geram dados por in-context com n=20–200 exemplos reais + curadoria por dinâmica de aprendizado; 4 das 7 bases são médicas (Covid, CUTRACT, MAGGIC, SEER) | Sim (exemplos no prompt) | Sim | Não | **Alta como competidor em n pequeno**: mesma faixa de n que a nossa curva | Sim |
| Kim J, Kim T, Choo J. 2024. *EPIC: Effective Prompting for Imbalanced-Class Data Synthesis in Tabular Data Classification via Large Language Models.* NeurIPS 2024; arXiv:2404.12404. Projeto: seharanul17.github.io/project-synthetic-tabular-llm | Prompt com amostras balanceadas, formato CSV e mapeamento de variáveis para gerar classe minoritária | Sim | Sim | Não informado | Média: relevante para coortes com óbito raro | Sim |
| Ling Y, Jiang X, Kim Y. 2024 (v5 2026). *MALLM-GAN: Multi-Agent Large Language Model as Generative Adversarial Network for Synthesizing Tabular Data.* Findings ACL 2026; arXiv:2406.10521 | LLMs em arranjo tipo GAN; o processo gerador entra como contexto e a LLM otimiza; foco em amostra pequena e saúde | Sim | Sim | Não informado | Média | Sim (resumo) |
| Hsieh C et al. 2024 (v3 2025). *DALL-M: Context-Aware Clinical Data Augmentation with LLMs.* arXiv:2407.08227 | LLM + RAG cria valores e novas variáveis clínicas em 799 casos do MIMIC-IV (9 → 91 variáveis); XGBoost etc. | Sim | Sim | **Sim** | Média: aumento por conhecimento em MIMIC-IV, mas parte do dado real | Sim (resumo) |
| Smolyak D, Welivita A, Bjarnadóttir MV, Agarwal R. 2024. *Improving Equity in Health Modeling with GPT4-Turbo Generated Synthetic Data: A Comparative Study.* arXiv:2412.16335 | GPT-4 Turbo gera dado por grupo demográfico (prompt com exemplos e contexto) para aumentar treino; MIMIC-IV e Framingham | Sim (exemplos) | Sim | **Sim** | Média: LLM + MIMIC-IV + utilidade; foco em equidade | Sim (resumo) |

### Grupo 4: transferência sintético → real e eficiência amostral em EHR/UTI

| Referência | O que faz | Dado real p/ gerar? | Utilidade real? | MIMIC? | Proximidade | Verif. |
|---|---|---|---|---|---|---|
| Hollmann N, Müller S, Purucker L, et al., Hutter F. 2025. *Accurate predictions on small data with a tabular foundation model (TabPFN).* Nature 637:319–326. doi:10.1038/s41586-024-08328-6 | Transformer pré-treinado em milhões de bases sintéticas de um prior de processos geradores; supera métodos ajustados em bases ≤10 mil amostras | Não (prior sintético genérico) | Sim | Não | **Alta conceitualmente**: é pré-treino em sintético; difere porque o prior é genérico (SCMs aleatórios), não conhecimento clínico da tarefa. Baseline obrigatório em n pequeno | Sim (Europe PMC) |
| Jayawardhana M, et al., Goldblum M. 2025. *Transformers Boost the Performance of Decision Trees on Tabular Data across Sample Sizes (LLM-Boost, PFN-Boost).* arXiv:2502.02672. Código: github.com/MayukaJ/LLM-Boost | Os logits da LLM ou do TabPFN entram como margem inicial do GBDT, que aprende os resíduos; vence ambos numa faixa intermediária de n | Sim (TabPFN usa dados em contexto) | Sim | Não informado | **Alta metodologicamente**: é o análogo mais próximo do nosso "XGBoost que continua de um modelo prévio" | Sim |
| Bühler M, Purucker L, Hutter F. 2025. *Towards Synthetic Data for Fine-tuning Tabular Foundation Models.* ICML 2025 Workshop FMSD. https://openreview.net/forum?id=h8hy1lABh3 | Ajuste fino de modelos tabulares de base com dado sintético para evitar sobreajuste em bases minúsculas | Sim (gerado do alvo) | Sim (5 bases) | Não | Média | Sim (página ICML) |
| Wornow M, Thapa R, Steinberg E, Fries JA, Shah NH. 2023. *EHRSHOT: An EHR Benchmark for Few-Shot Evaluation of Foundation Models.* arXiv:2307.02028 (NeurIPS 2023 D&B). Código: github.com/som-shahlab/ehrshot-benchmark | 6.739 pacientes de Stanford, 15 tarefas few-shot, modelo CLMBR-T-base pré-treinado em 2,57 M pacientes | Sim (pré-treino real) | Sim (curva por k) | Não (Stanford) | Média: referência de "curva por n" em EHR | Sim |
| van de Water R, Schmidt H, Elbers P, Thoral P, Arnrich B, Rockenschaub P. 2024. *Yet Another ICU Benchmark: A Flexible Multi-Center Framework for Clinical ML (YAIB).* ICLR 2024; arXiv:2306.05109. Código: github.com/rvandewater/YAIB | Coortes, pré-processamento e tarefas reprodutíveis (óbito, LRA, sepse, função renal, permanência) em MIMIC-III/IV, eICU, HiRID, AUMCdb; mostra que coorte e pré-processamento pesam mais que o modelo | Sim | Sim | **Sim** | **Alta como regra do painel**: o projeto usa a definição de óbito do YAIB | Sim |
| Hegselmann S, et al., Wild B. 2025 (v6 2026). *Large Language Models are Powerful Electronic Health Record Encoders.* arXiv:2502.17403 | EHR serializado em texto; embeddings de LLM geral equivalem ao CLMBR-T-base no EHRSHOT e ganham no UK Biobank | Sim (rótulos reais para o classificador) | Sim | Não | Média | Sim (resumo) |
| Wilde H, Jewson J, Vollmer S, Holmes C. 2020. *Foundations of Bayesian Learning from Synthetic Data.* arXiv:2011.08299 | Atualização bayesiana ao aprender de dado sintético (ou real + sintético de terceiros) | Sim | Sim | Não | Média para a métrica: a busca atribui a ele um "nº efetivo de amostras reais"; **isso não aparece no resumo aberto** e precisa de leitura do texto | Sim (resumo) |

### Grupo 5: LLM predizendo desfecho direto em MIMIC/EHR estruturado vs ML clássico

| Referência | O que faz | Dado real p/ gerar? | Utilidade real? | MIMIC? | Proximidade | Verif. |
|---|---|---|---|---|---|---|
| Chen C, Yu J, Chen S, et al., Shu K. 2024 (v2 2026). *ClinicalBench: Can LLMs Beat Traditional ML Models in Clinical Prediction?* KDD 2026; arXiv:2411.06469. Site: clinicalbench.github.io | 22 LLMs vs 11 modelos clássicos (incl. XGBoost) em óbito, permanência e readmissão; LLMs não superam ML clássico | — | Sim | **Sim** (MIMIC-III/IV, por busca) | Média: comparador "LLM prediz direto" | Sim |
| Zhu Y, Wang Z, Gao J, et al., Pan C. 2024. *Prompting Large Language Models for Zero-Shot Clinical Prediction with Structured Longitudinal Electronic Health Record Data.* arXiv:2402.01713. Código: github.com/yhzhu99/llm4healthcare | Prompt com unidades e faixas de referência; GPT-4 zero/few-shot em óbito, permanência, readmissão; supera ML em few-shot | — | Sim | **Sim** (MIMIC-IV, TJH) | **Alta como comparador em n pequeno** | Sim |
| Zhu Y, Gao J, Wang Z, et al., Ma L. 2024 (v3 2025). *ClinicRealm: Re-evaluating Large Language Models with Conventional Machine Learning for Non-Generative Clinical Prediction Tasks.* arXiv:2407.18525. Código: github.com/yhzhu99/ehr-llm-benchmark | Em EHR estruturado, ML convencional vence com dado farto; LLMs recentes em zero-shot vencem em escassez | — | Sim | Não informado na página v3 (busca indica MIMIC-IV) | **Alta**: o achado deles (LLM vence em escassez, perde com dado farto) é o mesmo formato da nossa curva | Sim (resumo) |
| Hegselmann S, Buendia A, Lang H, Agrawal M, Jiang X, Sontag D. 2023. *TabLLM: Few-shot Classification of Tabular Data with Large Language Models.* AISTATS 2023, PMLR 206:5549–5581. Código: github.com/clinicalml/TabLLM | Serializa linhas em texto; LLM zero/few-shot competitiva com GBDT quando há poucos rótulos | Sim (poucos rótulos) | Sim | Não | Média | Sim |
| Lovon J, Ben-Haddi T, Di Scala J, Moreno JG, Tamine L. 2024. *Revisiting the MIMIC-IV Benchmark: Experiments Using Language Models for Electronic Health Records.* CL4Health @ LREC-COLING 2024; arXiv:2504.20547 | MIMIC-IV em texto por templates; modelos de texto ajustados competem com classificadores tabulares em óbito; LLMs zero-shot têm dificuldade | — | Sim | **Sim** | Média | Sim |
| Willems S, et al., Denoyer L. 2026. *Future Querying: Can LLMs Serve as Implicit Medical World Models?* MICCAI 2026 Workshop on Medical World Models; arXiv:2608.23248 | LLM responde perguntas indexadas no tempo sobre o futuro do paciente a partir de notas não estruturadas | — | Sim | **Sim** (notas de UTI do MIMIC-IV) | Baixa/média: "LLM como modelo de mundo médico", mas texto, não tabular | Sim (resumo) |

### Grupo 6: geradores treinados em MIMIC/EHR avaliados por utilidade (TSTR)

| Referência | O que faz | Dado real p/ gerar? | Utilidade real? | MIMIC? | Proximidade | Verif. |
|---|---|---|---|---|---|---|
| Yoon J, Mizrahi M, Ghalaty NF, et al., Pfister T. 2023. *EHR-Safe: generating high-fidelity and privacy-preserving synthetic electronic health records.* npj Digit Med 6:141. doi:10.1038/s41746-023-00888-7 | Encoder-decoder + GAN para EHR heterogêneo e esparso; TSTR em óbito com GBDT/RF/LR/GRU: melhor modelo sintético 2,6% abaixo do real no MIMIC-III e 0,9% no eICU | Sim | Sim (TSTR) | **Sim** (MIMIC-III, eICU) | Média: teto de referência para "sintético treinado no real" em óbito de UTI | Sim (Europe PMC + blog Google) |
| Theodorou B, Xiao C, Sun J. 2023. *Synthesize high-dimensional longitudinal electronic health records via hierarchical autoregressive language model (HALO).* Nat Commun 14:5305; arXiv:2304.02169 | Modelo de linguagem hierárquico gera EHR longitudinal; modelos treinados no sintético: AUROC 0,938 vs 0,943 no real | Sim | Sim | Não informado na página | Média | Sim (resumo) |
| Yan C, Yan Y, Wan Z, et al., Malin BA. 2022. *A Multifaceted Benchmarking of Synthetic Electronic Health Record Generation Models.* Nat Commun 13:7609; arXiv:2208.01230 | Arcabouço de utilidade e privacidade; nenhum gerador vence em tudo; trade-off utilidade-privacidade | Sim | Sim | Não (dois centros acadêmicos) | Média | Sim (resumo) |
| Qian Z, Davis R, van der Schaar M. 2023. *Synthcity: a benchmark framework for diverse use cases of tabular synthetic data.* NeurIPS 2023 D&B | Biblioteca aberta com geradores (GAN, VAE, difusão, cópula etc.) e avaliação de fidelidade/utilidade/privacidade | Sim | Sim | Não | Média: ferramenta para rodar os baselines de gerador | Sim |
| Ceritli T, Ghosheh GO, Chauhan VK, Zhu T, Creagh AP, Clifton DA. 2023. *Synthesizing Mixed-type Electronic Health Records using Diffusion Models.* arXiv:2302.14679 | TabDDPM em EHR tabular misto, quatro bases; vence em qualidade, utilidade e aumento, perde em privacidade | Sim | Sim | Não informado | Baixa/média | Sim (resumo) |
| Perets O, Rappoport N. 2023 (v2 2024). *Subpopulation-Specific Synthetic EHR for Better Mortality Prediction.* arXiv:2305.16363 | GAN por subpopulação para aumentar grupos sub-representados; óbito; duas coortes do MIMIC | Sim | Sim | **Sim** | Média: aumento em grupos pequenos no MIMIC (análogo às nossas coortes por doença) | Sim (resumo) |
| Karami H, Atienza D, Ionescu A. 2024. *SynEHRgy: Synthesizing Mixed-Type Structured Electronic Health Records using Decoder-Only Transformers.* arXiv:2411.13428 | Transformer decoder-only gera EHR com covariáveis, CID e séries irregulares | Sim | Sim (utilidade; TSTR não confirmado) | **Sim** (MIMIC-III) | Baixa/média | Sim (resumo) |
| Asiaee A, Liang ZJ, Yan C. 2026. *CausalWrap: Model-Agnostic Causal Constraint Wrappers for Tabular Synthetic Data.* arXiv:2603.02015 | Impõe conhecimento causal parcial (arestas, monotonicidade) sobre geradores pré-treinados; coorte de UTI do MIMIC-IV | Sim | Efeito causal (ATE), não predição | **Sim** (MIMIC-IV) | Média: conhecimento de especialista injetado no gerador, em MIMIC-IV | Sim (resumo) |

---

## 3. O que é novo no nosso projeto e o que não é

| Componente | Já existe? | Trabalho(s) que mais se aproximam | Avaliação |
|---|---|---|---|
| **Simulador escrito pela LLM** (código Python com latentes clínicos, laboratório correlacionado e desfecho), sem dado de paciente | **Parcialmente.** "LLM escreve o modelo gerador como código a partir só do esquema" existe fora da saúde: Hod et al. 2025 (DAG + equações estruturais em Pyro, só com esquema). Em saúde, os trabalhos sem dado real fazem a LLM **escrever linhas** (Törnqvist 2024/2025; Barr 2025a,b; Jakobsen 2026). FASTGEN e TabSSD fazem a LLM escrever scripts, mas por campo (FASTGEN) ou a partir de resumos do dado real (TabSSD). SimSUM tem simulador de conhecimento clínico, mas escrito por especialistas. Li et al. 2024 têm LLM escrevendo programa probabilístico, mas ajustado a dados | Novo no recorte clínico/UTI. Não é novo como ideia geral; Hod et al. precisa ser citado como precedente direto |
| **Modelo de dado faltante / padrão de solicitação de exames** dentro do simulador | **Não encontrado** em nenhum gerador por LLM. Törnqvist excluiu pacientes com faltante e pediu à LLM saída sem faltante. Selby et al. usam a LLM para *imputar* faltante, não para *gerar* o mecanismo | Aparentemente novo. Ressalva: não busquei especificamente a literatura de faltante informativo em EHR (seção 5) |
| **Métrica em "pacientes reais equivalentes"** (cruzamento da curva só-sintético com a curva de treino em n reais) | **Ideia geral existe** (comparar curvas de aprendizado real × sintético; Wilde et al. 2020 é citado como "nº efetivo de amostras reais", mas isso não foi confirmado no resumo). AutoElicit e Arai et al. expressam ganho em rótulos/pacientes poupados. Não encontrei a métrica aplicada a dado sintético de LLM em EHR | Novo na aplicação; não reivindicar como métrica inédita |
| **Continuação de treino do sintético para o real** (XGBoost pré-treinado no sintético e continuado em n reais) | **Existe em formas vizinhas.** Hod et al. (pré-treino em surrogate da LLM + ajuste em real), Gouk & Gao (sintético da LLM como prior + poucos rótulos), AutoElicit (prior + rótulos), TabPFN (pré-treino em prior sintético genérico), LLM-Boost/PFN-Boost (saída de modelo prévio como margem inicial do GBDT) | O mecanismo não é novo. Novo é a combinação simulador clínico de LLM + XGBoost + curva por n em MIMIC-IV. LLM-Boost é o análogo técnico mais próximo e deve ser citado |
| **Painel com regras de benchmark (YAIB) e controles negativos** | **Não encontrado.** YAIB fornece as regras, mas nenhum trabalho de sintético por LLM usa coortes YAIB. Nenhum trabalho encontrado usa tarefas-controle negativas para separar conhecimento real de vazamento ou artefato | Novo nesta literatura; é provavelmente a contribuição metodológica mais defensável |
| **Decomposição pelo escore de sinais** (somar variáveis com o sinal de livro-texto) | **O ingrediente existe**: Dawes 1979 (modelos impróprios); LoID (direção do efeito pelos logits); LLM-Select (importância só pelo nome, testado em MIMIC-IV); AutoElicit (média e DP do coeficiente). Não encontrei quem use o escore de sinais como **ablação para decompor** quanto do valor de um gerador sintético vem só da direção dos efeitos | Novo como desenho de ablação. Um revisor vai pedir LoID/LLM-Select/AutoElicit como comparadores desse escore |

**A combinação inteira** (LLM sem dado escreve simulador clínico com faltante → XGBoost → teste em pacientes reais → continuação de treino com curva por n → painel YAIB + coortes por doença + controles negativos → decomposição por escore de sinais) **não foi encontrada** em nenhum trabalho verificado nem nos resultados de busca não verificados.

---

## 4. Concorrentes que um revisor exigiria

A recomendação é incluir os quatro primeiros como baselines no experimento (não só citar) e citar os demais.

| Concorrente | Por que o revisor pediria | Código disponível? |
|---|---|---|
| **LLM gerando linhas a partir da descrição** (Törnqvist et al. 2024/2025) | É a alternativa direta ao simulador: mesma entrada (dicionário + população), saída em linhas em vez de código. Sem ele, não se sabe se escrever o simulador ajuda | Sim: github.com/quinten-health-os/synth-data-gen-from-text (verificado no artigo) |
| **TabPFN** (Hollmann et al. 2025) e **PFN-Boost/LLM-Boost** (Jayawardhana et al. 2025) | TabPFN é o estado da arte em n pequeno e já é "pré-treino em sintético"; LLM-Boost é o análogo técnico da continuação de treino do XGBoost | LLM-Boost: sim, github.com/MayukaJ/LLM-Boost (verificado). TabPFN: pesos no Hugging Face (Prior-Labs/TabPFN-v2), visto só em resultado de busca, não aberto |
| **Priors elicitados por LLM**: AutoElicit (Capstick et al. 2025), LoID (2026), Gouk & Gao (2024) | Extraem o mesmo conhecimento da LLM a custo muito menor; o escore de sinais é um caso degenerado deles | AutoElicit: sim, github.com/alexcapstick/llm-elicited-priors (verificado). LoID e Gouk & Gao: não verificado |
| **LLM predizendo direto** (Zhu et al. 2024; ClinicRealm) | ClinicRealm mostra LLM zero-shot vencendo ML clássico em escassez no EHR estruturado, exatamente a região onde o só-sintético rende | Sim: github.com/yhzhu99/llm4healthcare e github.com/yhzhu99/ehr-llm-benchmark (verificados) |
| **Hod et al. 2025** (LLM escreve SCM em Pyro a partir do esquema) | Precedente direto do "simulador escrito pela LLM" + pré-treino/ajuste | Sim: github.com/shlomihod/surrogate-public-data (verificado no artigo) |
| **CLLM** (Seedat et al. 2024) e **EPIC** (Kim et al. 2024) | Usam os mesmos n reais (20–200) para gerar com LLM; respondem "por que não usar os 50 pacientes como exemplos no prompt?" | CLLM: sim, github.com/seedatnabeel/CLLM. EPIC: página de projeto (verificada) |
| **Geradores clássicos treinados nos n reais** (CTGAN, TVAE, TabDDPM, cópula via Synthcity) | Baseline padrão de aumento em amostra pequena | Synthcity é biblioteca aberta (artigo verificado; repositório não aberto) |
| **FeatLLM** (Han et al. 2024) e **LLM-Select** (Jeong et al. 2025) | Conhecimento da LLM como regras/seleção com modelo simples; LLM-Select já tem MIMIC-IV | FeatLLM: sim, github.com/Sungwon-Han/FeatLLM (verificado). LLM-Select: não verificado |
| **TabLLM** (Hegselmann et al. 2023) | Referência histórica de LLM em tabular few-shot | Sim: github.com/clinicalml/TabLLM |
| **Escores clínicos clássicos** (ex.: SAPS/APACHE para óbito em UTI) | O escore de sinais será comparado a eles por qualquer intensivista | Não buscado nesta rodada (seção 5) |

---

## 5. Lacunas da própria busca

1. **Não é busca bibliográfica formal.** Foi usado um buscador web geral (só EUA), sem PubMed, Scopus, Embase, Web of Science, Google Scholar ou Semantic Scholar, sem sintaxe booleana controlada e sem busca por citações (para frente e para trás). Trabalhos de periódicos clínicos sem preprint são os mais prováveis de ter escapado.
2. **Leitura majoritariamente no nível do resumo.** Só cinco trabalhos tiveram partes do texto completo lidas: Hod et al., Törnqvist et al. e CLLM (método e avaliação), AutoElicit e LLM-Select (só datasets e modelos). Afirmações sobre dataset, código e protocolo dos demais vêm do resumo; onde a página não informava, a tabela diz "não informado".
3. **Acesso bloqueado.** PubMed Central (captcha), nature.com (redirecionamento de login), JMIR (página vazia) e o PDF de Dawes (binário ilegível). Metadados foram confirmados por Europe PMC ou Crossref quando possível; o conteúdo de Dawes 1979 não foi lido.
4. **Detalhes não confirmados em trabalhos verificados:** uso de MIMIC no HALO e no ClinicRealm v3; se o FASTGEN vê linhas reais; se o Wilde et al. define "nº efetivo de amostras reais"; datasets do LoID, LLM-Lasso, EPIC, Gouk & Gao; protocolo de TSTR do SynEHRgy; se Hod et al. usam alguma base de saúde além da EDAD (deficiência).
5. **Encontrados só em busca (não verificados; não entram nas tabelas):**
   - Pôster ISPOR 2026 com pipeline de dois agentes em que um escreve scripts Python para recriar coortes de ensaio a partir de estatísticas publicadas, e pôster companheiro comparando saída direta da LLM com código escrito pela LLM. **Se confirmados, são os precedentes clínicos mais próximos do "simulador escrito pela LLM"; vale ler.**
   - Pôster ISPOR Europe 2026 "Synthetically generated data are useful for clinical tasks even when data are unrealistic" (pré-treino Mamba em MIMIC-IV, ajuste privado).
   - Preprint JMIR 92164 (perfis de paciente gerados por LLM filtrados por discriminador treinado em real, avaliado em MIMIC-III).
   - Estudo JMIR 2026 (e88678) sobre transferência de modelo de sobrevida em câncer colorretal treinado em sintético e ajustado em dado local.
   - Tese da GIST comparando SMOTE, TVAE, CTGAN e TABSYN em coorte precoce de UTI do MIMIC-III (TSTR em óbito e insuficiência respiratória).
   - FairCauseSyn (arXiv:2506.19082, EMBC 2025): página aberta, mas o resumo não diz o papel da LLM nem a base usada.
   - KnowsTFM (arXiv:2606.30258), TabICLv2 (arXiv:2602.11139), O'PRIOR, LimiX: priors sintéticos para modelos tabulares de base; nenhum com prior escrito por LLM, segundo a busca.
   - LMPriors (Choi et al. 2022), Riegler et al. (priors de LLM em regressão), Nafar et al. (probabilidades de LLM para redes bayesianas), arXiv:2510.09783 (oversampling por LLM), pôster AMIA sobre GPT-4 para subgrupos, Enhanced TimeAutoDiff (MIMIC-III/eICU, TSTR em óbito), EHRWorld e ChronoMedicalWorld (modelos de mundo médico).
6. **Temas não buscados que o projeto toca:** (a) faltante informativo e padrão de solicitação de exames em EHR como preditor (literatura clássica de "processo assistencial no dado"); (b) controles negativos em ML clínico; (c) escores de gravidade em UTI como baseline; (d) contaminação, ou seja, se o MIMIC-IV está no corpus de treino da LLM, o que afeta a leitura de "sem acesso a dado" (LLM-Select trata disso; não buscado de forma dirigida).
7. **Viés temporal.** Preprints de 2026 aparecem com frequência e mudam de versão (ex.: ClinicalBench v2 em 06/2026, Hegselmann v6 em 08/2026). O que foi lido é a versão vigente em 14/10/2026.
8. **Um só revisor (agente), sem dupla checagem.** A classificação de proximidade é julgamento, não critério operacional.
