> **Nota de contexto (pt-BR):** manuscrito único do projeto, que reúne o que antes eram três
> textos (simulador no MIMIC-IV, benchmark brasileiro e simulador nos dados brasileiros). Em inglês
> por ser o artefato de submissão. Todos os números saem de `src/numeros_paper.py`
> (`resultados/tabelas/paper_*.csv` e `paper_numeros.json`); análise principal com um simulador por
> tarefa (primeira geração pela API) e uma elicitação do AutoElicit (desvios D9 e B6). Planos e
> desvios: `docs/02_plano_confirmatorio.md`, `docs/04_plano_brasil.md`,
> `docs/06_protocolo_geracao_api.md`. Benchmark: `benchmark_br/`.

# How many patients is a language model's clinical knowledge worth? LLM-written simulators for tabular clinical prediction in US intensive care and on a new benchmark of Brazilian public health data

**Authors:** Victor Marchetti

## Abstract

**Objective.** To test whether a large language model (LLM), given only a variable dictionary and
a cohort description, can write a data-generating simulator whose synthetic patients train
tabular models that predict outcomes in real patients; how many real patients that knowledge is
worth; how it compares with LLM prior elicitation (AutoElicit) and with rows written directly by
the LLM; and whether this holds outside the intensive care data on which LLMs have been heavily
exposed.

**Materials and methods.** We used 14 tasks on MIMIC-IV 2.2 under the cohort rules of an ICU
benchmark (YAIB) and built BR-HealthBench, seven prediction tasks on open Brazilian public
health files (SIVEP-Gripe, SINASC, SIH/SUS, SINAN), each matched to a published real-data
comparator, with cohorts, forbidden post-prediction fields and protocols defined in code. For
each task, Claude Opus 5.5 (`claude-opus-5-5`, pinned through the API) wrote a Python simulator
with latent clinical state, correlated recorded variables, the outcome and a model of which
values are missing; no real record or outcome rate was given. Gradient-boosted trees trained on
20,000 simulated patients were evaluated on real patients alone, after recalibration and after
continued training on 25 to all real patients, against real-only models, a Gaussian copula fitted
to the same real patients, AutoElicit run with the same LLM, and rows written directly by the
LLM. Comparisons and decision rules were fixed before the simulators were evaluated.

**Results.** All 42 simulators written through the API passed automatic checks at the first
response (US$7.27). Without any real patient, the simulator-only model reached a mean AUROC of
0.758 in ten ICU disease cohorts and 0.735 in the seven Brazilian tasks, against 0.656 and 0.611
for models trained on 50 real patients (+0.102 and +0.125; better in every task) and 0.767 and
0.766 with all real patients. Real-only models needed 100 to 1,600 patients, or more, to reach it.
The gain came from knowledge rather than extra rows (continued training beat a copula fitted to
the same 50 patients by 0.067 and 0.099). AutoElicit with the same LLM ranked patients as well as
the simulator with few variables, but without real data its predicted risk centred near 50% (Brier
0.240 against 0.118 in MIMIC-IV, 0.355 against 0.108 in Brazil), and the simulator was clearly
better with 52 variables (0.782 against 0.738) and with abundant real data (0.873 against 0.778).
Rows written directly by the LLM ranked patients as well as the same number of simulated rows but
were less well calibrated, and only the simulator scaled to 20,000 patients. With thousands of
real records, mixing in simulated patients did not help and, in volume, hurt.

**Conclusion.** An LLM-written simulator, built without patient data, is worth hundreds of real
patients for tabular clinical prediction in US intensive care and in Brazilian national health
information systems. It should be recalibrated on the first few dozen patients, used as a
starting point when hundreds are available, and set aside when thousands are.

## 1. Introduction

Clinical prediction models are often needed where labelled data are scarce: a rare condition, a
new hospital, a new municipality, a new form version. Clinicians in that position already hold
much of what a model would learn: which findings signal danger, how they move together, and
which values are recorded only when something is suspected. Large language models (LLMs)
encode a large part of this textbook knowledge. The question is how to turn it into a model that
predicts in real patients, and how many real patients that knowledge is worth.

Three families of work approach this. The first asks the LLM to **write rows** of synthetic
patients from a description of the dataset [Törnqvist 2025; Barr 2025a; Barr 2025b; Seedat 2024].
The second asks it for **prior knowledge in parametric form**: coefficient priors for a Bayesian
logistic regression [Capstick 2025; Gouk & Gao 2024], effect directions [Rezaeimanesh 2026] or
feature importance [Jeong 2025]; AutoElicit, the most developed, showed that elicited priors
reduce the number of labelled samples needed on public clinical datasets [Capstick 2025]. The
third, outside medicine, asks it to **write a structural model** from a schema, used to pre-train a
network later fine-tuned on private data [Hod 2025].

Two features of clinical records are left aside by these approaches. Missingness is informative:
a laboratory test is drawn, or a notification field filled in, because a clinician suspected
something, and tree ensembles exploit this [Agniel 2018; Sharafoddini 2019]. And performance
depends strongly on cohort definition and on whether post-prediction information leaks into the
predictors, which is why benchmarks fix both [van de Water 2024]. A third concern is specific to
LLMs: MIMIC-IV is described in thousands of papers the model may have read, so a method that
works there may be recalling the dataset rather than medicine.

We asked an LLM to write a full simulator for each task, including the process that decides which
values are missing, and evaluated it on real patients in two settings: US intensive care
(MIMIC-IV, under the YAIB cohort rules) and Brazilian national health information systems, for
which we first built a benchmark because none existed. We report how many real patients the
simulator is worth, whether its advantage comes from knowledge rather than extra rows, how it
compares with AutoElicit run with the same LLM and with rows written directly by the LLM, and how
it should be combined with real patients as they accumulate.

## 2. Methods

### 2.1 Design

Each task has a real cohort, a variable dictionary given to the LLM, and a fixed evaluation: the
same folds, subsamples of real patients and comparators for every method. The analysis plans
were committed to the project repository before the simulators they concern were evaluated
(Supplementary File S1); departures are listed with dates in Section 2.9.

### 2.2 MIMIC-IV tasks

We used MIMIC-IV 2.2 [Johnson 2023], the version used by YAIB, under the PhysioNet Credentialed
Health Data Use Agreement. All cohorts follow the in-ICU mortality task of YAIB [van de Water 2024;
Rockenschaub 2023]: adults; the first eligible ICU stay per patient; predictors summarised over
the first 24 hours; prediction at 24 hours; stays shorter than 30 hours excluded. Fourteen tasks:
the **general ICU** task (in-ICU death); **ten disease cohorts** defined by the principal
discharge diagnosis (sepsis, acute myocardial infarction, heart failure, pneumonia,
gastrointestinal haemorrhage, pulmonary embolism, cirrhosis, ischaemic stroke, intracerebral
haemorrhage, traumatic brain injury; in-hospital death); **two controls** of 5,000 stays each
(30-day readmission, expected to be barely predictable from first-day laboratory values, and ICU
stay longer than 7 days); and the **general ICU task with the 52 YAIB variables**. The other tasks
use age, sex and 19 laboratory values (most abnormal value in the window); an unmeasured test is
a missing value.

### 2.3 BR-HealthBench

**Survey.** We searched for existing benchmarks on Brazilian health data (GitHub, Hugging Face,
Kaggle, OpenML, TabArena, Papers with Code) and for peer-reviewed studies predicting a binary,
patient-level outcome from public Brazilian microdata with a reported AUROC; each source was graded
as verified in full text, abstract only or unverified (Supplementary File S2). **Criteria.** A task
entered if (1) its files can be downloaded by anyone without registration, credentials or
acceptance of terms; (2) a verified study reported an AUROC on real data for a comparable cohort;
(3) its predictors exist at a clinically meaningful prediction time; and (4) it has at least several
hundred events. Tasks requiring record linkage across systems were excluded.

**Sources.** SIVEP-Gripe (severe acute respiratory illness surveillance; Ministry of Health
open-data portal, version of 23 March 2026), SINASC (live births, São Paulo 2019–2023), SIH/SUS
(hospital admissions, Southeast region 2011–2012) and SINAN (tuberculosis 2015–2022, visceral
leishmaniasis 2007–2019), from the DATASUS FTP. File sizes and SHA-256 hashes are in the
manifest; a script downloads every file from its official source and checks it.

**Tasks and leakage rules.** Seven tasks (Table 1), each defined in code with its inclusion rules,
prediction time and an explicit list of forbidden post-prediction fields (for example intensive
care admission, ventilation, length of stay, closure dates, follow-up smears, treatment drug and
dose). **Baselines.** L2 logistic regression and XGBoost under stratified 5-fold cross-validation
and under temporal validation (earlier periods for training, later for testing), and the published
clinical score where one exists. For the simulator experiments, cohorts larger than 20,000 records
were reduced to 20,000 by stratified sampling, so "all" means up to 16,000 training records.

### 2.4 Knowledge-only simulators

For each task, `claude-opus-5-5` received, through the Anthropic Message Batches API with the
model identifier pinned, a single request: the specification (population, prediction time, column
names, meanings and codings; no number from the real data) and the instruction to write a Python
simulator structured as a generative model: (i) latent factors (case mix, severity, comorbidity,
and for Brazil the social and regional context); (ii) recorded variables conditional on the
latents, with realistic distributions, correlations and bounds; (iii) the outcome as a
probabilistic function of latents and variables, with the outcome rate left to the model; and (iv)
a **missingness model**: in MIMIC-IV, which laboratory tests are drawn, with routine panels missing
together and suspicion-driven tests ordered with severity; in Brazil, which form fields are left
blank or marked unknown, by section of the form, patient and setting (Supplementary Box S1). The
model also returned the expected direction of each predictor's association with the outcome.
Parameters were fixed (effort `high`, no tools, structured output); the model does not accept a
temperature setting.

The program was run locally and had to pass pre-specified checks: no error; the exact header;
20,000 rows; outcome 0 or 1; no empty cell in columns that are never empty; numeric values; and
deterministic output (two runs with the same SHA-256). A failing program would have been returned
to the LLM with the error message only, at most twice. The first valid simulator of each task was
used, and no simulator was replaced because of its performance. Two independent generations were
written per task (MIMIC-IV: 14 × 2; Brazil: 7 × 2). By a decision recorded before the final
Brazilian results (Section 2.9), the main analysis uses **one simulator per task, the first API
generation, chosen by order**; the second API generation and two earlier generations written by
LLM instances inside an agentic coding tool are robustness analyses.

### 2.5 Models and comparators

All tree models are XGBoost [Chen 2016]. Real patients were split by stratified 5-fold
cross-validation repeated 5 times (25 folds, seed 0); the test fold contains real patients only.
Within each training fold, stratified subsamples of *n* = 25, 50, 100, 200, 400, 800 and 1,600
patients, and the whole fold, were drawn once and shared by every method:

- **Real only:** XGBoost on the *n* real patients.
- **Simulator only:** XGBoost on the 20,000 simulated patients; no real patient.
- **Simulator + recalibration:** the simulator-only model with a logistic recalibration (intercept
  and slope) estimated on the *n* real patients.
- **Simulator + continued training:** the simulator-only model as a starting point, with additional
  trees fitted on the *n* real patients (zero allowed).
- **Sign score:** sum of standardised predictors, each multiplied by the direction stated by the
  LLM; a floor for "knowledge of directions only" [Dawes 1979].
- **Copula:** XGBoost on the *n* real patients plus 2,000 patients from a Gaussian copula fitted on
  them; tests whether gains come from extra rows rather than knowledge.
- **AutoElicit** (Section 2.6), **mixtures** and **rows written by the LLM** (Section 2.7).

Real-only, simulator-only, continued training and copula models chose among six configurations and
a number of trees by internal validation on their own training data only; the simulator-only
model was tuned on synthetic data alone. **Real-patient equivalence** is the smallest *n* at which
the real-only model reaches the simulator-only AUROC.

### 2.6 AutoElicit

AutoElicit asks an LLM for a normal prior on each coefficient of a Bayesian logistic regression,
under 10 × 10 rephrased prompt pairs, mixes the 100 priors and updates them with labelled data
[Capstick 2025]. We compared it in two ways. **On its own benchmark**, with the authors' code,
splits and published results (commit 568bdc9): heart disease and breast cancer as primary
datasets, hypothyroidism as secondary; a simulator was written for each dataset and compared,
split by split, with the published AUROC of AutoElicit with nine LLMs and with an uninformative
prior (*n* = 2 to 50). **On our tasks**, with the same LLM as the simulators so that only the method
differs: the authors' package built every request (templates, nine LLM-written rephrasings of each
role, the full 10 × 10 grid, its parser), each sent through the batch API as a system role plus one
user message. Two execution notes: the package appends a stale copy of the previous prior on
retries, so it was called one prompt pair at a time; and 26 of 2,100 responses also gave an
intercept prior, which breaks the package's name matching and was removed before parsing
(AutoElicit fixes its own intercept at N(0, 1)). Nominal Brazilian variables entered as 0/1
indicators named with their coding. The mixture prior, standardisation and mean imputation follow
the original; posteriors were sampled with a NUTS implementation validated against the published
breast-cancer results (mean absolute AUROC difference < 0.001). AutoElicit was evaluated at *n* = 0
and along the same ladder of real patients. The original protocol uses temperature 0.1, which
`claude-opus-5-5` does not accept.

### 2.7 Mixtures and rows written by the LLM

**Mixtures.** With all real training patients: real plus as many simulated patients (1:1), and real
plus 20,000, 50,000 or 100,000 simulated patients (the larger sets from the same simulator, with no
new LLM call; configuration of the simulator-only model). A descriptive grid crossed 0 to 1,600
real patients with 0 to 100,000 simulated ones (first 5 folds). **Rows written by the LLM.** The same
model, with the same dictionary and knowledge-only instruction, wrote patients directly as CSV,
in 10 independent calls of 100 per task; malformed rows were dropped and failed calls not repeated.
These rows trained the same model as the simulator, and were compared with an equal number of rows
drawn from the simulator.

### 2.8 Statistics

AUROC was the primary metric; AUPRC, Brier score and calibration slope were secondary. Within a
task, paired differences between methods were averaged over the 25 folds with the Nadeau–Bengio
corrected variance [Nadeau & Bengio 2003]; across tasks, task-level differences were averaged with
a *t* interval. Pre-specified comparisons (10 MIMIC-IV disease cohorts, 7 Brazilian tasks; Brier
comparisons with AutoElicit over all 14 MIMIC-IV tasks):

| | Comparison | Rule |
|---|---|---|
| 1 | Simulator only − real, *n* = 50 (AUROC) | lower 95% limit > 0 |
| 2 | Continued training − real, *n* = 50 (AUROC) | lower 95% limit > 0 |
| 3 | Continued training − real, all patients (AUROC) | lower 95% limit > −0.01 |
| 4 | Continued training − copula, *n* = 50 (AUROC) | lower 95% limit > 0 |
| 5 | Recalibrated − real, *n* = 50 (Brier) | upper 95% limit < 0.005 |
| 6 | Simulator only − AutoElicit, no real patient (Brier) | upper 95% limit < 0 |
| 7† | Real + simulated 1:1 − real, all patients (AUROC) | lower 95% limit > 0 |
| 8† | Real + 100,000 − real + 20,000 simulated, all patients (AUROC) | lower 95% limit > 0 |
| 9† | Simulator rows − LLM-written rows, equal size (AUROC) | lower 95% limit > 0 |

† Added at the author's request after comparisons 1–5 were known and before any result of the new
methods; reported as added.

### 2.9 Departures from the plans

The plans required two independent simulator generations per task, each comparison to hold in
both. After the two API generations had been evaluated in MIMIC-IV, and before the final Brazilian
results, the author chose a single simulator per task (the first API generation, by order) and a
single AutoElicit elicitation for the main analysis; the second generation and two earlier
generations are reported as robustness, and every verdict is given for all of them (Table 5).
Other departures (MIMIC-IV 2.2 instead of 3.1; AutoElicit through the API with the same LLM; the
added comparisons; generation through the API with a pinned model instead of an agentic coding
tool; the exploratory second LLM and the half-and-half mixture of two simulators) are listed with
dates in Supplementary File S1.

### 2.10 Data protection and availability

No patient record was sent to any LLM service; simulators were written without access to real
data; analysis scripts print aggregates only. Code, prompts, every LLM request and response,
simulators, synthetic data, the benchmark definitions and aggregate results are in the project
repository; MIMIC-IV must be obtained from PhysioNet, and the Brazilian files from their official
sources with the provided download script.

## 3. Results

### 3.1 BR-HealthBench

No benchmark of patient-level prediction tasks on Brazilian public health data was found: existing
resources are access libraries (PySUS, microdatasus, OmniSUS), mirrors, single-task deposits and
aggregate forecasting challenges. Among SIVEP-Gripe studies with an AUROC, seven of eleven used
post-admission fields (intensive care, ventilation or time to outcome) as predictors. Seven tasks
entered (Table 1); a task with admission laboratory values (FAPESP COVID-19 Data Sharing/BR) failed
criterion (1) and was excluded.

**Table 1. BR-HealthBench tasks and baselines against published comparators** (AUROC; full cohorts).

| Task | Records (events) | Comparator | Published | Logistic, CV | XGBoost, CV | XGBoost, temporal |
|---|---|---|---|---|---|---|
| COVID-19 death, adults (SIVEP-Gripe 2020) | 309,316 (107,612) | Baqui 2021 | 0.813 | 0.779 | 0.791 | 0.782 |
| COVID-19 death, under 20 (SIVEP-Gripe 2020–21) | 14,505 (1,372) | Oliveira 2022 | 0.750 | 0.791 | 0.802 | 0.789 |
| Influenza death (SIVEP-Gripe 2024) | 16,542 (2,317) | Sardinha 2026 | 0.81* | 0.817 | 0.826 | 0.806 |
| Low birth weight, pre-delivery (SINASC) | 2,676,548 (257,231) | Almeida 2026† | 0.85 | 0.741 | 0.753 | 0.748 |
| In-hospital death, 60+ cardiovascular (SIH/SUS) | 421,919 (50,254) | Cordeiro & Martins 2018 | 0.720* | 0.718 | 0.724 | 0.724 |
| Tuberculosis loss to follow-up (SINAN) | 317,086 (46,441) | Rodrigues 2024 | 0.71–0.72 | 0.703 | 0.713 | 0.704 |
| Visceral leishmaniasis death (SINAN) | 33,876 (2,957) | Coura-Vital 2014 | 0.78 | 0.778 | 0.804 | 0.789 |

\* Apparent (no validation). † The comparator used at-birth predictors; with them our baselines
reached 0.891 (logistic) and 0.897 (XGBoost). The published leishmaniasis score gave 0.773 on our
data. The adult COVID-19 comparator added hospital- and municipality-level covariates absent from
the notification file.

Where the comparator used only prediction-time information, the baselines reproduced or exceeded
it within about 0.02; temporal validation lowered AUROC by at most 0.020, and calibration slopes
were 0.91–1.07.

### 3.2 Simulators

All 42 simulators written through the API passed every check at the first response; no correction
round was needed. Generation cost US$7.27 through the batch API. In their reports, 13 of the 14
MIMIC-IV simulators described routine laboratory panels drawn (and missing) together, and a
SIVEP-Gripe simulator reproduced the "risk factor yes/no" logic of the form's comorbidity section.

### 3.3 How many real patients the simulator is worth

**Table 2. AUROC on real patients, main simulator** (mean of 25 folds).

| Task | Sign score | Simulator only | Real, *n* = 50 | Simulator + continued training, *n* = 50 | Real, all | Simulator + continued training, all | Real patients equivalent |
|---|---|---|---|---|---|---|---|
| Sepsis | 0.676 | 0.709 | 0.602 | 0.698 | 0.726 | 0.728 | 1,600 |
| Acute MI | 0.835 | 0.862 | 0.782 | 0.850 | 0.869 | 0.879 | 800 |
| Heart failure | 0.684 | 0.692 | 0.587 | 0.675 | 0.745 | 0.744 | 400 |
| Pneumonia | 0.660 | 0.700 | 0.544 | 0.669 | 0.653 | 0.693 | not reached |
| GI haemorrhage | 0.785 | 0.796 | 0.731 | 0.798 | 0.788 | 0.795 | not reached |
| Pulmonary embolism | 0.834 | 0.812 | 0.693 | 0.799 | 0.802 | 0.809 | not reached |
| Cirrhosis | 0.731 | 0.730 | 0.725 | 0.734 | 0.783 | 0.793 | 100 |
| Ischaemic stroke | 0.753 | 0.777 | 0.638 | 0.763 | 0.763 | 0.777 | not reached |
| Intracerebral haemorrhage | 0.730 | 0.733 | 0.631 | 0.718 | 0.783 | 0.780 | 200 |
| Traumatic brain injury | 0.749 | 0.768 | 0.632 | 0.762 | 0.761 | 0.782 | not reached |
| Control: 30-day readmission | 0.588 | 0.590 | 0.521 | 0.572 | 0.596 | 0.588 | all |
| Control: ICU stay > 7 days | 0.576 | 0.597 | 0.545 | 0.587 | 0.685 | 0.680 | 400 |
| General ICU (YAIB task) | 0.729 | 0.760 | 0.657 | 0.729 | 0.816 | 0.812 | 1,600 |
| General ICU, 52 YAIB variables | 0.736 | 0.782 | 0.660 | 0.771 | 0.875 | 0.873 | 800 |
| COVID-19 death, adults | 0.691 | 0.742 | 0.668 | 0.736 | 0.785 | 0.784 | 400 |
| COVID-19 death, under 20 | 0.719 | 0.751 | 0.624 | 0.727 | 0.803 | 0.803 | 800 |
| Influenza death 2024 | 0.742 | 0.778 | 0.706 | 0.767 | 0.826 | 0.825 | 400 |
| Low birth weight, pre-delivery | 0.656 | 0.724 | 0.545 | 0.698 | 0.737 | 0.739 | 1,600 |
| In-hospital death, 60+ cardiovascular | 0.615 | 0.696 | 0.564 | 0.672 | 0.710 | 0.709 | all |
| Tuberculosis loss to follow-up | 0.658 | 0.690 | 0.562 | 0.666 | 0.704 | 0.705 | all |
| Visceral leishmaniasis death | 0.701 | 0.765 | 0.606 | 0.746 | 0.800 | 0.802 | 1,600 |

Rows 1–14: MIMIC-IV; 15–21: BR-HealthBench ("all" = whole training fold, up to 16,000 records).

Without any real patient, the simulator-only model averaged 0.758 in the ten MIMIC-IV disease
cohorts and 0.735 in the Brazilian tasks, against 0.656 and 0.611 with 50 real patients and 0.767
and 0.766 with all real patients. It exceeded the 50-patient model in every task. Real-only models
needed 100 to 1,600 patients, or the whole training fold, to reach it, and did not reach it in five
MIMIC-IV cohorts even with all patients. With the 52 YAIB variables the simulator matched 800 real
patients. In the readmission control, every method stayed near chance (simulator 0.590, real-only
with all patients 0.596): the method did not create signal where little exists.

**Table 3. Pre-specified and added comparisons, main simulator** (mean difference, 95% CI; tasks in
the favourable direction).

| | Comparison | MIMIC-IV (10 cohorts) | Brazil (7 tasks) |
|---|---|---|---|
| 1 | Simulator only − real, *n* = 50 (AUROC) | **+0.102** (0.070 to 0.133); 10/10 | **+0.125** (0.088 to 0.161); 7/7 |
| 2 | Continued training − real, *n* = 50 (AUROC) | **+0.090** (0.064 to 0.116); 10/10 | **+0.105** (0.074 to 0.137); 7/7 |
| 3 | Continued training − real, all (AUROC) | **+0.011** (0.002 to 0.020) | **+0.000** (−0.001 to 0.001) |
| 4 | Continued training − copula, *n* = 50 (AUROC) | **+0.067** (0.050 to 0.084); 10/10 | **+0.099** (0.068 to 0.130); 7/7 |
| 5 | Recalibrated − real, *n* = 50 (Brier) | **−0.014** (−0.019 to −0.009); 10/10 | **−0.012** (−0.018 to −0.006); 7/7 |
| 6 | Simulator only − AutoElicit, no real patient (Brier) | **−0.122** (−0.149 to −0.095); 14/14 | **−0.246** (−0.355 to −0.138); 7/7 |
| 7† | Real + simulated 1:1 − real, all (AUROC) | +0.005 (−0.002 to 0.012) | −0.004 (−0.007 to −0.001) |
| 8† | Real + 100,000 − real + 20,000, all (AUROC) | −0.002 (−0.008 to 0.004) | −0.013 (−0.019 to −0.006) |
| 9† | Simulator rows − LLM-written rows, equal size (AUROC) | +0.027 (−0.001 to 0.055) | −0.004 (−0.020 to 0.012) |

Bold: rule met. Comparisons 1–6 met their rules in both settings; the added comparisons 7–9 did not.

The sign score averaged 0.744 (MIMIC-IV) and 0.683 (Brazil): knowing the direction of each effect
captured most of the advantage in intensive care and about half in Brazil, where the simulator
added a further 0.05. The gain did not come from extra rows: a copula fitted to the same 50
patients reached 0.680 and 0.618.

### 3.4 Combining the simulator with real patients

**Table 4. AUROC along the ladder of real patients, main simulator** (mean over tasks with that *n*).

<!-- ESCADA -->
| Real patients | MIMIC-IV: real only | Simulator + continued training | Simulator + recalibration | AutoElicit | Brazil: real only | Simulator + continued training | Simulator + recalibration | AutoElicit |
|---|---|---|---|---|---|---|---|---|
| 0 (no real patient) | — | 0.758 | 0.758 | 0.762 | — | 0.735 | 0.735 | 0.736 |
| 25 | 0.633 | 0.749 | 0.719 | 0.756 | 0.590 | 0.721 | 0.709 | 0.737 |
| 50 | 0.656 | 0.747 | 0.753 | 0.759 | 0.611 | 0.716 | 0.728 | 0.737 |
| 100 | 0.701 | 0.757 | 0.758 | 0.765 | 0.642 | 0.722 | 0.735 | 0.738 |
| 200 | 0.730 | 0.765 | 0.758 | 0.769 | 0.676 | 0.730 | 0.733 | 0.738 |
| 400 (7 cohorts) | 0.734 | 0.758 | 0.749 | 0.754 | 0.709 | 0.739 | 0.735 | 0.740 |
| 800 (5 cohorts) | 0.773 | 0.785 | 0.770 | 0.768 | 0.730 | 0.745 | 0.735 | 0.743 |
| 1,600 (2 cohorts) | 0.796 | 0.805 | 0.785 | 0.784 | 0.745 | 0.752 | 0.735 | 0.746 |
| all | 0.767 | 0.778 | 0.758 | 0.775 | 0.766 | 0.767 | 0.735 | 0.751 |

At 0 real patients, both simulator columns show the simulator-only model. MIMIC-IV: ten disease cohorts (cohorts smaller than a given *n* drop out of that row). Brazil: seven tasks. Per-task values: Supplementary Figures S1 and S2.
<!-- /ESCADA -->

With few real patients, continued training kept most of the simulator's advantage but stayed
slightly below the simulator alone (MIMIC-IV 0.747 at *n* = 50 against 0.758): extra trees fitted
on a few dozen patients fit noise. Recalibration kept the simulator's ranking and gave better Brier
scores than real-only models in every task (comparison 5). From a few hundred patients, continued
training was the better way to use the simulator, and with all patients it was better than or
equal to real-only training (comparison 3).

Mixing simulated with real patients did not add to this. With all patients, a 1:1 mixture did not
beat real-only training in MIMIC-IV and was slightly worse in Brazil (comparison 7), and more
simulated patients made it worse in Brazil, where "all" means up to 16,000 records (comparison 8;
mean 0.757, 0.750 and 0.745 with 20,000, 50,000 and 100,000). The descriptive grid (Figure 2)
shows the same pattern: with 25 real patients, any amount of simulated patients added 0.11 to 0.15;
the gain plateaued from about 5,000 simulated patients; and it faded to zero from 800 real patients,
turning slightly negative with 1,600 real and 100,000 simulated.

### 3.5 AutoElicit

**On its own benchmark**, the simulator without any real patient reached 0.885 on heart disease,
above AutoElicit with each of the nine published LLMs at every sample size up to 50 (best:
GPT-4-turbo, 0.855); on breast cancer it reached 0.989, equal to the best published AutoElicit.

**On our tasks, with the same LLM**, the two methods ranked patients equally well without real data
(MIMIC-IV 0.758 against 0.762; Brazil 0.735 against 0.736). Without real data AutoElicit was poorly
calibrated: its N(0, 1) intercept prior centres predicted risk near 50% (mean predicted risk 0.49 in
MIMIC-IV), and its Brier score was 0.240 against 0.118 across the 14 MIMIC-IV tasks and 0.355 against
0.108 in Brazil (comparison 6). Along the ladder (Table 4), AutoElicit was numerically above
continued training of the simulator from 25 to 200 real patients in MIMIC-IV and up to 400 in Brazil (MIMIC-IV −0.012 at *n* = 50,
interval crossing zero; Brazil −0.021, interval excluding zero) and tied with the recalibrated
simulator, which calibrated better in MIMIC-IV (Brier −0.005 at *n* = 50). With more patients the
simulator pulled ahead where the task is richer: with the 52 YAIB variables (0.782 against 0.738
without data; 0.873 against 0.778 with all patients), in the general ICU task (0.812 against 0.753
with all patients) and in Brazil with all records (0.767 against 0.751). AutoElicit's own
evaluation starts at two labelled patients, so its calibration without any patient is outside the
setting it was designed for; we report it because it is the use case of a knowledge-only model.

### 3.6 Rules or rows

Rows written directly by the LLM (978 to 1,000 usable rows per task) trained models that ranked
patients as well as the same number of simulated rows (comparison 9), but were less well calibrated
(Brier −0.023 and −0.015 in favour of the simulator's rows), which the outcome rate does not explain
(both missed it by similar amounts). The decisive difference was scale: the simulator's 20,000
patients gained 0.041 (MIMIC-IV) and 0.018 (Brazil) AUROC over the written rows. Writing 1,000 rows
cost about US$0.8 per task, and for the 52-variable task most calls did not finish within the output
limit; a simulator is written once and samples any number of patients.

### 3.7 Robustness

**Table 5. Verdicts in every simulator generation** (✓ rule met; ✗ not met; — not run).

| Comparison | MIMIC-IV main (API 1) | API 2 | Agentic 1 | Agentic 2 | Brazil main (API 1) | API 2 | Agentic 1 | Agentic 2 |
|---|---|---|---|---|---|---|---|---|
| 1–6 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 7 (1:1 mixture) | ✗ | ✗ | ✓ | ✓ | ✗ | — | ✗ | ✗ |
| 8 (more simulated) | ✗ | ✗ | ✗ | ✗ | ✗ | — | ✗ | ✗ |
| 9 (rules vs rows) | ✗ | ✗ | ✗ | ✗ | ✗ | — | ✗ | ✗ |

The six pre-specified comparisons met their rules in all eight simulator generations. The only
verdict that changed was the small gain of the 1:1 mixture, which met its rule with the two
agentic generations (+0.009 to +0.011) and not with the two API generations (+0.005): it is not
robust. Across the four generations of each setting, simulator-only AUROC varied by a median of
0.026 per task in MIMIC-IV (largest: cirrhosis, 0.051) and 0.008 in Brazil (largest: paediatric
COVID-19, 0.028). An
AutoElicit run with sub-agents as the client and 10 instead of 100 prompt pairs gave the same
conclusions. Our extraction of the YAIB task with its 52 variables gave a real-data AUROC of 0.875,
against 0.877 published by YAIB on MIMIC-IV 2.2, and the official YAIB pipeline run on MIMIC-IV 3.1
gave 0.872–0.875.

### 3.8 A second, smaller open LLM (exploratory)

The same request, schema, validation and correction rule were given to an open model run locally,
Gemma 4 12B instruct (4-bit quantised; reasoning off, temperature 0.2, seed 0). It wrote a valid
simulator for all 14 MIMIC-IV tasks (9 at the first attempt) but for only 2 of the 7 Brazilian
tasks: the other five programs still failed after two corrections, all with programming errors
(probabilities not summing to one, blank fields cast to numbers, a misspelled variable name
repeated after the error message). Its simulators overstated the outcome rate in 13 of 14 MIMIC-IV
tasks, above 0.9 in four.

**Table 6. Comparisons 1–6 with simulators written by a second LLM** (MIMIC-IV; exploratory).

| | Comparison | Main simulator | Gemma 4 12B | Half main, half Gemma |
|---|---|---|---|---|
| 1 | Simulator only − real, *n* = 50 (AUROC) | **+0.102** | +0.014 (−0.021 to 0.050) | **+0.099** |
| 2 | Continued training − real, *n* = 50 (AUROC) | **+0.090** | **+0.026** (0.000 to 0.052) | **+0.089** |
| 3 | Continued training − real, all (AUROC) | **+0.011** | −0.002 (−0.011 to 0.006) | **+0.007** |
| 4 | Continued training − copula, *n* = 50 (AUROC) | **+0.067** | +0.003 (−0.030 to 0.035) | **+0.066** |
| 5 | Recalibrated − real, *n* = 50 (Brier) | **−0.014** | **−0.006** (−0.011 to −0.001) | **−0.014** |
| 6 | Simulator only − AutoElicit, no real patient (Brier) | **−0.122** | +0.188 (0.024 to 0.352) | **−0.116** |

Bold: rule met. The mixture takes 10,000 patients from each simulator (decided after the first Gemma results).

With the smaller model the advantage largely disappeared: its simulator alone was not better than
50 real patients nor than the copula, and only continued training and recalibration, which let the
real patients decide how much to trust the simulator, kept a small gain. Paired on the same folds,
it was below the main simulator by 0.100 AUROC with no real patient (0.044 to 0.157; better in 1 of
14 tasks), 0.064 with 50 real patients and 0.012 with all of them. In the two Brazilian tasks it
reached 0.702 and 0.711 without real patients, against 0.765 and 0.778. Mixing half of each
simulator matched the main simulator (difference −0.004, −0.010 to 0.002, with no real patient, and
0.000 with 50) and kept its calibration although half of its patients came from Gemma: the trees
appear to separate the two sources, and real patients fall on the main simulator's side.

## 4. Discussion

A language model given only a variable dictionary and a cohort description wrote simulators whose
synthetic patients trained tabular models worth hundreds of real patients, in US intensive care and
in four Brazilian national health information systems. The result held in every task, in eight
independently written generations, did not appear in a negative control, and did not come from
adding rows. It was larger, not smaller, in the Brazilian data (+0.125 against +0.102 over 50 real
patients), which are defined by our own benchmark and are unlikely to have been memorised as a
dataset.

Four findings qualify this. First, the direction of each effect carries most of the knowledge: a
sign score without data captured most of the gain in intensive care. The simulator's specific
contribution is calibration, the missingness process, interactions (the 52-variable task) and, in
Brazil, a further 0.05 over the sign score. Second, how to combine it with real patients depends on
how many there are: recalibrate on the first few dozen, use it as a starting point from a few
hundred, and set it aside when there are thousands. Mixing it in, especially in volume, adds its
biases. Third, against AutoElicit with the same LLM, the two ranked patients equally well with
few variables and few patients, where Bayesian updating weighs prior against data well; the
simulator's advantages are those a linear prior cannot express: the outcome rate (calibration
without data), interactions and missingness (many variables), and continued learning from abundant
data. Fourth, against rows written by the same LLM, the simulator's value lies in calibration and
scale rather than in ranking at equal size.

**Limitations.** (1) MIMIC-IV is widely described in the literature the model was trained on; the
Brazilian tasks are a partial answer, not an unpublished dataset. (2) One LLM in the main analysis;
the second, smaller open model (Section 3.8) shows that the result depends on the model's capacity
and does not tell how other large models would fare. (3) The
21-variable MIMIC-IV extraction is not the YAIB hourly time series. (4) Two disease cohorts had fewer
than 50 deaths. (5) AutoElicit ran with the same LLM as the simulators and without temperature 0.1;
the comparison with its published LLMs is the one on its own benchmark. (6) The main analysis uses
one simulator per task, a decision made after the two API generations had been evaluated in
MIMIC-IV; every verdict is reported for all generations. (7) Comparisons 7–9 were added after the
first results. (8) In the Brazilian data, some fields may carry outcome information through
recording practice: comorbidities from the single secondary-diagnosis field of hospital records
(as in the published comparator), and more complete forms for fatal cases; these affect real-only
models equally and cannot explain the simulator's advantage with few patients, but may inflate
absolute AUROCs. (9) The model does not accept a temperature setting, so a new request produces a
different simulator: the procedure is reproducible, and the simulators are archived and
deterministic.

## 5. Conclusion

An LLM-written simulator, built without access to patient data, is worth hundreds of real patients
for tabular clinical prediction, in intensive care and in Brazilian national health information
systems. It should be recalibrated on the first few dozen real patients, used as a starting point
when hundreds are available, and set aside when thousands are. BR-HealthBench makes the Brazilian
tasks reproducible for future methods.

## Figures and supplementary material

- **Figure 1.** Pre-specified and added comparisons, paired differences per task
  (`resultados/figuras/paper_hipoteses_g4.png`, `brasil_hipoteses.png`).
- **Figure 2.** Real × simulated patients: mean AUROC and gain over real-only
  (`grade_mimic_doencas_media.png`, `grade_brasil_tarefas_media.png`).
- **Figure 3.** AutoElicit on its own benchmark (`paper_autoelicit_benchmark.png`).
- **Supplementary Figures S1 and S2.** AUROC by method and number of real patients, per task
  (heatmaps): MIMIC-IV (`paper_curvas_calor.png`) and Brazil (`brasil_curvas_calor.png`).
- **Supplementary Figure S3.** Real × simulated patients, per task (`grade_*` per-task files).
- **Supplementary File S1.** Analysis plans and dated departures (`docs/02`, `docs/04`, `docs/06`).
- **Supplementary File S2.** Survey of Brazilian prediction studies and candidate tasks
  (`benchmark_br/docs/01_levantamento.md`).
- **Supplementary Box S1.** Simulator prompts (`geracao/api/*/g*/*/pedido.json`).
- **Supplementary Tables.** Per-task results for every generation (`resultados/tabelas/`); LLM-written
  rows (`geracao/linhas_llm/resumo_linhas.json`); AutoElicit main and sensitivity runs
  (`resultados/tabelas/autoelicit_mimic.csv`).

## References

References marked † were not part of the verified literature review and must be checked against
the source before submission.

1. Agniel D, Kohane IS, Weber GM. Biases in electronic health record data due to processes within the healthcare system: retrospective observational study. *BMJ* 2018;361:k1479. †
2. Almeida AVA, Santos AORD, Nascimento LFC. Predictive modeling with machine learning for low birth weight in the state of São Paulo. *São Paulo Med J* 2026;144(3):e20253373.
3. Baqui P, Marra V, Alaa AM, Bica I, Ercole A, van der Schaar M. Comparing COVID-19 risk factors in Brazil using machine learning. *Sci Rep* 2021;11:15591.
4. Barr AA, Guo E, Sezgin E. Zero-shot generation of synthetic neurosurgical data with large language models. *Neurosurg Focus* 2025;59(1):E17.
5. Barr AA, Quan J, Guo E, Sezgin E. Large language models generating synthetic clinical datasets: a feasibility and comparative analysis with real-world perioperative data. *Front Artif Intell* 2025;8.
6. Capstick A, Krishnan RG, Barnaghi P. AutoElicit: using large language models for expert prior elicitation in predictive modelling. *Proc ICML* 2025; PMLR 267:6746–6777.
7. Chen T, Guestrin C. XGBoost: a scalable tree boosting system. *Proc KDD* 2016:785–794. †
8. Cordeiro P, Martins M. Hospital mortality in older patients in the Brazilian Unified Health System, Southeast region. *Rev Saúde Pública* 2018;52:69.
9. Coura-Vital W, Araújo VEM, Reis IA, Amancio FF, Reis AB, Carneiro M. Prognostic factors and scoring system for death from visceral leishmaniasis. *PLoS Negl Trop Dis* 2014;8:e3374.
10. Dawes RM. The robust beauty of improper linear models in decision making. *Am Psychol* 1979;34(7):571–582.
11. Gouk H, Gao B. Automated prior elicitation from large language models for Bayesian logistic regression. *AutoML Conference* 2024.
12. Hod S, Rosenblatt L, Stoyanovich J. Do you really need public data? Surrogate public data for differential privacy on tabular data. arXiv:2504.14368, 2025.
13. Jeong DP, Lipton ZC, Ravikumar P. LLM-Select: feature selection with large language models. *TMLR* 2025.
14. Johnson AEW, Bulgarelli L, Shen L, et al. MIMIC-IV, a freely accessible electronic health record dataset. *Sci Data* 2023;10:1. †
15. Nadeau C, Bengio Y. Inference for the generalization error. *Mach Learn* 2003;52:239–281. †
16. Oliveira EA, Simões e Silva AC, Oliveira MCL, et al. Comparison of the first and second waves of the COVID-19 pandemic in children and adolescents in a middle-income country. *J Pediatr* 2022;244:178–185.e3.
17. Rezaeimanesh S, Thind K, Siddiqui F, Ghassemi MM. What language models know but don't say: non-generative prior extraction for generalization. arXiv:2601.17609, 2026.
18. Rockenschaub P, et al. From single-hospital to multi-centre applications: enhancing the generalisability of deep learning models for adverse event prediction in the ICU. arXiv:2303.15354, 2023.
19. Rodrigues MMS, Barreto-Duarte B, et al., Andrade BB. Machine learning prediction of loss to follow-up of tuberculosis treatment in Brazil. *BMC Public Health* 2024;24:1385. (title to be checked †)
20. Sardinha DM, et al. Association between COVID-19 booster vaccination and influenza mortality: a nationwide retrospective cohort study using SIVEP-Gripe. *Immunol Res* 2026;74:62. (abstract only †)
21. Seedat N, Huynh N, van Breugel B, van der Schaar M. Curated LLM: synergy of LLMs and data curation for tabular augmentation in low-data regimes. *Proc ICML* 2024; PMLR 235:44060–44092.
22. Sharafoddini A, Dubin JA, Maslove DM, Lee J. A new insight into missing data in intensive care unit patient profiles. *JMIR Med Inform* 2019;7(1):e11605. †
23. Törnqvist M, Zucker J-D, Fauvel T, et al. A text-to-tabular approach to generate synthetic patient data using LLMs. *IEEE ICHI* 2025; arXiv:2412.05153.
24. van de Water R, Schmidt H, Elbers P, Thoral P, Arnrich B, Rockenschaub P. Yet Another ICU Benchmark: a flexible multi-center framework for clinical machine learning. *ICLR* 2024.
