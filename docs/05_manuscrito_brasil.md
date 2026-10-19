> **Nota de contexto (pt-BR):** manuscrito do terceiro paper: o pipeline do simulador escrito
> pela LLM aplicado ao benchmark brasileiro (`09_Projetos_Paralelos/Benchmark_Saude_BR`).
> Plano congelado em `docs/04_plano_brasil.md` antes da geração. Números de
> `resultados/brasil/` (análise em `src/confirmatorio_brasil.py`). Em inglês por ser o artefato
> de submissão.

# Does an LLM's clinical knowledge transfer to Brazilian public health data? Knowledge-only simulators for prediction on SUS information systems

**Authors:** Victor Marchetti

## Abstract

**Objective.** To test whether a method that turned a large language model's (LLM) clinical
knowledge into training data for intensive care prediction in the United States also works on
Brazilian public health data, where predictors come from notification forms and administrative
records and outcomes include treatment abandonment and low birth weight.

**Methods.** For seven tasks of a benchmark built on public Brazilian health files (SIVEP-Gripe,
SINASC, SIH/SUS, SINAN), two independent instances of Claude Opus 5.5 per task wrote Python
simulators from a variable dictionary and a population description, with a model of how the
notification form is filled in. No real record was shown. Gradient-boosted trees trained on
20,000 simulated records were evaluated on real records alone and after recalibration or
continued training on 25 to 16,000 real records, against real-only models and a Gaussian copula
fitted to the same real records, with hypotheses and rules frozen before generation. Three
comparisons were added afterwards: AutoElicit run with the same LLM, keeping simulated records
alongside all real records, and rows written directly by the LLM.

**Results.** All five pre-specified hypotheses held in both generations. Averaged over seven
tasks, the simulator-only model reached an AUROC of 0.738–0.739, against 0.611 for models trained
on 50 real records and 0.766 for models trained on 16,000; it exceeded the 50-record model in
every task (+0.13 on average, larger than the +0.11 in intensive care data, contrary to the
prediction recorded before generation). Continued training tied with real-only models when all
records were used, recalibration on 50 records gave better Brier scores than real-only models
in every task, and a copula fitted to the same records added almost nothing. Knowing only the
direction of each effect (sign score, 0.68) accounted for about half of the gain. AutoElicit
with the same LLM ranked records about as well as the simulator but, without real records, was
poorly calibrated (Brier 0.355 vs 0.107); with 50 real records it matched the recalibrated
simulator and beat continued training. With up to 16,000 real records, adding simulated
records slightly reduced discrimination (−0.003 (−0.005 to −0.002)), and adding up to 100,000
reduced it further (−0.010 (−0.016 to −0.004) against 20,000), and rows written directly by the LLM
ranked records about as well as the same number of simulated rows but were less well calibrated.

**Conclusions.** The method transfers to Brazilian public health data from notification forms
and administrative records, with larger gains than in intensive care data.

## 1. Introduction

In intensive care data from MIMIC-IV, simulators written by an LLM from textbook knowledge
alone produced models that matched real-data models trained on hundreds of patients
(companion paper). That setting is favourable: physiology of critical illness is extensively
described in textbooks, laboratory values carry most of the signal, and the LLM has likely read
about MIMIC itself. Brazilian public health data are a harder and more relevant test. Predictors
are notification-form fields (symptoms, comorbidities ticked or left blank, schooling, region),
missingness reflects how forms are filled in across a continental health system, outcomes
include behaviour (abandoning tuberculosis treatment) and perinatal events, and the
literature describing these systems is mostly in Portuguese and much smaller. Health systems
where labelled data are scarce, such as a new municipality, a new disease or a new form version,
are where knowledge-based priors would be most useful.

We applied the same pipeline, unchanged except for replacing the laboratory test-ordering
model with a form-filling model, to seven tasks of a Brazilian benchmark, each with a published
real-data comparator.

## 2. Methods

### 2.1 Tasks and data

Seven tasks of the BR-HealthBench benchmark (companion paper): in-hospital death in adults and
in under-20s hospitalised with COVID-19 (SIVEP-Gripe 2020–2021), death in influenza (SIVEP-Gripe
2024), low birth weight with pre-delivery information (SINASC, São Paulo, 2019–2023), in-hospital
death of older adults with cardiovascular disease (SIH/SUS, Southeast, 2011–2012), loss to
follow-up in pulmonary tuberculosis (SINAN 2015–2022) and death in visceral leishmaniasis
(SINAN 2007–2019). Cohorts and predictors are those of the benchmark. For computational
reasons, each cohort was reduced to 20,000 records by outcome-stratified random sampling
(seed 0) when larger.

### 2.2 Simulators

The prompt was the one used for MIMIC-IV, with two changes fixed before generation: variables
are "recorded variables" rather than laboratory values, and the fourth component is a
recording model, in which the LLM decides, field by field, the probability that a field is left
blank or marked unknown as a function of the latent state and the setting (region, period,
type of service). The dictionary gave the population, time point, column names, meanings and
codings, and no number from the real data. For each task, two instances (generations 1 and 2)
wrote a simulator independently, restricted to their own folder, each producing 20,000 records
and a file of expected directions of association. Transcripts were audited for access outside
the folder and for web use.

### 2.3 Evaluation and hypotheses

Identical to the MIMIC-IV study: stratified 5×5 cross-validation, subsamples of 25 to 1,600
records and the full training fold, arms S (sign score), B (synthetic only), A (real only), T1
(recalibration), T2 (continued training) and C (Gaussian copula fitted to the real subsample),
hyperparameters by internal validation, AUROC, AUPRC, Brier score and calibration slope.
After the results of H1–H5 were known, three comparisons were added with fixed rules before
any of their results (plan deviations B2 and B3): AutoElicit (arm AE), run exactly as in the
MIMIC-IV study (authors' package, the same LLM through the batch API, 100 prompt pairs,
*n* = 0, 50 and all), with each nominal variable (race, region, state, diagnosis group, ICD
code, marital status) entered as 0/1 indicators named with their coding; arm M, all real
training records plus as many simulated records (1:1); and arm R, about 1,000 rows written
directly by the LLM from the same dictionary (10 calls of 100), compared with B_R, the same
number of rows drawn from the simulator. Rules: H6, Brier B − AE(0), upper 95% limit < 0; H7,
AUROC M(all) − A(all), lower limit > 0; H8, AUROC B_R(0) − R(0), lower limit > 0. After H7 was
known, the author asked whether more simulated records help (H7b, deviation B4): all real records
plus 20,000, 50,000 or 100,000 records from the same simulator, with the hyperparameters of arm B;
rule AUROC M100k(all) − M20k(all), lower limit > 0.
Hypotheses H1–H5 and their decision rules were those of the MIMIC-IV study, pooled across the
seven tasks, and declared confirmed if they held in both generations. The plan also recorded,
before generation, the prediction that gains would be smaller than in MIMIC-IV.

## 3. Results

### 3.1 Simulators

All 14 simulators (7 tasks × 2 generations) ran deterministically and produced 20,000 records
with a recording model. No instance used the web or touched any file outside its own folder
(Supplementary File S2). The instances encoded, among other things, the "risk factor" filter
of the SIVEP-Gripe form (comorbidity boxes left blank when the filter is "no"), the change of
form version during 2020, hospital-level differences in completeness, the rare recording of
"no" compared with "yes", and the fact that death cases are investigated and their forms
completed.

### 3.2 Pre-specified hypotheses

All five pre-specified hypotheses passed in both generations (Figure 2). Of the four added
hypotheses (†, Section 3.5), H6 passed in both generations, and H7, H7b and H8 did not pass in
either generation:

| | Comparison (mean of 7 tasks, 95% CI) | Generation 1 | Generation 2 |
|---|---|---|---|
| H1 | AUROC, simulator only − real (n = 50) | +0.128 (0.098 to 0.158) | +0.127 (0.095 to 0.159) |
| H2 | AUROC, continued training − real (n = 50) | +0.109 (0.085 to 0.133) | +0.107 (0.079 to 0.135) |
| H3 | AUROC, continued training − real (all) | −0.001 (−0.002 to 0.001) | 0.000 (−0.001 to 0.001) |
| H4 | AUROC, continued training − copula (n = 50) | +0.102 (0.075 to 0.129) | +0.100 (0.073 to 0.127) |
| H5 | Brier, recalibrated − real (n = 50) | −0.013 (−0.021 to −0.005) | −0.014 (−0.022 to −0.005) |
| H6† | Brier, simulator only − AutoElicit without data | −0.248 (−0.353 to −0.143) | −0.249 (−0.353 to −0.145) |
| H7† | AUROC, real + simulated (1:1) − real (all) | −0.003 (−0.005 to −0.002) | −0.004 (−0.006 to −0.001) |
| H7b† | AUROC, real + 100,000 − real + 20,000 simulated (all) | −0.010 (−0.016 to −0.004) | −0.010 (−0.017 to −0.003) |
| H8† | AUROC, simulator subsample − LLM-written rows (equal size) | +0.007 (−0.009 to 0.023) | −0.007 (−0.022 to 0.008) |

For H1, H2, H4 and H5 all seven tasks went in the same direction in both generations. The
prediction recorded in the plan, that gains would be smaller than in MIMIC-IV, was wrong: the
advantage over 50 real records was larger (+0.13 against +0.11).

### 3.3 Task results

**Table 1. AUROC on real records** (mean of 25 folds; cohorts reduced to 20,000 records; "real,
16,000" is the whole training fold). Published AUROC from the benchmark's comparators; * apparent
(no validation).

| Task | Sign score | Simulator only (g1 / g2) | Real, n = 50 | Simulator + continued training, n = 50 (g1 / g2) | Real, 16,000 | Published AUROC | Real records equivalent (g1 / g2) |
|---|---|---|---|---|---|---|---|
| COVID-19 death, adults (SIVEP-Gripe) | 0.684 | 0.756 / 0.768 | 0.668 | 0.746 / 0.758 | 0.785 | 0.813 | 800 / all |
| COVID-19 death, under 20 (SIVEP-Gripe) | 0.706 | 0.759 / 0.731 | 0.624 | 0.737 / 0.714 | 0.803 | 0.750 | 1600 / 800 |
| Influenza death, 2024 (SIVEP-Gripe) | 0.720 | 0.794 / 0.788 | 0.706 | 0.784 / 0.766 | 0.826 | 0.81* | 800 / 800 |
| Low birth weight, pre-delivery (SINASC) | 0.668 | 0.718 / 0.725 | 0.545 | 0.693 / 0.701 | 0.737 | — | 1600 / all |
| In-hospital death, 60+ cardiovascular (SIH/SUS) | 0.616 | 0.692 / 0.697 | 0.564 | 0.672 / 0.678 | 0.710 | 0.720* | all / all |
| TB loss to follow-up (SINAN) | 0.658 | 0.686 / 0.688 | 0.562 | 0.664 / 0.670 | 0.704 | 0.71–0.72 | all / all |
| Visceral leishmaniasis death (SINAN) | 0.698 | 0.767 / 0.768 | 0.606 | 0.740 / 0.736 | 0.800 | 0.78 | 1600 / 1600 |

Averaged over the seven tasks, the simulator-only model reached 0.738–0.739, against 0.611 for
real-only models with 50 records and 0.766 with 16,000. Real-only models needed 800 to 1,600
records, or the whole training fold, to reach the simulator. With all records, continued
training tied with real-only (0.766 in both). Recalibration on 50 records moved the median
calibration slope from 0.75 to 0.82–0.87, against 0.56 for real-only models on the same 50
records.

### 3.4 What the simulator adds beyond directions

The sign score averaged 0.678–0.680, so knowing the directions of effect accounted for about half
of the gain over 50 real records here, and the simulator added a further 0.06, more than in
MIMIC-IV (0.025). Simulator-only AUROC differed between generations by 0.001 to 0.028.

### 3.5 Added comparisons: AutoElicit, keeping simulated records, rows written by the LLM

These three comparisons were added after the results above were known and before any of their
own results (Section 2.3).

**AutoElicit (H6).** Run with the same LLM and the authors' package, AutoElicit's prior alone
reached a mean AUROC of 0.736 against 0.739 for the simulator alone
(simulator − AutoElicit +0.002 (−0.009 to 0.013); generation 2 +0.002 (−0.007 to 0.011)). Without real records it
was poorly calibrated (mean predicted risk 0.63; Brier 0.355 against
0.107), and H6 passed in both generations (−0.248 (−0.353 to −0.143); −0.249 (−0.353 to −0.145)). With 50 real records,
AutoElicit was higher than continued training of the simulator (0.719 against
0.737; −0.017 (−0.025 to −0.009)), and with all records continued training was higher than AutoElicit
(0.766 against 0.751; +0.015 (0.004 to 0.025)). With 50 records continued training
erodes the simulator (Section 3.3); against the recalibrated simulator, the use recommended for
few records, AutoElicit did not differ (AUROC −0.009 (−0.028 to 0.011); Brier +0.001 (−0.001 to 0.004)).

**Keeping simulated records with all real records (H7).** Unlike in MIMIC-IV, adding as many
simulated records as real ones to the full training fold did not help: H7 did not pass in either generation
(AUROC −0.003 (−0.005 to −0.002) and −0.004 (−0.006 to −0.001); 0.763 against 0.766), and the
difference from continued training was −0.003 (−0.005 to −0.001). Here "all" means up to 16,000 real
records, against a few hundred to under two thousand in the MIMIC-IV cohorts; with that many
records the real data already carry what the simulator knows, and its biases cost a little.

**More simulated records (H7b).** Adding 20,000, 50,000 or 100,000 records from the same simulator
to all real records (hyperparameters of arm B) made things steadily worse: H7b did not pass in either generation
(AUROC M100k − M20k −0.010 (−0.016 to −0.004) and −0.010 (−0.017 to −0.003)). Mean AUROC fell from 0.757–0.758
with 20,000 to 0.750–0.753 with 50,000 and 0.747–0.748 with 100,000, against
0.766 for real only (Brier also worse, +0.003 (0.001 to 0.006) for 100,000 against real
only). The more the simulated records outnumber the real ones, the more the simulator's biases
weigh in the model.

**Rows written by the LLM (H8).** With the same number of rows (about 1,000 per task), the
simulator's rows did not give better discrimination than rows written directly by the LLM: H8
did not pass in either generation (+0.007 (−0.009 to 0.023); −0.007 (−0.022 to 0.008); means 0.724 and 0.712 against
0.717 and 0.719). The simulator's rows were better calibrated (Brier
−0.020 (−0.029 to −0.010) and −0.019 (−0.028 to −0.009)), which the outcome rate does not explain (mean absolute
error 1.5 percentage points for the written rows and 1.8 for the simulators).
The simulator's 20,000 records gained +0.022 (0.010 to 0.034) and +0.019 (0.008 to 0.031) AUROC over the written
rows. Written rows with many binary fields repeated often (up to 206 identical rows
out of 1,000).

## 4. Discussion

The pipeline transferred to Brazilian public health data without changes other than replacing
the laboratory test-ordering model with a form-filling model, and the gain over few real
records was larger than in intensive care data. On seven tasks from four national information
systems, including behavioural and perinatal outcomes, a simulator written without any data was
worth hundreds to thousands of real records, and close to the full-data model in several tasks
(for example 0.686–0.688 against 0.704 for tuberculosis loss to follow-up, 0.767–0.768 against
0.800 for leishmaniasis death).

Two features may explain why the gain was larger than predicted. First, notification forms have
many binary fields with strong but well-known associations (age, comorbidities, oxygen
saturation, HIV, drug use), which the LLM encodes reliably; real-data models with 50 records
cannot estimate 30 such effects. Second, missingness in these forms follows recognisable rules
(filter questions, form versions, investigation of deaths), and the instances wrote them
explicitly; the simulator therefore added more beyond the sign score than in MIMIC-IV.

These data are less likely than MIMIC-IV to be memorised as a dataset: the cohorts are defined by
our benchmark, and their exact distributions do not appear in the literature. They are not
unpublished data, however, and the epidemiology of COVID-19, tuberculosis and leishmaniasis in
Brazil is widely described.

The added comparisons sharpen the practical advice. The simulator's edge over AutoElicit, which
elicits the same directions and strengths of effect for a linear model, is calibration without
data; its edge over rows written directly by the LLM is calibration and scale, not ranking at
equal size. And when thousands of real records exist, the simulator should not stay in the
training data.

**Limitations.** Cohorts were reduced to 20,000 records for computation, so "all" means 16,000
training records; the full-data baselines of the benchmark are slightly higher for the largest
tasks. Two generations per task. One LLM. Comorbidity fields in the SIH/SUS task come from a
single secondary-diagnosis field recorded at discharge (as in the published comparator). H6–H8 and H7b
were added after the results of H1–H5 were known.

## 5. Conclusion

An LLM's knowledge of medicine and of how Brazilian health information systems are filled in can
be turned, without any data, into training data worth hundreds to thousands of real records for
prediction on SIVEP-Gripe, SINASC, SIH/SUS and SINAN. The finding replicates and extends the
intensive care result in a setting where labelled data are often scarce.

## Figures

- **Figure 1.** AUROC by number of real records, per task and generation (`resultados/figuras/brasil_curvas.png`).
- **Figure 2.** Hypotheses H1–H5 (pre-specified) and H6, H7, H7b, H8 (added): paired differences per task, generations 1 and 2 (`brasil_hipoteses.png`).
- **Supplementary Table S3.** Rows written by the LLM: usable rows, duplicates, outcome rate and empty cells per task (`geracao/linhas_llm/resumo_linhas.json`).

## References

1. Companion paper: How many patients is a language model’s clinical knowledge worth? Knowledge-only simulators written by an LLM for tabular ICU prediction (this project, docs/03_manuscrito.md).
2. Companion paper: BR-HealthBench, a benchmark of clinical prediction tasks built on public Brazilian health data. https://github.com/victorovanimarchetti/BR-HealthBench
3. Baqui P, et al. *Sci Rep* 2021;11:15591. doi:10.1038/s41598-021-95004-8.
4. Capstick A, Krishnan RG, Barnaghi P. AutoElicit. *Proc ICML* 2025; PMLR 267:6746–6777.
5. Cordeiro P, Martins M. *Rev Saúde Pública* 2018;52:69.
6. Coura-Vital W, et al. *PLoS Negl Trop Dis* 2014;8:e3374.
7. Dawes RM. The robust beauty of improper linear models in decision making. *Am Psychol* 1979;34:571–582.
8. Hod S, Rosenblatt L, Stoyanovich J. Surrogate public data for differential privacy on tabular data. arXiv:2504.14368, 2025.
9. Nadeau C, Bengio Y. Inference for the generalization error. *Mach Learn* 2003;52:239–281.
10. Oliveira EA, et al. *J Pediatr* 2022;244:178–185.e3.
11. Rodrigues MMS, et al. *BMC Public Health* 2024;24:1385.
12. Sardinha DM, et al. *Immunol Res* 2026;74:62.
13. Törnqvist M, et al. A text-to-tabular approach to generate synthetic patient data using LLMs. *IEEE ICHI* 2025.
