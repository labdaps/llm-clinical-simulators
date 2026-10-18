> **Nota de contexto (pt-BR):** manuscrito do projeto, em inglês por ser o artefato de
> submissão. Números de `resultados/confirmatorio/` e `resultados/autoelicit_bench/` (análise em
> `src/confirmatorio.py` e `src/autoelicit_benchmark.py`; tabelas e figuras em
> `resultados/tabelas/` e `resultados/figuras/paper_*.png`). O plano de análise foi congelado antes dos
> dados confirmatórios em `docs/02_plano_confirmatorio.md` (commit a9666f6). Revista-alvo
> sugerida: *npj Digital Medicine* ou *JAMIA*; formato e limite de palavras a ajustar.

# How many patients is a language model's clinical knowledge worth? Knowledge-only simulators written by an LLM for tabular ICU prediction

**Authors:** Victor Marchetti

## Abstract

**Objective.** To test whether a large language model (LLM), given only a variable dictionary
and a cohort description, can write a data-generating simulator whose synthetic patients train
a tabular model that predicts outcomes in real intensive care unit (ICU) patients, and whether
pre-training on these patients improves models trained on few real patients.

**Materials and methods.** For 14 prediction tasks built on MIMIC-IV 2.2 with the cohort rules of
an established ICU benchmark (YAIB), separate instances of Claude Opus 5.5 wrote Python
simulators with latent clinical state, correlated laboratory values, the outcome, and a
test-ordering model that decides which laboratory tests are missing. No real record was
shown to the model. Gradient-boosted trees trained on 20,000 simulated patients were
evaluated on real patients alone (synthetic-only), after recalibration, and after continued
training on *n* = 25 to all real patients, against models trained on real patients only, a
Gaussian-copula generator fitted to the same real patients, and, on AutoElicit’s own benchmark
datasets and splits, against the published results of that LLM prior-elicitation method. Hypotheses, tests and decision rules were frozen before two new,
independent generations of every simulator were produced and evaluated.

**Results.** All five testable pre-specified hypotheses held in both confirmatory generations.
Averaged over ten disease cohorts (378–2,199 patients), the simulator-only model reached an
AUROC of 0.764, against 0.656 for models trained on 50 real patients and 0.767 for models trained
on all available real patients; it exceeded the 50-patient model in every cohort. Continued
training on all patients did not hurt (0.778–0.780), recalibration on 50 patients gave better
Brier scores than real-only models in every cohort, and a copula fitted to the same patients added
little (+0.024 against +0.094). A sign score using only textbook directions reached 0.74. Results
were stable across generations (median range 0.022) and absent in a readmission negative control.
On AutoElicit's own benchmark, the simulator without real data exceeded every published
AutoElicit model on heart disease (0.885 vs at most 0.855) and tied on breast cancer (0.989).

**Conclusion.** An LLM-written simulator, with no access to patient data, is worth hundreds of
real patients for tabular ICU prediction; most of its value comes from knowing the direction of
effects, and it should be recalibrated before being retrained on the first real patients.

## 1. Introduction

Clinical prediction models are often needed where labelled data are scarce: a rare
condition, a new hospital, a new outcome definition. Clinicians in that position already hold
much of what a model would learn: which laboratory values signal danger, how they move
together, and which tests are ordered only when something is suspected. Large language
models (LLMs) encode a large part of this textbook knowledge. The question is how to turn it
into a model that predicts in real patients, and how many real patients that knowledge is
worth.

Three families of work approach this. The first asks the LLM to **write rows** of synthetic
patients from a textual description of the dataset [Törnqvist 2025; Barr 2025a; Barr 2025b];
these studies report utility close to real data on small clinical datasets, but exclude
missing values and do not ask how the synthetic data combine with real patients. The second
asks the LLM for **prior knowledge in parametric form**: coefficient priors for a Bayesian
logistic regression [Capstick 2025; Gouk & Gao 2024], the direction of each effect [Rezaeimanesh
2026], or feature importance [Jeong 2025]. AutoElicit, the most developed of these, showed
that elicited priors reduce the number of labelled samples needed on several public clinical
datasets [Capstick 2025]. The third, outside medicine, asks the LLM to **write a structural
causal model** from a schema, used to pre-train a network later fine-tuned on private data
[Hod 2025].

ICU data add two features that these approaches leave aside. Missingness is informative:
lactate, troponin or lipase are measured because a clinician suspected something, so the
absence of a value carries prognostic information that tree ensembles exploit [Agniel 2018;
Sharafoddini 2019]. And performance on ICU tasks depends strongly on cohort definition
and preprocessing, which is why benchmarks such as YAIB fix them [van de Water 2024].

We asked an LLM to write a full simulator for each task, including a test-ordering model,
and evaluated it on real MIMIC-IV patients under the YAIB cohort rules. We report how many
real patients the simulator is worth, whether pre-training on it helps when real patients
are few, whether it hurts when they are many, whether its advantage comes from knowledge
rather than from extra rows, and how it compares with AutoElicit run as published. The
exploratory phase used one simulator per task; all confirmatory claims rest on two new,
independent generations evaluated under an analysis plan frozen in advance.

## 2. Methods

### 2.1 Data source and cohorts

We used MIMIC-IV version 2.2 [Johnson 2023], the version used by the YAIB benchmark, which
contains de-identified records of patients admitted to the ICUs of Beth Israel Deaconess
Medical Center (Boston, MA, USA) between 2008 and 2019. Access was obtained through PhysioNet credentialing; the study uses
de-identified data under the PhysioNet Credentialed Health Data Use Agreement.

All cohorts follow the rules of the in-ICU mortality task of YAIB [van de Water 2024;
Rockenschaub 2023]: adults (≥ 18 years); one ICU stay per patient (the first eligible);
predictors summarised over the first 24 hours after ICU admission; prediction made at
24 hours; exclusion of stays shorter than 30 hours, so that no patient who died or left the
ICU during the predictor window is included.

The panel has 14 tasks (Table 1):

- **General ICU, in-ICU death** (task 13): every eligible first stay; outcome = death between
  ICU admission and ICU discharge. This is the YAIB mortality task.
- **Ten disease cohorts** (tasks 01–10): stays whose admission has the condition as the
  principal discharge diagnosis (ICD-9 or ICD-10; codes in Supplementary Table S1): sepsis,
  acute myocardial infarction, heart failure, pneumonia, gastrointestinal haemorrhage,
  pulmonary embolism, cirrhosis, ischaemic stroke, non-traumatic intracerebral haemorrhage,
  and traumatic intracranial injury. Outcome = in-hospital death.
- **Two control tasks**, 5,000 randomly sampled eligible stays each: 30-day readmission among
  patients discharged alive (expected to be barely predictable from first-day laboratory
  values; a negative control for spurious signal), and ICU stay longer than 7 days.
- **General ICU with the YAIB variable set** (task 14): same cohort and outcome as task 13,
  with the 48 dynamic and 4 static variables of YAIB, each summarised as a single value over
  the first 24 hours.

Tasks 01–13 use 21 predictors: age, sex and 19 laboratory values (the most abnormal value in
the window, in the clinically relevant direction; Supplementary Table S2). A test with no
result in the window is a missing value; no imputation is done for the tree models.

### 2.2 Knowledge-only simulators

For each task, a new instance of Claude Opus 5.5 (`claude-opus-5-5`), running as a Claude
Code sub-agent with file access restricted to its own working folder and no web access,
received a frozen prompt (Supplementary Box S1) and a specification file with the population
description, the predictor window, and the column names, meanings and units. It received no
patient record, no outcome rate, no distribution and no missingness rate. It was asked to
write a Python simulator structured as a generative model: (i) latent factors (case mix,
severity, organ dysfunction, comorbidity); (ii) laboratory values conditional on the latents,
with skewed distributions, correlations and physiological bounds; (iii) the outcome as a
probabilistic function of latents and laboratory values; and (iv) a **test-ordering model**
deciding, test by test, the probability that the test is drawn, as a function of the latent
state, with routine panels missing together and suspicion-driven tests ordered with
severity. Each instance ran its simulator to produce 20,000 patients and returned the
expected direction of association of each predictor with the outcome (`sinais.json`).
Transcripts of the instances were audited for access outside the working folder.

Three generations were produced for every task: generation 1 (exploratory, used to develop
the evaluation) and generations 2 and 3 (confirmatory), each by a fresh instance with the same
prompt and specification.

### 2.3 Models and comparators

All tree models are XGBoost [Chen 2016]. For each task, real patients were split by
stratified 5-fold cross-validation repeated 5 times (25 folds; seed 0); the test fold always
contains real patients only. Within the training fold, stratified subsamples of *n* = 25, 50,
100, 200, 400, 800 and 1,600 patients, and the full fold, were drawn once per fold and shared
by every arm.

- **A, real only:** XGBoost trained on the *n* real patients.
- **B, synthetic only:** XGBoost trained on the 20,000 simulated patients; no real patient.
- **T1, recalibrated:** B with a logistic recalibration (intercept and slope on the logit)
  estimated on the *n* real patients.
- **T2, continued training:** B used as the starting model; additional trees fitted on the
  *n* real patients (zero additional trees allowed).
- **S, sign score:** sum of z-scored predictors, each multiplied by the direction stated by
  the LLM; scaling parameters taken from the synthetic data. A floor for "knowledge of
  directions only" [Dawes 1979].
- **C, copula:** XGBoost on the *n* real patients plus 2,000 patients from a Gaussian copula
  fitted on those same patients (outcome, missingness indicators and values; correlation
  shrunk towards identity with weight *p*/(*p*+*n*)). Tests whether gains come from extra rows
  rather than external knowledge.
**Hyperparameters.** Arms A, B, T2 and C chose among six configurations (depth 1–5, learning
rate 0.05–0.10, minimum child weight 1–5, L2 penalty 1–10) and a number of trees by internal
validation on their own training data only (AUROC; 3-fold repeated 3 times up to 400 rows,
3-fold up to 5,000, a 20% hold-out above). B was tuned on synthetic data alone, so no real
patient informed it.

### 2.4 Outcomes and statistical analysis

The primary metric was AUROC; secondary metrics were the area under the precision–recall
curve (AUPRC), the Brier score and the calibration slope. **Real-patient equivalence** was the
smallest *n* at which the mean AUROC of A reached that of B.

The analysis plan (Supplementary File S1) was committed to the project repository before
generations 2 and 3 were produced. Within each task, the paired difference between two arms
was averaged over the 25 folds, with the Nadeau–Bengio corrected variance for repeated
cross-validation [Nadeau & Bengio 2003]. Across tasks, task-level differences were averaged
with a *t* interval (one observation per task). Six hypotheses, each with a pre-specified
rule, were tested in generation 2 and in generation 3 separately and declared confirmed if
they passed in both:

| | Hypothesis | Comparison | Rule (10 disease cohorts unless stated) |
|---|---|---|---|
| H1 | Synthetic-only beats 50 real patients | AUROC B − A(50) | lower 95% limit > 0 |
| H2 | Continued training helps with few patients | AUROC T2(50) − A(50) | lower 95% limit > 0 |
| H3 | Continued training does not hurt with all patients | AUROC T2(all) − A(all) | lower 95% limit > −0.01 |
| H4 | The gain comes from knowledge, not extra rows | AUROC T2(50) − C(50) | lower 95% limit > 0 |
| H5 | Recalibrated synthetic calibrates as well as real | Brier T1(50) − A(50) | upper 95% limit < 0.005 |
| H6 | The simulator calibrates better than AutoElicit without real data | Brier B − AE(0), 14 tasks | not run (Section 2.5) |

### 2.5 Comparison with AutoElicit on its own benchmark

AutoElicit elicits, through an LLM API at temperature 0.1, 100 normal priors per coefficient for
a Bayesian logistic regression [Capstick 2025]. Running it faithfully requires direct API
access, which this study did not have (the simulators were written by Claude Code sub-agents,
which do not expose temperature). Rather than an approximation, we compared the two methods on
**AutoElicit's own benchmark**, using the authors' code, data loaders, splits and published
results (repository `alexcapstick/llm-elicited-priors`, commit 568bdc9). The three
classification datasets with public data were used: heart disease (Cleveland, 299 patients,
10 predictors) and breast cancer (Wisconsin diagnostic, 569 patients, 30 predictors) as primary
datasets, and hypothyroidism (150 patients, 4 predictors) as secondary. Partitions and
subsamples were generated by the authors' code (10 stratified shuffle splits with 50% test;
*n* = 2, 5, 10, 20, 30, 40 and 50 training patients). For each dataset a new Claude Opus 5.5
instance wrote a simulator from a short dataset description, with the same prompt as the panel
minus the missingness model (these datasets have no missing values). Our arms B, T1 and T2 were
compared, split by split, with the AUROC published by the authors for AutoElicit with each of
nine LLMs and for their uninformative-prior regression (Nadeau–Bengio corrected *t* interval
over the 10 splits). Accuracy was not compared: the authors average the accuracy of stochastic
posterior-predictive draws, which is not comparable with a thresholded probability. The
hypothyroidism file stores laboratory values on an undocumented rescaled range; there, and only
there, each predictor was standardised separately in the synthetic and in the real data (using
the unlabelled training half), which AutoElicit does not use, so no conclusion rests on that
dataset. H6 (AutoElicit on MIMIC-IV) was not run and is reported as such. All of this was
registered as deviations D2 and D2a before any result was seen.

### 2.6 External benchmark check

To verify the cohort, the YAIB mortality task was rebuilt with its 48 dynamic and 4 static
variables (task 14, one value per variable over the first 24 hours) and a real-only model was
compared with the AUROC published by YAIB on MIMIC-IV 2.2. The official YAIB pipeline (ricu-based
extraction, LightGBM with hyperparameter search) was also run on MIMIC-IV 3.1 during development.

### 2.7 Data protection

No MIMIC-IV record was sent to any LLM service. Simulators were written without access to
real data. Analysis scripts
print aggregates only. The repository contains code, simulators, synthetic data and
aggregate results, and no patient-level data.

## 3. Results

### 3.1 Cohorts and simulators

On MIMIC-IV 2.2, the ten disease cohorts had 378 to 2,199 patients (40 to 480 deaths), the
general ICU cohort 37,037 patients (2,682 ICU deaths, 7.2%), and the two control cohorts 5,000
patients each (Supplementary Table S1). All 42 simulators (14 tasks × 3 generations) ran, were
deterministic and produced 20,000 patients with a test-ordering model. No instance used the web.
Sixteen of the 28 confirmatory instances wrote temporary check files in the session's shared
temporary folder, outside their own folder; four of them also listed that folder (file names
only). No instance opened a file it had not created, and no real data or results were in that
folder when generations 2 and 3 were written (Supplementary File S2).

### 3.2 Pre-specified hypotheses

All five testable hypotheses passed in both confirmatory generations (Figure 2) and also in the
exploratory generation:

| | Comparison (mean of 10 disease cohorts, 95% CI) | Generation 2 | Generation 3 |
|---|---|---|---|
| H1 | AUROC, simulator only − real (n = 50) | +0.107 (0.077 to 0.138) | +0.107 (0.081 to 0.133) |
| H2 | AUROC, continued training − real (n = 50) | +0.094 (0.067 to 0.120) | +0.092 (0.071 to 0.113) |
| H3 | AUROC, continued training − real (all patients) | +0.013 (−0.002 to 0.028) | +0.010 (0.003 to 0.018) |
| H4 | AUROC, continued training − copula (n = 50) | +0.070 (0.047 to 0.093) | +0.068 (0.052 to 0.084) |
| H5 | Brier, recalibrated − real (n = 50) | −0.014 (−0.020 to −0.008) | −0.014 (−0.020 to −0.009) |

For H1, H2, H4 and H5 every one of the ten cohorts went in the same direction in both
generations. Excluding the four instances that listed the temporary folder changed no verdict
(Supplementary Table S4). H6 (AutoElicit on MIMIC-IV) was not run (Section 2.5).

### 3.3 How many real patients the simulator is worth

Averaged over the ten disease cohorts, the simulator-only model reached an AUROC of 0.764 in
both confirmatory generations, against 0.656 for real-only models trained on 50 patients and
0.767 for real-only models trained on the whole training fold (Table 1, Figure 1). Where
real-only models reached the simulator, they needed 100 to 1,600 patients or the whole training
fold; in four of the ten cohorts they did not reach it even with all patients (pneumonia,
pulmonary embolism and ischaemic stroke in both generations, plus traumatic brain injury or
gastrointestinal haemorrhage). In the general ICU task the simulator matched 400 to 1,600
real patients, and with the 52 YAIB variables it matched 800.

**Table 1. AUROC on real patients, MIMIC-IV 2.2** (mean of 25 folds; sign score from generation 2).

| Task | Patients (events) | Sign score | Simulator only (g2 / g3) | Real, n = 50 | Simulator + continued training, n = 50 (g2 / g3) | Real, all | Simulator + continued training, all (g2 / g3) | Real patients equivalent (g2 / g3) |
|---|---|---|---|---|---|---|---|---|
| Sepsis | 2,099 (480) | 0.662 | 0.707 / 0.710 | 0.602 | 0.695 / 0.697 | 0.726 | 0.727 / 0.730 | 1600 / 1600 |
| Acute MI | 2,199 (214) | 0.825 | 0.853 / 0.869 | 0.782 | 0.846 / 0.850 | 0.869 | 0.866 / 0.875 | 800 / 1600 |
| Heart failure | 952 (101) | 0.688 | 0.682 / 0.714 | 0.587 | 0.664 / 0.703 | 0.745 | 0.734 / 0.750 | 200 / all |
| Pneumonia | 717 (100) | 0.651 | 0.721 / 0.690 | 0.544 | 0.700 / 0.660 | 0.653 | 0.719 / 0.688 | not reached / not reached |
| GI haemorrhage | 444 (44) | 0.779 | 0.782 / 0.807 | 0.731 | 0.777 / 0.797 | 0.788 | 0.795 / 0.795 | all / not reached |
| Pulmonary embolism | 380 (40) | 0.837 | 0.803 / 0.808 | 0.693 | 0.784 / 0.790 | 0.802 | 0.813 / 0.814 | not reached / not reached |
| Cirrhosis | 378 (67) | 0.721 | 0.774 / 0.750 | 0.725 | 0.770 / 0.754 | 0.783 | 0.802 / 0.794 | all / 100 |
| Ischaemic stroke | 1,342 (214) | 0.735 | 0.787 / 0.782 | 0.638 | 0.769 / 0.763 | 0.763 | 0.783 / 0.782 | not reached / not reached |
| Intracerebral haemorrhage | 1,031 (236) | 0.733 | 0.752 / 0.759 | 0.631 | 0.732 / 0.736 | 0.783 | 0.783 / 0.779 | 400 / 800 |
| Traumatic brain injury | 1,158 (159) | 0.730 | 0.777 / 0.749 | 0.632 | 0.763 / 0.734 | 0.761 | 0.783 / 0.771 | not reached / 800 |
| Control: 30-day readmission | 5,000 (977) | 0.582 | 0.592 / 0.587 | 0.521 | 0.570 / 0.571 | 0.596 | 0.590 / 0.598 | all / all |
| Control: ICU stay > 7 days | 5,000 (772) | 0.577 | 0.607 / 0.607 | 0.545 | 0.592 / 0.595 | 0.685 | 0.671 / 0.680 | 400 / 400 |
| General ICU (YAIB task) | 37,037 (2,682) | 0.718 | 0.728 / 0.757 | 0.657 | 0.711 / 0.736 | 0.816 | 0.815 / 0.815 | 400 / 1600 |
| General ICU, YAIB variables | 37,037 (2,682) | 0.721 | 0.787 / 0.789 | 0.660 | 0.776 / 0.764 | 0.875 | 0.872 / 0.874 | 800 / 800 |

The sign score, which uses only the textbook direction of each variable, averaged 0.736–0.740:
most of the advantage over few real patients is captured by knowing the directions, and the
simulator added about 0.025 on average.

### 3.4 Combining the simulator with real patients

Continued training on 50 real patients kept most of the simulator's advantage (0.748–0.750
against 0.656 real-only) but stayed slightly below the simulator alone (0.764): with very few
patients the extra trees fit noise. With all patients, continued training was at least as good
as real-only (0.778–0.780 against 0.767). Recalibration on 50 real patients moved the median
calibration slope from 0.77–0.81 (simulator only) to 0.91–0.95, against 0.56 for real-only
models trained on the same 50 patients, and gave a better Brier score than real-only models in
all ten cohorts (H5).

### 3.5 Stability across generations and controls

Simulator-only AUROC varied little between the three independent generations: the largest range
in a task was 0.041 (gastrointestinal haemorrhage) and the median range 0.022 (Figure 3). In the
negative control, 30-day readmission, every arm stayed near chance (simulator 0.587–0.592,
real-only with all patients 0.596): the method did not create signal where first-day laboratory
values carry little.

### 3.6 Comparison with AutoElicit on its own benchmark

On heart disease, the simulator without any real patient reached an AUROC of 0.885, above
AutoElicit with every one of the nine published LLMs at every sample size up to 50 patients
(best: GPT-4-turbo, 0.855 at n = 50; uninformative prior 0.829); paired differences against
GPT-4-turbo ranged from +0.031 to +0.071, with confidence intervals that mostly crossed zero. On
breast cancer the simulator reached 0.989, equal to the best published AutoElicit (GPT-4-turbo,
0.989) and to the uninformative regression with 50 patients (0.990). On the secondary
hypothyroidism dataset it reached 1.000 against 0.995 (Figure 4). Continued training on 20–40
heart disease patients lowered the AUROC (0.846 at n = 20); recalibration did not.

### 3.7 External benchmark check

Our extraction of the YAIB mortality task with its 52 variables on MIMIC-IV 2.2 gave a real-data
AUROC of 0.875 with all patients, against 0.877 published by YAIB. The official YAIB pipeline, run on MIMIC-IV 3.1
(64,641 stays, 9.3% ICU mortality), gave cross-validated AUROCs of 0.872–0.875 in its
hyperparameter-search rounds; its final evaluation was not completed. Both agree with the
published value within 0.005.

## 4. Discussion

A language model given only a variable dictionary and a population description wrote simulators
whose synthetic patients trained gradient-boosted trees as good, on average, as trees trained on
every available real patient in ten small ICU disease cohorts, and better than trees trained on
50 real patients in all ten. The result held in two new generations written after the analysis
plan was frozen, was stable across generations, did not appear in a negative control, and did
not come from adding rows: a copula fitted to the same 50 patients gained 0.024 over real-only,
the simulator with continued training 0.094.

Three findings qualify this. First, the direction of each variable explains most of the gain: a
sign score without any data reached 0.74. The simulator's specific contribution is smaller
(about 0.025 in discrimination) but clearer in calibration and in the YAIB task with 52
variables, where the sign score stayed at 0.72 and the simulator reached 0.79. Second, continued
training with very few patients slightly erodes the simulator; recalibration is the safer use of
the first few dozen patients, and continued training pays off from a few hundred. Third, on
AutoElicit's own benchmark, with its published numbers, the simulator was better on heart
disease and tied on breast cancer; both datasets are public and well known, so memorisation
cannot be excluded for either method.

**Relation to prior work.** Knowledge-based priors [Capstick 2025; Gouk & Gao 2024], LLM-written
structural models outside medicine [Hod 2025] and LLM-generated rows [Törnqvist 2025] each cover
part of this design. The test-ordering model, absent from those generators, makes the synthetic
data usable by tree models that exploit informative missingness.

## 5. Limitations

(1) MIMIC-IV is widely described in the literature the model was trained on; part of the
knowledge may be about MIMIC itself. An unpublished dataset is the decisive test; the companion
study on Brazilian public health data is a partial answer. (2) A single LLM. (3) Our 21-variable
extraction is not the YAIB hourly time series. (4) Two disease cohorts had fewer than 50 deaths.
(5) AutoElicit was compared on its own datasets rather than on MIMIC-IV, because a faithful run
needs API access with fixed temperature. (6) Several confirmatory instances wrote temporary files
outside their folder; excluding those that listed the folder did not change any conclusion.

## 6. Conclusion

For ICU prediction with few labelled patients, an LLM-written simulator, built without access to
patient data, is worth hundreds of real patients; it should be recalibrated rather than
retrained on the first few dozen patients, and it does not hurt when abundant data arrive.

## Figures

- **Figure 1.** AUROC by number of real patients, per task (`resultados/figuras/paper_curvas.png`).
- **Figure 2.** Pre-specified hypotheses: paired differences per task with Nadeau–Bengio 95% CI, generations 2 and 3 (`paper_hipoteses_g2.png`, `paper_hipoteses_g3.png`).
- **Figure 3.** Simulator-only AUROC by task and generation (`paper_geracoes.png`).
- **Figure 4.** Comparison with AutoElicit on its own benchmark (`paper_autoelicit_benchmark.png`).

## References

References marked † were not part of the verified literature review
(`docs/01_revisao_literatura.md`) and must be checked against the source before submission.

1. Agniel D, Kohane IS, Weber GM. Biases in electronic health record data due to processes within the healthcare system: retrospective observational study. *BMJ* 2018;361:k1479. †
2. Barr AA, Guo E, Sezgin E. Zero-shot generation of synthetic neurosurgical data with large language models. *Neurosurg Focus* 2025;59(1):E17.
3. Barr AA, Quan J, Guo E, Sezgin E. Large language models generating synthetic clinical datasets: a feasibility and comparative analysis with real-world perioperative data. *Front Artif Intell* 2025;8. doi:10.3389/frai.2025.1533508.
4. Capstick A, Krishnan RG, Barnaghi P. AutoElicit: using large language models for expert prior elicitation in predictive modelling. *Proc ICML* 2025; PMLR 267:6746–6777.
5. Chen T, Guestrin C. XGBoost: a scalable tree boosting system. *Proc KDD* 2016:785–794. †
6. Dawes RM. The robust beauty of improper linear models in decision making. *Am Psychol* 1979;34(7):571–582.
7. Gouk H, Gao B. Automated prior elicitation from large language models for Bayesian logistic regression. *AutoML Conference* 2024.
8. Hod S, Rosenblatt L, Stoyanovich J. Do you really need public data? Surrogate public data for differential privacy on tabular data. arXiv:2504.14368, 2025.
9. Hollmann N, Müller S, Purucker L, et al. Accurate predictions on small data with a tabular foundation model. *Nature* 2025;637:319–326.
10. Jayawardhana M, et al. Transformers boost the performance of decision trees on tabular data across sample sizes. arXiv:2502.02672, 2025.
11. Jeong DP, Lipton ZC, Ravikumar P. LLM-Select: feature selection with large language models. *TMLR* 2025.
12. Johnson AEW, Bulgarelli L, Shen L, et al. MIMIC-IV, a freely accessible electronic health record dataset. *Sci Data* 2023;10:1. †
13. Nadeau C, Bengio Y. Inference for the generalization error. *Mach Learn* 2003;52:239–281. †
14. Rezaeimanesh S, Thind K, Siddiqui F, Ghassemi MM. What language models know but don't say: non-generative prior extraction for generalization. arXiv:2601.17609, 2026.
15. Rockenschaub P, et al. From single-hospital to multi-centre applications: enhancing the generalisability of deep learning models for adverse event prediction in the ICU. arXiv:2303.15354, 2023.
16. Seedat N, Huynh N, van Breugel B, van der Schaar M. Curated LLM: synergy of LLMs and data curation for tabular augmentation in low-data regimes. *Proc ICML* 2024; PMLR 235:44060–44092.
17. Sharafoddini A, Dubin JA, Maslove DM, Lee J. A new insight into missing data in intensive care unit patient profiles: observational study. *JMIR Med Inform* 2019;7(1):e11605. †
18. Törnqvist M, Zucker J-D, Fauvel T, et al. A text-to-tabular approach to generate synthetic patient data using LLMs. *IEEE ICHI* 2025; arXiv:2412.05153.
19. van de Water R, Schmidt H, Elbers P, Thoral P, Arnrich B, Rockenschaub P. Yet Another ICU Benchmark: a flexible multi-center framework for clinical machine learning. *ICLR* 2024; arXiv:2306.05109.
20. Zhu Y, Gao J, Wang Z, et al. ClinicRealm: re-evaluating large language models with conventional machine learning for non-generative clinical prediction tasks. arXiv:2407.18525, 2025.
