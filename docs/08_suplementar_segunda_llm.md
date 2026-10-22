> **Nota de contexto (pt-BR):** arquivo suplementar S3 do manuscrito (`07_manuscrito.md`). Análise de
> sensibilidade com uma segunda LLM, aberta e menor (Gemma 4 12B), e com a mistura meio a meio dos
> simuladores das duas LLMs. Exploratória: desvios D10 e D11 em `02_plano_confirmatorio.md` e B7 em
> `04_plano_brasil.md`. Em inglês por acompanhar a submissão. Gerador: `src/gera_gemma.py`; mistura:
> `src/mistura_llms.py`; arquivo das respostas: `geracao/gemma/`; resultados:
> `resultados/confirmatorio/g6`, `g7` e `resultados/brasil/g5`.

# Supplementary File S3. Sensitivity analysis: simulators written by a second, smaller open LLM

## Methods

The same request, output schema, automatic validation and correction rule used for the main
simulators (Section 2.4) were given to an open model run locally on a laboratory server: Gemma 4 12B
instruct (`gemma-4-12B-it-QAT-GGUF`, 11.9 billion parameters, 4-bit quantised, served by llama.cpp),
with reasoning off (with it on, the model did not finish even a trivial task), temperature 0.2 and
seed 0. Up to two corrections were allowed, each showing only the failed checks; the first valid
simulator was kept, with no selection by result. The analysis was registered before generation;
before registration, a probe on two tasks had been seen (Supplementary File S1, departure D10).
Evaluation used the same folds and arms that depend on the simulator: simulator only, recalibration
and continued training along the ladder of real patients, and comparisons 1–6.

A half-and-half mixture was added after the first Gemma results had been seen (departure D11):
10,000 patients drawn from the main simulator and 10,000 from the Gemma simulator of each MIMIC-IV
task (seed 0), with no new LLM call.

## Results

**Simulators.** Gemma wrote a valid simulator for all 14 MIMIC-IV tasks (9 at the first attempt)
but for only 2 of the 7 Brazilian tasks; the other five programs still failed after two corrections,
all with programming errors (probabilities not summing to one, blank fields cast to numbers, a
misspelled variable name repeated after the error message). Its simulators overstated the outcome
rate in 13 of 14 MIMIC-IV tasks, above 0.9 in four (general ICU: 0.999 against 0.072 in real
patients).

**Table S3.1. Comparisons 1–6, MIMIC-IV** (mean difference over tasks, 95% CI; bold: rule met).

| | Comparison | Main simulator | Gemma 4 12B | Half main, half Gemma |
|---|---|---|---|---|
| 1 | Simulator only − real, *n* = 50 (AUROC) | **+0.102** (0.070 to 0.133) | +0.014 (−0.021 to 0.050) | **+0.099** (0.070 to 0.127) |
| 2 | Continued training − real, *n* = 50 (AUROC) | **+0.090** (0.064 to 0.116) | **+0.026** (0.000 to 0.052) | **+0.089** (0.066 to 0.113) |
| 3 | Continued training − real, all (AUROC) | **+0.011** (0.002 to 0.020) | −0.002 (−0.011 to 0.006) | **+0.007** (−0.002 to 0.016) |
| 4 | Continued training − copula, *n* = 50 (AUROC) | **+0.067** (0.050 to 0.084) | +0.003 (−0.030 to 0.035) | **+0.066** (0.050 to 0.081) |
| 5 | Recalibrated − real, *n* = 50 (Brier) | **−0.014** (−0.019 to −0.009) | **−0.006** (−0.011 to −0.001) | **−0.014** (−0.019 to −0.009) |
| 6 | Simulator only − AutoElicit, no real patient (Brier) | **−0.122** (−0.149 to −0.095) | +0.188 (0.024 to 0.352) | **−0.116** (−0.141 to −0.090) |

Comparisons 1–5: ten disease cohorts; comparison 6: all 14 tasks.

**Table S3.2. Gemma and mixture against the main simulator, same arm and folds** (MIMIC-IV, 14
tasks; mean difference, 95% CI; tasks in which the alternative was better).

| Arm | Real patients | Gemma − main (AUROC) | Mixture − main (AUROC) |
|---|---|---|---|
| Simulator only | 0 | −0.100 (−0.157 to −0.044); 1/14 | −0.004 (−0.010 to 0.002); 5/14 |
| Recalibration | 50 | −0.107 (−0.152 to −0.062); 1/14 | −0.007 (−0.018 to 0.003); 4/14 |
| Continued training | 25 | −0.081 (−0.121 to −0.042); 1/14 | −0.003 (−0.010 to 0.005); 5/14 |
| Continued training | 50 | −0.064 (−0.096 to −0.032); 1/14 | −0.000 (−0.005 to 0.004); 6/14 |
| Continued training | 200 | −0.039 (−0.056 to −0.021); 0/14 | −0.004 (−0.010 to 0.001); 4/14 |
| Continued training | all | −0.012 (−0.022 to −0.003); 5/14 | −0.004 (−0.009 to −0.000); 3/14 |

Brier, simulator only: Gemma − main +0.310 (0.130 to 0.489); mixture − main +0.006 (−0.001 to 0.013).

**Table S3.3. Brazilian tasks with a valid Gemma simulator** (mean AUROC over 25 folds).

| Task | Arm | Main simulator | Gemma 4 12B | Real only |
|---|---|---|---|---|
| Visceral leishmaniasis death | Simulator only | 0.765 | 0.702 | — |
| | Continued training, *n* = 50 | 0.746 | 0.684 | 0.606 |
| | Continued training, all | 0.802 | 0.802 | 0.800 |
| Influenza death 2024 | Simulator only | 0.778 | 0.711 | — |
| | Continued training, *n* = 50 | 0.767 | 0.717 | 0.706 |
| | Continued training, all | 0.825 | 0.826 | 0.826 |

## Interpretation

With the smaller model the advantage largely disappeared: its simulator alone was not better than
50 real patients nor than the copula, and only continued training and recalibration, which let the
real patients decide how much to trust the simulator, kept a small gain. The method depends on the
model's capacity, both to encode clinical knowledge and to write a correct program. Mixing half of
each simulator matched the main simulator and kept its calibration although half of its patients
came from Gemma; the trees appear to separate the two sources, and real patients fall on the main
simulator's side. A weaker simulator diluted in a stronger one did not harm it, but added nothing.
