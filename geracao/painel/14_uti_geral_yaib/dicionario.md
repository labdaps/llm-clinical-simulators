# Synthetic cohort specification (knowledge-only generation)

## Population

Adult patients (18 years or older) admitted to an intensive care unit of a large tertiary academic hospital in the United States, for any reason (unselected medical and surgical ICU case mix). Only patients who were still in the ICU 30 hours after ICU admission are included: anyone who died or left the ICU before that is excluded. One row per patient (their first such ICU stay).

## Time window

All laboratory and vital-sign variables summarise the first 24 hours after ICU admission.
Each is the single value stated below for that window (the most abnormal value, a mean, or
the total for urine output). A measurement that was not taken in that window is an empty
cell. height and weight are recorded once, and can also be missing. The outcome is
predicted at the end of that window, 24 hours after ICU admission.

## Columns (CSV, this exact order and these exact names)

| column | meaning | unit |
|---|---|---|
| age | age at admission | years |
| male | sex, 1 = male, 0 = female | 0/1 |
| height | height | cm |
| weight | weight at admission | kg |
| alb_min | lowest serum albumin | g/dL |
| alp_max | highest alkaline phosphatase | IU/L |
| alt_max | highest alanine aminotransferase | IU/L |
| ast_max | highest aspartate aminotransferase | IU/L |
| be_min | lowest base excess (blood gas) | mEq/L |
| bicar_min | lowest serum bicarbonate | mEq/L |
| bili_max | highest total bilirubin | mg/dL |
| bili_dir_max | highest direct bilirubin | mg/dL |
| bnd_max | highest band neutrophils | % of white cells |
| bun_max | highest blood urea nitrogen | mg/dL |
| ca_min | lowest total serum calcium | mg/dL |
| cai_min | lowest ionized calcium (blood gas) | mmol/L |
| ck_max | highest creatine kinase | IU/L |
| ckmb_max | highest creatine kinase MB | ng/mL |
| cl_max | highest serum chloride | mEq/L |
| crea_max | highest serum creatinine | mg/dL |
| crp_max | highest C-reactive protein | mg/L |
| fgn_min | lowest fibrinogen | mg/dL |
| glu_max | highest serum glucose | mg/dL |
| hgb_min | lowest hemoglobin | g/dL |
| inr_max | highest INR | ratio |
| k_max | highest serum potassium | mEq/L |
| lact_max | highest blood lactate | mmol/L |
| lymph_min | lowest lymphocytes | % of white cells |
| mch_mean | mean MCH | pg |
| mchc_mean | mean MCHC | g/dL |
| mcv_mean | mean MCV | fL |
| methb_max | highest methemoglobin (blood gas) | % |
| mg_min | lowest serum magnesium | mg/dL |
| na_min | lowest serum sodium | mEq/L |
| neut_max | highest neutrophils | % of white cells |
| pco2_max | highest pCO2 (blood gas) | mmHg |
| ph_min | lowest pH (blood gas) | pH units |
| phos_max | highest serum phosphate | mg/dL |
| plt_min | lowest platelet count | 10^3/uL |
| po2_min | lowest pO2 (blood gas) | mmHg |
| ptt_max | highest partial thromboplastin time | seconds |
| tnt_max | highest troponin T | ng/mL |
| wbc_max | highest white blood cell count | 10^3/uL |
| hr_max | highest heart rate | beats/min |
| sbp_min | lowest systolic blood pressure | mmHg |
| dbp_min | lowest diastolic blood pressure | mmHg |
| map_min | lowest mean arterial pressure | mmHg |
| resp_max | highest respiratory rate | breaths/min |
| temp_max | highest body temperature | degrees Celsius |
| o2sat_min | lowest peripheral oxygen saturation | % |
| fio2_max | highest inspired oxygen fraction | % |
| urine_24h | total urine output | mL |
| outcome | died in the ICU during this ICU stay, 1 = yes, 0 = no | 0/1 |

age, male and outcome are never empty. Use a dot as decimal separator.

## What you may use

Only your own clinical knowledge: pathophysiology, textbook prognostic factors, published
severity scores, typical ICU case mix, usual test-ordering practice. You have no access to
any patient dataset and must not look for one. Nothing about the true distributions, the
true outcome rate or the true rates of unmeasured tests in this cohort is given to you;
decide them from what you know.
