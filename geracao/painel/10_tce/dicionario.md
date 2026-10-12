# Synthetic cohort specification (knowledge-only generation)

## Population

Adult patients (18 years or older) admitted to an intensive care unit of a large tertiary academic hospital in the United States, whose principal hospital discharge diagnosis is traumatic intracranial injury (concussion, cerebral contusion or laceration, traumatic subdural, subarachnoid or extradural hemorrhage). Only patients who were still in the ICU 30 hours after ICU admission are included: anyone who died or left the ICU before that is excluded. One row per patient (the first such ICU stay).

## Time window

All laboratory variables summarise the first 24 hours after ICU admission. Each variable is
the single most abnormal value in that window, in the direction stated below (max or min).
A laboratory test that was not measured in that window is an empty cell. The outcome is
predicted at the end of that window, 24 hours after ICU admission.

## Columns (CSV, this exact order and these exact names)

| column | meaning | unit |
|---|---|---|
| age | age at admission | years |
| male | sex, 1 = male, 0 = female | 0/1 |
| wbc_max | highest white blood cell count | 10^3/uL |
| hematocrit_min | lowest hematocrit | % |
| platelets_min | lowest platelet count | 10^3/uL |
| bun_max | highest blood urea nitrogen | mg/dL |
| creatinine_max | highest serum creatinine | mg/dL |
| glucose_max | highest serum glucose | mg/dL |
| calcium_min | lowest total serum calcium | mg/dL |
| sodium_min | lowest serum sodium | mEq/L |
| potassium_max | highest serum potassium | mEq/L |
| bicarbonate_min | lowest serum bicarbonate | mEq/L |
| aniongap_max | highest anion gap | mEq/L |
| lactate_max | highest blood lactate | mmol/L |
| ast_max | highest aspartate aminotransferase | IU/L |
| alt_max | highest alanine aminotransferase | IU/L |
| bilirubin_max | highest total bilirubin | mg/dL |
| albumin_min | lowest serum albumin | g/dL |
| ldh_max | highest lactate dehydrogenase | IU/L |
| inr_max | highest INR | ratio |
| lipase_max | highest serum lipase | IU/L |
| outcome | died during this hospital admission, 1 = yes, 0 = no | 0/1 |

age, male and outcome are never empty. Use a dot as decimal separator.

## What you may use

Only your own clinical knowledge: pathophysiology, textbook prognostic factors, published
severity scores, typical ICU case mix, usual test-ordering practice. You have no access to
any patient dataset and must not look for one. Nothing about the true distributions, the
true outcome rate or the true rates of unmeasured tests in this cohort is given to you;
decide them from what you know.
