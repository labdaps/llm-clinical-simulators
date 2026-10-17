# Synthetic cohort specification (knowledge-only generation)

## Population

Admissions of patients aged 60 years or older to hospitals paid by the Brazilian Unified Health
System (SUS) in the Southeast region (São Paulo, Rio de Janeiro, Minas Gerais, Espírito Santo)
in 2011 and 2012, whose principal diagnosis was a hypertensive disease, ischaemic heart disease,
heart failure or stroke. Source: the hospital admission authorisation records (AIH, SIH/SUS),
an administrative billing system. One row per admission (the same patient can appear more than
once; the public file does not identify patients). In this period the form had a single field
for a secondary diagnosis, often left blank.

## Time point

Information known at admission: age, sex, race, principal diagnosis, type of admission, state,
and the secondary diagnosis field. Length of stay, ICU use, procedures, costs and discharge
fields are not included.

## Columns (CSV, this exact order and these exact names)

| column | meaning | coding |
|---|---|---|
| idade | age at admission | years; never empty |
| sexo_masc | sex | 1 = male, 0 = female |
| raca | race/colour recorded on the admission form | 1 white, 2 black, 3 brown (parda), 4 East Asian descent (amarela), 5 Indigenous; empty = not recorded |
| grupo_dx | group of the principal diagnosis | 1 hypertensive diseases (ICD-10 I10-I15), 2 ischaemic heart disease (I20-I25), 3 heart failure (I50), 4 stroke (I60-I64) |
| dx_cid | ICD-10 code number of the principal diagnosis within chapter I | for example 10 = I10, 21 = I21, 50 = I50, 63 = I63 |
| urgencia | type of admission | 1 = urgent/emergency, 0 = elective |
| diabetes | secondary diagnosis: diabetes mellitus (E10-E14) | 1 = recorded as the secondary diagnosis, 0 = not recorded |
| renal_cronica | secondary diagnosis: chronic kidney disease (N18-N19) | 1 = recorded as the secondary diagnosis, 0 = not recorded |
| dpoc | secondary diagnosis: chronic lower respiratory disease (J40-J47) | 1 = recorded as the secondary diagnosis, 0 = not recorded |
| cancer | secondary diagnosis: malignant neoplasm (C00-C97) | 1 = recorded as the secondary diagnosis, 0 = not recorded |
| demencia | secondary diagnosis: dementia (F00-F03, G30) | 1 = recorded as the secondary diagnosis, 0 = not recorded |
| hepatopatia | secondary diagnosis: liver disease (K70-K76) | 1 = recorded as the secondary diagnosis, 0 = not recorded |
| fa_arritmia | secondary diagnosis: atrial fibrillation or other arrhythmia (I47-I49) | 1 = recorded as the secondary diagnosis, 0 = not recorded |
| obesidade | secondary diagnosis: obesity (E66) | 1 = recorded as the secondary diagnosis, 0 = not recorded |
| pneumonia | secondary diagnosis: pneumonia (J12-J18) | 1 = recorded as the secondary diagnosis, 0 = not recorded |
| icc_sec | secondary diagnosis: heart failure (I50) | 1 = recorded as the secondary diagnosis, 0 = not recorded |
| insuf_renal_aguda | secondary diagnosis: acute kidney failure (N17) | 1 = recorded as the secondary diagnosis, 0 = not recorded |
| tem_dx_secundario | any secondary diagnosis recorded | 1 = yes, 0 = no |
| uf | state of the hospital | 1 São Paulo, 2 Rio de Janeiro, 3 Minas Gerais, 4 Espírito Santo |
| outcome | death in hospital during this admission | 1 = yes, 0 = no; never empty |

Use a dot as decimal separator. Empty cell = missing.

## What you may use

Only your own knowledge. No real record, no outcome rate, no distribution and no rate of
missing fields from the real dataset is given to you.
