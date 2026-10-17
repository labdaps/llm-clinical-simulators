# Synthetic cohort specification (knowledge-only generation)

## Population

Patients of all ages with SARI notified in Brazil during 2024 (COVID-19 vaccines and annual
influenza vaccination available), with influenza virus infection confirmed by RT-PCR, and whose
outcome was recorded. Almost all are hospitalised.

## Source and time point

The national surveillance system for severe acute respiratory illness (SARI) in Brazil,
SIVEP-Gripe. Every hospitalised SARI case in public and private hospitals must be notified on a
standard form, filled in by hospital or surveillance staff. All predictors come from the
notification form at admission. Nothing that happens after admission (ICU, ventilation, length
of stay) is included. One row per notified case.

## Columns (CSV, this exact order and these exact names)

| column | meaning | coding |
|---|---|---|
| idade | age at notification | years; 0 for infants under one year; never empty |
| sexo_masc | sex | 1 = male, 0 = female |
| raca | self-declared race/colour | 1 white, 2 black, 3 East Asian descent (amarela), 4 brown (parda), 5 Indigenous; empty = not recorded |
| escolaridade | schooling | 0 none, 1 primary 1st-5th grade, 2 primary 6th-9th grade, 3 secondary, 4 higher education; empty = unknown or not applicable (children) |
| regiao | macro-region of the notifying state | 1 North, 2 Northeast, 3 Southeast, 4 South, 5 Centre-West |
| zona_urbana | area of residence | 1 urban or peri-urban, 0 rural, empty = unknown |
| nosocomial | infection acquired in hospital | 1 = yes, 0 = no, empty = unknown or not recorded |
| cardiopati | comorbidity: chronic cardiovascular disease | 1 = yes, 0 = no, empty = unknown or not recorded |
| hematologi | comorbidity: chronic haematological disease | 1 = yes, 0 = no, empty = unknown or not recorded |
| sind_down | comorbidity: Down syndrome | 1 = yes, 0 = no, empty = unknown or not recorded |
| hepatica | comorbidity: chronic liver disease | 1 = yes, 0 = no, empty = unknown or not recorded |
| asma | comorbidity: asthma | 1 = yes, 0 = no, empty = unknown or not recorded |
| diabetes | comorbidity: diabetes mellitus | 1 = yes, 0 = no, empty = unknown or not recorded |
| neurologic | comorbidity: chronic neurological disease | 1 = yes, 0 = no, empty = unknown or not recorded |
| pneumopati | comorbidity: other chronic lung disease | 1 = yes, 0 = no, empty = unknown or not recorded |
| imunodepre | comorbidity: immunodeficiency or immunosuppression | 1 = yes, 0 = no, empty = unknown or not recorded |
| renal | comorbidity: chronic kidney disease | 1 = yes, 0 = no, empty = unknown or not recorded |
| obesidade | comorbidity: obesity | 1 = yes, 0 = no, empty = unknown or not recorded |
| puerpera | comorbidity: postpartum woman (up to 45 days after delivery) | 1 = yes, 0 = no, empty = unknown or not recorded |
| febre | sign or symptom at presentation: fever | 1 = yes, 0 = no, empty = unknown or not recorded |
| tosse | sign or symptom at presentation: cough | 1 = yes, 0 = no, empty = unknown or not recorded |
| garganta | sign or symptom at presentation: sore throat | 1 = yes, 0 = no, empty = unknown or not recorded |
| dispneia | sign or symptom at presentation: dyspnoea | 1 = yes, 0 = no, empty = unknown or not recorded |
| desc_resp | sign or symptom at presentation: respiratory distress | 1 = yes, 0 = no, empty = unknown or not recorded |
| saturacao | sign or symptom at presentation: oxygen saturation below 95% at presentation | 1 = yes, 0 = no, empty = unknown or not recorded |
| diarreia | sign or symptom at presentation: diarrhoea | 1 = yes, 0 = no, empty = unknown or not recorded |
| vomito | sign or symptom at presentation: vomiting | 1 = yes, 0 = no, empty = unknown or not recorded |
| dor_abd | sign or symptom at presentation: abdominal pain | 1 = yes, 0 = no, empty = unknown or not recorded |
| fadiga | sign or symptom at presentation: fatigue | 1 = yes, 0 = no, empty = unknown or not recorded |
| perd_olft | sign or symptom at presentation: loss of smell | 1 = yes, 0 = no, empty = unknown or not recorded |
| perd_pala | sign or symptom at presentation: loss of taste | 1 = yes, 0 = no, empty = unknown or not recorded |
| vacina_gripe | received influenza vaccine in the last campaign | 1 = yes, 0 = no, empty = unknown or not recorded |
| vacina_covid | received any COVID-19 vaccine dose | 1 = yes, 0 = no, empty = unknown or not recorded |
| outcome | death from any cause during this episode, 1 = yes, 0 = no (cured/discharged) | never empty |

Use a dot as decimal separator. Empty cell = missing.

## What you may use

Only your own knowledge. No real record, no outcome rate, no distribution and no rate of
missing fields from the real dataset is given to you.
