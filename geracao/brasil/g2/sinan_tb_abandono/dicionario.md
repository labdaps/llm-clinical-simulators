# Synthetic cohort specification (knowledge-only generation)

## Population

Adults (18 years or older) notified in Brazil between 2015 and 2022 to the national notifiable
diseases system (SINAN) with **new** (never previously treated) **pulmonary-only** tuberculosis,
drug-susceptible as far as known (no rifampicin resistance on the molecular test and no
resistance on drug-susceptibility testing), who are not homeless, not deprived of liberty, not
health workers, not immigrants and not pregnant, and whose treatment ended either in **cure**
or in **loss to follow-up** (treatment abandonment, including primary abandonment). Patients
who died, were transferred, changed diagnosis or regimen, or failed treatment are not in the
file. One row per notification.

## Time point

All predictors come from the notification form filled in at diagnosis. Nothing from treatment
follow-up (monthly smears, directly observed therapy, closure dates) is included.

## Columns (CSV, this exact order and these exact names)

| column | meaning | coding |
|---|---|---|
| idade | age at notification | years; never empty |
| sexo_masc | sex | 1 = male, 0 = female |
| raca | self-declared race/colour | 1 white, 2 black, 3 East Asian descent (amarela), 4 brown (parda), 5 Indigenous; empty = unknown |
| escolaridade | schooling | 0 illiterate, 1 1st-4th grade incomplete, 2 4th grade complete, 3 5th-8th grade incomplete, 4 primary complete, 5 secondary incomplete, 6 secondary complete, 7 higher incomplete, 8 higher complete; empty = unknown |
| regiao | macro-region of the notifying state | 1 North, 2 Northeast, 3 Southeast, 4 South, 5 Centre-West |
| institucionalizado | living in an institution (asylum, shelter, psychiatric hospital, other) | 1 = yes, 0 = no, empty = unknown or not recorded |
| raiox_suspeito | chest X-ray suspicious of tuberculosis at diagnosis | 1 = suspicious, 0 = normal or other disease, empty = not done or unknown |
| baciloscopia_positiva | sputum smear microscopy at diagnosis | 1 = positive, 0 = negative, empty = not done or unknown |
| trm_detectavel | rapid molecular test (Xpert MTB/RIF) at diagnosis | 1 = M. tuberculosis detected, 0 = not detected, empty = not done, inconclusive or unknown |
| hiv_positivo | HIV test | 1 = positive, 0 = negative, empty = not done, pending or unknown |
| aids | AIDS as associated condition | 1 = yes, 0 = no, empty = unknown or not recorded |
| alcool | alcohol use disorder | 1 = yes, 0 = no, empty = unknown or not recorded |
| diabetes | diabetes | 1 = yes, 0 = no, empty = unknown or not recorded |
| doenca_mental | mental illness | 1 = yes, 0 = no, empty = unknown or not recorded |
| drogas_ilicitas | illicit drug use | 1 = yes, 0 = no, empty = unknown or not recorded |
| tabagismo | smoking | 1 = yes, 0 = no, empty = unknown or not recorded |
| beneficio_governo | beneficiary of a government cash-transfer programme | 1 = yes, 0 = no, empty = unknown or not recorded |
| outcome | treatment outcome | 1 = loss to follow-up (abandonment), 0 = cure; never empty |

Use a dot as decimal separator. Empty cell = missing.

## What you may use

Only your own knowledge. No real record, no outcome rate, no distribution and no rate of
missing fields from the real dataset is given to you.
