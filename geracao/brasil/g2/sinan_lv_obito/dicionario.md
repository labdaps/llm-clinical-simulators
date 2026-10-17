# Synthetic cohort specification (knowledge-only generation)

## Population

New, confirmed cases of **visceral leishmaniasis** (kala-azar) notified in Brazil between 2007
and 2019 to the national notifiable diseases system (SINAN), all ages, whose outcome was either
**cure** or **death from visceral leishmaniasis**. Deaths from other causes, abandonment and
transfers are not in the file. One row per case.

## Time point

All predictors come from the notification/investigation form at clinical suspicion: who the
patient is and the clinical signs present. Treatment drug, dose, treatment failure and dates of
death or closure are not included.

## Columns (CSV, this exact order and these exact names)

| column | meaning | coding |
|---|---|---|
| idade | age | years, with decimals for children under one year (for example 0.5 = six months); never empty |
| sexo_masc | sex | 1 = male, 0 = female |
| raca | self-declared race/colour | 1 white, 2 black, 3 East Asian descent (amarela), 4 brown (parda), 5 Indigenous; empty = unknown |
| regiao | macro-region of the notifying state | 1 North, 2 Northeast, 3 Southeast, 4 South, 5 Centre-West |
| febre | fever | 1 = yes, 0 = no, empty = unknown or not recorded |
| fraqueza | weakness | 1 = yes, 0 = no, empty = unknown or not recorded |
| edema | oedema | 1 = yes, 0 = no, empty = unknown or not recorded |
| emagrecimento | weight loss | 1 = yes, 0 = no, empty = unknown or not recorded |
| tosse_diarreia | cough and/or diarrhoea | 1 = yes, 0 = no, empty = unknown or not recorded |
| palidez | pallor | 1 = yes, 0 = no, empty = unknown or not recorded |
| esplenomegalia | splenomegaly | 1 = yes, 0 = no, empty = unknown or not recorded |
| quadro_infeccioso | concurrent bacterial infection | 1 = yes, 0 = no, empty = unknown or not recorded |
| hemorragia | bleeding phenomena | 1 = yes, 0 = no, empty = unknown or not recorded |
| hepatomegalia | hepatomegaly | 1 = yes, 0 = no, empty = unknown or not recorded |
| ictericia | jaundice | 1 = yes, 0 = no, empty = unknown or not recorded |
| coinfeccao_hiv | HIV co-infection | 1 = yes, 0 = no, empty = unknown or not recorded |
| outcome | outcome of the case | 1 = death from visceral leishmaniasis, 0 = cure; never empty |

Use a dot as decimal separator. Empty cell = missing.

## What you may use

Only your own knowledge. No real record, no outcome rate, no distribution and no rate of
missing fields from the real dataset is given to you.
