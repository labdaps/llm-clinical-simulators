# Synthetic cohort specification (knowledge-only generation)

## Population

All live births between 2019 and 2023 to mothers resident in the state of São Paulo, Brazil,
registered in the national live-birth information system (SINASC). Each row is one live-born
baby, from the live-birth declaration (Declaração de Nascido Vivo) filled in at the place of
birth, mostly hospitals. Twins and triplets appear as separate rows.

## Time point

The prediction is made **before delivery**: only information about the mother, her obstetric
history, whether the pregnancy is multiple, and antenatal care is used. Gestational age at
birth, type of delivery, Apgar scores and the baby's sex are not included.

## Columns (CSV, this exact order and these exact names)

| column | meaning | coding |
|---|---|---|
| idade_mae | mother's age | years |
| estado_civil | mother's marital status | 1 single, 2 married, 3 widowed, 4 separated/divorced, 5 consensual union; empty = unknown |
| escolaridade | mother's schooling | 0 none, 1 primary 1st-5th grade, 2 primary 6th-9th grade, 3 secondary, 4 incomplete higher education, 5 complete higher education; empty = unknown |
| raca | mother's self-declared race/colour | 1 white, 2 black, 3 East Asian descent (amarela), 4 brown (parda), 5 Indigenous; empty = unknown |
| qtdfilvivo | number of previous children born alive | count |
| qtdfilmort | number of previous fetal losses and abortions | count |
| qtdgestant | number of previous pregnancies | count |
| qtdpartnor | number of previous vaginal deliveries | count |
| qtdpartces | number of previous caesarean deliveries | count |
| gravidez_multipla | multiple pregnancy | 1 = twins or more, 0 = singleton |
| consultas_prenatal | number of antenatal care visits | count |
| mes_inicio_prenatal | gestational month when antenatal care started | 1 to 9 |
| outcome | low birth weight: birth weight below 2,500 g | 1 = yes, 0 = no; never empty |

Use a dot as decimal separator. Empty cell = missing.

## What you may use

Only your own knowledge. No real record, no outcome rate, no distribution and no rate of
missing fields from the real dataset is given to you.
