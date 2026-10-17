# Synthetic cohort specification (knowledge-only generation)

## Population

Patients referred for thyroid function testing at the Garvan Institute (Sydney, Australia) in
the 1980s. The dataset was built by sampling an equal number of patients diagnosed with
**primary hypothyroidism** and patients with **normal thyroid function**, so half of the rows
have each outcome by design. One row per patient. There are no empty cells.

## Columns (CSV, this exact order and these exact names)

| column | meaning | unit |
|---|---|---|
| thyroid-stimulating hormone value (TSH) | serum TSH | mU/L |
| triiodothyronine value (T3) | serum total T3 | nmol/L |
| total thyroxine value (TT4) | serum total T4 | nmol/L |
| thyroxine uptake value (T4U) | thyroxine uptake (T4U, ratio to reference) | ratio |
| outcome | diagnosis | 1 = hypothyroidism, 0 = normal |

## What you may use

Only your own knowledge. No real record and no distribution from the real dataset is given to
you.
