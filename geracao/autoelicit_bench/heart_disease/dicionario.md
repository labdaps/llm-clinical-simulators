# Synthetic cohort specification (knowledge-only generation)

## Population

Adult patients referred for coronary angiography at the Cleveland Clinic Foundation (Ohio,
USA) in the early 1980s, who also had a clinical evaluation, resting ECG and an exercise test.
One row per patient. Patients with any missing value were removed from the file, so there are
no empty cells.

## Columns (CSV, this exact order and these exact names)

| column | meaning | unit / coding |
|---|---|---|
| age | age | years |
| sex (1 = male, 0 = female) | sex | 1 = male, 0 = female |
| resting blood pressure (on admission to the hospital) | resting systolic blood pressure | mmHg |
| serum cholestoral in mg/dl | serum total cholesterol | mg/dL |
| fasting blood sugar > 120 mg/dl (1 = true, 0 = false) | fasting glucose above 120 mg/dL | 1 = true, 0 = false |
| resting electrocardiographic results (1 = abnormal, 0 = normal) | resting ECG: ST-T wave abnormality or probable/definite left ventricular hypertrophy | 1 = abnormal, 0 = normal |
| maximum heart rate achieved | maximum heart rate on the exercise test | beats/min |
| exercise induced angina | angina during the exercise test | 1 = yes, 0 = no |
| ST depression induced by exercise relative to rest | ST depression on exercise relative to rest | mm (one decimal) |
| number of major vessels (0 - 3) colored by flourosopy | major vessels coloured by fluoroscopy | integer 0 to 3 |
| outcome | angiographic coronary artery disease: more than 50% diameter narrowing in any major vessel | 1 = yes, 0 = no |

Write the header exactly as in the first column, including spaces and parentheses. Since the
names contain commas only where shown above (none), a plain comma-separated header works;
quote any field if you prefer.

## What you may use

Only your own knowledge. No real record, no outcome rate and no distribution from the real
dataset is given to you.
