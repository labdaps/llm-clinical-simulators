Latent structure: age (mixture centred near 67 years, with a younger component) and sex. Pneumonia subtype: bacterial CAP 42%, viral 18%, HCAP/HAP/resistant organism 25%, immunocompromised host 15%. Chronic state: frailty, CKD (20% of CKD patients on dialysis), liver disease, diabetes, heart failure, COPD, malignancy (concentrated in the immunocompromised subtype) and anticoagulation. A continuous acute severity score drives septic shock, AKI, shock liver and DIC.

Labs are drawn from these latents with mostly log-normal distributions, clipped to physiological bounds:
- Creatinine comes from CKD/ESRD and AKI; BUN follows creatinine, plus age and heart failure.
- Lactate comes from severity and shock.
- The anion gap rises with lactate and creatinine and falls with albumin.
- Bicarbonate falls with the anion gap, AKI and shock, and rises with COPD.
- Calcium tracks albumin.
- ALT tracks AST; both carry big rises in shock liver.
- Bilirubin and INR rise with liver disease; INR also with anticoagulation and DIC.
- LDH is highest in viral and immunocompromised patients.
- WBC is low in immunocompromised and viral patients, with a leukopenia component that grows with severity.
- Platelets fall with DIC, liver disease and malignancy.

Outcome (in-hospital death): a logistic model on the latents plus labs. Main effects are age, severity, shock, AKI, malignancy, liver disease, frailty, resistant subtype, log lactate, log BUN, low albumin, platelets below 100, INR, bilirubin, leukopenia, a U-shaped effect of sodium deviation, and a goals-of-care random effect. The intercept is set by bisection so the mean predicted risk is 22%, so the expected mortality is about 22%.

Ordering model (separate random stream):
- CBC and the basic metabolic panel are near-universal (about 98.5%) and go missing as blocks; calcium is about 85-90%.
- Lactate (about 55-60%) is ordered more in sicker or shocked patients.
- The liver panel (AST/ALT/bilirubin together, about 60%) is ordered more with severity, liver disease and shock.
- Albumin is mostly drawn with the liver panel.
- INR (about 65%) is driven by anticoagulation, liver disease and severity.
- LDH (about 30%) is ordered mainly in viral and immunocompromised patients.
- Lipase (about 10-15%) is ordered on suspicion: high AST or pancreatitis.