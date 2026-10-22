import sys
import csv
import random
import numpy as np

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_synthetic_data(n_samples):
    data = []
    
    for _ in range(n_samples):
        # 1. Latent Factors
        # Severity: 0 (Mild/Stable) to 1 (Septic Shock/Multi-organ failure)
        # Distribution skewed towards moderate-high severity for ICU sepsis
        severity = np.random.beta(2, 5) 
        
        # Comorbidity/Age factor: Older patients often have more chronic renal/hepatic issues
        age = int(np.random.normal(68, 15) * (0.8 + 0.2 * severity) + 20)
        age = max(18, min(100, age))
        
        male = 1 if random.random() < 0.52 else 0
        
        # 2. Laboratory Values (Conditional on Severity and Age)
        # We use log-normal or shifted distributions to mimic physiological reality
        
        # WBC: High in infection, but can be low in severe sepsis (leukopenia)
        wbc_max = np.random.normal(12000, 4000) * (1 + severity * 2) 
        if severity > 0.8: wbc_max *= 0.7 # Leukopenia in shock
        
        # Hematocrit: Low in sepsis (anemia/hemoconcentration/bleeding)
        hematocrit_min = 35 - (severity * 15) + np.random.normal(0, 2)
        
        # Platelets: Thrombocytopenia is a key marker of severity
        platelets_min = 250000 * (1 - severity * 0.8) + np.random.normal(0, 30000)
        
        # Renal Function (BUN/Creatinine)
        # Creatinine rises with severity and age
        creatinine_max = (0.8 + severity * 3.0) + (age / 100) + np.random.normal(0, 0.5)
        bun_max = creatinine_max * 15 + (severity * 20) + np.random.normal(0, 10)
        
        # Glucose: Often high in stress/sepsis
        glucose_max = 100 + (severity * 200) + np.random.normal(0, 30)
        
        # Electrolytes
        calcium_min = 9.0 - (severity * 1.5) + np.random.normal(0, 0.3)
        sodium_min = 140 - (severity * 10) + np.random.normal(0, 3)
        potassium_max = 4.0 + (severity * 2.0) + np.random.normal(0, 0.5)
        
        # Acid-Base
        bicarbonate_min = 24 - (severity * 15) + np.random.normal(0, 2)
        aniongap_max = (severity * 20) + np.random.normal(0, 5)
        lactate_max = (severity * 10) + np.random.normal(0, 2)
        
        # Liver/Metabolic
        ast_max = 40 + (severity * 150) + np.random.normal(0, 20)
        alt_max = 40 + (severity * 150) + np.random.normal(0, 20)
        bilirubin_max = 1.0 + (severity * 4.0) + np.random.normal(0, 0.5)
        albumin_min = 4.0 - (severity * 2.5) + np.random.normal(0, 0.3)
        ldh_max = 200 + (severity * 1000) + np.random.normal(0, 100)
        
        # Coagulation
        inr_max = 1.0 + (severity * 3.0) + np.random.normal(0, 0.3)
        
        # Pancreas
        lipase_max = 100 + (severity * 500) + np.random.normal(0, 50)
        
        # 3. Outcome Prediction
        # Probability of death increases exponentially with severity and specific markers (lactate, INR, creatinine)
        logit_death = -5 + (severity * 6) + (lactate_max * 0.5) + (creatinine_max * 0.3) + (inr_max * 0.5)
        prob_death = 1 / (1 + np.exp(-logit_death))
        outcome = 1 if random.random() < prob_death else 0
        
        # 4. Test Ordering Model
        # Routine panels (CBC, Chem, Lytes) have high probability of being measured
        # Specific markers (Lipase, LDH) are ordered based on severity/suspicion
        
        def get_val(val, prob):
            return val if random.random() < prob else ""
        
        # Routine (95% chance)
        wbc_max = get_val(wbc_max, 0.95)
        hematocrit_min = get_val(hematocrit_min, 0.95)
        platelets_min = get_val(platelets_min, 0.95)
        bun_max = get_val(bun_max, 0.95)
        creatinine_max = get_val(creatinine_max, 0.95)
        glucose_max = get_val(glucose_max, 0.95)
        calcium_min = get_val(calcium_min, 0.90)
        sodium_min = get_val(sodium_min, 0.90)
        potassium_max = get_val(potassium_max, 0.90)
        bicarbonate_min = get_val(bicarbonate_min, 0.90)
        aniongap_max = get_val(aniongap_max, 0.85)
        lactate_max = get_val(lactate_max, 0.80 + severity * 0.2)
        
        # Organ specific / Secondary (Probability depends on severity)
        ast_max = get_val(ast_max, 0.70 + severity * 0.3)
        alt_max = get_val(alt_max, 0.70 + severity * 0.3)
        bilirubin_max = get_val(bilirubin_max, 0.60 + severity * 0.4)
        albumin_min = get_val(albumin_min, 0.60 + severity * 0.4)
        ldh_max = get_val(ldh_max, 0.50 + severity * 0.5)
        inr_max = get_val(inr_max, 0.80 + severity * 0.2)
        lipase_max = get_val(lipase_max, 0.40 + severity * 0.6)
        
        data.append([
            age, male, wbc_max, hematocrit_min, platelets_min, 
            bun_max, creatinine_max, glucose_max, calcium_min, 
            sodium_min, potassium_max, bicarbonate_min, aniongap_max, 
            lactate_max, ast_max, alt_max, bilirubin_max, 
            albumin_min, ldh_max, inr_max, lipase_max, outcome
        ])

    return data

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python simulador.py <N> <output.csv>")
    else:
        n = int(sys.argv[1])
        filename = sys.argv[2]
        
        headers = [
            "age", "male", "wbc_max", "hematocrit_min", "platelets_min", 
            "bun_max", "creatinine_max", "glucose_max", "calcium_min", 
            "sodium_min", "potassium_max", "bicarbonate_min", "aniongap_max", 
            "lactate_max", "ast_max", "alt_max", "bilirubin_max", 
            "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"
        ]
        
        results = generate_synthetic_data(n)
        
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(results)
