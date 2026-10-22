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
        # Severity: 0 (Mild/Stable) to 1 (Septic/Critical)
        # Distribution skewed towards moderate-high severity for ICU pneumonia
        severity = np.random.beta(2, 5) 
        
        # Comorbidities: Age-dependent, higher in older patients
        # 0 = Healthy/Fit, 1 = Frail/Chronic Disease
        comorbidity_score = np.random.beta(3, 2) if severity > 0.4 else np.random.beta(1, 4)
        
        # Age: ICU pneumonia often hits older populations
        age = int(np.random.normal(68, 25) * (0.7 + 0.3 * comorbidity_score) + 18)
        age = max(18, min(100, age))
        
        male = 1 if np.random.random() > 0.48 else 0
        
        # 2. Laboratory Values (Conditional on Latents)
        # We use log-normal or shifted distributions to model right-skew
        
        # WBC: High in infection, but can be low in severe sepsis
        wbc_max = np.random.normal(12000, 5000) * (1 + severity * 2) 
        if severity > 0.8: wbc_max *= 0.7 # Leukopenia in severe sepsis
        
        # Hematocrit: Low in sepsis/fluid resuscitation
        hematocrit_min = max(15, 40 - (severity * 20) - (comorbidity_score * 5))
        
        # Platelets: Thrombocytopenia common in severe infection
        platelets_min = max(20000, 300000 - (severity * 200000))
        
        # Renal Function (BUN/Cr)
        # Cr correlates with severity and age
        creatinine_max = max(0.8, 1.0 + (severity * 4) + (comorbidity_score * 1.5))
        bun_max = creatinine_max * 15 + (severity * 50)
        
        # Metabolic
        glucose_max = max(70, 100 + (severity * 150) + (comorbidity_score * 50))
        sodium_min = max(110, 140 - (severity * 15) - (random.random() * 10))
        potassium_max = max(3.5, 4.0 + (severity * 2) + (random.random() * 1.5))
        bicarbonate_min = max(10, 24 - (severity * 15))
        aniongap_max = max(5, (severity * 20) + (random.random() * 10))
        
        # Acid-Base / Lactate
        lactate_max = max(0.5, 1.5 + (severity * 10) + (random.random() * 2))
        
        # Liver / Proteins
        ast_max = max(20, 40 + (severity * 200))
        alt_max = max(20, 40 + (severity * 200))
        bilirubin_max = max(0.5, 1.0 + (severity * 5))
        albumin_min = max(2.0, 4.0 - (severity * 2) - (comorbidity_score * 1.5))
        ldh_max = max(200, 400 + (severity * 1000))
        
        # Coagulation
        inr_max = max(0.8, 1.0 + (severity * 2) + (random.random() * 0.5))
        
        # Pancreas
        lipase_max = max(100, 100 + (severity * 500))
        
        # Calcium
        calcium_min = max(6.0, 9.0 - (severity * 2))
        
        # 3. Outcome Prediction
        # Probability of death based on severity, age, and lactate
        # Logistic-like sigmoid
        logit_death = -5 + (severity * 6) + (age / 20) + (lactate_max * 0.5) + (comorbidity_score * 2)
        prob_death = 1 / (1 + np.exp(-logit_death))
        outcome = 1 if np.random.random() < prob_death else 0
        
        # 4. Test Ordering Model
        # Routine panels (high probability of being measured)
        # Specific tests (lower probability unless severity is high)
        
        def get_val(val, prob):
            return val if np.random.random() < prob else ""
        
        # Routine: WBC, Hct, Plt, Bun, Cr, Glu, Na, K, Bicarb, LDH, INR
        # Suspicion-based: Lactate, AnionGap, AST, ALT, Bilirubin, Albumin, Lipase, Ca
        
        row = [
            age,
            male,
            get_val(wbc_max, 0.98),
            get_val(hematocrit_min, 0.98),
            get_val(platelets_min, 0.98),
            get_val(bun_max, 0.98),
            get_val(creatinine_max, 0.98),
            get_val(glucose_max, 0.98),
            get_val(calcium_min, 0.7 + severity * 0.3),
            get_val(sodium_min, 0.98),
            get_val(potassium_max, 0.98),
            get_val(bicarbonate_min, 0.98),
            get_val(aniongap_max, 0.6 + severity * 0.4),
            get_val(lactate_max, 0.5 + severity * 0.5),
            get_val(ast_max, 0.7 + severity * 0.3),
            get_val(alt_max, 0.7 + severity * 0.3),
            get_val(bilirubin_max, 0.7 + severity * 0.3),
            get_val(albumin_min, 0.8),
            get_val(ldh_max, 0.95),
            get_val(inr_max, 0.95),
            get_val(lipase_max, 0.4 + severity * 0.6),
            outcome
        ]
        data.append(row)
        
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
