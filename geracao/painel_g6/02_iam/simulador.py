import sys
import csv
import random
import numpy as np

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_synthetic_data(n_samples):
    # Latent Factors
    # 1. Severity (0.0 to 1.0): High severity correlates with multi-organ failure and death
    # 2. Metabolic State: (0: Normal, 1: Acidotic/Shock, 2: Renal Failure, 3: Hepatic/Sepsis)
    # 3. Age Factor: Older patients have higher baseline risk
    
    data = []
    for _ in range(n_samples):
        # Latent variables
        severity = np.random.beta(2, 5)  # Skewed towards lower severity (most patients survive)
        metabolic_state = np.random.choice([0, 1, 2, 3], p=[0.5, 0.2, 0.15, 0.15])
        
        # Demographics
        age = int(np.random.normal(68, 15) + (severity * 10))
        age = max(18, min(100, age))
        male = 1 if np.random.rand() < 0.55 else 0
        
        # Lab Values (Conditional on Latents)
        # We use log-normal or shifted distributions to mimic physiological reality
        
        # WBC: High in sepsis/inflammation
        wbc_max = np.random.lognormal(np.log(8000) + (severity * 0.5), 0.5)
        
        # Hematocrit: Low in hemorrhage/dilution, high in dehydration
        hematocrit_min = 35 - (severity * 15) + np.random.normal(0, 2)
        
        # Platelets: Low in sepsis/DIC
        platelets_min = np.random.lognormal(np.log(250000) - (severity * 0.8), 0.6)
        
        # Renal Function (BUN/Cr)
        # State 2 is Renal Failure
        cr_base = 1.0 if metabolic_state != 2 else 3.0
        creatinine_max = cr_base + (severity * 5) + np.random.normal(0, 0.5)
        bun_max = creatinine_max * 10 + (severity * 20) + np.random.normal(0, 10)
        
        # Glucose
        glucose_max = 100 + (severity * 150) + np.random.normal(0, 30)
        
        # Electrolytes
        calcium_min = 9.0 - (severity * 1.5) + np.random.normal(0, 0.3)
        sodium_min = 140 - (severity * 10) + np.random.normal(0, 3)
        potassium_max = 4.0 + (severity * 2.5) + np.random.normal(0, 0.5)
        
        # Acid-Base
        bicarbonate_min = 24 - (severity * 15) + np.random.normal(0, 2)
        aniongap_max = 12 + (severity * 20) + np.random.normal(0, 5)
        lactate_max = 1.5 + (severity * 8) + np.random.normal(0, 1)
        
        # Liver/Organ Function
        ast_max = 40 + (severity * 200) + np.random.normal(0, 50)
        alt_max = 40 + (severity * 200) + np.random.normal(0, 50)
        bilirubin_max = 1.0 + (severity * 4) + np.random.normal(0, 0.5)
        albumin_min = 4.0 - (severity * 2) + np.random.normal(0, 0.3)
        ldh_max = 200 + (severity * 1000) + np.random.normal(0, 200)
        
        # Coagulation
        inr_max = 1.0 + (severity * 3) + np.random.normal(0, 0.2)
        
        # Enzymes
        lipase_max = 100 + (severity * 500) + np.random.normal(0, 100)
        
        # Outcome Logic
        # Probability of death increases with severity and specific metabolic states
        death_prob = 0.05 + (severity * 0.8) + (1 if metabolic_state == 1 else 0) * 0.1
        outcome = 1 if np.random.rand() < death_prob else 0
        
        # Test Ordering Model
        # Routine panels (CBC, Chem, Lytes) are highly likely to be present
        # Specific tests (Lipase, LDH) are ordered based on severity/suspicion
        
        def get_val(val, prob):
            return val if np.random.rand() < prob else ""
        
        # Routine (95% chance)
        wbc_max = get_val(wbc_max, 0.98)
        hematocrit_min = get_val(hematocrit_min, 0.98)
        platelets_min = get_val(platelets_min, 0.98)
        bun_max = get_val(bun_max, 0.98)
        creatinine_max = get_val(creatinine_max, 0.98)
        glucose_max = get_val(glucose_max, 0.98)
        calcium_min = get_val(calcium_min, 0.95)
        sodium_min = get_val(sodium_min, 0.95)
        potassium_max = get_val(potassium_max, 0.95)
        bicarbonate_min = get_val(bicarbonate_min, 0.95)
        aniongap_max = get_val(aniongap_max, 0.90)
        
        # Secondary/Specific (Ordered on suspicion/severity)
        lactate_max = get_val(lactate_max, 0.8 + severity * 0.2)
        ast_max = get_val(ast_max, 0.7 + severity * 0.3)
        alt_max = get_val(alt_max, 0.7 + severity * 0.3)
        bilirubin_max = get_val(bilirubin_max, 0.7 + severity * 0.3)
        albumin_min = get_val(albumin_min, 0.8)
        ldh_max = get_val(ldh_max, 0.6 + severity * 0.4)
        inr_max = get_val(inr_max, 0.9)
        lipase_max = get_val(lipase_max, 0.4 + severity * 0.6)
        
        data.append([
            age, male, wbc_max, hematocrit_min, platelets_min, bun_max, 
            creatinine_max, glucose_max, calcium_min, sodium_min, 
            potassium_max, bicarbonate_min, aniongap_max, lactate_max, 
            ast_max, alt_max, bilirubin_max, albumin_min, ldh_max, 
            inr_max, lipase_max, outcome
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
