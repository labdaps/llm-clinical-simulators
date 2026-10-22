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
    # 2. Etiology/Comorbidity (0.0 to 1.0): High comorbidity (HTN, DM, CKD) affects baseline labs
    # 3. Hemorrhagic Shock (0.0 to 1.0): Specific to ICH, affects hematocrit and lactate
    
    data = []
    for _ in range(n_samples):
        severity = np.random.beta(2, 5)  # Most patients are not in extreme shock
        comorbidity = np.random.beta(3, 7)
        shock = np.random.beta(2, 8)
        
        # Age and Sex
        age = int(np.random.gamma(shape=5, scale=10) + 30)
        male = 1 if np.random.random() > 0.45 else 0
        
        # Laboratory Values (Conditional on Latents)
        # We use log-normal or shifted distributions to model right-skew
        
        # WBC: High in infection/inflammation
        wbc_max = np.random.lognormal(mean=np.log(10) + severity*0.5, sigma=0.4) * (1 + severity)
        
        # Hematocrit: Low in active bleed/shock
        hematocrit_min = 30 + (100 - 30) * (1 - (shock * 0.8 + (1-severity)*0.1))
        
        # Platelets: Low in sepsis/consumption
        platelets_min = np.random.lognormal(mean=np.log(200) - severity*0.3, sigma=0.3)
        
        # Renal Function (BUN/Cr)
        # High severity and comorbidity increase Cr
        cr_base = 0.8 + comorbidity * 1.5
        creatinine_max = cr_base * (1 + severity * 4) + np.random.normal(0, 0.2)
        bun_max = creatinine_max * 10 + (severity * 50) + np.random.normal(0, 10)
        
        # Glucose: High in stress/DM
        glucose_max = 100 + (severity * 200) + (comorbidity * 100) + np.random.normal(0, 30)
        
        # Electrolytes
        calcium_min = 8.5 + (10 - 8.5) * (1 - severity*0.5) + np.random.normal(0, 0.2)
        sodium_min = 135 + (145 - 135) * (1 - severity*0.4) + np.random.normal(0, 2)
        potassium_max = 3.5 + (6.5 - 3.5) * (severity * 0.6) + np.random.normal(0, 0.3)
        
        # Acid-Base
        bicarbonate_min = 24 - (severity * 15) - (shock * 5) + np.random.normal(0, 1)
        aniongap_max = (glucose_max - 100) * 0.1 + (severity * 10) + np.random.normal(0, 2)
        lactate_max = 1.0 + (shock * 8) + (severity * 3) + np.random.normal(0, 0.5)
        
        # Liver/Metabolic
        ast_max = 40 + (severity * 300) + np.random.normal(0, 50)
        alt_max = 40 + (severity * 300) + np.random.normal(0, 50)
        bilirubin_max = 1.0 + (severity * 4) + np.random.normal(0, 0.5)
        albumin_min = 4.0 - (severity * 2.5) - (comorbidity * 0.5) + np.random.normal(0, 0.2)
        ldh_max = 200 + (severity * 1000) + np.random.normal(0, 100)
        
        # Coagulation
        inr_max = 1.0 + (severity * 3) + (shock * 1) + np.random.normal(0, 0.2)
        
        # Pancreas
        lipase_max = 100 + (severity * 500) + np.random.normal(0, 100)
        
        # Outcome Logic
        # Probability of death increases with severity, shock, and renal failure
        death_prob = 1 / (1 + np.exp(-(severity * 4 + shock * 3 + (creatinine_max/2) - 5)))
        outcome = 1 if np.random.random() < death_prob else 0
        
        # Test Ordering Model
        # Routine panels (high probability of being measured)
        # Suspicion-based (lower probability, higher if severity is high)
        labs = {
            'wbc_max': 0.95, 'hematocrit_min': 0.95, 'platelets_min': 0.95, 
            'bun_max': 0.95, 'creatinine_max': 0.95, 'glucose_max': 0.95, 
            'calcium_min': 0.90, 'sodium_min': 0.90, 'potassium_max': 0.90, 
            'bicarbonate_min': 0.90, 'aniongap_max': 0.85, 'lactate_max': 0.80 + severity*0.2, 
            'ast_max': 0.85, 'alt_max': 0.85, 'bilirubin_max': 0.80, 
            'albumin_min': 0.80, 'ldh_max': 0.75, 'inr_max': 0.90, 
            'lipase_max': 0.60 + severity*0.3
        }
        
        row = [
            age, male, wbc_max, hematocrit_min, platelets_min, bun_max, 
            creatinine_max, glucose_max, calcium_min, sodium_min, 
            potassium_max, bicarbonate_min, aniongap_max, lactate_max, 
            ast_max, alt_max, bilirubin_max, albumin_min, ldh_max, 
            inr_max, lipase_max, outcome
        ]
        
        # Apply missingness
        for i in range(21):
            col_name = ['age', 'male', 'wbc_max', 'hematocrit_min', 'platelets_min', 
                         'bun_max', 'creatinine_max', 'glucose_max', 'calcium_min', 
                         'sodium_min', 'potassium_max', 'bicarbonate_min', 'aniongap_max', 
                         'lactate_max', 'ast_max', 'alt_max', 'bilirubin_max', 
                         'albumin_min', 'ldh_max', 'inr_max', 'lipase_max'][i]
            
            if col_name in ['age', 'male', 'outcome']:
                continue
            
            prob = labs[col_name]
            if np.random.random() > prob:
                row[i] = ''
                
        data.append(row)
    
    return data

if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit(1)
    
    n = int(sys.argv[1])
    filename = sys.argv[2]
    
    headers = ['age', 'male', 'wbc_max', 'hematocrit_min', 'platelets_min', 
                 'bun_max', 'creatinine_max', 'glucose_max', 'calcium_min', 
                 'sodium_min', 'potassium_max', 'bicarbonate_min', 'aniongap_max', 
                 'lactate_max', 'ast_max', 'alt_max', 'bilirubin_max', 
                 'albumin_min', 'ldh_max', 'inr_max', 'lipase_max', 'outcome']
    
    results = generate_synthetic_data(n)
    
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for r in results:
            # Ensure floats are formatted with dot
            formatted_row = []
            for item in r:
                if item == '':
                    formatted_row.append('')
                elif isinstance(item, float):
                    formatted_row.append(f"{item:.4f}")
                else:
                    formatted_row.append(str(item))
            writer.writerow(formatted_row)
