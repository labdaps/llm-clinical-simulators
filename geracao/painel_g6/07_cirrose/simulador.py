import sys
import csv
import random
import numpy as np

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_synthetic_data(n_samples):
    # Latent Factors
    # 1. Severity (0 to 1): 0 = stable, 1 = multi-organ failure
    # 2. Etiology: 0 = Alcoholic, 1 = Non-Alcoholic (NAFLD/NASH)
    # 3. Comorbidity: 0 = Isolated Cirrhosis, 1 = Sepsis/Acute Decompensation
    
    data = []
    for _ in range(n_samples):
        severity = np.random.beta(2, 5)  # Skewed towards lower severity
        etiology = np.random.choice([0, 1], p=[0.6, 0.4])
        comorbidity = np.random.choice([0, 1], p=[0.7, 0.3])
        
        # Age and Sex
        age = int(np.random.normal(62, 15))
        age = max(18, min(95, age))
        male = np.random.choice([0, 1], p=[0.65, 0.35])
        
        # Lab values based on latent factors
        # Cirrhosis baseline: Low Albumin, High INR, High Bilirubin
        # Severity/Sepsis: High WBC, High Cr, High Lactate, Low Na, Low Bicarb
        
        # WBC (10^3/uL)
        wbc_max = np.random.gamma(shape=5, scale=2) * (1 + severity * 4) + (comorbidity * 5)
        
        # Hematocrit (%)
        hematocrit_min = np.random.normal(30, 5) - (severity * 10)
        
        # Platelets (10^3/uL)
        platelets_min = np.random.normal(100, 30) - (severity * 40)
        platelets_min = max(10, platelets_min)
        
        # BUN (mg/dL)
        bun_max = np.random.normal(40, 10) + (severity * 50) + (comorbidity * 30)
        
        # Creatinine (mg/dL)
        creatinine_max = np.random.normal(1.2, 0.3) + (severity * 2.5) + (comorbidity * 1.5)
        
        # Glucose (mg/dL)
        glucose_max = np.random.normal(120, 30) + (severity * 80)
        
        # Calcium (mg/dL)
        calcium_min = np.random.normal(9.0, 0.5) - (severity * 1.5)
        
        # Sodium (mEq/L)
        sodium_min = np.random.normal(135, 5) - (severity * 15) - (comorbidity * 10)
        
        # Potassium (mEq/L)
        potassium_max = np.random.normal(4.0, 0.5) + (severity * 1.5) + (comorbidity * 1.0)
        
        # Bicarbonate (mEq/L)
        bicarbonate_min = np.random.normal(24, 3) - (severity * 12) - (comorbidity * 8)
        
        # Anion Gap (mEq/L)
        aniongap_max = np.random.normal(10, 3) + (severity * 15) + (comorbidity * 10)
        
        # Lactate (mmol/L)
        lactate_max = np.random.gamma(shape=2, scale=2) + (severity * 5) + (comorbidity * 4)
        
        # Liver Function
        ast_max = np.random.normal(50, 20) * (1 + severity * 3) + (etiology * 50)
        alt_max = np.random.normal(40, 20) * (1 + severity * 3) + (etiology * 40)
        bilirubin_max = np.random.normal(1.5, 0.5) + (severity * 4) + (etiology * 1.5)
        albumin_min = np.random.normal(3.5, 0.5) - (severity * 1.5)
        albumin_min = max(1.0, albumin_min)
        
        # LDH (IU/L)
        ldh_max = np.random.normal(300, 100) + (severity * 1000)
        
        # INR (ratio)
        inr_max = np.random.normal(1.3, 0.3) + (severity * 1.5) + (etiology * 0.3)
        
        # Lipase (IU/L)
        lipase_max = np.random.normal(100, 50) + (severity * 200)
        
        # Outcome logic
        # Probability of death increases with severity, comorbidity, and specific lab thresholds
        death_prob = 0.05 + (severity * 0.4) + (comorbidity * 0.2) + (lactate_max / 20) + (inr_max / 5)
        death_prob = min(0.99, max(0.01, death_prob))
        outcome = 1 if np.random.random() < death_prob else 0
        
        # Test Ordering Model
        # Routine panels (High probability of being measured)
        # Suspicion-based (Higher probability if severity is high)
        def get_val(val, prob):
            return val if np.random.random() < prob else ""
        
        # Routine: WBC, Hct, Plt, Bun, Cr, Glu, Na, K, Bicarb, AST, ALT, Bil, Alb, INR
        # Suspicion: Ca, AnionGap, Lactate, LDH, Lipase
        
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
            get_val(lactate_max, 0.7 + severity * 0.3),
            get_val(ast_max, 0.98),
            get_val(alt_max, 0.98),
            get_val(bilirubin_max, 0.98),
            get_val(albumin_min, 0.98),
            get_val(ldh_max, 0.6 + severity * 0.4),
            get_val(inr_max, 0.98),
            get_val(lipase_max, 0.6 + severity * 0.4),
            outcome
        ]
        data.append(row)
        
    return data

if __name__ == "__main__":
    if len(sys.argv) < 2:
    
        print("Usage: python simulador.py <N_samples> <output_file.csv>")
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
