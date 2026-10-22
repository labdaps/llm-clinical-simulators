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
    # 2. PE Type: 0 = Massive/High Risk (Saddle PE, hemodynamic instability), 1 = Submassive/Stable
    # 3. Comorbidity: 0 = Healthy/Acute, 1 = Chronic (CHF, CKD, COPD)
    
    data = []
    for _ in range(n_samples):
        severity = np.random.beta(2, 5) # Skewed towards lower severity (most patients aren't dying instantly)
        pe_type = 1 if np.random.rand() > 0.3 else 0
        comorbidity = 1 if np.random.rand() > 0.6 else 0
        
        # Age and Sex
        age = int(np.random.normal(68, 15))
        age = max(18, min(100, age))
        male = 1 if np.random.rand() > 0.5 else 0
        
        # Physiological state derived from latents
        # High severity + PE type 0 = high lactate, low platelets, high BUN/Cr
        # Comorbidity = higher baseline BUN/Cr, lower albumin
        
        # Lab generation (Log-normal or Gamma-like distributions for right-skew)
        # Values are adjusted by severity and comorbidity
        
        # WBC: High in severe infection/inflammation
        wbc_max = max(3.0, np.random.lognormal(np.log(10) + (severity * 0.5), 0.4))
        
        # Hematocrit: Low in massive PE (hemorrhage/dilution) or high in severe dehydration
        hematocrit_min = max(15, min(55, 40 - (severity * 15) + (comorbidity * 5)))
        
        # Platelets: Low in severe PE (consumption/sequestration)
        platelets_min = max(20, np.random.lognormal(np.log(250) - (severity * 1.2), 0.5))
        
        # Renal Function
        bun_max = max(10, np.random.lognormal(np.log(20) + (severity * 0.8) + (comorbidity * 0.5), 0.6))
        creatinine_max = max(0.5, np.random.lognormal(np.log(1.0) + (severity * 0.7) + (comorbidity * 0.4), 0.5))
        
        # Metabolic
        glucose_max = max(70, np.random.lognormal(np.log(120) + (severity * 0.3), 0.4))
        calcium_min = max(6.0, np.random.normal(9.0, 0.8) - (severity * 0.5))
        sodium_min = max(110, np.random.normal(140, 5) - (severity * 10))
        potassium_max = max(3.0, np.random.normal(4.5, 0.8) + (severity * 1.5))
        bicarbonate_min = max(10, np.random.normal(24, 3) - (severity * 12))
        aniongap_max = max(5, np.random.normal(12, 4) + (severity * 10))
        lactate_max = max(0.5, np.random.lognormal(np.log(2.0) + (severity * 1.5), 0.6))
        
        # Liver/Other
        ast_max = max(20, np.random.lognormal(np.log(40) + (severity * 0.5), 0.6))
        alt_max = max(20, np.random.lognormal(np.log(40) + (severity * 0.5), 0.6))
        bilirubin_max = max(0.5, np.random.lognormal(np.log(1.0) + (severity * 0.4), 0.5))
        albumin_min = max(2.0, np.random.normal(4.0, 0.5) - (severity * 1.0) - (comorbidity * 0.5))
        ldh_max = max(100, np.random.lognormal(np.log(300) + (severity * 0.8), 0.7))
        inr_max = max(0.7, np.random.normal(1.0, 0.2) + (severity * 0.5))
        lipase_max = max(50, np.random.lognormal(np.log(100) + (severity * 0.3), 0.8))
        
        # Outcome Logic
        # Probability of death increases with severity, low platelets, high lactate, and low bicarbonate
        death_prob = 0.05 + (severity * 0.6) + (1 - (platelets_min/300) * 0.2) + (lactate_max/10 * 0.2)
        death_prob = max(0.01, min(0.99, death_prob))
        outcome = 1 if np.random.rand() < death_prob else 0
        
        # Test Ordering Model
        # Routine: WBC, Hct, Plt, Bun, Cr, Glu, Na, K, Bicarb, LDH, INR
        # Suspicion-based: Lactate, AnionGap, AST, ALT, Bilirubin, Albumin, Lipase, Calcium
        
        def get_val(val, prob):
            return val if np.random.rand() < prob else ""
        
        # Routine labs have high probability of being measured
        wbc_max = get_val(wbc_max, 0.98)
        hematocrit_min = get_val(hematocrit_min, 0.98)
        platelets_min = get_val(platelets_min, 0.98)
        bun_max = get_val(bun_max, 0.98)
        creatinine_max = get_val(creatinine_max, 0.98)
        glucose_max = get_val(glucose_max, 0.98)
        sodium_min = get_val(sodium_min, 0.98)
        potassium_max = get_val(potassium_max, 0.98)
        bicarbonate_min = get_val(bicarbonate_min, 0.98)
        ldh_max = get_val(ldh_max, 0.90)
        inr_max = get_val(inr_max, 0.90)
        
        # Suspicion-based labs (probability increases with severity)
        calcium_min = get_val(calcium_min, 0.7 + (severity * 0.3))
        aniongap_max = get_val(aniongap_max, 0.6 + (severity * 0.4))
        lactate_max = get_val(lactate_max, 0.8 + (severity * 0.2))
        ast_max = get_val(ast_max, 0.6 + (severity * 0.3))
        alt_max = get_val(alt_max, 0.6 + (severity * 0.3))
        bilirubin_max = get_val(bilirubin_max, 0.5 + (severity * 0.3))
        albumin_min = get_val(albumin_min, 0.5 + (severity * 0.3))
        lipase_max = get_val(lipase_max, 0.4 + (severity * 0.4))
        
        data.append([age, male, wbc_max, hematocrit_min, platelets_min, bun_max, 
                      creatinine_max, glucose_max, calcium_min, sodium_min, 
                      potassium_max, bicarbonate_min, aniongap_max, lactate_max, 
                      ast_max, alt_max, bilirubin_max, albumin_min, ldh_max, 
                      inr_max, lipase_max, outcome])
    
    return data

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python simulador.py <N> <output.csv>")
    else:
        n = int(sys.argv[1])
        filename = sys.argv[2]
        
        headers = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", 
                    "bun_max", "creatinine_max", "glucose_max", "calcium_min", 
                    "sodium_min", "potassium_max", "bicarbonate_min", "aniongap_max", 
                    "lactate_max", "ast_max", "alt_max", "bilirubin_max", 
                    "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]
        
        results = generate_synthetic_data(n)
        
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(results)
