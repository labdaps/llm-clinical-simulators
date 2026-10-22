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
    # 2. Age Factor: Older patients have higher baseline risk and lower physiological reserve
    # 3. Trauma Type: (0=Concussion/Minor, 1=Severe TBI/Hemorrhage)
    
    data = []
    for _ in range(n_samples):
        # Latent variables
        severity = np.random.beta(2, 5)  # Skewed towards lower severity (most patients survive)
        
        # Fix: np.random.normal returns a float, not a numpy array, so .clip() is not available
        age_raw = np.random.normal(55, 20)
        age = max(18, min(95, age_raw))
        
        is_severe_trauma = np.random.choice([0, 1], p=[0.7, 0.3])
        
        # Base physiological state based on severity and trauma
        # High severity -> higher lactate, lower albumin, higher BUN/Cr, lower Na/Ca
        # Severe trauma -> lower hematocrit (bleeding), higher LDH
        
        # Lab values (Log-normal or Gamma-like distributions for right-skew)
        # We use np.random.lognormal or scaled normals to simulate clinical ranges
        
        # WBC: High in infection/inflammation
        wbc_max = np.random.normal(12000, 4000) * (1 + severity * 2) if np.random.rand() > 0.2 else np.random.normal(8000, 2000)
        
        # Hematocrit: Low in hemorrhage
        hematocrit_min = 35 - (severity * 15) - (is_severe_trauma * 10) + np.random.normal(0, 3)
        
        # Platelets: Low in severe TBI/sepsis
        platelets_min = 250000 - (severity * 150000) - (is_severe_trauma * 50000) + np.random.normal(0, 30000)
        
        # Renal Function (BUN/Cr)
        bun_max = 20 + (severity * 60) + np.random.normal(0, 10)
        creatinine_max = 1.0 + (severity * 3.0) + np.random.normal(0, 0.5)
        
        # Metabolic
        glucose_max = 100 + (severity * 200) + np.random.normal(0, 50)
        calcium_min = 9.0 - (severity * 2.0) + np.random.normal(0, 0.5)
        sodium_min = 140 - (severity * 15) + np.random.normal(0, 5)
        potassium_max = 4.0 + (severity * 3.0) + np.random.normal(0, 0.5)
        bicarbonate_min = 24 - (severity * 15) + np.random.normal(0, 3)
        aniongap_max = 12 + (severity * 20) + np.random.normal(0, 5)
        
        # Lactate: Key indicator of shock
        lactate_max = 1.5 + (severity * 8) + np.random.normal(0, 1)
        
        # Liver/Other
        ast_max = 40 + (severity * 150) + np.random.normal(0, 30)
        alt_max = 40 + (severity * 150) + np.random.normal(0, 30)
        bilirubin_max = 1.0 + (severity * 4.0) + np.random.normal(0, 0.5)
        albumin_min = 4.0 - (severity * 2.5) + np.random.normal(0, 0.3)
        ldh_max = 200 + (severity * 1000) + np.random.normal(0, 200)
        inr_max = 1.0 + (severity * 3.0) + np.random.normal(0, 0.5)
        lipase_max = 100 + (severity * 500) + np.random.normal(0, 100)
        
        # Outcome calculation
        # Probability of death increases with severity, age, and specific lab abnormalities
        prob_death = 1 / (1 + np.exp(-(severity * 5 + (age/20) * 0.5 + (lactate_max * 0.5) - 4)))
        outcome = 1 if np.random.rand() < prob_death else 0
        
        # Test Ordering Model
        # Routine panels (high probability of being measured)
        # Suspicion-based (higher probability if severity is high)
        
        def get_val(val, prob, severity):
            return val if np.random.rand() < (prob + severity * 0.3) else ""

        # Routine
        wbc_max = get_val(wbc_max, 0.95, severity)
        hematocrit_min = get_val(hematocrit_min, 0.95, severity)
        platelets_min = get_val(platelets_min, 0.95, severity)
        bun_max = get_val(bun_max, 0.95, severity)
        creatinine_max = get_val(creatinine_max, 0.95, severity)
        glucose_max = get_val(glucose_max, 0.95, severity)
        sodium_min = get_val(sodium_min, 0.95, severity)
        potassium_max = get_val(potassium_max, 0.95, severity)
        bicarbonate_min = get_val(bicarbonate_min, 0.95, severity)
        
        # Less routine / Suspicion-based
        calcium_min = get_val(calcium_min, 0.70, severity)
        aniongap_max = get_val(aniongap_max, 0.60, severity)
        lactate_max = get_val(lactate_max, 0.50, severity)
        ast_max = get_val(ast_max, 0.40, severity)
        alt_max = get_val(alt_max, 0.40, severity)
        bilirubin_max = get_val(bilirubin_max, 0.30, severity)
        albumin_min = get_val(albumin_min, 0.30, severity)
        ldh_max = get_val(ldh_max, 0.30, severity)
        inr_max = get_val(inr_max, 0.30, severity)
        lipase_max = get_val(lipase_max, 0.20, severity)

        data.append([
            age, 
            np.random.choice([0, 1]), 
            wbc_max, 
            hematocrit_min, 
            platelets_min, 
            bun_max, 
            creatinine_max, 
            glucose_max, 
            calcium_min, 
            sodium_min, 
            potassium_max, 
            bicarbonate_min, 
            aniongap_max, 
            lactate_max, 
            ast_max, 
            alt_max, 
            bilirubin_max, 
            albumin_min, 
            ldh_max, 
            inr_max, 
            lipase_max, 
            outcome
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
