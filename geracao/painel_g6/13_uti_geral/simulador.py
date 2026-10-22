import sys
import csv
import random
import numpy as np

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_synthetic_data(n_samples):
    # Latent Factors
    # 0: Stable/Minor (40%), 1: Moderate Sepsis/Shock (40%), 2: Critical/Multi-organ Failure (15%), 3: Surgical/Trauma (5%)
    case_mix_indices = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.4, 0.4, 0.15, 0.05])
    
    # Severity score (0-100, higher is sicker)
    severity = np.random.beta(2, 5, size=n_samples) * 100
    
    # Age and Sex
    ages = np.random.normal(65, 25, size=n_samples)
    ages = np.clip(ages, 18, 100).astype(int)
    males = np.random.binomial(1, 0.5, size=n_samples)
    
    # Lab distributions based on latents and severity
    # WBC (10^3/uL)
    wbc_base = np.array([8.0, 15.0, 25.0, 12.0])
    wbc = wbc_base[case_mix_indices] + (severity * 0.5) + np.random.normal(0, 3, size=n_samples)
    wbc = np.maximum(2, wbc)
    
    # Hematocrit (%)
    hct = 40 - (severity * 0.2) - np.random.normal(0, 2, size=n_samples)
    hct = np.clip(hct, 15, 55)
    
    # Platelets (10^3/uL)
    plt = 250 - (severity * 1.5) - np.random.normal(0, 30, size=n_samples)
    plt = np.maximum(10, plt)
    
    # BUN (mg/dL)
    bun = 20 + (severity * 0.4) + np.random.normal(0, 5, size=n_samples)
    bun = np.maximum(5, bun)
    
    # Creatinine (mg/dL)
    crea = 1.0 + (severity * 0.05) + np.random.normal(0, 0.3, size=n_samples)
    crea = np.maximum(0.3, crea)
    
    # Glucose (mg/dL)
    gluc = 120 + (severity * 0.8) + np.random.normal(0, 30, size=n_samples)
    gluc = np.maximum(40, gluc)
    
    # Calcium (mg/dL)
    calc = 9.5 - (severity * 0.02) + np.random.normal(0, 0.5, size=n_samples)
    calc = np.clip(calc, 5, 13)
    
    # Sodium (mEq/L)
    sod = 140 - (severity * 0.1) + np.random.normal(0, 3, size=n_samples)
    sod = np.clip(sod, 110, 160)
    
    # Potassium (mEq/L)
    pot = 4.0 + (severity * 0.05) + np.random.normal(0, 0.4, size=n_samples)
    pot = np.clip(pot, 2.5, 8.0)
    
    # Bicarbonate (mEq/L)
    bicarb = 24 - (severity * 0.15) + np.random.normal(0, 2, size=n_samples)
    bicarb = np.clip(bicarb, 5, 30)
    
    # Anion Gap (mEq/L)
    ag = 12 + (severity * 0.2) + np.random.normal(0, 2, size=n_samples)
    ag = np.maximum(0, ag)
    
    # Lactate (mmol/L)
    lact = 1.5 + (severity * 0.12) + np.random.normal(0, 0.5, size=n_samples)
    lact = np.maximum(0.5, lact)
    
    # AST/ALT (IU/L)
    ast = 30 + (severity * 1.2) + np.random.normal(0, 10, size=n_samples)
    alt = 35 + (severity * 1.3) + np.random.normal(0, 12, size=n_samples)
    
    # Bilirubin (mg/dL)
    bili = 1.0 + (severity * 0.05) + np.random.normal(0, 0.3, size=n_samples)
    bili = np.maximum(0.1, bili)
    
    # Albumin (g/dL)
    alb = 4.0 - (severity * 0.03) + np.random.normal(0, 0.4, size=n_samples)
    alb = np.clip(alb, 1, 6)
    
    # LDH (IU/L)
    ldh = 150 + (severity * 5) + np.random.normal(0, 50, size=n_samples)
    ldh = np.maximum(50, ldh)
    
    # INR (ratio)
    inr = 1.0 + (severity * 0.04) + np.random.normal(0, 0.2, size=n_samples)
    inr = np.maximum(0.5, inr)
    
    # Lipase (IU/L)
    lipase = 100 + (severity * 2) + np.random.normal(0, 50, size=n_samples)
    lipase = np.maximum(20, lipase)
    
    # Outcome calculation
    # Logistic-like probability based on severity and specific markers (lactate, creatinine, inr)
    logit = -5 + (severity * 0.08) + (lact * 2) + (crea * 3) + (inr * 2)
    prob = 1 / (1 + np.exp(-logit))
    outcome = np.random.binomial(1, prob)
    
    # Test Ordering Model
    # Routine labs (high probability of being measured)
    # Suspicion labs (higher probability if severity is high)
    results = []
    keys = ["wbc_max", "hematocrit_min", "platelets_min", "bun_max", 
              "creatinine_max", "glucose_max", "sodium_min", "potassium_max", 
              "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", 
              "alt_max", "bilirubin_max", "albumin_min", "ldh_max", "inr_max", 
              "lipase_max", "calcium_min"]
    
    labs_data = [
        (wbc, True), (hct, True), (plt, True), (bun, True), 
        (crea, True), (gluc, True), (sod, True), (pot, True), 
        (bicarb, True), (ag, True), (lact, False), (ast, False), 
        (alt, False), (bili, False), (alb, False), (ldh, False), 
        (inr, False), (lipase, False), (calc, False)
    ]
    
    for i in range(n_samples):
        row = {
            "age": ages[i],
            "male": males[i],
            "wbc_max": "",
            "hematocrit_min": "",
            "platelets_min": "",
            "bun_max": "",
            "creatinine_max": "",
            "glucose_max": "",
            "calcium_min": "",
            "sodium_min": "",
            "potassium_max": "",
            "bicarbonate_min": "",
            "aniongap_max": "",
            "lactate_max": "",
            "ast_max": "",
            "alt_max": "",
            "bilirubin_max": "",
            "albumin_min": "",
            "ldh_max": "",
            "inr_max": "",
            "lipase_max": "",
            "outcome": outcome[i]
        }
        
        for j, (val, is_routine) in enumerate(labs_data):
            if is_routine:
                if random.random() < 0.95:
                    row[keys[j]] = f"{val[i]:.2f}"
            else:
                if random.random() < (0.3 + (severity[i] / 100) * 0.7):
                    row[keys[j]] = f"{val[i]:.2f}"
        
        results.append(row)
    
    header = ["age", "male", "wbc_max", "hematocrit_min", "platelets_min", 
                "bun_max", "creatinine_max", "glucose_max", "calcium_min", 
                "sodium_min", "potassium_max", "bicarbonate_min", "aniongap_max", 
                "lactate_max", "ast_max", "alt_max", "bilirubin_max", 
                "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"]
    
    with open(sys.argv[2], 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(results)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python simulador.py <N> <output.csv>")
    else:
        generate_synthetic_data(int(sys.argv[1]))