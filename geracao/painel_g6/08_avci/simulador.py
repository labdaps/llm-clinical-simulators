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
    # 2. Stroke Type: 0 = Hemorrhagic (higher BP, lower Hct), 1 = Ischemic (higher Lactate, lower Na)
    # 3. Comorbidities: 0 = Low (younger, fewer labs), 1 = High (older, more labs, worse labs)
    
    data = []
    for _ in range(n_samples):
        severity = np.random.beta(2, 5)  # Skewed towards lower severity
        stroke_type = np.random.choice([0, 1], p=[0.3, 0.7])
        comorbid = np.random.choice([0, 1], p=[0.7, 0.3])
        
        # Demographics
        age = int(np.random.normal(72, 15) * (0.8 + 0.4 * comorbid) + (10 * severity))
        age = max(18, min(100, age))
        male = np.random.choice([0, 1], p=[0.52, 0.48])
        
        # Lab Generation Logic
        # We use a helper to generate right-skewed values based on latent factors
        def get_val(mean, std, severity_impact, stroke_impact=0):
            # Adjust mean based on latent factors
            adj_mean = mean + (severity_impact * severity) + stroke_impact
            # Use a truncated normal to ensure values stay within physiological bounds
            val = np.random.normal(adj_mean, std)
            return max(0.1, val)

        # Labs (Mean, Std, Severity_Impact, Stroke_Impact)
        wbc_max = get_val(10, 4, 10)
        hct_min = get_val(38, 5, -5, stroke_impact=-(2 if stroke_type==0 else 0))
        plt_min = get_val(250, 50, -30)
        bun_max = get_val(20, 10, 15)
        cre_max = get_val(1.2, 0.5, 10)
        glu_max = get_val(140, 40, 20)
        ca_min = get_val(9.5, 0.5, -1)
        na_min = get_val(138, 5, 0, stroke_impact=-5 if stroke_type==1 else 0)
        k_max = get_val(4.5, 0.8, 1.5)
        bicarb_min = get_val(24, 3, -2)
        ag_max = get_val(12, 4, 3)
        lact_max = get_val(2.0, 1.0, 5)
        ast_max = get_val(40, 15, 10)
        alt_max = get_val(40, 15, 10)
        bil_max = get_val(1.0, 0.5, 2)
        alb_min = get_val(4.0, 0.8, -1)
        ldh_max = get_val(150, 50, 10)
        inr_max = get_val(1.2, 0.3, 0.5)
        lip_max = get_val(100, 50, 2)

        # Outcome calculation (Logit-like probability)
        # Risk factors: Severity, Age, Lactate, Creatinine, Sodium, INR
        risk_score = (severity * 10) + (age * 0.05) + (lact_max * 2) + (cre_max * 5) + (inr_max * 2) - (na_min * 0.1)
        prob_death = 1 / (1 + np.exp(-(risk_score - 15)))
        outcome = 1 if np.random.random() < prob_death else 0

        # Test Ordering Model
        # Routine labs (high probability of being measured)
        # Suspicion labs (higher probability if severity is high)
        routine_measured = np.random.random() < 0.95
        
        # Define measurement probabilities
        # (base_prob, severity_mod)
        # Note: Fixed the variable name from lipase_max to lip_max to match definition
        row_vals = [
            age, male, 
            wbc_max if routine_measured or np.random.random() < (0.95 + 0.1 * severity) else '', 
            hct_min if routine_measured or np.random.random() < (0.95 + 0.1 * severity) else '', 
            plt_min if routine_measured or np.random.random() < (0.95 + 0.1 * severity) else '', 
            bun_max if routine_measured or np.random.random() < (0.95 + 0.1 * severity) else '', 
            cre_max if routine_measured or np.random.random() < (0.95 + 0.1 * severity) else '', 
            glu_max if routine_measured or np.random.random() < (0.95 + 0.1 * severity) else '', 
            ca_min if routine_measured or np.random.random() < (0.80 + 0.2 * severity) else '', 
            na_min if routine_measured or np.random.random() < (0.80 + 0.2 * severity) else '', 
            k_max if routine_measured or np.random.random() < (0.80 + 0.2 * severity) else '', 
            bicarb_min if routine_measured or np.random.random() < (0.80 + 0.2 * severity) else '', 
            ag_max if routine_measured or np.random.random() < (0.70 + 0.3 * severity) else '', 
            lact_max if routine_measured or np.random.random() < (0.70 + 0.4 * severity) else '', 
            ast_max if routine_measured or np.random.random() < (0.70 + 0.3 * severity) else '', 
            alt_max if routine_measured or np.random.random() < (0.70 + 0.3 * severity) else '', 
            bil_max if routine_measured or np.random.random() < (0.70 + 0.3 * severity) else '', 
            alb_min if routine_measured or np.random.random() < (0.70 + 0.3 * severity) else '', 
            ldh_max if routine_measured or np.random.random() < (0.60 + 0.4 * severity) else '', 
            inr_max if routine_measured or np.random.random() < (0.80 + 0.2 * severity) else '', 
            lip_max if routine_measured or np.random.random() < (0.50 + 0.6 * severity) else '', 
            outcome
        ]
        
        # Format floats
        for i in range(len(row_vals)):
            if row_vals[i] != '' and isinstance(row_vals[i], float):
                row_vals[i] = f"{row_vals[i]:.2f}"
        
        data.append(row_vals)

    return data

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python simulador.py <N> <output.csv>")
        sys.exit(1)
    
    n = int(sys.argv[1])
    filename = sys.argv[2]
    
    headers = [
        "age", "male", "wbc_max", "hematocrit_min", "platelets_min", 
        "bun_max", "creatinine_max", "glucose_max", "calcium_min", 
        "sodium_min", "potassium_max", "bicarbonate_min", "aniongap_max", 
        "lactate_max", "ast_max", "alt_max", "bilirubin_max", 
        "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"
    ]
    
    dataset = generate_synthetic_data(n)
    
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(dataset)
