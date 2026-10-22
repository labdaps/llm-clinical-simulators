import sys
import csv
import random
import numpy as np

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_synthetic_data(n_samples):
    # Latent Factors
    # 1. Severity (0 to 1): High severity implies multi-organ failure, sepsis, and shock
    # 2. Etiology: 0 = Variceal Bleeding (Cirrhosis), 1 = Peptic Ulcer/Mallory-Weiss (Non-cirrhotic)
    # 3. Age Group: 0 = Young (<60), 1 = Old (>=60)
    
    data = []
    for _ in range(n_samples):
        severity = np.random.beta(2, 5)  # Skewed towards lower severity, but allows for high
        etiology = np.random.choice([0, 1], p=[0.6, 0.4])
        age_group = np.random.choice([0, 1], p=[0.7, 0.3])
        
        # Age distribution
        if age_group == 0:
            age = np.random.randint(18, 60)
        else:
            age = np.random.randint(60, 95)
        
        male = np.random.choice([0, 1], p=[0.55, 0.45])
        
        # Physiological variables based on etiology and severity
        # Cirrhosis (Etiology 0) -> Low Albumin, High INR, High Bilirubin, High BUN/Cr
        # Peptic (Etiology 1) -> Higher Platelets (usually), less liver dysfunction
        
        # Base values + severity impacts
        # WBC: Sepsis/Inflammation
        wbc_max = np.random.gamma(shape=5, scale=2) * (1 + severity * 10) + (10 if etiology == 0 else 8)
        
        # Hematocrit: Bleeding severity
        # Lower hematocrit = more severe bleeding
        hematocrit_min = 35 - (severity * 20) - np.random.uniform(0, 5)
        hematocrit_min = max(15, min(45, hematocrit_min))
        
        # Platelets: Thrombocytopenia (Cirrhosis or Sepsis)
        platelets_min = 250 * (1 - severity * 0.8) * (0.7 if etiology == 0 else 0.9)
        platelets_min = max(10, min(400, platelets_min))
        
        # Renal Function
        bun_max = 20 + (severity * 60) + (30 if etiology == 0 else 10)
        creatinine_max = 1.0 + (severity * 4.0) + (1.5 if etiology == 0 else 0.5)
        
        # Metabolic
        glucose_max = 100 + (severity * 150) + np.random.normal(0, 30)
        calcium_min = 9.0 - (severity * 2.0) + np.random.normal(0, 0.5)
        sodium_min = 140 - (severity * 15) + np.random.normal(0, 5)
        potassium_max = 4.0 + (severity * 3.0) + np.random.normal(0, 0.5)
        bicarbonate_min = 24 - (severity * 15) + np.random.normal(0, 3)
        aniongap_max = 12 + (severity * 20) + np.random.normal(0, 5)
        
        # Lactate: Shock/Hypoperfusion
        lactate_max = 1.5 + (severity * 12) + np.random.normal(0, 1)
        
        # Liver Function
        ast_max = 40 + (severity * 200) + (150 if etiology == 0 else 50)
        alt_max = 40 + (severity * 200) + (150 if etiology == 0 else 50)
        bilirubin_max = 1.0 + (severity * 8) + (4 if etiology == 0 else 1)
        albumin_min = 4.0 - (severity * 3.0) - (1.5 if etiology == 0 else 0)
        albumin_min = max(1.0, min(5.0, albumin_min))
        
        # Others
        ldh_max = 200 + (severity * 1000) + (500 if etiology == 0 else 200)
        inr_max = 1.0 + (severity * 3.0) + (1.5 if etiology == 0 else 0.5)
        lipase_max = 100 + (severity * 500) + np.random.normal(0, 100)
        
        # Outcome Probability
        # High severity, low hematocrit, high lactate, high INR are strong predictors
        logit = -5 + (severity * 8) + (35 - hematocrit_min)*0.05 + (lactate_max * 0.5) + (inr_max * 0.8) + (age/20)
        prob = 1 / (1 + np.exp(-logit))
        outcome = 1 if np.random.random() < prob else 0
        
        # Test Ordering Model
        # Routine: WBC, Hct, Plt, Bun, Cr, Glu, Na, K, Bicarb, INR
        # Suspicion-based: Lactate, AnionGap, AST, ALT, Bilirubin, Albumin, LDH, Lipase, Calcium
        
        def is_measured(is_routine, severity_factor):
            if is_routine:
                return np.random.random() < 0.98
            else:
                # Suspicion-based tests are more likely to be ordered if patient is sick
                return np.random.random() < (0.4 + severity_factor * 0.6)
        
        # Define columns and their ordering logic
        labs = [
            ('wbc_max', True), ('hematocrit_min', True), ('platelets_min', True), 
            ('bun_max', True), ('creatinine_max', True), ('glucose_max', True), 
            ('calcium_min', False), ('sodium_min', True), ('potassium_max', True), 
            ('bicarbonate_min', True), ('aniongap_max', False), ('lactate_max', False), 
            ('ast_max', False), ('alt_max', False), ('bilirubin_max', False), 
            ('albumin_min', False), ('ldh_max', False), ('inr_max', True), 
            ('lipase_max', False)
        ]
        
        row = {
            'age': age,
            'male': male,
            'wbc_max': '', 'hematocrit_min': '', 'platelets_min': '', 
            'bun_max': '', 'creatinine_max': '', 'glucose_max': '', 
            'calcium_min': '', 'sodium_min': '', 'potassium_max': '', 
            'bicarbonate_min': '', 'aniongap_max': '', 'lactate_max': '', 
            'ast_max': '', 'alt_max': '', 'bilirubin_max': '', 
            'albumin_min': '', 'ldh_max': '', 'inr_max': '', 
            'lipase_max': '', 'outcome': outcome
        }
        
        for i, (name, is_routine) in enumerate(labs):
            if is_measured(is_routine, severity):
                # Map the correct value from the generated variables
                val_map = {
                    'wbc_max': wbc_max, 'hematocrit_min': hematocrit_min, 
                    'platelets_min': platelets_min, 'bun_max': bun_max, 
                    'creatinine_max': creatinine_max, 'glucose_max': glucose_max, 
                    'calcium_min': calcium_min, 'sodium_min': sodium_min, 
                    'potassium_max': potassium_max, 'bicarbonate_min': bicarbonate_min, 
                    'aniongap_max': aniongap_max, 'lactate_max': lactate_max, 
                    'ast_max': ast_max, 'alt_max': alt_max, 'bilirubin_max': bilirubin_max, 
                    'albumin_min': albumin_min, 'ldh_max': ldh_max, 
                    'inr_max': inr_max, 'lipase_max': lipase_max
                }
                row[name] = f"{val_map[name]:.2f}"
        
        data.append(row)
    
    return data

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python simulador.py <N> <output.csv>")
    else:
        n = int(sys.argv[1])
        filename = sys.argv[2]
        
        headers = [
            'age', 'male', 'wbc_max', 'hematocrit_min', 'platelets_min', 
            'bun_max', 'creatinine_max', 'glucose_max', 'calcium_min', 
            'sodium_min', 'potassium_max', 'bicarbonate_min', 'aniongap_max', 
            'lactate_max', 'ast_max', 'alt_max', 'bilirubin_max', 
            'albumin_min', 'ldh_max', 'inr_max', 'lipase_max', 'outcome'
        ]
        
        results = generate_synthetic_data(n)
        with open(filename, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(results)
