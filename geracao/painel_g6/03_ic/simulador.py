import sys
import csv
import random
import numpy as np

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_synthetic_data(n_samples):
    # Latent Factors
    # 1. Severity (0 to 1): High severity implies multi-organ failure, sepsis, and high mortality
    # 2. Phenotype: 0 = Chronic HF (Stable), 1 = Acute Decompensated HF (ADHF) with Sepsis, 2 = Cardiogenic Shock
    
    data = []
    for _ in range(n_samples):
        severity = np.random.beta(2, 5)  # Skewed towards lower severity (most patients aren't in extremis)
        phenotype = np.random.choice([0, 1, 2], p=[0.5, 0.3, 0.2])
        
        # Age and Sex
        age = int(np.random.normal(72, 15) * (0.8 + 0.2 * severity) + 20)
        age = max(18, min(100, age))
        male = 1 if np.random.random() > 0.5 else 0
        
        # Lab Values (Conditional on Severity and Phenotype)
        # We use log-normal or shifted distributions to mimic physiological reality
        
        # WBC: High in sepsis (phenotype 1), low in severe shock (phenotype 2)
        wbc_max = np.random.normal(10, 4) + (severity * 15) + (10 if phenotype == 1 else 0)
        
        # Hematocrit: Low in anemia/sepsis/shock
        hematocrit_min = 35 - (severity * 20) - (np.random.normal(0, 3))
        
        # Platelets: Thrombocytopenia in sepsis/shock
        platelets_min = 250 - (severity * 150) - (np.random.normal(0, 50))
        
        # Renal Function (BUN/Cr)
        # High in heart failure (low perfusion) and sepsis
        bun_max = 20 + (severity * 80) + (np.random.normal(0, 10))
        creatinine_max = 1.0 + (severity * 4.0) + (np.random.normal(0, 0.5))
        
        # Metabolic
        glucose_max = 100 + (severity * 150) + (np.random.normal(0, 50))
        calcium_min = 9.0 - (severity * 2.0) + (np.random.normal(0, 0.5))
        sodium_min = 140 - (severity * 15) - (np.random.normal(0, 5))
        potassium_max = 4.0 + (severity * 3.0) + (np.random.normal(0, 0.5))
        bicarbonate_min = 24 - (severity * 15) - (np.random.normal(0, 3))
        aniongap_max = 10 + (severity * 20) + (np.random.normal(0, 5))
        
        # Lactate: Key marker of tissue hypoperfusion
        lactate_max = 1.5 + (severity * 10) + (np.random.normal(0, 1))
        
        # Liver/Other
        ast_max = 40 + (severity * 100) + (np.random.normal(0, 20))
        alt_max = 40 + (severity * 100) + (np.random.normal(0, 20))
        bilirubin_max = 1.0 + (severity * 3.0) + (np.random.normal(0, 0.5))
        albumin_min = 4.0 - (severity * 2.5) + (np.random.normal(0, 0.3))
        ldh_max = 200 + (severity * 800) + (np.random.normal(0, 100))
        inr_max = 1.0 + (severity * 2.0) + (np.random.normal(0, 0.3))
        lipase_max = 60 + (severity * 300) + (np.random.normal(0, 50))
        
        # Outcome Logic
        # Probability of death increases exponentially with severity and specific markers (lactate, creatinine, inr)
        base_prob = 0.05 + (severity * 0.6)
        if lactate_max > 4.0: base_prob += 0.2
        if creatinine_max > 3.0: base_prob += 0.1
        if inr_max > 2.0: base_prob += 0.1
        
        outcome = 1 if np.random.random() < min(0.95, base_prob) else 0
        
        # Test Ordering Model
        # Routine labs (CBC, Chem, Lytes) have high probability of being measured
        # Specialized labs (Lipase, LDH) depend on severity/clinical suspicion
        
        def is_measured(lab_name, severity):
            # Routine panels
            if lab_name in ['wbc_max', 'hematocrit_min', 'platelets_min', 'bun_max', 'creatinine_max', 'glucose_max', 'sodium_min', 'potassium_max', 'bicarbonate_min', 'aniongap_max', 'ast_max', 'alt_max', 'bilirubin_max', 'albumin_min', 'inr_max']:
                return np.random.random() < 0.95
            # Suspicion-based labs
            if lab_name in ['calcium_min', 'lactate_max', 'ldh_max', 'lipase_max']:
                return np.random.random() < (0.4 + severity * 0.6)
            return False

        row = {
            'age': age,
            'male': male,
            'wbc_max': wbc_max if is_measured('wbc_max', severity) else '',
            'hematocrit_min': hematocrit_min if is_measured('hematocrit_min', severity) else '',
            'platelets_min': platelets_min if is_measured('platelets_min', severity) else '',
            'bun_max': bun_max if is_measured('bun_max', severity) else '',
            'creatinine_max': creatinine_max if is_measured('creatinine_max', severity) else '',
            'glucose_max': glucose_max if is_measured('glucose_max', severity) else '',
            'calcium_min': calcium_min if is_measured('calcium_min', severity) else '',
            'sodium_min': sodium_min if is_measured('sodium_min', severity) else '',
            'potassium_max': potassium_max if is_measured('potassium_max', severity) else '',
            'bicarbonate_min': bicarbonate_min if is_measured('bicarbonate_min', severity) else '',
            'aniongap_max': aniongap_max if is_measured('aniongap_max', severity) else '',
            'lactate_max': lactate_max if is_measured('lactate_max', severity) else '',
            'ast_max': ast_max if is_measured('ast_max', severity) else '',
            'alt_max': alt_max if is_measured('alt_max', severity) else '',
            'bilirubin_max': bilirubin_max if is_measured('bilirubin_max', severity) else '',
            'albumin_min': albumin_min if is_measured('albumin_min', severity) else '',
            'ldh_max': ldh_max if is_measured('ldh_max', severity) else '',
            'inr_max': inr_max if is_measured('inr_max', severity) else '',
            'lipase_max': lipase_max if is_measured('lipase_max', severity) else '',
            'outcome': outcome
        }
        
        # Format floats to strings with dot
        for k, v in row.items():
            if k not in ['male', 'outcome'] and v != '':
                row[k] = f"{v:.2f}"
        
        data.append(row)

    # Write to CSV
    headers = ['age', 'male', 'wbc_max', 'hematocrit_min', 'platelets_min', 'bun_max', 'creatinine_max', 'glucose_max', 'calcium_min', 'sodium_min', 'potassium_max', 'bicarbonate_min', 'aniongap_max', 'lactate_max', 'ast_max', 'alt_max', 'bilirubin_max', 'albumin_min', 'ldh_max', 'inr_max', 'lipase_max', 'outcome']
    with open(sys.argv[2], 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(data)

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python simulador.py <N> <output.csv>")
    else:
        generate_synthetic_data(int(sys.argv[1]))
