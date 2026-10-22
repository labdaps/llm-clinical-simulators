import sys
import csv
import random
import numpy as np

def simulate():
    if len(sys.argv) < 3:
        print("Usage: python simulador.py <N> <output_file>\n")
        return

    n_patients = int(sys.argv[1])
    output_file = sys.argv[2]
    
    # Fixed seed for determinism
    np.random.seed(42)
    random.seed(42)

    # Latent Factors
    # 1. Severity (0-1): High severity implies multi-organ failure, sepsis, etc.
    # 2. Case Mix: 0 = Medical (Respiratory/Renal), 1 = Surgical/Trauma
    # 3. Comorbidity: 0 = Healthy/Acute, 1 = Chronic/Frail
    
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'age', 'male', 'wbc_max', 'hematocrit_min', 'platelets_min', 
            'bun_max', 'creatinine_max', 'glucose_max', 'calcium_min', 
            'sodium_min', 'potassium_max', 'bicarbonate_min', 'aniongap_max', 
            'lactate_max', 'ast_max', 'alt_max', 'bilirubin_max', 
            'albumin_min', 'ldh_max', 'inr_max', 'lipase_max', 'outcome'
        ])

        for _ in range(n_patients):
            severity = np.random.beta(2, 5)  # Skewed towards lower severity
            case_mix = np.random.choice([0, 1], p=[0.6, 0.4]) # Medical vs Surgical
            comorbidity = np.random.beta(3, 7) # Probability of high comorbidity
            
            # Age and Sex
            age_raw = np.random.normal(65, 20)
            age = int(max(18, min(100, age_raw)))
            male = np.random.choice([0, 1])
            
            # Lab Generation Logic (Conditional on Latents)
            # We use log-normal or shifted distributions to mimic physiological reality
            
            # Renal Function
            # High severity + high comorbidity -> High BUN/Cr
            bun_max = np.random.lognormal(np.log(40) + (severity * 0.8) + (comorbidity * 0.5), 0.4)
            creatinine_max = np.random.lognormal(np.log(1.2) + (severity * 1.2) + (comorbidity * 0.4), 0.5)
            
            # Hematology
            # Sepsis/Inflammation -> High WBC, Low Platelets, Low Hct
            wbc_max = np.random.lognormal(np.log(8) + (severity * 0.7), 0.6)
            hct_raw = np.random.normal(35, 5)
            hematocrit_min = max(15, min(50, hct_raw))
            platelets_min = np.random.lognormal(np.log(200) + (severity * -0.5), 0.6)
            
            # Metabolic/Acid-Base
            # Sepsis -> High Lactate, Low Bicarb, High Anion Gap
            lactate_max = np.random.lognormal(np.log(2) + (severity * 1.0), 0.8)
            bicarb_raw = np.random.normal(24, 4) - (severity * 10)
            bicarbonate_min = max(5, min(30, bicarb_raw))
            aniongap_max = np.random.normal(12, 3) + (severity * 15)
            sodium_min = max(110, min(160, np.random.normal(140, 5)))
            potassium_max = max(3, min(8, np.random.normal(4.5, 1) + (severity * 1.5)))
            calcium_min = max(6, min(12, np.random.normal(9, 1)))
            glucose_max = np.random.lognormal(np.log(120) + (severity * 0.5), 0.5)
            
            # Liver/Organ Damage
            # High severity -> High AST/ALT/Bili/LDH
            ast_max = np.random.lognormal(np.log(40) + (severity * 0.9), 0.7)
            alt_max = np.random.lognormal(np.log(40) + (severity * 0.9), 0.7)
            bilirubin_max = np.random.lognormal(np.log(1) + (severity * 0.8), 0.8)
            ldh_max = np.random.lognormal(np.log(500) + (severity * 1.0), 1.0)
            albumin_raw = np.random.normal(3.5, 0.5) - (severity * 1)
            albumin_min = max(1, min(5, albumin_raw))
            inr_max = np.random.lognormal(np.log(1.2) + (severity * 0.8), 0.4)
            
            # Lipase (Surgical/Acute Pancreatitis)
            lipase_max = np.random.lognormal(np.log(100) + (case_mix * 2.5) + (severity * 0.5), 1.2)
            
            # Outcome Logic
            # Probability of readmission increases with severity, age, and organ failure
            base_prob = 0.15
            severity_effect = severity * 0.6
            age_effect = (age - 18) / 100 * 0.3
            comorbidity_effect = comorbidity * 0.2
            
            # Specific lab triggers (e.g., high lactate or high creatinine)
            lab_trigger = 0
            if lactate_max > 4: lab_trigger += 0.1
            if creatinine_max > 3: lab_trigger += 0.1
            
            prob = np.clip(base_prob + severity_effect + age_effect + comorbidity_effect + lab_trigger, 0, 0.95)
            outcome = 1 if np.random.random() < prob else 0
            
            # Test Ordering Model
            # Routine panels (CBC, Chem, Lytes) have high probability of being measured
            # Specific tests (Lipase, LDH) depend on severity/case_mix
            
            def get_val(val, prob):
                return val if np.random.random() < prob else ""
            
            # Routine (95% chance)
            wbc_max = get_val(wbc_max, 0.95)
            hematocrit_min = get_val(hematocrit_min, 0.95)
            platelets_min = get_val(platelets_min, 0.95)
            bun_max = get_val(bun_max, 0.95)
            creatinine_max = get_val(creatinine_max, 0.95)
            glucose_max = get_val(glucose_max, 0.95)
            sodium_min = get_val(sodium_min, 0.95)
            potassium_max = get_val(potassium_max, 0.95)
            
            # Acid-Base / Metabolic (80% chance, higher if severe)
            bicarbonate_min = get_val(bicarbonate_min, 0.8 + severity * 0.2)
            aniongap_max = get_val(aniongap_max, 0.8 + severity * 0.2)
            lactate_max = get_val(lactate_max, 0.7 + severity * 0.3)
            
            # Organ/Special (Conditional)
            calcium_min = get_val(calcium_min, 0.8)
            ast_max = get_val(ast_max, 0.7 + severity * 0.3)
            alt_max = get_val(alt_max, 0.7 + severity * 0.3)
            bilirubin_max = get_val(bilirubin_max, 0.7 + severity * 0.3)
            albumin_min = get_val(albumin_min, 0.7)
            ldh_max = get_val(ldh_max, 0.6 + severity * 0.4)
            inr_max = get_val(inr_max, 0.7 + severity * 0.3)
            lipase_max = get_val(lipase_max, 0.4 + case_mix * 0.4 + severity * 0.3)
            
            writer.writerow([age, male, wbc_max, hematocrit_min, platelets_min, 
                              bun_max, creatinine_max, glucose_max, calcium_min, 
                              sodium_min, potassium_max, bicarbonate_min, aniongap_max, 
                              lactate_max, ast_max, alt_max, bilirubin_max, 
                              albumin_min, ldh_max, inr_max, lipase_max, outcome])

if __name__ == "__main__":
    simulate()