import sys
import json
import random
import numpy as np

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

def simulate():
    if len(sys.argv) < 3:
        print("Usage: python simulador.py <N> <output_file>")
        return
    
    n_samples = int(sys.argv[1])
    output_file = sys.argv[2]
    
    # Latent Factors
    # 1. Severity (0-1): High severity increases risk and probability of comorbidities
    # 2. Age_Factor (0-1): Higher age increases risk
    # 3. Comorbidity_Load (0-1): High load increases risk and probability of secondary dx
    # 4. Social_Vulnerability (0-1): Higher vulnerability (often linked to specific regions/races)
    
    data = []
    
    for _ in range(n_samples):
        # Latent variables
        severity = np.random.beta(2, 5)
        age_factor = np.random.beta(3, 7)
        comorbidity_load = np.random.beta(2, 8)
        social_vulnerability = np.random.beta(2, 8)
        
        # 1. idade (Age)
        # Mean age ~ 68, skewed towards older
        idade = int(np.random.gamma(shape=5, scale=10) + 40)
        if idade < 60: idade = 60
        
        # 2. sexo_masc
        # Slightly more males in cardiovascular events
        sexo_masc = 1 if np.random.rand() < 0.55 else 0
        
        # 3. raca
        # Distribution based on SE Brazil demographics
        # Fixed probabilities to sum to 1.0
        raca_choices = [1, 2, 3, 4, 5, None]
        raca_probs = [0.50, 0.30, 0.10, 0.05, 0.03, 0.02]
        raca = np.random.choice(raca_choices, p=raca_probs)
        
        # 4. grupo_dx
        # Distribution: 1: Hypertensive, 2: Ischaemic, 3: Heart Failure, 4: Stroke
        p_grupo = [0.35, 0.30, 0.15, 0.20]
        grupo_dx = np.random.choice([1, 2, 3, 4], p=p_grupo)
        
        # 5. dx_cid
        # Mapping ICD-10 codes
        cid_map = {1: [10, 11, 12, 13, 14, 15], 2: [20, 21, 22, 23, 24, 25], 3: [50], 4: [60, 61, 62, 63, 64]}
        dx_cid = np.random.choice(cid_map[grupo_dx])
        
        # 6. urgencia
        # Higher severity = higher urgency
        urgencia = 1 if np.random.rand() < (0.4 + 0.5 * severity) else 0
        
        # Secondary Diagnoses (Probabilities influenced by latents and primary dx)
        # Logic: Diabetes and Renal Chronic are very common in Hypertensive (grupo 1)
        # Pneumonia is common in elderly and heart failure
        # ICC_sec is common in Heart Failure (grupo 3)
        
        def get_dx(base_p, latent_mod):
            p = base_p + latent_mod
            return 1 if np.random.rand() < np.clip(p, 0, 1) else 0
        
        diabetes = get_dx(0.2, 0.1 * comorbidity_load + (0.3 if grupo_dx == 1 else 0))
        renal_cronica = get_dx(0.1, 0.1 * comorbidity_load + (0.2 if grupo_dx == 1 else 0))
        dpoc = get_dx(0.1, 0.1 * comorbidity_load + (0.1 if idade > 75 else 0))
        cancer = get_dx(0.05, 0.1 * comorbidity_load)
        demencia = get_dx(0.05, 0.1 * comorbidity_load + (0.1 if idade > 80 else 0))
        hepatopatia = get_dx(0.05, 0.1 * comorbidity_load)
        fa_arritmia = get_dx(0.1, 0.1 * comorbidity_load + (0.2 if grupo_dx == 3 else 0))
        obesidade = get_dx(0.3, 0.1 * comorbidity_load)
        pneumonia = get_dx(0.1, 0.2 * severity + (0.2 if grupo_dx == 3 else 0))
        icc_sec = get_dx(0.1, 0.3 if grupo_dx == 3 else 0.1 * comorbidity_load)
        insuf_renal_aguda = get_dx(0.05, 0.2 * severity)
        
        tem_dx_secundario = 1 if any([diabetes, renal_cronica, dpoc, cancer, demencia, 
                                       hepatopatia, fa_arritmia, obesidade, pneumonia, 
                                       icc_sec, insuf_renal_aguda]) else 0
        
        # 18. uf
        uf = np.random.choice([1, 2, 3, 4], p=[0.4, 0.3, 0.2, 0.1])
        
        # 19. outcome (Death)
        # Logistic-like probability
        # Base risk + age + severity + comorbidities
        log_odds = -4.0 + (idade * 0.03) + (severity * 3.0) + (comorbidity_load * 2.0) + (urgencia * 1.5)
        prob_death = 1 / (1 + np.exp(-log_odds))
        outcome = 1 if np.random.rand() < prob_death else 0
        
        # Recording Model (Missingness)
        # Fields are often missing in SUS records if not clinically relevant or if the form is rushed
        # raca is often missing
        raca_final = raca
        if raca_final is not None and np.random.rand() < 0.15: raca_final = None
        
        # Secondary diagnoses are often missing if not recorded as the primary focus
        # Probability of missingness increases if tem_dx_secundario is 0
        dx_fields = [diabetes, renal_cronica, dpoc, cancer, demencia, 
                      hepatopatia, fa_arritmia, obesidade, pneumonia, 
                      icc_sec, insuf_renal_aguda]
        
        # If no secondary dx was recorded, many fields will be empty (0 is recorded, None is empty)
        # In many SUS forms, if it's not present, it's often empty.
        # We simulate 'empty' as None.
        
        processed_dx = []
        for dx in dx_fields:
            if dx == 0:
                # If it's 0, it might be 'not recorded' (empty) or 'recorded as 0' (not applicable)
                # In many SUS forms, if not present, it's often empty.
                if np.random.rand() < (0.8 if tem_dx_secundario == 0 else 0.3):
                    processed_dx.append(None)
                else:
                    processed_dx.append(0)
            else:
                processed_dx.append(1)
        
        # Re-assigning processed dx values
        diabetes, renal_cronica, dpoc, cancer, demencia, hepatopatia, 
        fa_arritmia, obesidade, pneumonia, icc_sec, insuf_renal_aguda = processed_dx
        
        # Final row construction
        row = [idade, sexo_masc, raca_final, grupo_dx, dx_cid, urgencia, 
                diabetes, renal_cronica, dpoc, cancer, demencia, hepatopatia, 
                fa_arritmia, obesidade, pneumonia, icc_sec, insuf_renal_aguda, 
                tem_dx_secundario, uf, outcome]
        data.append(row)
        
    # Write to CSV
    header = ["idade", "sexo_masc", "raca", "grupo_dx", "dx_cid", "urgencia", 
                "diabetes", "renal_cronica", "dpoc", "cancer", "demencia", 
                "hepatopatia", "fa_arritmia", "obesidade", "pneumonia", 
                "icc_sec", "insuf_renal_aguda", "tem_dx_secundario", "uf", "outcome"]
    
    with open(output_file, 'w') as f:
        f.write(",".join(header) + "\n")
        for r in data:
            # Handle None as empty string
            line = [str(x) if x is not None else "" for x in r]
            f.write(",".join(line) + "\n")

if __name__ == "__main__":
    simulate()
