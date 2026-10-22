import sys
import csv
import random
import numpy as np

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_synthetic_data(n_samples):
    # Latent Factors
    # 1. Severity (0 to 1): High severity correlates with multi-organ failure and longer stay
    # 2. Case Mix: 0=Sepsis/Infection, 1=Trauma/Surgery, 2=Metabolic/Renal, 3=Cardiac/Respiratory
    # 3. Age Factor: Older patients have higher baseline risk
    
    data = []
    for _ in range(n_samples):
        severity = np.random.beta(2, 5)  # Skewed towards lower severity
        case_mix = np.random.choice([0, 1, 2, 3], p=[0.4, 0.2, 0.2, 0.2])
        
        age_raw = np.random.normal(65, 20)
        age = int(np.clip(age_raw, 18, 100))
        male = np.random.choice([0, 1], p=[0.5, 0.5])
        
        # Base physiological states based on case mix
        # [wbc, hct, plt, bun, cr, glu, ca, na, k, bicarb, ag, lact, ast, alt, bili, alb, ldh, inr, lipase]
        if case_mix == 0: # Sepsis
            base_labs = [12.0, 35.0, 150.0, 25.0, 1.2, 110.0, 9.0, 138.0, 4.0, 24.0, 12.0, 2.0, 40.0, 40.0, 1.0, 3.5, 1.0, 1.2, 300.0]
        elif case_mix == 1: # Trauma
            base_labs = [10.0, 30.0, 100.0, 30.0, 1.5, 120.0, 8.5, 135.0, 4.5, 22.0, 14.0, 3.0, 50.0, 50.0, 1.2, 3.0, 1.5, 1.4, 400.0]
        elif case_mix == 2: # Renal/Metabolic
            base_labs = [8.0, 40.0, 200.0, 60.0, 3.0, 150.0, 8.0, 130.0, 5.5, 18.0, 20.0, 1.5, 35.0, 35.0, 1.0, 3.2, 1.1, 1.3, 250.0]
        else: # Cardiac/Resp
            base_labs = [9.0, 38.0, 180.0, 20.0, 1.0, 100.0, 9.5, 140.0, 4.2, 24.0, 10.0, 1.8, 30.0, 30.0, 0.8, 3.8, 1.0, 1.1, 200.0]

        # Apply severity and age effects (Right-skewed distributions)
        wbc_max = max(3.0, base_labs[0] * (1 + severity * 5) + np.random.normal(0, 2))
        hct_min = max(20.0, base_labs[1] * (1 - severity * 0.4) + np.random.normal(0, 3))
        plt_min = max(50.0, base_labs[2] * (1 - severity * 0.6) + np.random.normal(0, 20))
        bun_max = max(5.0, base_labs[3] * (1 + severity * 3) + np.random.normal(0, 5))
        cr_max = max(0.5, base_labs[4] * (1 + severity * 4) + np.random.normal(0, 0.5))
        glu_max = max(40.0, base_labs[5] * (1 + severity * 2) + np.random.normal(0, 20))
        ca_min = max(6.0, base_labs[6] * (1 - severity * 0.2) + np.random.normal(0, 0.5))
        na_min = max(110.0, base_labs[7] * (1 - severity * 0.3) + np.random.normal(0, 5))
        k_max = max(2.5, base_labs[8] * (1 + severity * 2) + np.random.normal(0, 0.5))
        bicarb_min = max(5.0, base_labs[9] * (1 - severity * 0.5) + np.random.normal(0, 2))
        ag_max = max(5.0, base_labs[10] * (1 + severity * 1.5) + np.random.normal(0, 2))
        lact_max = max(0.5, base_labs[11] * (1 + severity * 8) + np.random.normal(0, 0.5))
        ast_max = max(10.0, base_labs[12] * (1 + severity * 3) + np.random.normal(0, 10))
        alt_max = max(10.0, base_labs[13] * (1 + severity * 3) + np.random.normal(0, 10))
        bili_max = max(0.3, base_labs[14] * (1 + severity * 2) + np.random.normal(0, 0.2))
        alb_min = max(1.0, base_labs[15] * (1 - severity * 0.3) + np.random.normal(0, 0.3))
        ldh_max = max(100.0, base_labs[16] * (1 + severity * 4) + np.random.normal(0, 50))
        inr_max = max(0.5, base_labs[17] * (1 + severity * 3) + np.random.normal(0, 0.2))
        lipase_max = max(50.0, base_labs[18] * (1 + severity * 5) + np.random.normal(0, 50))

        # Outcome Logic: Probability of stay > 7 days
        logit = -2.0 + (severity * 4.0) + (age / 100.0 * 2.0) + (lact_max / 10.0) + (inr_max / 2.0) + (cr_max / 5.0)
        prob_outcome = 1 / (1 + np.exp(-logit))
        outcome = 1 if np.random.rand() < prob_outcome else 0

        # Test Ordering Model
        # Routine: WBC, Hct, Plt, Bun, Cr, Glu, Na, K, Bicarb, Alb, LDH, INR
        # Suspicion-based: Lactate, Lipase, AST, ALT, Bili, Anion Gap
        measured = []
        # Routine: high probability of being measured
        for i in range(12): # Indices for routine
            measured.append(1 if np.random.rand() < 0.95 else 0)
        
        # Suspicion-based: Probability increases with severity
        suspicion_indices = [11, 18, 12, 13, 14, 10]
        # We need to ensure the list 'measured' has 19 elements before appending
        # The previous code had a logic error where it appended to a list that was already partially filled
        # Let's fix the structure: 
        # Indices 0-11 are routine. Indices 12-18 are suspicion-based.
        # We need to fill indices 12-18 correctly.
        
        # Re-calculating measured list to be exactly 19 elements
        measured = []
        for i in range(12): # 0 to 11
            measured.append(1 if np.random.rand() < 0.95 else 0)
        
        # Indices 12, 13, 14, 15, 16, 17, 18
        # Let's map them specifically to the columns
        # 12: ag_max, 13: ast_max, 14: alt_max, 15: bili_max, 16: alb_min, 17: ldh_max, 18: inr_max, 19: lipase_max
        # Wait, the column list is: 
        # 0:wbc, 1:hct, 2:plt, 3:bun, 4:cr, 5:glu, 6:ca, 7:na, 8:k, 9:bicarb, 10:ag, 11:lact, 12:ast, 13:alt, 14:bili, 15:alb, 16:ldh, 17:inr, 18:lipase
        
        # Let's redefine the suspicion indices based on the actual column positions
        # ag_max(10), lact_max(11), ast_max(12), alt_max(13), bili_max(14), alb_min(15), ldh_max(16), inr_max(17), lipase_max(18)
        
        # Correcting the loop to fill 19 slots (0-18)
        # Routine: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16 (Alb and LDH are often routine)
        # Suspicion: 10, 11, 12, 13, 14, 17, 18
        
        # Let's just do it sequentially to avoid index errors
        # 0-9 are routine
        for i in range(10):
            measured.append(1 if np.random.rand() < 0.95 else 0)
        # 10-18 are suspicion-based
        for i in range(10, 19):
            p = 0.4 + (severity * 0.6)
            measured.append(1 if np.random.rand() < p else 0)

        # Adjusting for common co-ordering (e.g., AST/ALT, Bun/Cr)
        # Bun(3), Cr(4), AST(12), ALT(13)
        if not measured[12] and np.random.rand() < 0.5: measured[13] = 0
        if not measured[3] and np.random.rand() < 0.5: measured[4] = 0

        # Final construction
        row = [
            age, male, 
            wbc_max if measured[0] else "", 
            hct_min if measured[1] else "", 
            plt_min if measured[2] else "", 
            bun_max if measured[3] else "", 
            cr_max if measured[4] else "", 
            glu_max if measured[5] else "", 
            ca_min if measured[6] else "", 
            na_min if measured[7] else "", 
            k_max if measured[8] else "", 
            bicarb_min if measured[9] else "", 
            ag_max if measured[10] else "", 
            lact_max if measured[11] else "", 
            ast_max if measured[12] else "", 
            alt_max if measured[13] else "", 
            bili_max if measured[14] else "", 
            alb_min if measured[15] else "", 
            ldh_max if measured[16] else "", 
            inr_max if measured[17] else "", 
            lipase_max if measured[18] else "", 
            outcome
        ]
        data.append(row)

    return data

if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(1)
    
    n = int(sys.argv[1])
    output_file = sys.argv[2]
    
    headers = [
        "age", "male", "wbc_max", "hematocrit_min", "platelets_min", 
        "bun_max", "creatinine_max", "glucose_max", "calcium_min", 
        "sodium_min", "potassium_max", "bicarbonate_min", "aniongap_max", 
        "lactate_max", "ast_max", "alt_max", "bilirubin_max", 
        "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome"
    ]
    
    data = generate_synthetic_data(n)
    
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(data)
