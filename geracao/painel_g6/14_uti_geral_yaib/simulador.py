import sys
import csv
import random
import numpy as np

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_synthetic_data(n_samples):
    # Latent Factors
    # 1. Case Mix: 0=Medical (Sepsis, Respiratory, Renal), 1=Surgical (Post-op, Trauma)
    # 2. Severity: 0=Mild/Moderate, 1=Severe/Critical
    # 3. Comorbidities: 0=Low, 1=High (Age, Chronic Disease)
    
    data = []
    for _ in range(n_samples):
        case_mix = np.random.choice([0, 1], p=[0.6, 0.4])
        severity = np.random.choice([0, 1], p=[0.7, 0.3])
        comorbid = np.random.choice([0, 1], p=[0.6, 0.4])
        
        # Demographics
        age = int(np.random.normal(65, 20) if comorbid == 1 else np.random.normal(50, 25))
        age = max(18, min(100, age))
        male = np.random.choice([0, 1])
        height = np.random.normal(170, 10) if male == 1 else np.random.normal(160, 10)
        weight = np.random.normal(80, 20) if male == 1 else np.random.normal(70, 20)
        
        # Physiological State (Latent variables for labs)
        # Sepsis/Shock indicators
        sepsis_score = (severity * 2) + (comorbid * 0.5) + (np.random.rand() * 2)
        
        # Lab Generation Logic
        # We use log-normal or shifted distributions to mimic physiological reality
        
        def get_val(mean, std, skew=1, min_val=0):
            val = np.random.normal(mean, std)
            if skew > 1: # Right skewed
                val = np.exp(np.random.normal(np.log(mean), std))
            return max(min_val, val)

        # Labs influenced by severity and case mix
        alb_min = get_val(3.5 - (severity * 1.5), 0.5)
        alp_max = get_val(150, 50) + (case_mix * 100)
        alt_max = get_val(40, 20) + (severity * 50)
        ast_max = get_val(40, 20) + (severity * 50)
        be_min = -2 + (severity * -3) + (np.random.normal(0, 1))
        bicar_min = 24 - (severity * 8) + (np.random.normal(0, 2))
        bili_max = get_val(1.0, 0.5) + (severity * 2)
        bili_dir_max = bili_max * 0.6
        bnd_max = 70 + (severity * 20) + (np.random.normal(0, 10))
        bun_max = get_val(20, 10) + (severity * 20)
        ca_min = get_val(9.0, 0.5)
        cai_min = get_val(1.2, 0.1)
        ck_max = get_val(150, 50) + (severity * 500)
        ckmb_max = get_val(50, 20) + (severity * 200)
        cl_max = get_val(100, 10)
        crea_max = get_val(1.0, 0.3) + (severity * 2.0)
        crp_max = get_val(10, 10) + (severity * 100)
        fgn_min = get_val(200, 50) - (severity * 50)
        glu_max = get_val(110, 30) + (severity * 40)
        hgb_min = get_val(13, 1.5) - (severity * 2)
        inr_max = get_val(1.0, 0.2) + (severity * 1.5)
        k_max = get_val(4.0, 0.5) + (severity * 1.0)
        lact_max = get_val(1.5, 0.5) + (severity * 4.0)
        lymph_min = 20 - (severity * 10)
        mch_mean = 27 + np.random.normal(0, 1)
        mchc_mean = 33 + np.random.normal(0, 1)
        mcv_mean = 85 + np.random.normal(0, 5)
        methb_max = get_val(0.5, 0.2)
        mg_min = get_val(2.0, 0.3)
        na_min = get_val(140, 5) - (severity * 5)
        neut_max = 70 + (severity * 20)
        pco2_max = 40 + (severity * 5)
        ph_min = 7.4 - (severity * 0.3)
        phos_max = get_val(3.0, 0.5)
        plt_min = get_val(250, 50) - (severity * 100)
        po2_min = 90 - (severity * 30)
        ptt_max = get_val(30, 5) + (severity * 10)
        tnt_max = get_val(0.05, 0.02) + (severity * 0.5)
        wbc_max = get_val(7, 2) + (severity * 10)
        hr_max = 80 + (severity * 40)
        sbp_min = 120 - (severity * 40)
        dbp_min = 80 - (severity * 20)
        map_min = 90 - (severity * 30)
        resp_max = 16 + (severity * 10)
        temp_max = 37 + (severity * 2)
        o2sat_min = 98 - (severity * 20)
        fio2_max = 0.21 + (severity * 0.4)
        urine_24h = 1500 - (severity * 800) + (np.random.normal(0, 200))
        
        # Outcome Logic
        # Probability of death increases with severity, age, and specific lab markers (lactate, inr, crp)
        death_prob = 0.05 + (severity * 0.4) + (age / 1000) + (lact_max / 20) + (inr_max / 10)
        death_prob = np.clip(death_prob, 0, 0.99)
        outcome = 1 if np.random.rand() < death_prob else 0
        
        # Test Ordering Model
        # Routine panels (high probability of being measured)
        routine = ['alb_min', 'alp_max', 'alt_max', 'ast_max', 'be_min', 'bicar_min', 'bili_max', 'bili_dir_max', 'bun_max', 'ca_min', 'cai_min', 'cl_max', 'crea_max', 'crp_max', 'fgn_min', 'glu_max', 'hgb_min', 'inr_max', 'k_max', 'lact_max', 'lymph_min', 'mch_mean', 'mchc_mean', 'mcv_mean', 'methb_max', 'mg_min', 'na_min', 'neut_max', 'pco2_max', 'ph_min', 'phos_max', 'plt_min', 'po2_min', 'ptt_max', 'tnt_max', 'wbc_max', 'hr_max', 'sbp_min', 'dbp_min', 'map_min', 'resp_max', 'temp_max', 'o2sat_min', 'fio2_max', 'urine_24h']
        
        results = {
            'age': age, 'male': male, 'height': height, 'weight': weight,
            'alb_min': alb_min, 'alp_max': alp_max, 'alt_max': alt_max, 'ast_max': ast_max,
            'be_min': be_min, 'bicar_min': bicar_min, 'bili_max': bili_max, 'bili_dir_max': bili_dir_max,
            'bnd_max': bnd_max, 'bun_max': bun_max, 'ca_min': ca_min, 'cai_min': cai_min,
            'ck_max': ck_max, 'ckmb_max': ckmb_max, 'cl_max': cl_max, 'crea_max': crea_max,
            'crp_max': crp_max, 'fgn_min': fgn_min, 'glu_max': glu_max, 'hgb_min': hgb_min,
            'inr_max': inr_max, 'k_max': k_max, 'lact_max': lact_max, 'lymph_min': lymph_min,
            'mch_mean': mch_mean, 'mchc_mean': mchc_mean, 'mcv_mean': mcv_mean, 'methb_max': methb_max,
            'mg_min': mg_min, 'na_min': na_min, 'neut_max': neut_max, 'pco2_max': pco2_max,
            'ph_min': ph_min, 'phos_max': phos_max, 'plt_min': plt_min, 'po2_min': po2_min,
            'ptt_max': ptt_max, 'tnt_max': tnt_max, 'wbc_max': wbc_max, 'hr_max': hr_max,
            'sbp_min': sbp_min, 'dbp_min': dbp_min, 'map_min': map_min, 'resp_max': resp_max,
            'temp_max': temp_max, 'o2sat_min': o2sat_min, 'fio2_max': fio2_max,
            'urine_24h': urine_24h, 'outcome': outcome
        }
        
        # Apply missingness
        for col in routine:
            if np.random.rand() > 0.95: # 5% chance of missing even routine
                results[col] = ""
        
        # Specific tests (less routine)
        special = ['methb_max', 'tnt_max', 'ptt_max', 'cai_min']
        for col in special:
            if np.random.rand() > 0.4: # 60% chance of missing
                results[col] = ""
                
        data.append(results)
    
    return data

if __name__ == "__main__":
    if len(sys.argv) < 2:
    
        print("Usage: python simulador.py <N> <output.csv>")
    else:
        n = int(sys.argv[1])
        filename = sys.argv[2]
        
        cols = [
            'age', 'male', 'height', 'weight', 'alb_min', 'alp_max', 'alt_max', 'ast_max', 
            'be_min', 'bicar_min', 'bili_max', 'bili_dir_max', 'bnd_max', 'bun_max', 'ca_min', 
            'cai_min', 'ck_max', 'ckmb_max', 'cl_max', 'crea_max', 'crp_max', 'fgn_min', 
            'glu_max', 'hgb_min', 'inr_max', 'k_max', 'lact_max', 'lymph_min', 'mch_mean', 
            'mchc_mean', 'mcv_mean', 'methb_max', 'mg_min', 'na_min', 'neut_max', 'pco2_max', 
            'ph_min', 'phos_max', 'plt_min', 'po2_min', 'ptt_max', 'tnt_max', 'wbc_max', 
            'hr_max', 'sbp_min', 'dbp_min', 'map_min', 'resp_max', 'temp_max', 'o2sat_min', 
            'fio2_max', 'urine_24h', 'outcome'
        ]
        
        synthetic_data = generate_synthetic_data(n)
        
        with open(filename, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            for row in synthetic_data:
                # Ensure all values are strings for CSV and handle empty cells
                formatted_row = {}
                for k in cols:
                    val = row[k]
                    if val == "":
                        formatted_row[k] = ""
                    elif isinstance(val, float):
                        formatted_row[k] = f"{val:.3f}"
                    else:
                        formatted_row[k] = str(val)
                writer.writerow(formatted_row)
