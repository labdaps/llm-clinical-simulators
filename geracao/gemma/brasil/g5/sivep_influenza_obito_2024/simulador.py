import numpy as np
import sys
import json

def simulate():
    if len(sys.argv) < 3:
        print("Usage: python simulador.py <N> <output_file>")
        return
    
    n_patients = int(sys.argv[1])
    output_file = sys.argv[2]
    
    np.random.seed(42)

    # 1. Latent Factors
    # Severity (0-1): 0 = mild/moderate, 1 = severe/critical
    # Social Vulnerability (0-1): 0 = high, 1 = low
    # Age Group: 0=Infant, 1=Child, 2=Adult, 3=Elderly
    
    severities = np.random.beta(2, 5, n_patients) 
    # Shift severity higher for elderly and those with comorbidities
    
    vulnerabilities = np.random.beta(3, 7, n_patients)
    
    # 2. Recorded Variables
    data = []
    
    for i in range(n_patients):
        sev = severities[i]
        vuln = vulnerabilities[i]
        
        # Demographics
        idade = np.random.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99], p=None)
        # Adjust age distribution: higher probability for elderly
        idade = int(np.random.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99], size=1)[0])
        # Simple logic: 20% infants, 20% children, 30% adults, 30% elderly
        if np.random.rand() < 0.2: idade = np.random.randint(0, 1)
        elif np.random.rand() < 0.4: idade = np.random.randint(1, 13)
        elif np.random.rand() < 0.7: idade = np.random.randint(13, 65)
        else: idade = np.random.randint(65, 100)

        sexo_masc = 1 if np.random.rand() < 0.51 else 0
        raca = np.random.choice([1, 2, 3, 4, 5], p=[0.4, 0.2, 0.05, 0.25, 0.1])
        escolaridade = np.random.choice([0, 1, 2, 3, 4], p=[0.05, 0.1, 0.2, 0.4, 0.25])
        regiao = np.random.choice([1, 2, 3, 4, 5], p=[0.15, 0.2, 0.3, 0.2, 0.15])
        zona_urbana = 1 if np.random.rand() < 0.8 else 0
        
        nosocomial = 1 if np.random.rand() < 0.05 else 0
        
        # Comorbidities (correlated with age and severity)
        cardiopati = 1 if np.random.rand() < (0.1 + 0.3 * (idade/100) + 0.2 * sev) else 0
        hematologi = 1 if np.random.rand() < (0.02 + 0.1 * sev) else 0
        sind_down = 1 if np.random.rand() < 0.005 else 0
        hepatica = 1 if np.random.rand() < (0.03 + 0.1 * sev) else 0
        asma = 1 if np.random.rand() < (0.05 + 0.2 * sev) else 0
        diabetes = 1 if np.random.rand() < (0.08 + 0.2 * (idade/100) + 0.1 * sev) else 0
        neurologic = 1 if np.random.rand() < (0.02 + 0.1 * sev) else 0
        pneumopati = 1 if np.random.rand() < (0.05 + 0.2 * sev) else 0
        imunodepre = 1 if np.random.rand() < (0.03 + 0.15 * sev) else 0
        renal = 1 if np.random.rand() < (0.04 + 0.15 * sev) else 0
        obesidade = 1 if np.random.rand() < (0.15 + 0.2 * sev) else 0
        puerpera = 1 if (idade > 13 and idade < 45 and np.random.rand() < 0.02) else 0
        
        # Symptoms
        febre = 1 if np.random.rand() < 0.85 else 0
        tosse = 1 if np.random.rand() < 0.80 else 0
        garganta = 1 if np.random.rand() < 0.60 else 0
        dispneia = 1 if np.random.rand() < (0.3 + 0.5 * sev) else 0
        desc_resp = 1 if np.random.rand() < (0.1 + 0.6 * sev) else 0
        saturacao = 1 if np.random.rand() < (0.2 + 0.6 * sev) else 0
        diarreia = 1 if np.random.rand() < 0.20 else 0
        vomito = 1 if np.random.rand() < 0.20 else 0
        dor_abd = 1 if np.random.rand() < 0.15 else 0
        fadiga = 1 if np.random.rand() < 0.60 else 0
        perd_olft = 1 if np.random.rand() < 0.30 else 0
        perd_pala = 1 if np.random.rand() < 0.30 else 0
        
        # Vaccines
        vacina_gripe = 1 if np.random.rand() < 0.60 else 0
        vacina_covid = 1 if np.random.rand() < 0.80 else 0
        
        # Outcome Calculation
        # Base risk + age factor + comorbidity factor + severity factor
        risk_score = (sev * 0.5) + (idade / 100 * 0.3) + (cardiopati * 0.05) + (diabetes * 0.05) + (pneumopati * 0.05) + (imunodepre * 0.1) + (saturacao * 0.1) + (desc_resp * 0.1)
        # Vaccination reduces risk slightly
        risk_score -= (vacina_gripe * 0.02) + (vacina_covid * 0.02)
        
        # Logistic-like probability
        prob_death = 1 / (1 + np.exp(-(risk_score - 1.5)))
        outcome = 1 if np.random.rand() < prob_death else 0
        
        # Recording Model (Missingness)
        # Some fields are often missing in SIVEP-Gripe
        def get_val(val, missing_prob):
            return val if np.random.rand() > missing_prob else ""

        # Missingness logic: 
        # - Comorbidities are often missing (higher prob)
        # - Social data (escolaridade, zona_urbana) often missing
        # - Symptoms are usually filled
        
        row = [
            idade, sexo_masc, raca, 
            get_val(escolaridade, 0.15), 
            regiao, 
            get_val(zona_urbana, 0.1), 
            get_val(nosocomial, 0.2), 
            get_val(cardiopati, 0.25), 
            get_val(hematologi, 0.3), 
            get_val(sind_down, 0.4), 
            get_val(hepatica, 0.3), 
            get_val(asma, 0.2), 
            get_val(diabetes, 0.2), 
            get_val(neurologic, 0.3), 
            get_val(pneumopati, 0.2), 
            get_val(imunodepre, 0.3), 
            get_val(renal, 0.3), 
            get_val(obesidade, 0.2), 
            get_val(puerpera, 0.4), 
            febre, tosse, garganta, dispneia, desc_resp, saturacao, 
            diarreia, vomito, dor_abd, fadiga, perd_olft, perd_pala, 
            vacina_gripe, vacina_covid, outcome
        ]
        data.append(row)

    header = ["idade", "sexo_masc", "raca", "escolaridade", "regiao", "zona_urbana", "nosocomial", "cardiopati", "hematologi", "sind_down", "hepatica", "asma", "diabetes", "neurologic", "pneumopati", "imunodepre", "renal", "obesidade", "puerpera", "febre", "tosse", "garganta", "dispneia", "desc_resp", "saturacao", "diarreia", "vomito", "dor_abd", "fadiga", "perd_olft", "perd_pala", "vacina_gripe", "vacina_covid", "outcome"]
    
    with open(output_file, 'w') as f:
        f.write(",".join(header) + "\n")
        for r in data:
            f.write(",".join(map(str, r)) + "\n")

if __name__ == "__main__":
    simulate()
