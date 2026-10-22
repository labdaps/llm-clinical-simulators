import numpy as np
import sys

def simulate():
    if len(sys.argv) < 3:
        print("Usage: python simulador.py <N> <output_file>")
        return
    
    n_patients = int(sys.argv[1])
    output_file = sys.argv[2]
    
    np.random.seed(42)

    # --- Latent Factors ---
    # 1. Severity (0-1): High severity increases risk and symptoms
    severity = np.random.beta(2, 5, n_patients)
    # 2. Age Group (0: Child, 1: Adult, 2: Elderly)
    age_group = np.random.choice([0, 1, 2], n_patients, p=[0.2, 0.6, 0.2])
    # 3. Comorbidity Burden (0-1): High burden increases risk
    comorbidity_burden = np.random.beta(3, 7, n_patients)
    # 4. Socioeconomic Status (0-1): 1 is high SES, 0 is low
    ses = np.random.beta(4, 6, n_patients)
    
    # --- Derived Variables ---
    idades = np.zeros(n_patients, dtype=int)
    for i in range(n_patients):
        if age_group[i] == 0:
            idades[i] = np.random.randint(0, 18)
        elif age_group[i] == 1:
            idades[i] = np.random.randint(18, 65)
        else:
            idades[i] = np.random.randint(65, 100)
    
    sexo_masc = np.random.choice([0, 1], n_patients, p=[0.55, 0.45])
    regiao = np.random.choice([1, 2, 3, 4, 5], n_patients, p=[0.1, 0.2, 0.3, 0.2, 0.2])
    raca = np.random.choice([1, 2, 3, 4, 5], n_patients, p=[0.4, 0.3, 0.05, 0.2, 0.05])
    
    escolaridade = np.zeros(n_patients, dtype=int)
    for i in range(n_patients):
        if age_group[i] == 0:
            escolaridade[i] = -1  # Placeholder for missing
        else:
            p_high = np.clip(ses[i], 0.1, 0.9)
            escolaridade[i] = np.random.choice([0, 1, 2, 3, 4], p=[0.1, 0.2, 0.3, 0.3, 0.1])

    # Comorbidities
    comorbidities = []
    for i in range(n_patients):
        probs = {
            'cardiopati': 0.1 + comorbidity_burden[i] * 0.4,
            'hematologi': 0.05 + comorbidity_burden[i] * 0.2,
            'sind_down': 0.01,
            'hepatica': 0.05 + comorbidity_burden[i] * 0.2,
            'asma': 0.08 + comorbidity_burden[i] * 0.3,
            'diabetes': 0.1 + comorbidity_burden[i] * 0.5,
            'neurologic': 0.05 + comorbidity_burden[i] * 0.2,
            'pneumopati': 0.05 + comorbidity_burden[i] * 0.4,
            'imunodepre': 0.02 + comorbidity_burden[i] * 0.3,
            'renal': 0.05 + comorbidity_burden[i] * 0.3,
            'obesidade': 0.15 + comorbidity_burden[i] * 0.4,
            'puerpera': 0.02 if age_group[i] == 1 else 0.0
        }
        comorbidities.append({k: (1 if np.random.rand() < probs[k] else 0) for k in probs})

    # Symptoms
    febre = np.random.choice([0, 1], n_patients, p=[0.2, 0.8])
    tosse = np.random.choice([0, 1], n_patients, p=[0.3, 0.7])
    garganta = np.random.choice([0, 1], n_patients, p=[0.6, 0.4])
    dispneia = np.random.choice([0, 1], n_patients, p=[0.4, 0.6])
    desc_resp = np.random.choice([0, 1], n_patients, p=[0.7, 0.3])
    saturacao = np.random.choice([0, 1], n_patients, p=[0.8, 0.2])
    diarreia = np.random.choice([0, 1], n_patients, p=[0.8, 0.2])
    vomito = np.random.choice([0, 1], n_patients, p=[0.8, 0.2])
    dor_abd = np.random.choice([0, 1], n_patients, p=[0.8, 0.2])
    fadiga = np.random.choice([0, 1], n_patients, p=[0.5, 0.5])
    perd_olft = np.random.choice([0, 1], n_patients, p=[0.6, 0.4])
    perd_pala = np.random.choice([0, 1], n_patients, p=[0.6, 0.4])

    # Outcome Calculation
    # Corrected logic to avoid array ambiguity
    logits = (severity * 3) + (comorbidity_burden * 2) - (ses * 1.5)
    for i in range(n_patients):
        if age_group[i] == 2:
            logits[i] += 1.0
        if comorbidities[i]['diabetes'] == 1:
            logits[i] += 0.5
        if comorbidities[i]['cardiopati'] == 1:
            logits[i] += 0.5
        if comorbidities[i]['obesidade'] == 1:
            logits[i] += 0.3
    
    prob_death = 1 / (1 + np.exp(-logits))
    outcome = np.random.choice([0, 1], n_patients, p=[1-prob_death, prob_death])

    # Recording Model
    def get_val(val, missing_prob):
        return val if np.random.rand() > missing_prob else ""

    data = []
    for i in range(n_patients):
        row = [
            idades[i],
            sexo_masc[i],
            get_val(raca[i], 0.15),
            get_val(escolaridade[i] if escolaridade[i] != -1 else "", 0.2),
            regiao[i],
            get_val(1, 0.1),
            get_val(0, 0.3),
            get_val(comorbidities[i]['cardiopati'], 0.2),
            get_val(comorbidities[i]['hematologi'], 0.2),
            get_val(comorbidities[i]['sind_down'], 0.2),
            get_val(comorbidities[i]['hepatica'], 0.2),
            get_val(comorbidities[i]['asma'], 0.2),
            get_val(comorbidities[i]['diabetes'], 0.2),
            get_val(comorbidities[i]['neurologic'], 0.2),
            get_val(comorbidities[i]['pneumopati'], 0.2),
            get_val(comorbidities[i]['imunodepre'], 0.2),
            get_val(comorbidities[i]['renal'], 0.2),
            get_val(comorbidities[i]['obesidade'], 0.2),
            get_val(1, 0.1),
            get_val(febre[i], 0.1),
            get_val(tosse[i], 0.1),
            get_val(garganta[i], 0.1),
            get_val(dispneia[i], 0.1),
            get_val(desc_resp[i], 0.1),
            get_val(saturacao[i], 0.1),
            get_val(diarreia[i], 0.1),
            get_val(vomito[i], 0.1),
            get_val(dor_abd[i], 0.1),
            get_val(fadiga[i], 0.1),
            get_val(perd_olft[i], 0.1),
            get_val(perd_pala[i], 0.1),
            outcome[i]
        ]
        data.append(row)

    header = ["idade", "sexo_masc", "raca", "escolaridade", "regiao", "zona_urbana", 
                "nosocomial", "cardiopati", "hematologi", "sind_down", "hepatica", 
                "asma", "diabetes", "neurologic", "pneumopati", "imunodepre", 
                "renal", "obesidade", "puerpera", "febre", "tosse", "garganta", 
                "dispneia", "desc_resp", "saturacao", "diarreia", "vomito", 
                "dor_abd", "fadiga", "perd_olft", "perd_pala", "outcome"]

    with open(output_file, 'w') as f:
        f.write(','.join(header) + '\n')
        for row in data:
            f.write(','.join([str(x) if x != "" else "" for x in row]) + '\n')

if __name__ == "__main__":
    simulate()
