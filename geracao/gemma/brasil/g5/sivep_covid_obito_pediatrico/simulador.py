import numpy as np
import sys

def simulate():
    if len(sys.argv) < 3:
        print("Usage: python simulador.py <N> <output_file>")
        return
    
    n_samples = int(sys.argv[1])
    output_file = sys.argv[2]
    
    np.random.seed(42)
    
    # 1. Latent Factors
    # Severity: 0 (Mild) to 1 (Critical)
    severity = np.random.beta(2, 5, n_samples)
    # Comorbidity Burden: 0 to 1
    comorbidity_burden = np.random.beta(3, 8, n_samples)
    # Socioeconomic Vulnerability: 0 to 1 (Higher = more rural/lower schooling)
    vulnerability = np.random.beta(4, 7, n_samples)
    
    # 2. Recorded Variables
    # Age: Distribution skewed towards children/adolescents
    idades = np.random.gamma(shape=3, scale=5, size=n_samples).astype(int)
    idades = np.clip(idades, 0, 19)
    
    # Sex: Slightly more males in severe pediatric SARI
    sexo_masc = np.random.choice([0, 1], size=n_samples, p=[0.55, 0.45])
    
    # Race: Brazilian distribution (approximate)
    raca = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.4, 0.3, 0.05, 0.2, 0.05])
    
    # Schooling: Dependent on age
    escolaridade = np.zeros(n_samples, dtype=int)
    for i in range(n_samples):
        if idades[i] < 6:
            escolaridade[i] = 0
        elif idades[i] < 14:
            escolaridade[i] = 1
        elif idades[i] < 18:
            escolaridade[i] = 3
        else:
            escolaridade[i] = 4
    
    # Region: 1-5
    regiao = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.15, 0.2, 0.3, 0.2, 0.15])
    
    # Urban/Rural: Correlated with vulnerability
    zona_urbana = np.where(np.random.rand(n_samples) > (vulnerability * 0.7), 1, 0)
    
    # Nosocomial: Low probability
    nosocomial = np.random.choice([0, 1], size=n_samples, p=[0.98, 0.02])
    
    # Comorbidities (Conditional on burden and age)
    # Most common in older kids/adolescents
    def get_comorb(burden, age, prob_base):
        return 1 if np.random.rand() < (burden * prob_base * (1 + age/20)) else 0

    cardiopati = np.array([get_comorb(comorbidity_burden[i], idades[i], 0.1) for i in range(n_samples)])
    hematologi = np.array([get_comorb(comorbidity_burden[i], idades[i], 0.05) for i in range(n_samples)])
    sind_down = np.array([get_comorb(comorbidity_burden[i], idades[i], 0.01) for i in range(n_samples)])
    hepatica = np.array([get_comorb(comorbidity_burden[i], idades[i], 0.05) for i in range(n_samples)])
    asma = np.array([get_comorb(comorbidity_burden[i], idades[i], 0.15) for i in range(n_samples)])
    diabetes = np.array([get_comorb(comorbidity_burden[i], idades[i], 0.08) for i in range(n_samples)])
    neurologic = np.array([get_comorb(comorbidity_burden[i], idades[i], 0.05) for i in range(n_samples)])
    pneumopati = np.array([get_comorb(comorbidity_burden[i], idades[i], 0.12) for i in range(n_samples)])
    imunodepre = np.array([get_comorb(comorbidity_burden[i], idades[i], 0.03) for i in range(n_samples)])
    renal = np.array([get_comorb(comorbidity_burden[i], idades[i], 0.05) for i in range(n_samples)])
    obesidade = np.array([get_comorb(comorbidity_burden[i], idades[i], 0.1) for i in range(n_samples)])
    puerpera = np.array([1 if (idades[i] > 15 and idades[i] < 19 and np.random.rand() < 0.01) else 0 for i in range(n_samples)])
    
    # Symptoms (Conditional on severity)
    febre = np.where(np.random.rand(n_samples) < (0.8 + severity * 0.2), 1, 0)
    tosse = np.where(np.random.rand(n_samples) < (0.7 + severity * 0.3), 1, 0)
    garganta = np.where(np.random.rand(n_samples) < (0.4 + severity * 0.2), 1, 0)
    dispneia = np.where(np.random.rand(n_samples) < (0.3 + severity * 0.6), 1, 0)
    desc_resp = np.where(np.random.rand(n_samples) < (0.2 + severity * 0.7), 1, 0)
    saturacao = np.where(np.random.rand(n_samples) < (0.4 + severity * 0.5), 1, 0)
    diarreia = np.where(np.random.rand(n_samples) < (0.2 + severity * 0.1), 1, 0)
    vomito = np.where(np.random.rand(n_samples) < (0.2 + severity * 0.1), 1, 0)
    dor_abd = np.where(np.random.rand(n_samples) < (0.1 + severity * 0.1), 1, 0)
    fadiga = np.where(np.random.rand(n_samples) < (0.3 + severity * 0.4), 1, 0)
    perd_olft = np.where(np.random.rand(n_samples) < (0.3 + severity * 0.2), 1, 0)
    perd_pala = np.where(np.random.rand(n_samples) < (0.3 + severity * 0.2), 1, 0)
    
    # Outcome (Probabilistic function of severity, comorbidities, and age)
    # Base risk is low, increased by severity and comorbidities
    logit_p = -5 + (severity * 4) + (comorbidity_burden * 2) + (idades / 20)
    prob_death = 1 / (1 + np.exp(-logit_p))
    outcome = np.where(np.random.rand(n_samples) < prob_death, 1, 0)
    
    # 3. Recording Model (Missingness)
    # We use an object array to allow mixed types (int and str)
    # This avoids the ValueError when trying to assign "" to an int array
    data_list = []
    
    # Prepare the raw data as a list of lists to handle mixed types easily
    raw_data = np.column_stack([
        idades, sexo_masc, raca, escolararidade, regiao, zona_urbana, nosocomial, 
        cardiopati, hematologi, sind_down, hepatica, asma, diabetes, neurologic, 
        pneumopati, imunodepre, renal, obesidade, puerpera, febre, tosse, 
        garganta, dispneia, desc_resp, saturacao, diarreia, vomito, dor_abd, 
        fadiga, perd_olft, perd_pala, outcome
    ])
    
    # Apply missingness logic
    # We iterate and create a list of rows to ensure we can have empty strings
    final_rows = []
    for i in range(n_samples):
        row = list(raw_data[i])
        
        # raca, escolararidade, zona_urbana, nosocomial
        if np.random.rand() < 0.2: row[2] = ""
        if np.random.rand() < 0.15: row[3] = ""
        if np.random.rand() < 0.1: row[5] = ""
        if np.random.rand() < 0.3: row[6] = ""
        
        # Comorbidities missingness is higher in non-severe cases
        # Indices 7 to 18 are comorbidities
        for j in range(7, 19):
            m_prob = 0.4 + (1 - severity[i]) * 0.4
            if np.random.rand() < m_prob:
                row[j] = ""
        
        final_rows.append(row)
    
    # Prepare CSV
    header = ["idade", "sexo_masc", "raca", "escolaridade", "regiao", "zona_urbana", "nosocomial", 
                "cardiopati", "hematologi", "sind_down", "hepatica", "asma", "diabetes", "neurologic", 
                "pneumopati", "imunodepre", "renal", "obesidade", "puerpera", "febre", "tosse", 
                "garganta", "dispneia", "desc_resp", "saturacao", "diarreia", "vomito", "dor_abd", 
                "fadiga", "perd_olft", "perd_pala", "outcome"]
    
    with open(output_file, 'w') as f:
        f.write(",".join(header) + "\n")
        for row in final_rows:
            f.write(",".join([str(x) for x in row]) + "\n")

if __name__ == "__main__":
    simulate()