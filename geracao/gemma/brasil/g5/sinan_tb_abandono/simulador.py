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
    # Case Mix: 0=Low risk (younger, healthier), 1=High risk (older, comorbidities, social vulnerability)
    case_mix = np.random.choice([0, 1], size=n_samples, p=[0.6, 0.4])
    
    # Regional Context: 1=North/Northeast (higher poverty/prevalence), 2=South/Southeast/Center-West
    region_latent = np.random.choice([1, 2], size=n_samples, p=[0.5, 0.5])
    
    # 2. Predictor Generation
    # idade: Mean 35, SD 15. High risk group shifts older.
    idades = np.random.normal(35, 15, n_samples).astype(int)
    idades = np.where(case_mix == 1, idades + 10, idades)
    idades = np.clip(idades, 18, 90)
    
    # sexo_masc: Slightly higher in some regions, but generally balanced
    sexo_masc = np.random.choice([0, 1], size=n_samples, p=[0.55, 0.45])
    
    # raca: Brazil distribution (1=white, 2=black, 3=amarela, 4=parda, 5=indigenous)
    raca = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.3, 0.25, 0.02, 0.35, 0.08])
    
    # escolaridade: 0-8. High risk = lower schooling
    # Fixed probabilities to sum exactly to 1.0
    p_escolaridade = [0.05, 0.1, 0.1, 0.15, 0.15, 0.1, 0.1, 0.05, 0.05]
    escolaridade = np.random.choice([0, 1, 2, 3, 4, 5, 6, 7, 8], size=n_samples, p=p_escolaridade)
    # Adjust for high risk latent
    high_risk_mask = (case_mix == 1)
    escolaridade[high_risk_mask] = np.random.choice([0, 1, 2, 3, 4], size=np.sum(high_risk_mask), p=[0.2, 0.2, 0.2, 0.2, 0.2])
    
    # regiao: 1=N, 2=NE, 3=SE, 4=S, 5=CW
    regiao = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.15, 0.2, 0.3, 0.2, 0.15])
    
    # institucionalizado: Low prevalence
    institucionalizado = np.random.choice([0, 1], size=n_samples, p=[0.95, 0.05])
    
    # Clinical markers
    raiox_suspeito = np.random.choice([0, 1], size=n_samples, p=[0.2, 0.8])
    baciloscopia_positiva = np.random.choice([0, 1], size=n_samples, p=[0.4, 0.6])
    trm_detectavel = np.random.choice([0, 1], size=n_samples, p=[0.3, 0.7])
    
    # HIV/AIDS
    hiv_positivo = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
    # Higher prevalence in high risk latent
    hiv_positivo[high_risk_mask] = np.random.choice([0, 1], size=np.sum(high_risk_mask), p=[0.8, 0.2])
    
    aids = np.where(hiv_positivo == 1, np.random.choice([0, 1], size=n_samples, p=[0.8, 0.2]), 0)
    
    # Comorbidities and behaviors
    alcool = np.random.choice([0, 1], size=n_samples, p=[0.8, 0.2])
    diabetes = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
    doenca_mental = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
    drogas_ilicitas = np.random.choice([0, 1], size=n_samples, p=[0.85, 0.15])
    tabagismo = np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3])
    
    # beneficio_governo: High in North/Northeast and low schooling
    beneficio_governo = np.random.choice([0, 1], size=n_samples, p=[0.5, 0.5])
    beneficio_governo = np.where((regiao <= 2) & (escolaridade <= 4), 1, beneficio_governo)
    
    # 3. Outcome Model (Loss to Follow-up = 1, Cure = 0)
    # Probability of abandonment increases with age, low schooling, drugs, alcohol, and mental illness
    # Decreases with government benefit (support)
    logit_p = (0.02 * idades + 
                 -0.5 * escolaridade + 
                 0.8 * drogas_ilicitas + 
                 0.6 * alcool + 
                 0.7 * doenca_mental + 
                 0.5 * (case_mix == 1) + 
                 -0.8 * beneficio_governo - 
                 0.4 * (regiao <= 2))
    
    prob_abandon = 1 / (1 + np.exp(-logit_p))
    outcome = np.random.choice([0, 1], size=n_samples, p=[1-prob_abandon, prob_abandon])
    
    # 4. Recording Model (Missingness)
    # Use a separate random stream for missingness
    def get_missing(p): return np.random.rand(n_samples) < p
    
    m_raca = get_missing(0.05)
    m_escolaridade = get_missing(0.1)
    m_institucionalizado = get_missing(0.2)
    m_raiox_suspeito = get_missing(0.05)
    m_baciloscopia_positiva = get_missing(0.1)
    m_trm_detectavel = get_missing(0.1)
    m_hiv_positivo = get_missing(0.15)
    m_aids = get_missing(0.2)
    m_alcool = get_missing(0.3)
    m_diabetes = get_missing(0.2)
    m_doenca_mental = get_missing(0.3)
    m_drogas_ilicitas = get_missing(0.3)
    m_tabagismo = get_missing(0.3)
    m_beneficio_governo = get_missing(0.2)
    
    # Apply missingness
    raca = np.where(m_raca, "", raca)
    escolaridade = np.where(m_escolaridade, "", escolaridade)
    institucionalizado = np.where(m_institucionalizado, "", institucionalizado)
    raiox_suspeito = np.where(m_raiox_suspeito, "", raiox_suspeito)
    baciloscopia_positiva = np.where(m_baciloscopia_positiva, "", baciloscopia_positiva)
    trm_detectavel = np.where(m_trm_detectavel, "", trm_detectavel)
    hiv_positivo = np.where(m_hiv_positivo, "", hiv_positivo)
    aids = np.where(m_aids, "", aids)
    alcool = np.where(m_alcool, "", alcool)
    diabetes = np.where(m_diabetes, "", diabetes)
    doenca_mental = np.where(m_doenca_mental, "", doenca_mental)
    drogas_ilicitas = np.where(m_drogas_ilicitas, "", drogas_ilicitas)
    tabagismo = np.where(m_tabagismo, "", tabagismo)
    beneficio_governo = np.where(m_beneficio_governo, "", beneficio_governo)
    
    # Write to CSV
    header = ["idade", "sexo_masc", "raca", "escolaridade", "regiao", 
                "institucionalizado", "raiox_suspeito", "baciloscopia_positiva", 
                "trm_detectavel", "hiv_positivo", "aids", "alcool", "diabetes", 
                "doenca_mental", "drogas_ilicitas", "tabagismo", "beneficio_governo", "outcome"]
    
    with open(output_file, 'w') as f:
        f.write(",".join(header) + "\n")
        for i in range(n_samples):
            row = [str(idades[i]), str(sexo_masc[i]), str(raca[i]), str(escolaridade[i]), 
                   str(regiao[i]), str(institucionalizado[i]), str(raiox_suspeito[i]), 
                   str(baciloscopia_positiva[i]), str(trm_detectavel[i]), str(hiv_positivo[i]), 
                   str(aids[i]), str(alcool[i]), str(diabetes[i]), str(doenca_mental[i]), 
                   str(drogas_ilicitas[i]), str(tabagismo[i]), str(beneficio_governo[i]), 
                   str(outcome[i])]
            f.write(",".join(row) + "\n")

if __name__ == "__main__":
    simulate()
