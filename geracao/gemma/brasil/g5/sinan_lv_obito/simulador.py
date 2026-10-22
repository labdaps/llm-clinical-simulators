import sys
import csv
import random
import numpy as np

def simulate():
    if len(sys.argv) < 3:
        print("Usage: python simulador.py <N> <output_file>\n")
        return

    n_samples = int(sys.argv[1])
    output_file = sys.argv[2]
    
    # Fixed seed for determinism
    np.random.seed(42)
    random.seed(42)

    headers = [
        "idade", "sexo_masc", "raca", "regiao", "febre", 
        "fraqueza", "edema", "emagrecimento", "tosse_diarreia", 
        "palidez", "esplenomegalia", "quadro_infeccioso", 
        "hemorragia", "hepatomegalia", "ictericia", 
        "coinfeccao_hiv", "outcome"
    ]

    with open(output_file, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(headers)

        for _ in range(n_samples):
            # 1. Latent Factors
            # Severity: 0 (mild/moderate) to 1 (severe/critical)
            severity = np.random.beta(2, 5)
            # Regional Context: 1=North, 2=Northeast, 3=Southeast, 4=South, 5=Centre-West
            # VL is endemic in North, Northeast, and parts of the Center-West
            regiao = np.random.choice([1, 2, 3, 4, 5], p=[0.3, 0.4, 0.1, 0.1, 0.1])
            # Comorbidity/Immunocompromise: High probability of HIV in certain regions
            hiv_latent = np.random.beta(1, 8)
            
            # 2. Recorded Variables
            # Age: VL affects all ages, but often seen in children and adults
            idade = round(np.random.gamma(shape=3, scale=20), 1)
            if idade > 80: idade = 80.0
            
            sexo_masc = 1 if np.random.rand() > 0.5 else 0
            
            # Race: Brazil specific distribution
            raca = np.random.choice([1, 2, 3, 4, 5], p=[0.4, 0.2, 0.05, 0.25, 0.1])
            
            # Clinical Signs (Probabilistic based on severity and latent factors)
            # Fever is almost universal in active VL
            febre = 1 if np.random.rand() < (0.9 + 0.1 * severity) else 0
            fraqueza = 1 if np.random.rand() < (0.7 + 0.3 * severity) else 0
            edema = 1 if np.random.rand() < (0.4 + 0.6 * severity) else 0
            emagrecimento = 1 if np.random.rand() < (0.6 + 0.4 * severity) else 0
            tosse_diarreia = 1 if np.random.rand() < 0.3 else 0
            palidez = 1 if np.random.rand() < (0.5 + 0.5 * severity) else 0
            esplenomegalia = 1 if np.random.rand() < (0.8 + 0.2 * severity) else 0
            quadro_infeccioso = 1 if np.random.rand() < (0.3 + 0.4 * severity) else 0
            hemorragia = 1 if np.random.rand() < (0.1 + 0.9 * severity) else 0
            hepatomegalia = 1 if np.random.rand() < (0.5 + 0.5 * severity) else 0
            ictericia = 1 if np.random.rand() < (0.2 + 0.8 * severity) else 0
            coinfeccao_hiv = 1 if np.random.rand() < (0.1 + 0.9 * hiv_latent) else 0
            
            # 3. Outcome Model
            # Probability of death increases with severity, age, and HIV
            # Base risk is low, but high in severe cases
            death_prob = (severity * 0.6) + (0.1 if coinfeccao_hiv == 1 else 0) + (0.1 if idade > 60 else 0)
            death_prob = np.clip(death_prob, 0.05, 0.95)
            outcome = 1 if np.random.rand() < death_prob else 0
            
            # 4. Recording Model (Missingness)
            # Fields are often missing in rural/remote areas (North/Northeast)
            # Severity doesn't usually affect missingness, but 'region' and 'type of service' (proxied by region) do.
            missing_prob_base = 0.1
            if regiao in [1, 2]: missing_prob_base = 0.25
            
            def get_val(val, prob):
                return val if np.random.rand() > prob else ""

            # Grouped missingness: if 'febre' is missing, 'fraqueza' and 'edema' are likely missing too
            # (Simulating a partially filled clinical form)
            f_val = get_val(febre, missing_prob_base)
            if f_val == "":
                fraqueza = ""
                edema = ""
            else:
                fraqueza = get_val(fraqueza, missing_prob_base)
                edema = get_val(edema, missing_prob_base)

            # Other fields
            emagrecimento = get_val(emagrecimento, missing_prob_base)
            tosse_diarreia = get_val(tosse_diarreia, missing_prob_base)
            palidez = get_val(palidez, missing_prob_base)
            esplenomegalia = get_val(esplenomegalia, missing_prob_base)
            quadro_infeccioso = get_val(quadro_infeccioso, missing_prob_base)
            hemorragia = get_val(hemorragia, missing_prob_base)
            hepatomegalia = get_val(hepatomegalia, missing_prob_base)
            ictericia = get_val(ictericia, missing_prob_base)
            coinfeccao_hiv = get_val(coinfeccao_hiv, 0.15) # HIV usually more consistently recorded

            writer.writerow([
                idade, sexo_masc, raca, regiao, f_val, fraqueza, edema, 
                emagrecimento, tosse_diarreia, palidez, esplenomegalia, 
                quadro_infeccioso, hemorragia, hepatomegalia, ictericia, 
                coinfeccao_hiv, outcome
            ])

if __name__ == "__main__":
    simulate()