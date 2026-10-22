import numpy as np
import sys
import csv

def simulate():
    if len(sys.argv) < 3:
        print("Usage: python simulador.py <N> <output_file>")
        return
    
    n_rows = int(sys.argv[1])
    output_file = sys.argv[2]
    
    np.random.seed(42)

    # 1. Latent Factors
    # SES: 0=Low, 1=Medium, 2=High
    ses = np.random.choice([0, 1, 2], n_rows, p=[0.6, 0.3, 0.1])
    # Obstetric Risk (OR): 0=Low, 1=Moderate, 2=High
    or_risk = np.random.choice([0, 1, 2], n_rows, p=[0.7, 0.2, 0.1])
    # Biological Vulnerability (BV): 0=Low, 1=High
    bv_risk = np.random.choice([0, 1], n_rows, p=[0.85, 0.15])

    # 2. Recorded Variables
    # idade_mae
    idade_mae = np.random.normal(28, 5, n_rows).astype(int)
    idade_mae = np.clip(idade_mae, 15, 50)
    idade_mae[ses == 0] += 2

    # estado_civil (1:single, 2:married, 3:widowed, 4:separated, 5:consensual)
    estado_civil = np.random.choice([1, 2, 3, 4, 5], n_rows, p=[0.3, 0.4, 0.05, 0.1, 0.15])
    
    # escolaridade (0:none, 1:primary 1-5, 2:primary 6-9, 3:secondary, 4:inc_high, 5:comp_high)
    escolaridade = np.zeros(n_rows, dtype=int)
    for i in range(n_rows):
        if ses[i] == 0:
            escolaridade[i] = np.random.choice([0, 1, 2], p=[0.6, 0.3, 0.1])
        elif ses[i] == 1:
            escolaridade[i] = np.random.choice([2, 3, 4], p=[0.3, 0.4, 0.3])
        else:
            escolaridade[i] = np.random.choice([4, 5], p=[0.4, 0.6])

    # raca (1:white, 2:black, 3:east_asian, 4:brown, 5:indigenous)
    raca = np.random.choice([1, 2, 3, 4, 5], n_rows, p=[0.4, 0.3, 0.01, 0.25, 0.04])

    # Obstetric History
    qtdgestant = np.random.poisson(2, n_rows).astype(int)
    qtdgestant = np.clip(qtdgestant, 1, 10)
    
    qtdfilvivo = np.random.poisson(1.5, n_rows).astype(int)
    qtdfilvivo = np.minimum(qtdfilvivo, qtdgestant)
    
    qtdfilmort = np.random.poisson(0.5, n_rows).astype(int)
    qtdfilmort = np.minimum(qtdfilmort, qtdgestant - qtdfilvivo)
    
    qtdpartnor = np.random.poisson(1.5, n_rows).astype(int)
    qtdpartces = np.random.poisson(0.5, n_rows).astype(int)
    
    # gravidez_multipla (1=twins+, 0=singleton)
    gravidez_multipla = np.random.choice([0, 1], n_rows, p=[0.95, 0.05])
    
    # Antenatal Care
    consultas_prenatal = np.random.poisson(6, n_rows).astype(int)
    consultas_prenatal[ses == 0] -= 2
    consultas_prenatal = np.clip(consultas_prenatal, 0, 20)
    
    mes_inicio_prenatal = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9], n_rows, p=[0.1, 0.1, 0.2, 0.2, 0.2, 0.1, 0.05, 0.03, 0.02])
    
    # 3. Outcome Logic
    prob_lbw = np.full(n_rows, 0.05)
    
    prob_lbw += (gravidez_multipla * 0.3)
    prob_lbw += (bv_risk * 0.15)
    prob_lbw += (or_risk * 0.1)
    
    # Vectorized SES and Education impacts
    prob_lbw[ses == 0] += 0.15
    prob_lbw[escolaridade < 2] += 0.05
    
    # Antenatal care protection
    prob_lbw[consultas_prenatal > 6] -= 0.05
    prob_lbw[mes_inicio_prenatal > 4] += 0.05
    
    # Age impact
    prob_lbw[idade_mae < 18] += 0.1
    prob_lbw[idade_mae > 35] += 0.1
    
    prob_lbw = np.clip(prob_lbw, 0.01, 0.8)
    outcome = (np.random.rand(n_rows) < prob_lbw).astype(int)

    # 4. Recording Model
    missing_r = np.random.rand(n_rows)
    
    # Probabilities of being empty
    p_missing_civil = 0.05 + (0.2 * (ses == 0))
    p_missing_escol = 0.05 + (0.1 * (ses == 0))
    p_missing_raca = 0.05
    p_missing_hist = 0.1
    p_missing_prenat = 0.05
    
    # Apply missingness
    estado_civil[missing_r < p_missing_civil] = ""
    escolaridade[escolaridade.astype(float) != escolararidade[missing_r < p_missing_escol]] = ""
    # Correction for array assignment with mixed types: use a temporary object array
    
    # Re-doing missingness with object array to handle strings and ints correctly
    data_array = np.empty((n_rows, 13), dtype=object)
    data_array[:, 0] = idade_mae
    data_array[:, 1] = estado_civil
    data_array[:, 2] = escolaridade
    data_array[:, 3] = raca
    data_array[:, 4] = qtdfilvivo
    data_array[:, 5] = qtdfilmort
    data_array[:, 6] = qtdgestant
    data_array[:, 7] = qtdpartnor
    data_array[:, 8] = qtdpartces
    data_array[:, 9] = gravidez_multipla
    data_array[:, 10] = consultas_prenatal
    data_array[:, 11] = mes_inicio_prenatal
    data_array[:, 12] = outcome

    # Apply missingness to the object array
    data_array[missing_r < p_missing_civil, 1] = ""
    data_array[missing_r < p_missing_escol, 2] = ""
    data_array[missing_r < p_missing_raca, 3] = ""
    
    hist_mask = missing_r < p_missing_hist
    data_array[hist_mask, 4:9] = ""
    
    prenat_mask = missing_r < p_missing_prenat
    data_array[prenat_mask, 10:12] = ""

    # Write to CSV
    headers = ["idade_mae", "estado_civil", "escolaridade", "raca", "qtdfilvivo", 
                 "qtdfilmort", "qtdgestant", "qtdpartnor", "qtdpartces", 
                 "gravidez_multipla", "consultas_prenatal", "mes_inicio_prenatal", "outcome"]
    
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(data_array)

if __name__ == "__main__":
    simulate()