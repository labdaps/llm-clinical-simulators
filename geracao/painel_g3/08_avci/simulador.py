"""
Simulador knowledge-only: AVC isquemico em UTI (adultos, ainda na UTI 30 h apos a admissao).

Uso:  python simulador.py N saida.csv

Estrutura (modelo gerativo/causal em camadas):
  1. Latentes: subtipo clinico (case mix), gravidade neurologica, carga de doenca sistemica,
     comorbidades, e disfuncoes organicas derivadas (infeccao/sepse, choque, LRA, lesao
     hepatica isquemica, coagulopatia de consumo, transformacao hemorragica, osmoterapia).
  2. Exames condicionais aos latentes (log-normais assimetricas a direita, correlacoes
     fisiologicas, limites plausiveis).
  3. Desfecho (obito intra-hospitalar) como funcao logistica dos latentes e dos exames.
  4. Modelo de solicitacao de exames, em fluxo aleatorio separado: paineis de rotina
     (BMP, hemograma) faltam juntos; coagulograma, hepatograma, lactato, LDH e lipase
     dependem de suspeita clinica, que cresce com a gravidade.

Apenas biblioteca padrao + numpy. Semente fixa, saida deterministica.
"""

import csv
import sys

import numpy as np

SEED_CLINICO = 20261017
SEED_SOLICITACAO = 77001  # fluxo independente para o modelo de solicitacao de exames

COLUNAS = [
    "age", "male", "wbc_max", "hematocrit_min", "platelets_min", "bun_max",
    "creatinine_max", "glucose_max", "calcium_min", "sodium_min", "potassium_max",
    "bicarbonate_min", "aniongap_max", "lactate_max", "ast_max", "alt_max",
    "bilirubin_max", "albumin_min", "ldh_max", "inr_max", "lipase_max", "outcome",
]

# Intercepto do modelo de desfecho, calibrado uma vez para mortalidade intra-hospitalar
# ~16% nesta coorte (AVC isquemico em UTI, sobreviventes da UTI ate 30 h).
B0_DESFECHO = -3.72


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def lognorm(rng, mediana, sdlog, n):
    return mediana * np.exp(rng.normal(0.0, sdlog, n))


def simular(n):
    rng = np.random.default_rng(SEED_CLINICO)
    rng_ord = np.random.default_rng(SEED_SOLICITACAO)

    # ------------------------------------------------------------------
    # 1. LATENTES
    # ------------------------------------------------------------------
    # Subtipos (case mix de UTI neurologica/geral para AVC isquemico que fica > 30 h):
    # 0 = pos-reperfusao (tPA/trombectomia) com permanencia estendida (instabilidade PA,
    #     vigilancia de transformacao hemorragica) - infarto em geral menor
    # 1 = infarto hemisferico extenso / oclusao de grande vaso (risco de edema maligno)
    # 2 = circulacao posterior (basilar, cerebelar) - via aerea, hidrocefalia
    # 3 = AVC em contexto clinico complexo (sepse, endocardite, pos-cirurgia cardiaca,
    #     cancer ativo, AVC intra-hospitalar)
    p_sub = np.array([0.34, 0.30, 0.13, 0.23])
    sub = rng.choice(4, size=n, p=p_sub)
    s0, s1, s2, s3 = (sub == 0), (sub == 1), (sub == 2), (sub == 3)

    idade_media = np.select([s0, s1, s2, s3], [68.0, 72.0, 66.0, 67.0])
    age = np.clip(rng.normal(idade_media, 13.5), 18, 100)
    age = np.round(age).astype(int)
    ag10 = (age - 70) / 10.0
    male = (rng.random(n) < 0.52).astype(int)

    # Comorbidades (dependem da idade e do subtipo)
    diabetes = rng.random(n) < sig(-0.75 + 0.10 * ag10)
    ckd = rng.random(n) < sig(-1.70 + 0.35 * ag10 + 0.5 * diabetes)
    af = rng.random(n) < sig(-1.05 + 0.55 * ag10 + 0.5 * s1 + 0.3 * s3)
    # varfarina: contraindica tPA quando INR alto -> menos no grupo de reperfusao
    warfarin = af & (rng.random(n) < np.where(s0, 0.10, 0.28))
    doac = af & ~warfarin & (rng.random(n) < 0.50)
    chf = rng.random(n) < sig(-1.80 + 0.35 * ag10 + 0.8 * af)
    cancer = rng.random(n) < np.where(s3, 0.18, 0.06)
    liver = rng.random(n) < np.where(s3, 0.07, 0.03)
    alcohol = rng.random(n) < (0.06 + 0.03 * male)

    # Gravidade neurologica (escala tipo NIHSS padronizada)
    sev_media = np.select([s0, s1, s2, s3], [-0.55, 0.85, 0.45, 0.05])
    sev = rng.normal(sev_media, 0.8)

    # Carga de doenca sistemica (inflamacao/infeccao/descompensacao organica)
    sys_media = np.select([s0, s1, s2, s3], [-0.45, -0.15, -0.10, 0.95])
    zsys = rng.normal(sys_media, 0.75) + 0.25 * sev + 0.20 * chf + 0.15 * ckd + 0.2 * cancer

    # Disfuncoes organicas derivadas
    sepsis = rng.random(n) < sig(-2.4 + 1.2 * zsys + 0.45 * sev)          # inclui pneumonia aspirativa
    shock = rng.random(n) < sig(-3.9 + 1.2 * zsys + 1.0 * sepsis + 0.5 * chf)
    aki = rng.random(n) < sig(-2.9 + 0.75 * zsys + 1.0 * ckd + 0.9 * shock + 0.4 * chf
                              + 0.25 * (s0 | s1))                          # contraste
    shock_liver = rng.random(n) < sig(-4.0 + 2.0 * shock + 0.6 * chf + 0.4 * zsys)
    dic = rng.random(n) < sig(-4.6 + 1.4 * sepsis + 1.0 * cancer + 0.8 * shock + 0.6 * liver)
    hem_transf = rng.random(n) < sig(-2.6 + 0.6 * sev + 0.5 * s0 + 0.4 * (warfarin | doac))
    osmo = rng.random(n) < sig(-3.3 + 1.3 * sev + 0.9 * s1 + 0.5 * s2 + 0.7 * hem_transf)
    pancreatitis = rng.random(n) < (0.004 + 0.02 * alcohol)
    rhabdo = rng.random(n) < sig(-3.6 + 0.6 * sev + 0.4 * ag10)            # paciente achado no chao

    # ------------------------------------------------------------------
    # 2. EXAMES (valores "verdadeiros", antes do modelo de solicitacao)
    # ------------------------------------------------------------------
    # Creatinina: basal por sexo/idade, multiplicada por DRC e LRA
    cr_base = np.where(male == 1, 1.00, 0.80) * np.exp(0.05 * ag10)
    cr_mult = np.exp(ckd * rng.normal(0.75, 0.35, n)) * np.exp(aki * np.abs(rng.normal(0.55, 0.3, n)))
    creat = np.clip(lognorm(rng, 1.0, 0.17, n) * cr_base * cr_mult, 0.2, 15.0)

    # BUN: acompanha a creatinina (sub-linear), sobe com catabolismo, ICC e idade
    bun = (15.0 * (creat / 0.95) ** 0.85 * np.exp(0.06 * ag10 + 0.10 * zsys + 0.18 * chf
                                                   + rng.normal(0, 0.24, n)))
    bun = np.clip(bun, 3, 200)

    # Glicose: hiperglicemia de estresse cresce com gravidade; diabetes desloca e alarga
    glu = 125.0 * np.exp(0.42 * diabetes + 0.10 * sev + 0.10 * zsys + 0.12 * sepsis
                         + rng.normal(0, np.where(diabetes, 0.32, 0.20), n))
    glucose = np.clip(glu, 45, 1200)

    # Lactato: hipoperfusao, sepse; convulsao e hiperglicemia contribuem pouco
    lact = 1.35 * np.exp(0.95 * shock + 0.30 * sepsis + 0.08 * zsys + 0.10 * np.log(glucose / 125)
                         + 0.25 * shock_liver + rng.normal(0, 0.33, n))
    lactate = np.clip(lact, 0.3, 25.0)

    # Bicarbonato minimo: acidose lactica e uremica, DRC
    bic = (24.5 - 3.2 * np.log(lactate / 1.35) - 1.4 * aki - 0.9 * ckd - 0.6 * sepsis
           - 0.5 * (creat > 2.5) + rng.normal(0, 2.2, n))
    bicarb = np.clip(bic, 5, 42)

    # Anion gap maximo: acompanha o deficit de bicarbonato, lactato e uremia
    ag = (11.5 + 0.45 * (24.5 - bicarb) + 0.9 * (lactate - 1.35) + 1.2 * np.log(creat / 0.95)
          + rng.normal(0, 1.8, n))
    aniongap = np.clip(ag, 3, 40)

    # Sodio minimo: hiponatremia (SIADH, ICC, diureticos); osmoterapia eleva
    na = (138.8 - 0.9 * zsys - 1.2 * chf - 0.8 * liver - 0.6 * sepsis + 6.5 * osmo
          + rng.normal(0, 2.8, n))
    sodium = np.clip(na, 112, 168)

    # Potassio maximo: LRA, DRC, acidose, rabdomiolise; cauda a direita
    k = (4.05 + 0.30 * aki + 0.30 * ckd + 0.06 * (24.5 - bicarb) + 0.3 * rhabdo
         + rng.normal(0, 0.35, n) + rng.exponential(0.15, n))
    potassium = np.clip(k, 2.5, 8.0)

    # Albumina minima: inflamacao, hepatopatia, cancer, idade; hemodiluicao
    alb = (3.75 - 0.24 * zsys - 0.55 * liver - 0.30 * cancer - 0.08 * ag10 - 0.25 * sepsis
           + rng.normal(0, 0.38, n))
    albumin = np.clip(alb, 1.0, 5.3)

    # Calcio total minimo: segue a albumina (ligado a proteina), sepse e LRA reduzem
    ca = (8.85 + 0.55 * (albumin - 3.75) - 0.25 * sepsis - 0.2 * aki - 0.2 * shock
          + rng.normal(0, 0.38, n))
    calcium = np.clip(ca, 5.0, 12.5)

    # Hemograma
    wbc = 8.8 * np.exp(0.07 * sev + 0.13 * zsys + 0.30 * sepsis + 0.15 * shock + 0.10 * osmo
                       + rng.normal(0, 0.32, n))
    wbc = np.clip(wbc, 0.5, 60)

    hct = (np.where(male == 1, 39.5, 36.0) - 1.6 * zsys - 2.5 * ckd - 2.0 * cancer - 2.0 * liver
           - 0.10 * (age - 70) * 0.3 - 1.2 * sepsis - 1.5 * dic + rng.normal(0, 4.0, n))
    hematocrit = np.clip(hct, 15, 58)

    plt = (215.0 * np.exp(-0.10 * zsys - 0.75 * dic - 0.40 * liver - 0.15 * alcohol
                          - 0.05 * ag10 + rng.normal(0, 0.30, n)))
    platelets = np.clip(plt, 5, 900)

    # Hepatograma: AST/ALT correlacionados; hepatite isquemica eleva muito
    lft_noise = rng.normal(0, 0.40, n)
    ast = 24.0 * np.exp(0.12 * zsys + 2.2 * shock_liver * np.abs(rng.normal(1.0, 0.45, n))
                        + 0.55 * liver + 0.35 * alcohol + 0.9 * rhabdo + 0.1 * sepsis + lft_noise
                        + rng.normal(0, 0.18, n))
    ast = np.clip(ast, 6, 15000)
    alt = 22.0 * np.exp(0.08 * zsys + 1.9 * shock_liver * np.abs(rng.normal(0.9, 0.45, n))
                        + 0.45 * liver - 0.15 * alcohol + 0.3 * rhabdo + 0.95 * lft_noise
                        + rng.normal(0, 0.22, n) - 0.04 * ag10)
    alt = np.clip(alt, 4, 12000)

    bili = 0.6 * np.exp(0.15 * zsys + 1.1 * liver + 0.35 * sepsis + 0.5 * shock_liver
                        + 0.25 * chf + 0.3 * alcohol + rng.normal(0, 0.40, n))
    bilirubin = np.clip(bili, 0.1, 35)

    ldh = 220.0 * np.exp(0.10 * zsys + 0.08 * sev + 0.35 * cancer + 1.1 * shock_liver
                         + 0.25 * dic + 0.5 * rhabdo + 0.35 * lft_noise + rng.normal(0, 0.25, n))
    ldh = np.clip(ldh, 90, 8000)

    inr = 1.08 * np.exp(rng.normal(0, 0.06, n))
    inr = inr * np.where(warfarin, np.exp(rng.normal(0.62, 0.30, n)), 1.0)
    inr = inr * np.where(doac, np.exp(np.abs(rng.normal(0.05, 0.06, n))), 1.0)
    inr = inr * np.exp(0.35 * liver + 0.25 * dic + 0.05 * sepsis + 0.3 * shock_liver)
    inr = np.clip(inr, 0.8, 12.0)

    lip = 32.0 * np.exp(0.35 * aki + 0.3 * ckd + 0.12 * zsys + 2.4 * pancreatitis
                        + rng.normal(0, 0.55, n))
    lipase = np.clip(lip, 3, 6000)

    # ------------------------------------------------------------------
    # 3. DESFECHO: obito intra-hospitalar
    # ------------------------------------------------------------------
    sub_ef = np.select([s0, s1, s2, s3], [-0.35, 0.35, 0.30, 0.20])
    na_dev = np.abs(sodium - 139.0)
    logit = (B0_DESFECHO
             + 0.40 * ag10                       # idade (por decada)
             + 0.95 * sev                        # gravidade neurologica (domina)
             + sub_ef
             + 0.30 * zsys
             + 0.35 * sepsis + 0.75 * shock + 0.25 * aki
             + 0.75 * hem_transf + 0.35 * osmo   # edema maligno / herniacao
             + 0.55 * cancer + 0.35 * chf + 0.4 * liver
             # termos laboratoriais
             + 0.30 * np.log(glucose / 125.0)
             + 0.20 * np.log(wbc / 8.8)
             + 0.35 * np.log(bun / 15.0)
             + 0.15 * np.log(creat / 1.0)
             + 0.35 * np.log(lactate / 1.35)
             - 0.05 * (bicarb - 24.5)
             - 0.25 * (albumin - 3.75)
             + 0.35 * np.log(inr / 1.08)
             + 0.06 * np.maximum(na_dev - 4.0, 0.0)
             - 0.20 * np.log(platelets / 215.0)
             + 0.12 * np.log(bilirubin / 0.6)
             + 0.10 * np.log(ldh / 220.0)
             + 0.12 * np.maximum(potassium - 5.0, 0.0)
             - 0.08 * (hematocrit - 37.0) / 4.0)
    p_obito = sig(logit)
    outcome = (rng.random(n) < p_obito).astype(int)

    # ------------------------------------------------------------------
    # 4. MODELO DE SOLICITACAO DE EXAMES (fluxo aleatorio separado)
    # ------------------------------------------------------------------
    # Suspeita/acuidade percebida pela equipe (latentes apenas)
    acu = 0.5 * sev + 0.7 * zsys + 0.8 * sepsis + 1.2 * shock + 0.4 * aki
    u = rng_ord.random

    # Algum laboratorio no intervalo (raro: todos colhidos no PS antes da UTI e nada repetido)
    any_lab = u(n) < sig(4.0 + 0.8 * acu)
    # Painel bioquimico basico (BMP: Na, K, HCO3, BUN, Cr, glicose, AG calculado)
    bmp = any_lab & (u(n) < sig(4.2 + 0.6 * acu))
    # Hemograma (independente do BMP, mas ambos condicionados a "houve coleta")
    cbc = any_lab & (u(n) < sig(3.4 + 0.6 * acu))
    # Calcio: na maioria dos paineis, as vezes ausente do BMP
    ca_m = bmp & (u(n) < sig(2.0 + 0.4 * acu))
    # Coagulograma (INR): protocolo de AVC, varfarina, trombectomia, sangramento
    coag = u(n) < sig(0.9 + 0.45 * acu + 1.5 * warfarin + 0.5 * doac + 0.7 * s0
                      + 0.8 * hem_transf + 0.8 * liver + 0.6 * dic)
    # Hepatograma: CMP/hepatograma por suspeita (sepse, choque, hepatopatia, alcool)
    lft = u(n) < sig(-0.75 + 0.55 * acu + 1.0 * liver + 0.7 * alcohol + 0.4 * cancer + 0.5 * s3)
    # Lactato: quase so na suspeita de sepse/hipoperfusao
    lac_m = u(n) < sig(-1.6 + 0.65 * acu + 1.2 * sepsis + 1.6 * shock)
    # LDH: raro, ligado a cancer/hemolise/plaquetopenia e frequentemente junto do hepatograma
    ldh_m = u(n) < sig(-3.4 + 0.35 * acu + 1.0 * cancer + 0.8 * dic + 1.3 * lft)
    # Lipase: suspeita abdominal, alcool; costuma acompanhar o hepatograma
    lip_m = u(n) < sig(-3.5 + 0.30 * acu + 1.0 * alcohol + 1.4 * lft + 2.0 * pancreatitis)

    # Faltas individuais dentro de paineis (amostra hemolisada, cancelamentos)
    k_m = bmp & (u(n) > 0.012)
    na_m = bmp & (u(n) > 0.003)
    hco3_m = bmp & (u(n) > 0.004)
    ag_m = na_m & hco3_m & (u(n) > 0.008)    # AG exige Na, Cl, HCO3
    glu_m = (bmp & (u(n) > 0.004)) | (~bmp & any_lab & (u(n) < 0.15))
    bun_m = bmp & (u(n) > 0.003)
    cr_m = bmp & (u(n) > 0.002)
    wbc_m = cbc & (u(n) > 0.004)
    hct_m = cbc & (u(n) > 0.002)
    plt_m = cbc & (u(n) > 0.008)
    ast_m = lft & (u(n) > 0.02)
    alt_m = lft & (u(n) > 0.015)
    bili_m = lft & (u(n) > 0.03)
    alb_m = (lft & (u(n) < 0.82)) | (~lft & (u(n) < sig(-2.8 + 0.4 * acu)))

    medido = {
        "wbc_max": wbc_m, "hematocrit_min": hct_m, "platelets_min": plt_m,
        "bun_max": bun_m, "creatinine_max": cr_m, "glucose_max": glu_m,
        "calcium_min": ca_m, "sodium_min": na_m, "potassium_max": k_m,
        "bicarbonate_min": hco3_m, "aniongap_max": ag_m, "lactate_max": lac_m,
        "ast_max": ast_m, "alt_max": alt_m, "bilirubin_max": bili_m,
        "albumin_min": alb_m, "ldh_max": ldh_m, "inr_max": coag, "lipase_max": lip_m,
    }
    valores = {
        "wbc_max": (wbc, 1), "hematocrit_min": (hematocrit, 1), "platelets_min": (platelets, 0),
        "bun_max": (bun, 0), "creatinine_max": (creat, 1), "glucose_max": (glucose, 0),
        "calcium_min": (calcium, 1), "sodium_min": (sodium, 0), "potassium_max": (potassium, 1),
        "bicarbonate_min": (bicarb, 0), "aniongap_max": (aniongap, 0), "lactate_max": (lactate, 1),
        "ast_max": (ast, 0), "alt_max": (alt, 0), "bilirubin_max": (bilirubin, 1),
        "albumin_min": (albumin, 1), "ldh_max": (ldh, 0), "inr_max": (inr, 1),
        "lipase_max": (lipase, 0),
    }
    return age, male, outcome, valores, medido


def formatar(v, casas):
    if casas == 0:
        return str(int(round(float(v))))
    return f"{float(v):.{casas}f}"


def main():
    if len(sys.argv) != 3:
        print("uso: python simulador.py N saida.csv")
        sys.exit(1)
    n = int(sys.argv[1])
    saida = sys.argv[2]
    age, male, outcome, valores, medido = simular(n)
    with open(saida, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUNAS)
        for i in range(n):
            linha = [str(int(age[i])), str(int(male[i]))]
            for c in COLUNAS[2:-1]:
                arr, casas = valores[c]
                linha.append(formatar(arr[i], casas) if medido[c][i] else "")
            linha.append(str(int(outcome[i])))
            w.writerow(linha)


if __name__ == "__main__":
    main()
