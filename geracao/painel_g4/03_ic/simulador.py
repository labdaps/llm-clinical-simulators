import sys
import csv
import numpy as np


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20240531)   # latent + labs + outcome
    rmiss = np.random.default_rng(987654)   # ordering model (separate stream)

    # ---------------- demographics ----------------
    age = np.clip(np.round(rng.normal(72, 13, n)), 18, 100)
    p_male = np.clip(0.60 - 0.004 * (age - 72), 0.3, 0.75)
    male = (rng.random(n) < p_male).astype(int)

    # ---------------- case mix / phenotype ----------------
    # 0 congestive ADHF, 1 ischemic/ACS-driven, 2 low-output/cardiogenic shock, 3 infection-triggered
    pheno = rng.choice(4, size=n, p=[0.55, 0.18, 0.12, 0.15])
    shock = (pheno == 2).astype(float)
    infection = (pheno == 3).astype(float)
    ischemic = (pheno == 1).astype(float)

    # comorbidities
    ckd = (rng.random(n) < np.clip(0.38 + 0.004 * (age - 72), 0.1, 0.7)).astype(float)
    esrd = ((ckd == 1) & (rng.random(n) < 0.12)).astype(float)
    diabetes = (rng.random(n) < 0.45).astype(float)
    warfarin = (rng.random(n) < 0.22).astype(float)
    liver = (rng.random(n) < 0.05).astype(float)

    # ---------------- latent severity / organ dysfunction ----------------
    S = rng.normal(0, 1, n) + 0.8 * shock + 0.4 * infection + 0.3 * ischemic + 0.01 * (age - 72)
    C = rng.normal(0, 1, n) + 0.3 * S                                  # venous congestion
    H = np.maximum(0, 0.5 * S + 1.2 * shock + rng.normal(0, 0.5, n) - 0.3)  # hypoperfusion
    A = np.maximum(0, 0.4 * S + 0.5 * H + 0.3 * C + rng.normal(0, 0.6, n) - 0.3)  # AKI
    shockliver = ((H > 1.4) & (rng.random(n) < 0.5)).astype(float)

    # ---------------- labs ----------------
    base_cr = np.where(ckd == 1, np.exp(rng.normal(np.log(1.9), 0.4, n)),
                       np.exp(rng.normal(np.log(0.95), 0.25, n)))
    base_cr = base_cr * np.where(male == 1, 1.15, 1.0)
    base_cr = np.where(esrd == 1, np.exp(rng.normal(np.log(5.5), 0.35, n)), base_cr)
    creat = np.clip(base_cr * (1 + 0.5 * A * (1 - esrd)), 0.3, 15)

    bun = np.clip(18 * creat ** 0.75 * np.exp(0.12 * C + 0.12 * S + rng.normal(0, 0.3, n)), 3, 250)

    sodium = np.clip(138 - 1.5 * C - 0.9 * S + rng.normal(0, 3.5, n), 112, 160)
    potassium = np.clip(4.3 + 0.35 * np.log(creat) + 0.15 * H + rng.normal(0, 0.45, n), 2.5, 8.0)
    lactate = np.clip(np.exp(np.log(1.4) + 0.45 * H + 0.1 * S + 0.15 * infection + rng.normal(0, 0.35, n)), 0.4, 25)
    bicarb = np.clip(25 - 1.5 * (lactate - 1.5) - 1.3 * np.log(creat) + 0.8 * (C > 0.5) + rng.normal(0, 3, n), 6, 45)
    aniongap = np.clip(13 + 0.8 * (lactate - 1.5) + 1.6 * np.log(creat) + rng.normal(0, 2.2, n), 4, 40)
    glucose = np.where(diabetes == 1, np.exp(rng.normal(np.log(190), 0.35, n)),
                       np.exp(rng.normal(np.log(135), 0.25, n)))
    glucose = np.clip(glucose * np.exp(0.07 * S + 0.1 * H), 40, 1200)

    wbc = np.clip(np.exp(np.log(8.5) + 0.38 * infection + 0.1 * S + 0.15 * H + rng.normal(0, 0.35, n)), 0.5, 80)
    hct = np.clip(35 - 3.0 * ckd - 0.8 * S - 2.0 * esrd + rng.normal(0, 5.5, n), 15, 60)
    platelets = np.clip(np.exp(np.log(210) - 0.25 * infection - 0.08 * C - 0.1 * H - 0.45 * liver + rng.normal(0, 0.38, n)), 5, 900)

    albumin = np.clip(3.4 - 0.18 * S - 0.25 * infection - 0.5 * liver - 0.1 * C + rng.normal(0, 0.42, n), 1.2, 5.0)
    calcium = np.clip(8.4 + 0.5 * (albumin - 3.3) - 0.15 * H - 0.2 * esrd + rng.normal(0, 0.45, n), 5.5, 12)

    sl_mult = np.where(shockliver == 1, np.exp(rng.normal(np.log(12), 0.7, n)), 1.0)
    ast = np.clip(np.exp(np.log(30) + 0.22 * C + 0.35 * H + 0.5 * liver + rng.normal(0, 0.5, n)) * sl_mult, 6, 15000)
    alt = np.clip(ast * np.exp(np.log(0.85) + rng.normal(0, 0.35, n)), 4, 12000)
    bili = np.clip(np.exp(np.log(0.8) + 0.3 * C + 0.15 * H + 0.9 * liver + rng.normal(0, 0.45, n)), 0.1, 40)
    ldh = np.clip(np.exp(np.log(280) + 0.15 * C + 0.3 * H + 0.2 * infection + rng.normal(0, 0.35, n)) * np.where(shockliver == 1, 3.0, 1.0), 90, 15000)
    inr_nat = np.exp(np.log(1.2) + 0.08 * C + 0.12 * H + 0.4 * liver + rng.normal(0, 0.12, n))
    inr_war = np.exp(rng.normal(np.log(2.3), 0.3, n)) * np.exp(0.08 * C)
    inr = np.clip(np.where(warfarin == 1, inr_war, inr_nat), 0.8, 15)
    lipase = np.clip(np.exp(np.log(30) + 0.3 * np.log(creat) + 0.2 * H + rng.normal(0, 0.7, n)), 3, 5000)

    # ---------------- outcome ----------------
    lp = (0.035 * (age - 72) + 0.45 * S + 0.5 * shock + 0.35 * infection
          + 0.40 * np.log(bun / 25) + 0.45 * np.log(lactate / 1.5)
          - 0.045 * (sodium - 137) + 0.20 * np.log(bili / 0.8)
          - 0.55 * (albumin - 3.3) + 0.35 * np.log(wbc / 9)
          - 0.015 * (hct - 33) + 0.35 * np.log(inr / 1.2) * (1 - warfarin) + 0.1 * np.log(inr / 1.2) * warfarin
          + 0.2 * (potassium - 4.4) + 0.18 * np.log(ast / 30)
          - 0.04 * (bicarb - 24) + 0.02 * (aniongap - 13)
          - 0.30 * np.log(platelets / 200) + 0.10 * np.log(glucose / 140)
          - 0.10 * (calcium - 8.5) + 0.10 * np.log(ldh / 280)
          + 0.6 * shockliver + 0.4 * liver + 0.05 * male)
    target = 0.13
    lo, hi = -12.0, 6.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.mean(sig(mid + lp)) > target:
            hi = mid
        else:
            lo = mid
    p_death = sig(0.5 * (lo + hi) + lp)
    outcome = (rng.random(n) < p_death).astype(int)

    # ---------------- ordering model (separate stream) ----------------
    sev = S + 0.8 * shock + 0.5 * H
    u = {k: rmiss.random(n) for k in ['chem', 'glu', 'cbc', 'plt', 'ca', 'lac', 'lft', 'ast', 'alt', 'bil',
                                       'bil_alone', 'alb', 'inr', 'ldh', 'lip']}
    m_chem = u['chem'] < 0.985
    m_glu = m_chem | (u['glu'] < 0.3)
    m_cbc = u['cbc'] < 0.975
    m_plt = m_cbc & (u['plt'] < 0.995)
    m_ca = m_chem & (u['ca'] < sig(2.0 + 0.3 * sev + 0.5 * esrd))
    m_lac = u['lac'] < sig(-0.5 + 0.9 * sev + 0.8 * infection + 0.8 * shock)
    m_lft = u['lft'] < sig(-0.4 + 0.6 * sev + 0.4 * C + 0.5 * infection + 1.2 * liver)
    m_ast = m_lft & (u['ast'] < 0.98)
    m_alt = m_lft & (u['alt'] < 0.98)
    m_bil = (m_lft & (u['bil'] < 0.97)) | (u['bil_alone'] < 0.04)
    m_alb = np.where(m_lft, u['alb'] < 0.75, u['alb'] < 0.15)
    m_inr = u['inr'] < sig(0.7 + 0.5 * sev + 1.8 * warfarin + 1.0 * liver + 0.5 * m_lft)
    m_ldh = u['ldh'] < sig(-1.9 + 0.5 * sev + 0.6 * infection + 0.9 * shockliver + 0.4 * m_lft)
    m_lip = u['lip'] < sig(-2.4 + 0.4 * sev + 0.7 * m_lft + 0.3 * infection)

    cols = [
        ('age', age, None, 0), ('male', male, None, 0),
        ('wbc_max', wbc, m_cbc, 1), ('hematocrit_min', hct, m_cbc, 1), ('platelets_min', platelets, m_plt, 0),
        ('bun_max', bun, m_chem, 0), ('creatinine_max', creat, m_chem, 1), ('glucose_max', glucose, m_glu, 0),
        ('calcium_min', calcium, m_ca, 1), ('sodium_min', sodium, m_chem, 0), ('potassium_max', potassium, m_chem, 1),
        ('bicarbonate_min', bicarb, m_chem, 0), ('aniongap_max', aniongap, m_chem, 0), ('lactate_max', lactate, m_lac, 1),
        ('ast_max', ast, m_ast, 0), ('alt_max', alt, m_alt, 0), ('bilirubin_max', bili, m_bil, 1),
        ('albumin_min', albumin, m_alb, 1), ('ldh_max', ldh, m_ldh, 0), ('inr_max', inr, m_inr, 1),
        ('lipase_max', lipase, m_lip, 0), ('outcome', outcome, None, 0),
    ]
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow([c[0] for c in cols])
        for i in range(n):
            row = []
            for name, arr, mask, d in cols:
                if mask is not None and not bool(mask[i]):
                    row.append('')
                elif d == 0:
                    row.append(str(int(round(float(arr[i])))))
                else:
                    row.append(f'{float(arr[i]):.{d}f}')
            w.writerow(row)


if __name__ == '__main__':
    main()
