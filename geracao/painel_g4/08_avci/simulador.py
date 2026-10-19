import sys
import csv
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20240611)
    rmiss = np.random.default_rng(97531)

    # ---------------- demographics ----------------
    young = rng.random(n) < 0.15
    age = np.where(young, rng.normal(50, 11, n), rng.normal(73, 11, n))
    age = np.round(np.clip(age, 18, 99)).astype(int)
    a = (age - 70) / 10.0
    male = (rng.random(n) < np.where(age < 65, 0.58, 0.47)).astype(int)

    # ---------------- latent case mix ----------------
    # 0 large anterior (LVO, thrombectomy/tPA), 1 posterior/basilar, 2 minor/small vessel (post-tPA monitoring),
    # 3 medically complex (in-hospital/perioperative/endocarditis), 4 cryptogenic/other moderate
    subtype = rng.choice(5, size=n, p=[0.36, 0.14, 0.24, 0.14, 0.12])
    sev_mean = np.array([0.6, 0.5, -0.8, 0.2, 0.0])[subtype]
    sev = sev_mean + 0.12 * a + rng.normal(0, 0.8, n)
    st3 = (subtype == 3).astype(float)
    st1 = (subtype == 1).astype(float)
    embolic = np.isin(subtype, [0, 4]).astype(float)

    af = rng.random(n) < sigmoid(-1.3 + 0.45 * a + 0.8 * embolic)
    diab = rng.random(n) < 0.33
    ckd = rng.random(n) < sigmoid(-2.0 + 0.4 * a + 0.6 * diab)
    esrd = ckd & (rng.random(n) < 0.12)
    hf = rng.random(n) < sigmoid(-2.2 + 0.3 * a + 1.0 * af)
    liver = rng.random(n) < 0.04
    cancer = rng.random(n) < (0.08 + 0.06 * st3)
    anticoag = af & (rng.random(n) < 0.35)

    sysz = (0.25 * sev + 1.1 * st3 + 0.3 * hf + 0.3 * cancer + 0.3 * ckd
            + rng.normal(0, 0.7, n))
    infect = rng.random(n) < sigmoid(-2.3 + 0.7 * sev + 0.6 * sysz)
    shock = rng.random(n) < sigmoid(-4.0 + 0.9 * sysz + 0.8 * infect)
    edema = (subtype == 0) & (sev > 1.0) & (rng.random(n) < 0.5)

    fi = infect.astype(float)
    fs = shock.astype(float)
    fe = edema.astype(float)
    fl = liver.astype(float)
    fc = cancer.astype(float)
    fh = hf.astype(float)
    fd = diab.astype(float)
    fk = ckd.astype(float)

    # ---------------- labs ----------------
    lac = np.exp(np.log(1.4) + 0.15 * sysz + 0.08 * sev + 0.6 * fs + 0.05 * fd + rng.normal(0, 0.35, n))
    lac = np.clip(lac, 0.3, 25)
    lac_ex = np.maximum(lac - 1.5, 0)

    lcr = (np.log(0.85) + 0.2 * male + 0.75 * fk + 1.5 * esrd + 0.12 * sysz + 0.05 * a
           + 0.1 * fh + 0.5 * fs + rng.normal(0, 0.25, n))
    cr = np.clip(np.exp(lcr), 0.2, 15)
    lcr = np.log(cr)
    crx = lcr - np.log(0.9)

    bun = np.exp(np.log(16) + 0.7 * crx + 0.05 * a + 0.12 * fh + 0.08 * sysz + rng.normal(0, 0.25, n))
    bun = np.clip(bun, 2, 200)

    glu = np.exp(np.log(120) + 0.33 * fd + 0.07 * sev + 0.07 * sysz + rng.normal(0, 0.2, n)
                 + fd * rng.normal(0, 0.2, n))
    glu = np.clip(glu, 40, 1200)

    na = 139 - 0.8 * sysz + 2.5 * fe - 0.5 * st3 + rng.normal(0, 3.2, n)
    na = np.clip(na, 112, 165)

    k = 4.0 + 0.35 * crx + 0.15 * fs + rng.normal(0, 0.4, n)
    k = np.clip(k, 2.4, 8.5)

    hco3 = 24.5 - 0.8 * sysz - 1.6 * crx - 0.8 * lac_ex + rng.normal(0, 2.3, n)
    hco3 = np.clip(hco3, 5, 42)

    ag = 12 + 0.9 * lac_ex + 1.6 * crx + 0.3 * sysz + rng.normal(0, 2.0, n)
    ag = np.clip(ag, 3, 45)

    alb = 3.7 - 0.25 * sysz - 0.5 * fl - 0.3 * fc - 0.08 * a + rng.normal(0, 0.4, n)
    alb = np.clip(alb, 1.0, 5.3)

    ca = 8.6 + 0.55 * (alb - 3.7) - 0.1 * sysz - 0.2 * esrd + rng.normal(0, 0.4, n)
    ca = np.clip(ca, 5.0, 13.0)

    wbc = np.exp(np.log(8.5) + 0.1 * sev + 0.35 * fi + 0.1 * sysz + 0.2 * fs + rng.normal(0, 0.28, n))
    wbc = np.clip(wbc, 0.3, 80)

    hct = (39.5 + 3.0 * male - 2.5 * fk - 2.0 * st3 - 1.5 * fc - 0.6 * a - 0.9 * sysz
           + rng.normal(0, 4.2, n))
    hct = np.clip(hct, 15, 60)

    plt = np.exp(np.log(225) - 0.5 * fl - 0.1 * sysz - 0.05 * a - 0.15 * fs + 0.1 * (1 - male)
                 + rng.normal(0, 0.3, n))
    plt = np.clip(plt, 5, 1000)

    last = (np.log(24) + 0.15 * sysz + 1.0 * fl + 1.2 * fs * rng.random(n) + 0.2 * fh
            + rng.normal(0, 0.4, n))
    ast = np.clip(np.exp(last), 5, 10000)
    last = np.log(ast)
    alt = np.exp(np.log(21) + 0.85 * (last - np.log(24)) - 0.03 * a + rng.normal(0, 0.35, n))
    alt = np.clip(alt, 3, 10000)

    bili = np.exp(np.log(0.55) + 0.12 * sysz + 0.9 * fl + 0.2 * fh + 0.15 * male + rng.normal(0, 0.4, n))
    bili = np.clip(bili, 0.1, 40)

    ldh = np.exp(np.log(210) + 0.12 * sysz + 0.35 * (last - np.log(24)) + 0.1 * sev + rng.normal(0, 0.28, n))
    ldh = np.clip(ldh, 80, 8000)

    inr_base = np.exp(np.log(1.08) + 0.04 * sysz + 0.25 * fl + 0.15 * fs + rng.normal(0, 0.07, n))
    inr_ac = np.exp(rng.normal(np.log(1.9), 0.35, n))
    inr = np.where(anticoag, np.maximum(inr_base, inr_ac), inr_base)
    inr = np.clip(inr, 0.8, 12)

    lip = np.exp(np.log(28) + 0.35 * crx + 0.1 * sysz + rng.normal(0, 0.6, n))
    lip = np.clip(lip, 3, 5000)

    # ---------------- outcome ----------------
    lp = (0.45 * a + 1.0 * sev + 0.3 * sysz + 0.45 * fi + 0.6 * fs + 0.9 * fe + 0.4 * fc + 0.25 * fh
          + 0.6 * np.log(glu / 120.0) + 0.35 * np.log(bun / 16.0) + 0.15 * lac_ex
          + 0.25 * np.log(wbc / 8.5) - 0.25 * (alb - 3.7) + 0.06 * np.abs(na - 139)
          - 0.15 * np.log(plt / 225.0) + 0.3 * (inr > 1.7) + 0.2 * (hco3 < 20) + 0.25 * st1)
    target = 0.15
    lo, hi = -15.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sigmoid(mid + lp).mean() > target:
            hi = mid
        else:
            lo = mid
    b0 = 0.5 * (lo + hi)
    p = sigmoid(b0 + lp)
    outcome = (rng.random(n) < p).astype(int)

    # ---------------- test ordering (separate stream) ----------------
    sick = 0.4 * sev + 0.6 * sysz + 0.8 * fi + 1.0 * fs
    cbc_p = rmiss.random(n) < 0.985
    bmp_p = rmiss.random(n) < 0.985
    ag_p = bmp_p & (rmiss.random(n) < 0.995)
    ca_p = bmp_p & (rmiss.random(n) < sigmoid(2.0 + 0.4 * sick))
    inr_p = rmiss.random(n) < sigmoid(1.5 + 0.4 * sick + 1.5 * anticoag + 0.5 * fl)
    lft = rmiss.random(n) < sigmoid(-0.5 + 0.6 * sick + 1.5 * fl + 0.5 * st3)
    ast_p = lft & (rmiss.random(n) < 0.98)
    alt_p = lft & (rmiss.random(n) < 0.99)
    bili_p = lft & (rmiss.random(n) < 0.96)
    alb_p = rmiss.random(n) < np.where(lft, 0.6, 0.07)
    lac_p = rmiss.random(n) < sigmoid(-1.0 + 0.8 * sick + 0.6 * fi + 0.6 * fs)
    ldh_p = rmiss.random(n) < sigmoid(-2.6 + 0.5 * sick + 0.8 * lft + 0.8 * fc)
    lip_p = rmiss.random(n) < sigmoid(-2.8 + 0.4 * sick + 1.2 * lft)

    cols = [
        ('wbc_max', wbc, 1, cbc_p),
        ('hematocrit_min', hct, 1, cbc_p),
        ('platelets_min', plt, 0, cbc_p),
        ('bun_max', bun, 0, bmp_p),
        ('creatinine_max', cr, 1, bmp_p),
        ('glucose_max', glu, 0, bmp_p),
        ('calcium_min', ca, 1, ca_p),
        ('sodium_min', na, 0, bmp_p),
        ('potassium_max', k, 1, bmp_p),
        ('bicarbonate_min', hco3, 0, bmp_p),
        ('aniongap_max', ag, 0, ag_p),
        ('lactate_max', lac, 1, lac_p),
        ('ast_max', ast, 0, ast_p),
        ('alt_max', alt, 0, alt_p),
        ('bilirubin_max', bili, 1, bili_p),
        ('albumin_min', alb, 1, alb_p),
        ('ldh_max', ldh, 0, ldh_p),
        ('inr_max', inr, 1, inr_p),
        ('lipase_max', lip, 0, lip_p),
    ]
    header = ['age', 'male'] + [c[0] for c in cols] + ['outcome']
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for i in range(n):
            row = [str(int(age[i])), str(int(male[i]))]
            for name, arr, d, pres in cols:
                if pres[i]:
                    v = float(arr[i])
                    if d == 0:
                        row.append(str(int(round(v))))
                    else:
                        row.append('%.*f' % (d, v))
                else:
                    row.append('')
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == '__main__':
    main()
