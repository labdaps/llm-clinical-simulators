import sys
import csv
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20240517)
    rmiss = np.random.default_rng(97531)

    # ---------------- latent structure ----------------
    age = np.clip(rng.normal(71.0, 13.5, n), 18, 100)
    male = (rng.random(n) < 0.54).astype(int)
    # subtypes: 0 congestive ADHF, 1 cardiogenic shock, 2 HF + infection/sepsis, 3 arrhythmia/ischemic trigger
    sub = rng.choice(4, size=n, p=[0.55, 0.12, 0.15, 0.18])
    cong = (sub == 0).astype(float)
    shock = (sub == 1).astype(float)
    infx = (sub == 2).astype(float)
    isch = (sub == 3).astype(float)

    ckd = (rng.random(n) < sigmoid(-0.7 + 0.03 * (age - 70))).astype(float)
    diab = (rng.random(n) < 0.45).astype(float)
    anticoag = (rng.random(n) < 0.30).astype(float)
    cirr = (rng.random(n) < 0.05).astype(float)

    S = rng.normal(0, 1, n) + 1.5 * shock + 0.8 * infx + 0.2 * isch + 0.01 * (age - 70)
    H = 1.2 * shock + 0.4 * infx + 0.45 * S + rng.normal(0, 0.5, n)   # hypoperfusion
    C = rng.normal(0, 1, n) + 0.5 * cong + 0.3 * S                     # venous congestion
    R = 0.9 * ckd + 0.35 * H + 0.25 * C + rng.normal(0, 0.5, n)         # renal dysfunction
    I = 1.2 * infx + 0.3 * S + rng.normal(0, 0.6, n)                    # inflammation
    ischhep = (rng.random(n) < sigmoid(-3.2 + 1.5 * H)).astype(float)   # shock liver

    # ---------------- labs ----------------
    wbc = np.clip(np.exp(np.log(8.5) + 0.25 * I + 0.08 * H + rng.normal(0, 0.3, n)), 0.5, 60)
    hct = np.clip(34.0 - 2.5 * ckd - 0.5 * S - 1.0 * cirr + rng.normal(0, 5.5, n), 15, 58)
    plt = np.clip(np.exp(np.log(210) - 0.15 * I - 0.12 * S - 0.4 * cirr + rng.normal(0, 0.38, n)), 5, 900)
    er = rng.normal(0, 0.2, n)
    bun = np.clip(np.exp(np.log(30) + 0.45 * R + 0.1 * S + er + rng.normal(0, 0.25, n)), 4, 250)
    creat = np.clip(np.exp(np.log(1.25) + 0.5 * R + 0.15 * male + er + rng.normal(0, 0.25, n)), 0.3, 15)
    glu = np.clip(np.exp(np.log(135) + 0.3 * diab + 0.08 * S + 0.08 * H + rng.normal(0, 0.28, n)), 40, 1200)
    na = np.clip(137.5 - 1.6 * C - 0.8 * S + rng.normal(0, 3.5, n), 110, 160)
    k = np.clip(4.3 + 0.35 * R + 0.1 * H + rng.normal(0, 0.5, n), 2.5, 8.0)
    lac = np.clip(np.exp(np.log(1.5) + 0.45 * H + 0.2 * ischhep + rng.normal(0, 0.35, n)), 0.3, 25)
    bic = np.clip(25.5 - 1.3 * (lac - 1.5) - 1.2 * R + rng.normal(0, 3.0, n), 5, 45)
    ag = np.clip(12.0 + 0.9 * (lac - 1.5) + 1.0 * R + rng.normal(0, 2.5, n), 3, 40)
    alb = np.clip(3.4 - 0.2 * S - 0.25 * I - 0.4 * cirr + rng.normal(0, 0.45, n), 1.2, 5.2)
    ca = np.clip(8.6 + 0.6 * (alb - 3.4) - 0.1 * R + rng.normal(0, 0.45, n), 5.5, 12.0)
    ast = np.exp(np.log(30) + 0.15 * C + 0.3 * H + 0.4 * cirr + rng.normal(0, 0.5, n))
    ast = ast * np.where(ischhep > 0, np.exp(rng.normal(2.3, 0.7, n)), 1.0)
    ast = np.clip(ast, 5, 15000)
    alt = np.clip(ast * np.exp(rng.normal(-0.15, 0.35, n) - 0.2 * ischhep), 3, 12000)
    bili = np.clip(np.exp(np.log(0.9) + 0.3 * C + 0.2 * H + 0.7 * cirr + rng.normal(0, 0.45, n)), 0.1, 40)
    ldh = np.clip(np.exp(np.log(260) + 0.25 * H + 0.15 * S + 0.7 * ischhep + rng.normal(0, 0.3, n)), 80, 15000)
    inr = np.exp(np.log(1.15) + 0.08 * np.maximum(H, 0) + 0.3 * ischhep + 0.3 * cirr + 0.05 * C + rng.normal(0, 0.1, n))
    inr = np.clip(inr + anticoag * rng.gamma(2.0, 0.6, n), 0.8, 15)
    lip = np.clip(np.exp(np.log(30) + 0.25 * R + 0.2 * H + rng.normal(0, 0.6, n)), 3, 5000)

    # ---------------- outcome ----------------
    lp = (0.03 * (age - 71) + 0.4 * S + 0.4 * shock + 0.25 * infx
          + 0.5 * np.log(lac / 1.5) + 0.45 * np.log(bun / 30) + 0.2 * np.log(creat / 1.25)
          + 0.06 * np.maximum(0, 135 - na) + 0.04 * np.maximum(0, 22 - bic) + 0.03 * (ag - 12)
          + 0.4 * np.log(bili / 0.9) + 0.5 * np.log(inr / 1.15) * (1 - 0.6 * anticoag)
          - 0.6 * (alb - 3.4) + 0.25 * np.log(wbc / 8.5) - 0.3 * np.log(plt / 210)
          - 0.02 * (hct - 34) + 0.25 * np.maximum(0, k - 5.0) + 0.15 * np.log(glu / 135)
          - 0.2 * (ca - 8.6) + 0.12 * np.log(ast / 30) + 0.05 * np.log(alt / 25)
          + 0.2 * np.log(ldh / 260) + 0.08 * np.log(lip / 30))
    target = 0.15
    lo, hi = -15.0, 15.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if np.mean(sigmoid(mid + lp)) > target:
            hi = mid
        else:
            lo = mid
    p = sigmoid(0.5 * (lo + hi) + lp)
    outcome = (rng.random(n) < p).astype(int)

    # ---------------- test ordering (separate stream) ----------------
    u = lambda: rmiss.random(n)
    bmp = u() < 0.985
    agm = bmp & (u() < 0.98)
    cam = bmp & (u() < 0.93)
    cbc = u() < 0.975
    pltm = cbc & (u() < 0.99)
    lacm = u() < sigmoid(-0.5 + 0.8 * S + 1.0 * shock + 0.9 * infx)
    lft = u() < sigmoid(0.1 + 0.5 * S + 0.8 * shock + 0.3 * C + 0.5 * cirr)
    bilim = lft & (u() < 0.97)
    altm = lft & (u() < 0.99)
    albm = u() < np.where(lft, 0.75, 0.10)
    ldhm = u() < sigmoid(-1.5 + 0.5 * S + 0.6 * shock + 0.5 * lft)
    inrm = u() < sigmoid(0.9 + 1.5 * anticoag + 0.4 * S + 0.6 * shock + 0.5 * cirr)
    lipm = u() < np.clip(np.where(lft, 0.22, 0.05) + 0.03 * np.maximum(S, 0), 0, 0.6)

    def m(x, mask):
        y = x.astype(float).copy()
        y[~mask] = np.nan
        return y

    cols = [
        ('wbc_max', m(wbc, cbc), 1), ('hematocrit_min', m(hct, cbc), 1), ('platelets_min', m(plt, pltm), 0),
        ('bun_max', m(bun, bmp), 0), ('creatinine_max', m(creat, bmp), 1), ('glucose_max', m(glu, bmp), 0),
        ('calcium_min', m(ca, cam), 1), ('sodium_min', m(na, bmp), 0), ('potassium_max', m(k, bmp), 1),
        ('bicarbonate_min', m(bic, bmp), 0), ('aniongap_max', m(ag, agm), 0), ('lactate_max', m(lac, lacm), 1),
        ('ast_max', m(ast, lft), 0), ('alt_max', m(alt, altm), 0), ('bilirubin_max', m(bili, bilim), 1),
        ('albumin_min', m(alb, albm), 1), ('ldh_max', m(ldh, ldhm), 0), ('inr_max', m(inr, inrm), 1),
        ('lipase_max', m(lip, lipm), 0),
    ]

    def fmt(v, d):
        if np.isnan(v):
            return ''
        if d == 0:
            return str(int(round(v)))
        return '%.*f' % (d, v)

    header = ['age', 'male'] + [c[0] for c in cols] + ['outcome']
    with open(out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for i in range(n):
            row = [str(int(round(age[i]))), str(int(male[i]))]
            for _, arr, d in cols:
                row.append(fmt(arr[i], d))
            row.append(str(int(outcome[i])))
            w.writerow(row)


if __name__ == '__main__':
    main()
