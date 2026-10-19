import sys
import csv
import math
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    out = sys.argv[2] if len(sys.argv) > 2 else 'saida.csv'
    rng = np.random.default_rng(20240611)   # clinical / physiological stream
    rngm = np.random.default_rng(97531)     # test-ordering stream (separate)

    # ---------------- latent case mix ----------------
    age = np.clip(rng.normal(67.0, 14.5, n), 18, 100)
    age = np.round(age)
    male = (rng.random(n) < 0.52).astype(int)
    a = (age - 65.0) / 10.0

    # subtypes: 0 hypertensive deep, 1 lobar/amyloid, 2 anticoagulant-associated, 3 other (coagulopathy, tumour, AVM, liver)
    w = np.stack([0.50 * np.ones(n),
                  0.18 * np.exp(0.35 * a),
                  0.14 * np.exp(0.30 * a),
                  0.12 * np.exp(-0.40 * a)], axis=1)
    w = w / w.sum(axis=1, keepdims=True)
    cum = np.cumsum(w, axis=1)
    u = rng.random(n)[:, None]
    sub = np.minimum((u > cum).sum(axis=1), 3)
    is_ac = (sub == 2).astype(float)
    is_lob = (sub == 1).astype(float)
    is_oth = (sub == 3).astype(float)
    warfarin = ((sub == 2) & (rng.random(n) < 0.45)).astype(float)
    doac = is_ac - warfarin

    # comorbidities
    ckd = (rng.random(n) < sigmoid(-2.0 + 0.35 * a + 0.4 * is_ac)).astype(float)
    dm = (rng.random(n) < 0.27).astype(float)
    liver = (rng.random(n) < 0.03 + 0.12 * is_oth).astype(float)
    alcohol = (rng.random(n) < 0.06 + 0.05 * male).astype(float)
    frail = rng.normal(0, 1, n) + 0.3 * a
    heme = ((sub == 3) & (rng.random(n) < 0.20)).astype(float)  # haematological malignancy/coagulopathy

    # severity (hematoma volume, IVH, GCS, midline shift) as one latent
    S = rng.normal(0, 1, n) + 0.35 * is_ac - 0.10 * is_lob + 0.10 * is_oth
    # early infection / aspiration
    inf = (rng.random(n) < sigmoid(-2.2 + 0.6 * S + 0.15 * a)).astype(float)

    # ---------------- labs ----------------
    wbc = np.exp(np.log(9.0) + 0.15 * S + 0.25 * inf + 0.04 * male + rng.normal(0, 0.28, n))
    wbc = np.clip(wbc, 1.0, 60.0)

    hct = 39.5 - 3.5 * (1 - male) - 0.6 * np.clip(a, -2, 3) - 3.0 * ckd - 3.0 * liver - 2.0 * heme - 0.4 * S + rng.normal(0, 4.0, n)
    hct = np.clip(hct, 15.0, 58.0)

    plt = np.exp(np.log(215.0) + 0.08 * (1 - male) - 0.05 * a - 0.8 * liver - 0.25 * alcohol - 1.2 * heme + rng.normal(0, 0.32, n))
    plt = np.clip(plt, 5.0, 900.0)

    cbase = np.where(male == 1, 0.95, 0.75)
    ckdf = np.where(ckd > 0, rng.lognormal(np.log(2.2), 0.45, n), 1.0)
    cr = cbase * ckdf * np.exp(0.04 * a + 0.05 * S + 0.10 * inf + rng.normal(0, 0.18, n))
    cr = np.clip(cr, 0.2, 15.0)

    bun = np.exp(np.log(15.0) + 0.75 * np.log(cr / cbase) + 0.06 * a + 0.10 * inf + rng.normal(0, 0.28, n))
    bun = np.clip(bun, 2.0, 200.0)

    glucose = np.exp(np.log(128.0) + 0.35 * dm + 0.08 * S + 0.05 * inf + rng.normal(0, 0.22, n))
    glucose = np.clip(glucose, 50.0, 900.0)

    alb = 3.85 - 0.12 * a - 0.8 * liver - 0.10 * S - 0.2 * inf - 0.2 * ckd - 0.15 * alcohol + rng.normal(0, 0.40, n)
    alb = np.clip(alb, 1.2, 5.2)

    ca = 8.9 + 0.7 * (alb - 3.85) - 0.10 * ckd + rng.normal(0, 0.40, n)
    ca = np.clip(ca, 5.5, 11.5)

    na = 138.5 - 1.5 * alcohol - 2.0 * liver + 0.3 * S + rng.normal(0, 3.2, n)
    na = np.clip(na, 115.0, 160.0)

    k = 4.1 + 0.35 * ckd + 0.15 * np.log(cr / cbase) + rng.normal(0, 0.40, n)
    k = np.clip(k, 2.5, 7.5)

    lact = np.exp(np.log(1.6) + 0.18 * S + 0.20 * alcohol + 0.30 * liver + 0.15 * inf + rng.normal(0, 0.38, n))
    lact = np.clip(lact, 0.4, 20.0)

    bic = 24.0 - 1.2 * (lact - 1.6) - 2.0 * ckd + rng.normal(0, 2.4, n)
    bic = np.clip(bic, 8.0, 40.0)

    ag = 12.5 + 0.7 * (lact - 1.6) + 1.5 * ckd + 0.6 * (alb - 3.85) + rng.normal(0, 2.0, n)
    ag = np.clip(ag, 3.0, 35.0)

    hep = rng.normal(0, 0.40, n)
    ast = np.exp(np.log(24.0) + hep + 0.9 * liver + 0.35 * alcohol + 0.10 * S + rng.normal(0, 0.30, n))
    ast = np.clip(ast, 5.0, 8000.0)
    alt = np.exp(np.log(21.0) + 0.85 * hep + 0.7 * liver + 0.15 * alcohol - 0.05 * a + rng.normal(0, 0.35, n))
    alt = np.clip(alt, 3.0, 8000.0)
    bili = np.exp(np.log(0.6) + 1.0 * liver + 0.15 * alcohol + rng.normal(0, 0.40, n))
    bili = np.clip(bili, 0.1, 30.0)
    ldh = np.exp(np.log(230.0) + 0.12 * S + 0.30 * liver + 0.25 * heme + 0.2 * is_oth + rng.normal(0, 0.28, n))
    ldh = np.clip(ldh, 80.0, 5000.0)

    inr = np.exp(np.log(1.05) + 0.35 * liver + 0.4 * heme + rng.normal(0, 0.06, n))
    inr = np.where(warfarin > 0, rng.lognormal(np.log(2.4), 0.35, n), inr)
    inr = np.where(doac > 0, inr * np.exp(rng.normal(0.12, 0.08, n)), inr)
    inr = np.clip(inr, 0.8, 12.0)

    lip = np.exp(np.log(30.0) + 0.30 * ckd + 0.40 * alcohol + rng.normal(0, 0.55, n))
    lip = np.clip(lip, 3.0, 3000.0)

    # ---------------- outcome ----------------
    logit = (-1.90 + 1.35 * S + 0.38 * a + 0.40 * is_ac + 0.30 * is_oth + 0.12 * frail
             + 0.35 * np.log(glucose / 140.0) + 0.25 * np.log(wbc / 9.0) + 0.30 * np.log(lact / 1.6)
             + 0.25 * np.log(cr / 0.9) + 0.40 * inf + 0.50 * liver + 0.30 * np.log(inr / 1.05)
             - 0.20 * (alb - 3.85) - 0.20 * np.log(plt / 215.0) + 0.02 * (ag - 12.5))
    outcome = (rng.random(n) < sigmoid(logit)).astype(int)

    # ---------------- test-ordering model (separate stream) ----------------
    cbc_m = rngm.random(n) < 0.993
    plt_m = cbc_m & (rngm.random(n) < 0.998)
    bmp_m = rngm.random(n) < 0.992
    ca_m = bmp_m & (rngm.random(n) < 0.93)
    inr_m = rngm.random(n) < np.clip(0.90 + 0.09 * is_ac + 0.05 * liver, 0, 0.995)
    lact_m = rngm.random(n) < sigmoid(-0.6 + 0.5 * S + 0.8 * inf + 0.4 * liver + 0.3 * alcohol)
    lft_p = sigmoid(-0.1 + 0.3 * S + 1.5 * liver + 0.6 * alcohol + 0.3 * inf + 0.1 * a)
    lft_m = rngm.random(n) < lft_p
    ast_m = lft_m & (rngm.random(n) < 0.97)
    alt_m = lft_m & (rngm.random(n) < 0.97)
    bili_m = lft_m & (rngm.random(n) < 0.96)
    alb_m = np.where(lft_m, rngm.random(n) < 0.75, rngm.random(n) < 0.12)
    ldh_m = rngm.random(n) < sigmoid(-1.8 + 0.3 * S + 0.8 * is_oth + 0.5 * liver + 0.8 * heme)
    lip_m = np.where(lft_m, rngm.random(n) < 0.25 + 0.3 * alcohol, rngm.random(n) < 0.04)

    cols = [
        ('wbc_max', wbc, cbc_m, 1), ('hematocrit_min', hct, cbc_m, 1), ('platelets_min', plt, plt_m, 0),
        ('bun_max', bun, bmp_m, 0), ('creatinine_max', cr, bmp_m, 2), ('glucose_max', glucose, bmp_m, 0),
        ('calcium_min', ca, ca_m, 1), ('sodium_min', na, bmp_m, 0), ('potassium_max', k, bmp_m, 1),
        ('bicarbonate_min', bic, bmp_m, 0), ('aniongap_max', ag, bmp_m, 0), ('lactate_max', lact, lact_m, 1),
        ('ast_max', ast, ast_m, 0), ('alt_max', alt, alt_m, 0), ('bilirubin_max', bili, bili_m, 1),
        ('albumin_min', alb, alb_m, 1), ('ldh_max', ldh, ldh_m, 0), ('inr_max', inr, inr_m, 2),
        ('lipase_max', lip, lip_m, 0)]

    header = ['age', 'male'] + [c[0] for c in cols] + ['outcome']
    with open(out, 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(header)
        for i in range(n):
            row = [str(int(age[i])), str(int(male[i]))]
            for name, v, m, d in cols:
                if m[i]:
                    if d == 0:
                        row.append(str(int(round(float(v[i])))))
                    else:
                        row.append(('%.' + str(d) + 'f') % float(v[i]))
                else:
                    row.append('')
            row.append(str(int(outcome[i])))
            wr.writerow(row)


if __name__ == '__main__':
    main()
