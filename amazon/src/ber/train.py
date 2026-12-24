"""Stage 4 - pair model, calibration, has-match classifier, decoder tuning, LOCO report."""
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from . import data
from .config import work
from .decode import ENTITY_FEATURES, apply_decoder, entity_features, tune_decoder
from .features import feature_columns, load_features, monotone_vector
from .metrics import dashboard, per_entity_f05
from .utils import LOG, read_parquet, save_json, timer, write_parquet

KEEP_COLS = ["s1", "s23", "label", "prune_score", "ctx_rank", "ctx_rev_margin", "cons_name_top",
             "cons_addr_top", "f_core_q", "a_empty_q"]


def fold_of(s1, n_folds, seed):
    u = np.unique(s1)
    rng = np.random.default_rng(seed)
    f = pd.Series(rng.permutation(len(u)) % n_folds, index=u)
    return f.reindex(s1).values


def lgb_params(cfg, cols):
    p = dict(cfg["model"]["lgb"])
    p.update({"objective": "binary", "verbose": -1, "num_threads": cfg["runtime"]["n_jobs"],
              "seed": cfg["runtime"]["seed"]})
    if cfg["model"].get("monotone", True):
        p["monotone_constraints"] = monotone_vector(cols)
        p["monotone_constraints_method"] = "advanced"
    return p


def country_of_s1(meta, s1):
    names = list(meta["countries"])
    los = np.array([meta["countries"][c]["lo"] for c in names])
    order = np.argsort(los)
    idx = np.searchsorted(los[order], s1, side="right") - 1
    return np.array(names, dtype=object)[order][idx]


def _pair_metrics(y, p):
    return {"auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "logloss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))}


def run_train(cfg, force=False):
    mcfg = cfg["model"]
    cols = feature_columns(cfg)
    with timer("load training features"):
        df = load_features(cfg)
    LOG.info(f"  training pairs: {len(df):,}  S1: {df['s1'].nunique():,}  positives: {int(df['label'].sum()):,}"
             f"  features: {len(cols)}")
    X = df[cols].astype(np.float32)
    y = df["label"].values.astype(np.int8)
    n_folds = int(mcfg["n_folds"])
    folds = fold_of(df["s1"].values, n_folds, cfg["runtime"]["seed"])
    oof = np.zeros(len(df), np.float32)
    params = lgb_params(cfg, cols)
    imps = []
    best_iters = []
    for k in range(n_folds):
        path = work(cfg, "models", f"main_fold{k}.txt")
        tr, va = folds != k, folds == k
        if path.exists() and not force:
            model = lgb.Booster(model_file=str(path))
            LOG.info(f"  fold {k}: loaded existing model")
        else:
            with timer(f"train fold {k + 1}/{n_folds}"):
                dtr = lgb.Dataset(X[tr], label=y[tr], free_raw_data=True)
                dva = lgb.Dataset(X[va], label=y[va], reference=dtr)
                model = lgb.train(params, dtr, num_boost_round=int(mcfg["num_rounds"]), valid_sets=[dva],
                                  callbacks=[lgb.early_stopping(int(mcfg["early_stopping"]), verbose=False),
                                             lgb.log_evaluation(200)])
                model.save_model(str(path))
        best_iters.append(model.best_iteration or model.current_iteration())
        oof[va] = model.predict(X[va], num_threads=cfg["runtime"]["n_jobs"])
        imps.append(pd.Series(model.feature_importance("gain"), index=model.feature_name()))
    del X
    imp = pd.concat(imps, axis=1).mean(1).sort_values(ascending=False)
    imp.to_csv(work(cfg, "reports", "feature_importance.csv"), header=["gain"])
    LOG.info("  top features: " + ", ".join(imp.index[:15]))

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof, y)
    with open(work(cfg, "models", "isotonic.pkl"), "wb") as f:
        pickle.dump(iso, f)
    p_cal = iso.predict(oof).astype(np.float32)
    pm = {"raw": _pair_metrics(y, oof), "calibrated": _pair_metrics(y, p_cal), "best_iters": best_iters}
    LOG.info(f"  OOF pair metrics: {pm}")

    val = df[KEEP_COLS].copy()
    val["oof"], val["p"] = oof, p_cal
    del df
    write_parquet(val, work(cfg, "train", "oof.parquet"))
    run_hasmatch_and_tune(cfg, val, pm)


def g2_g3_split(cfg, scope_all):
    """Deterministic split of the role-2 entities: G2 (stacker + decoder tuning) / G3 (holdout)."""
    rng = np.random.default_rng(cfg["runtime"]["seed"] + 2)
    hold = rng.random(len(scope_all)) < float(cfg["decode"].get("holdout_frac", 0.2))
    return scope_all[~hold], scope_all[hold]


def run_hasmatch_and_tune(cfg, val=None, pair_metrics=None):
    if val is None:
        val = read_parquet(work(cfg, "train", "oof.parquet"))
    meta = data.load_meta(cfg, "train")
    gt = data.load_gt_pairs(cfg, "train")
    n_jobs = cfg["runtime"]["n_jobs"]

    with timer("has-match classifier"):
        ent = entity_features(val)
        lab = val.groupby("s1")["label"].max().reindex(ent.index).values
        hp = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 100,
              "feature_fraction": 0.9, "verbose": -1, "num_threads": n_jobs, "seed": cfg["runtime"]["seed"]}
        ef = fold_of(ent.index.values, 5, cfg["runtime"]["seed"] + 1)
        h_oof = np.zeros(len(ent), np.float32)
        for k in range(5):
            m = lgb.train(hp, lgb.Dataset(ent[ef != k], label=lab[ef != k]), num_boost_round=300)
            h_oof[ef == k] = m.predict(ent[ef == k])
        final = lgb.train(hp, lgb.Dataset(ent, label=lab), num_boost_round=300)
        final.save_model(str(work(cfg, "models", "hasmatch.txt")))
        h = pd.Series(h_oof, index=ent.index)
        LOG.info(f"  has-match OOF AUC={roc_auc_score(lab, h_oof):.4f}  (base rate {lab.mean():.4f})")

    roles = read_parquet(work(cfg, "train", "roles.parquet"))
    scope_all = np.sort(roles.loc[roles["role"] == 2, "s1"].values)
    rng = np.random.default_rng(cfg["runtime"]["seed"] + 5)
    scope, g3 = g2_g3_split(cfg, scope_all)
    n_tune = cfg["decode"].get("tune_s1_sample")
    if n_tune and n_tune < len(scope):
        scope = np.sort(rng.choice(scope, int(n_tune), replace=False))
    vt = val[np.isin(val["s1"].values, scope)].reset_index(drop=True)
    gts = gt[np.isin(gt["s1"].values, scope)]
    with timer(f"decoder tuning on G2: {len(scope):,} S1 / {len(vt):,} pairs"):
        best, dash_g2, _ = tune_decoder(vt, scope, gts, h, cfg["decode"]["grid"], country_of_s1(meta, scope))
    save_json(best, work(cfg, "models", "decoder.json"))

    v3 = val[np.isin(val["s1"].values, g3)].reset_index(drop=True)
    gt3 = gt[np.isin(gt["s1"].values, g3)]
    m = apply_decoder(v3, best, h)
    F, S, T, _ = per_entity_f05(g3, v3["s1"].values[m], v3["s23"].values[m], gt3["s1"].values, gt3["s23"].values)
    dash = dashboard(F, S, T, country_of_s1(meta, g3))
    pos = v3[v3["label"] == 1]
    Fc, *_ = per_entity_f05(g3, pos["s1"].values, pos["s23"].values, gt3["s1"].values, gt3["s23"].values)
    ceiling = float(Fc.mean())
    report = {"decoder": best, "G3_holdout": dash, "G2_tuning": dash_g2, "G3_oracle_ceiling": ceiling,
              "pair_metrics": pair_metrics}
    save_json(report, work(cfg, "reports", "validation.json"))
    LOG.info(f"  G3 HOLDOUT macro F0.5 = {dash['macro_f05']:.5f}  (G2 tuned {dash_g2['macro_f05']:.5f}, "
             f"blocking ceiling {ceiling:.5f})")
    LOG.info(f"  G3 by country: {dash.get('by_country')}  by |T|: {dash['by_truth_size']}")
    LOG.info(f"  G3 predicted empty {dash['pred_empty']:,} vs true empty {dash['true_empty']:,}")


def run_loco(cfg):
    """Leave-one-country-out."""
    meta = data.load_meta(cfg, "train")
    gt = data.load_gt_pairs(cfg, "train")
    cols = feature_columns(cfg)
    df = load_features(cfg)
    oof = read_parquet(work(cfg, "train", "oof.parquet"), ["s1", "s23", "oof"])
    df = df.merge(oof, on=["s1", "s23"], how="left")
    roles = read_parquet(work(cfg, "train", "roles.parquet"))
    scope_all = np.sort(roles.loc[roles["role"] == 2, "s1"].values)
    c_s1 = country_of_s1(meta, df["s1"].values)
    c_scope = country_of_s1(meta, scope_all)
    params = lgb_params(cfg, cols)
    rounds = int(cfg["model"].get("loco_rounds", 600))
    out = {}
    for c in np.unique(c_s1):
        tr, te = c_s1 != c, c_s1 == c
        if tr.sum() == 0 or te.sum() == 0:
            continue
        with timer(f"LOCO: train without {c}"):
            m = lgb.train(params, lgb.Dataset(df.loc[tr, cols].astype(np.float32), label=df.loc[tr, "label"]),
                          num_boost_round=rounds)
            p_loco = m.predict(df.loc[te, cols].astype(np.float32))
        sub = df.loc[te, ["s1", "s23", "label"]]
        scope = scope_all[c_scope == c]
        gts = gt[np.isin(gt["s1"].values, scope)]
        res = {}
        for name, p in (("in_country_oof", df.loc[te, "oof"].values), ("loco", p_loco)):
            best = (0, None)
            for t in np.arange(0.2, 0.95, 0.05):
                msk = p >= t
                F, *_ = per_entity_f05(scope, sub["s1"].values[msk], sub["s23"].values[msk],
                                       gts["s1"].values, gts["s23"].values)
                if F.mean() > best[0]:
                    best = (float(F.mean()), round(float(t), 2))
            res[name] = {"macro_f05_best_t": best[0], "t": best[1], **_pair_metrics(sub["label"].values, p)}
        res["gap"] = res["in_country_oof"]["macro_f05_best_t"] - res["loco"]["macro_f05_best_t"]
        out[c] = res
        LOG.info(f"  LOCO {c}: in-country {res['in_country_oof']['macro_f05_best_t']:.4f}  "
                 f"held-out {res['loco']['macro_f05_best_t']:.4f}  gap {res['gap']:.4f}")
    save_json(out, work(cfg, "reports", "loco.json"))
