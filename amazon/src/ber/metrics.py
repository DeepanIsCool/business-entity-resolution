"""Official-style macro F0.5 (per Source-1 entity, singletons included) + dashboard."""
import numpy as np
import pandas as pd

from .utils import pair_key


def macro_f05(pred: dict, truth: dict) -> float:
    """Reference implementation. pred/truth: {s1_id: set_of_ids}; every S1 in truth is scored."""
    total = 0.0
    for s1, T in truth.items():
        S = pred.get(s1, set())
        if not S and not T:
            total += 1.0
        elif S and T:
            tp = len(S & T)
            total += 1.25 * tp / (len(S) + 0.25 * len(T))
    return total / len(truth)


def per_entity_f05(scope, pred_s1, pred_s23, gt_s1, gt_s23):
    """Vectorised per-S1 F0.5 for S1 rids in ``scope``. Returns (F, |S|, |T|, TP) arrays."""
    scope = np.sort(np.asarray(scope))
    n = len(scope)

    def idx_of(ids):
        pos = np.searchsorted(scope, ids)
        pos = np.minimum(pos, max(n - 1, 0))
        ok = (scope[pos] == ids) if n else np.zeros(len(ids), bool)
        return pos, ok

    gpos, gok = idx_of(np.asarray(gt_s1))
    T = np.bincount(gpos[gok], minlength=n)
    ppos, pok = idx_of(np.asarray(pred_s1))
    S = np.bincount(ppos[pok], minlength=n)
    gk = np.sort(pair_key(np.asarray(gt_s1)[gok], np.asarray(gt_s23)[gok]))
    pk = pair_key(np.asarray(pred_s1)[pok], np.asarray(pred_s23)[pok])
    if len(gk):
        loc = np.minimum(np.searchsorted(gk, pk), len(gk) - 1)
        hit = gk[loc] == pk
    else:
        hit = np.zeros(len(pk), bool)
    TP = np.bincount(ppos[pok][hit], minlength=n)
    F = np.zeros(n, np.float64)
    both0 = (S == 0) & (T == 0)
    both = (S > 0) & (T > 0)
    F[both0] = 1.0
    F[both] = 1.25 * TP[both] / (S[both] + 0.25 * T[both])
    return F, S, T, TP


def dashboard(F, S, T, country=None):
    d = {"macro_f05": float(F.mean()) if len(F) else float("nan"), "n_s1": int(len(F)),
         "pred_empty": int((S == 0).sum()), "true_empty": int((T == 0).sum()),
         "pred_pairs": int(S.sum()), "true_pairs": int(T.sum())}
    buckets = pd.cut(T, [-1, 0, 1, 3, 5, 1000], labels=["T=0", "T=1", "T=2-3", "T=4-5", "T>5"])
    d["by_truth_size"] = {str(k): round(float(F[buckets == k].mean()), 4)
                          for k in buckets.categories if (buckets == k).any()}
    if country is not None:
        country = np.asarray(country)
        d["by_country"] = {str(c): round(float(F[country == c].mean()), 4) for c in np.unique(country)}
    return d


def selftest():
    v = macro_f05({"a": {"x", "y", "z"}}, {"a": {"x", "z"}})
    assert abs(v - 0.7142857) < 1e-6, v
    F, *_ = per_entity_f05(np.array([1]), np.array([1, 1, 1]), np.array([10, 11, 12]),
                           np.array([1, 1]), np.array([10, 12]))
    assert abs(F[0] - 0.7142857) < 1e-6
    F, *_ = per_entity_f05(np.array([1, 2, 3, 4]), np.array([], int), np.array([], int),
                           np.array([1, 2]), np.array([10, 11]))
    assert F.mean() == 0.5
    return "metrics selftest OK (0.714 worked example, all-empty == singleton fraction)"


if __name__ == "__main__":
    print(selftest())
