"""Stage 5 - decision layer."""
import itertools

import numpy as np
import pandas as pd

from .metrics import dashboard, per_entity_f05
from .utils import LOG, group_context, group_starts

ENTITY_FEATURES = ["e_p1", "e_p2", "e_p3", "e_gap12", "e_sum", "e_n50", "e_n20", "e_ncand",
                   "e_prune1", "e_fcore", "e_addr_empty", "e_cons1", "e_rev_margin1"]


def exclusivity(s23, p, mode="hard", margin=0.0):
    """Zero the probability of every link that is not the best S1 for its S2/S3 record."""
    if mode == "none" or len(p) == 0:
        return p.astype(np.float32)
    rank, _, best_other = group_context(s23, p)
    keep = rank == 0
    if margin > 0:
        keep &= (p - best_other) >= margin
    return np.where(keep, p, 0.0).astype(np.float32)


def entity_features(df, pcol="p"):
    """Per-S1 aggregates used by the has-match classifier. df needs s1, pcol and a few columns."""
    d = df[["s1", pcol, "prune_score", "f_core_q", "a_empty_q", "cons_name_top", "ctx_rev_margin"]].copy()
    d = d.sort_values(["s1", pcol], ascending=[True, False], kind="stable")
    d["r"] = d.groupby("s1").cumcount()
    d["hi50"] = (d[pcol] >= 0.5).astype(np.float32)
    d["hi20"] = (d[pcol] >= 0.2).astype(np.float32)
    g = d.groupby("s1", sort=True)
    e = pd.DataFrame({
        "e_p1": g[pcol].max(),
        "e_sum": g[pcol].sum(),
        "e_n50": g["hi50"].sum(),
        "e_n20": g["hi20"].sum(),
        "e_ncand": g.size(),
        "e_prune1": g["prune_score"].max(),
        "e_fcore": g["f_core_q"].first(),
        "e_addr_empty": g["a_empty_q"].first(),
    })
    top = d[d["r"] == 0].set_index("s1")
    e["e_cons1"] = top["cons_name_top"]
    e["e_rev_margin1"] = top["ctx_rev_margin"]
    e["e_p2"] = d[d["r"] == 1].set_index("s1")[pcol].reindex(e.index).fillna(0.0)
    e["e_p3"] = d[d["r"] == 2].set_index("s1")[pcol].reindex(e.index).fillna(0.0)
    e["e_gap12"] = e["e_p1"] - e["e_p2"]
    return e[ENTITY_FEATURES].astype(np.float32)


def decode_threshold(s1, p, t):
    return p >= t


def _f_table(K):
    """f[a, b, k] = F0.5 of a size-k prediction with a true positives inside, b true matches outside."""
    a = np.arange(K + 1, dtype=np.float64)[:, None, None]
    b = np.arange(K + 1, dtype=np.float64)[None, :, None]
    k = np.arange(K + 1, dtype=np.float64)[None, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        f = 1.25 * a / (k + 0.25 * (a + b))
    f = np.where((a > 0) & (a <= k), f, 0.0)
    f[0, 0, 0] = 1.0
    return f


def expected_f_matrix(P):
    """Exact E[F0.5] of predicting the top-k, k = 0..K, via Poisson-binomial dynamic programs."""
    G, K = P.shape
    pref = np.zeros((G, K + 1, K + 1))
    pref[:, 0, 0] = 1.0
    for k in range(1, K + 1):
        p = P[:, k - 1:k]
        pref[:, k] = pref[:, k - 1] * (1 - p)
        pref[:, k, 1:] += pref[:, k - 1, :-1] * p
    suf = np.zeros((G, K + 1, K + 1))
    suf[:, K, 0] = 1.0
    for k in range(K - 1, -1, -1):
        p = P[:, k:k + 1]
        suf[:, k] = suf[:, k + 1] * (1 - p)
        suf[:, k, 1:] += suf[:, k + 1, :-1] * p
    return np.einsum("gka,gkb,abk->gk", pref, suf, _f_table(K), optimize=True)


def decode_expected_f(s1, p, gamma=1.0, floor=0.0, h=None, alpha=0.0, batch=4000, **_):
    """Boolean mask of selected pairs maximising expected per-entity F0.5."""
    n = len(p)
    if n == 0:
        return np.zeros(0, bool)
    order = np.lexsort((-p, s1))
    s1o, po = s1[order], p[order].astype(np.float64)
    st = group_starts(s1o)
    sizes = np.diff(st)
    G, K = len(sizes), int(sizes.max())
    gid = np.repeat(np.arange(G), sizes)
    pos = np.arange(n) - st[:-1][gid]
    P = np.zeros((G, K))
    P[gid, pos] = np.clip(po, 0, 1) ** gamma
    hg = h.reindex(s1o[st[:-1]]).fillna(0.5).values if h is not None else None
    best_k = np.zeros(G, np.int32)
    for b in range(0, G, batch):
        Pb = P[b:b + batch]
        Kb = int(sizes[b:b + batch].max())
        E = expected_f_matrix(Pb[:, :Kb])
        E[np.arange(Kb + 1)[None, :] > sizes[b:b + batch, None]] = -1.0
        if hg is not None and alpha > 0:
            E[:, 0] = alpha * (1.0 - hg[b:b + batch]) + (1 - alpha) * E[:, 0]
        best_k[b:b + batch] = E.argmax(1)
    if floor > 0:
        best_k[P[:, 0] < floor ** gamma] = 0
    sel = pos < best_k[gid]
    mask = np.empty(n, bool)
    mask[order] = sel
    return mask


def add_rule(mask, s1, p, cons, is_top1, low, sim):
    """Add candidates with p >= low that are near-identical (cons >= sim) to the S1's prune-top-1 candidate, when that top-1 candidate is itself accepted."""
    if low is None or low >= 1:
        return mask
    acc_top = pd.Series(mask & is_top1, index=s1).groupby(level=0).max()
    top_ok = acc_top.reindex(s1).fillna(False).values.astype(bool)
    add = (~mask) & top_ok & (p >= low) & (np.nan_to_num(cons, nan=0.0) >= sim) & (~is_top1)
    return mask | add


def _best_ef(sel, unsel, gamma):
    """max over k of E[F0.5] when the top-k of ``sel`` are predicted; ``unsel`` are records this entity may truly own but cannot predict (given to another entity)."""
    q = np.sort(np.clip(np.asarray(sel, np.float64), 0, 1) ** gamma)[::-1]
    u = np.clip(np.asarray(unsel, np.float64), 0, 1) ** gamma
    allp = np.concatenate([q, u])
    if len(allp) == 0:
        return 1.0
    return float(expected_f_matrix(allp[None, :])[0][:len(q) + 1].max())


def reassign(s1, s23, p_all, p_excl, gamma=1.0, min_p=0.1, max_moves=None):
    """Exclusivity-aware local search."""
    p_excl = p_excl.copy()
    order = np.lexsort((-p_all, s23))
    s23o, s1o, po = s23[order], s1[order], p_all[order]
    st = group_starts(s23o)
    first, second = st[:-1], st[:-1] + 1
    has2 = (np.diff(st) > 1)
    idx_top, idx_run = order[first[has2]], order[second[has2]]
    cand = po[second[has2]] >= min_p
    idx_top, idx_run = idx_top[cand], idx_run[cand]
    if len(idx_top) == 0:
        return p_excl, 0
    live = np.flatnonzero(p_excl > 0)
    ent = pd.Series(live).groupby(s1[live]).apply(list).to_dict()
    prob = {i: p_excl[i] for i in live}
    moves = 0
    for k in np.argsort(-p_all[idx_run]):
        t, r = int(idx_top[k]), int(idx_run[k])
        a, b = s1[t], s1[r]
        if a == b or t not in prob:
            continue
        la = ent.get(a, [])
        lb = ent.get(b, [])
        pa = [prob[i] for i in la]
        pa_wo = [prob[i] for i in la if i != t]
        pb = [prob[i] for i in lb]
        before = _best_ef(pa, [], gamma) + _best_ef(pb, [p_all[r]], gamma)
        after = _best_ef(pa_wo, [p_all[t]], gamma) + _best_ef(pb + [p_all[r]], [], gamma)
        gain = after - before
        if gain > 1e-9:
            ent[a] = [i for i in la if i != t]
            ent[b] = lb + [r]
            del prob[t]
            prob[r] = p_all[r]
            p_excl[t], p_excl[r] = 0.0, p_all[r]
            moves += 1
            if max_moves and moves >= max_moves:
                break
    return p_excl, moves


def apply_decoder(df, dec, h=None):
    """df: s1, s23, p (+cons_*, ctx_rank). Returns boolean mask of predicted matches."""
    s1, s23 = df["s1"].values, df["s23"].values
    p = exclusivity(s23, df["p"].values, dec.get("exclusivity", "hard"), dec.get("excl_margin", 0.0))
    if dec.get("reassign"):
        p, n_mv = reassign(s1, s23, df["p"].values.astype(np.float64), p.astype(np.float64),
                           dec.get("gamma", 1.0), dec.get("reassign_min_p", 0.1))
        p = p.astype(np.float32)
        LOG.info(f"    reassign: {n_mv:,} records moved to their runner-up entity")
    if dec["type"] == "threshold":
        mask = decode_threshold(s1, p, dec["t"])
    else:
        live = p > 0
        mask = np.zeros(len(p), bool)
        mask[live] = decode_expected_f(s1[live], p[live], dec["gamma"], dec["floor"], h, dec["alpha"])
    mask &= p > 0
    cons = np.fmax(df["cons_name_top"].values, df["cons_addr_top"].values) if "cons_name_top" in df else None
    if cons is not None and dec.get("add_low") is not None:
        mask = add_rule(mask, s1, p, cons, df["ctx_rank"].values == 0, dec["add_low"], dec["add_sim"])
    return mask


def tune_decoder(df, scope, gt, h, grid, country=None):
    """Grid-search decoders on validation pairs ``df`` (OOF, calibrated p) for S1s ``scope``."""
    gt_s1, gt_s23 = gt["s1"].values, gt["s23"].values
    results = []

    def score(dec):
        m = apply_decoder(df, dec, h)
        F, S, T, _ = per_entity_f05(scope, df["s1"].values[m], df["s23"].values[m], gt_s1, gt_s23)
        return F.mean(), (F, S, T)

    base = {"exclusivity": grid.get("exclusivity", ["hard"])[0]}
    for ex in grid.get("exclusivity", ["hard", "none"]):
        for t in grid["thresholds"]:
            dec = {**base, "exclusivity": ex, "type": "threshold", "t": t}
            results.append((score(dec)[0], dec))
    best_thr = max(results, key=lambda r: r[0])[1]
    ex = best_thr["exclusivity"]
    for g_, fl, a in itertools.product(grid["gammas"], grid["floors"], grid["alphas"]):
        if a > 0 and h is None:
            continue
        dec = {"exclusivity": ex, "type": "expected_f", "gamma": g_, "floor": fl, "alpha": a}
        results.append((score(dec)[0], dec))
    best_val, best = max(results, key=lambda r: r[0])
    for low, sim in itertools.product(grid.get("add_lows", []), grid.get("add_sims", [])):
        dec = {**best, "add_low": low, "add_sim": sim}
        v = score(dec)[0]
        results.append((v, dec))
        if v > best_val:
            best_val, best = v, dec
    if grid.get("reassign", True) and best.get("type") == "expected_f":
        for mp in grid.get("reassign_min_p", [0.1]):
            dec = {**best, "reassign": True, "reassign_min_p": mp}
            v = score(dec)[0]
            results.append((v, dec))
            if v > best_val:
                best_val, best = v, dec
    results.sort(key=lambda r: -r[0])
    for v, d in results[:10]:
        LOG.info(f"    {v:.5f}  {d}")
    thr_best = max((r for r in results if r[1]["type"] == "threshold"), key=lambda r: r[0])
    ef_res = [r for r in results if r[1]["type"] == "expected_f"]
    LOG.info(f"  best threshold decoder {thr_best[0]:.5f} | best expected-F decoder "
             f"{max(ef_res, key=lambda r: r[0])[0] if ef_res else float('nan'):.5f} | chosen {best_val:.5f}")
    _, (F, S, T) = score(best)
    return best, dashboard(F, S, T, country), results


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = rng.integers(1, 7)
        p = np.sort(rng.random(n))[::-1]
        E = expected_f_matrix(p[None, :])[0]
        for k in range(n + 1):
            tot = 0.0
            for bits in range(1 << n):
                y = np.array([(bits >> i) & 1 for i in range(n)])
                w = np.prod(np.where(y == 1, p, 1 - p))
                tp, t = y[:k].sum(), y.sum()
                tot += w * (1.0 if (k == 0 and t == 0) else (1.25 * tp / (k + 0.25 * t) if tp > 0 else 0.0))
            assert abs(tot - E[k]) < 1e-9, (p, k, tot, E[k])
    s1_ = np.array([1, 1, 1, 1, 1, 2]); s23_ = np.array([10, 11, 13, 14, 12, 12])
    pa = np.array([.99, .99, .99, .99, .72, .7])
    pe = exclusivity(s23_, pa)
    pe2, mv = reassign(s1_, s23_, pa, pe.astype(np.float64))
    assert mv == 1 and pe2[4] == 0 and abs(pe2[5] - .7) < 1e-9, (pe2, mv)
    pa2 = np.array([.99, .99, .99, .99, .95, .4])
    pe3, mv3 = reassign(s1_, s23_, pa2, exclusivity(s23_, pa2).astype(np.float64))
    assert mv3 == 0, pe3
    m = decode_expected_f(np.array([1, 1, 1, 2, 2]), np.array([0.99, 0.98, 0.6, 0.05, 0.02]))
    assert m.tolist() == [True, True, False, False, False], m
    print("decode selftest OK (exact expected F0.5 == brute force)")
