"""Text primitives + lexicons mined ONLY from the provided files."""
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np
from anyascii import anyascii
from rapidfuzz.distance import JaroWinkler

from .utils import LOG

SEED_PLACEHOLDERS = ("nan", "null", "none", "n a", "na")

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_NONLATIN = re.compile(r"[^\x00-\u024F\u1E00-\u1EFF\u2000-\u206F\u20A0-\u20CF\uFB00-\uFB06]")
_ALIAS_SPLIT = re.compile(r"\s*\|\s*|\s+d\s*/\s*b\s*/\s*a\s+|\s+dba\s+", re.I)
_URL = re.compile(r"^(?:https?://)?(?:www\.)?([a-z0-9][a-z0-9\-]*)(?:\.[a-z]{2,3})?\.([a-z]{2,6})/?$")
_DIGIT = re.compile(r"\d")


def has_nonlatin(s):
    return bool(_NONLATIN.search(s or ""))


def clean(s):
    """NFKC + anyascii (accent folding / romanisation), casefold, '&' -> and, strip punctuation."""
    if not s:
        return ""
    if not s.isascii():
        s = anyascii(unicodedata.normalize("NFKC", s.replace("°", " ").replace("º", " ")))
    s = s.lower().replace("&", " and ").replace("'", "").replace("`", "")
    return " ".join(_NON_ALNUM.sub(" ", s).split())


def merge_single_letters(tokens):
    """'l l c' -> 'llc' (runs of >= 2 single letters)."""
    out, run = [], []
    for t in tokens + [None]:
        if t is not None and len(t) == 1 and t.isalpha():
            run.append(t)
            continue
        if run:
            out.append("".join(run)) if len(run) > 1 else out.extend(run)
            run = []
        if t is not None:
            out.append(t)
    return out


def dedupe(tokens):
    """Drop immediate repeats ('bakery bakery')."""
    return [t for k, t in enumerate(tokens) if k == 0 or t != tokens[k - 1]]


def tokens(text, tok_map):
    toks = clean(text).split()
    if tok_map and has_nonlatin(text):
        toks = " ".join(tok_map.get(t, t) for t in toks).split()
    return merge_single_letters(toks)


def name_parts(raw):
    """Split on '|' / dba markers (noise catalogue). Returns (non-URL parts, URL core)."""
    url, names = "", []
    for p in _ALIAS_SPLIT.split(raw or ""):
        p = p.strip()
        if not p:
            continue
        m = _URL.match(p.lower())
        if m and (p.lower().startswith(("www", "http")) or len(m.group(2)) <= 4):
            url = url or m.group(1).replace("-", "")
        else:
            names.append(p)
    return names, url


def name_tokens(raw, tok_map, alias):
    """Primary-name tokens (alias-mapped, deduped) and the tokens of any extra alias parts."""
    names, url = name_parts(raw)
    f = (lambda t: [alias.get(x, x) for x in tokens(t, tok_map)])
    main = dedupe(f(names[0])) if names else ([url] if url else [])
    other = [x for p in names[1:] for x in f(p)]
    return main, other, url


def addr_components(raw, tok_map, phrase_map, placeholders, alias):
    """Cleaned address components with placeholders dropped; native-script components mapped through the learned transliteration lexicon; tokens alias-mapped."""
    out, nonlatin = [], False
    for c_raw in (raw or "").split(","):
        c = clean(c_raw)
        if not c or c in placeholders:
            continue
        if has_nonlatin(c_raw):
            nonlatin = True
            c = phrase_map.get(c) or " ".join(tok_map.get(t, t) for t in c.split())
        if alias:
            c = " ".join(alias.get(t, t) for t in c.split())
        out.append(c)
    return out, nonlatin


def is_geo_like(c):
    return bool(c) and not _DIGIT.search(c)


def learn_translit(names, addrs, s1, s23, min_count, min_precision):
    """Native-script token -> Latin token, from aligned true pairs (equal token counts)."""
    tok_pair, tok_cnt, ph_pair, ph_cnt = Counter(), Counter(), Counter(), Counter()
    for a, b in zip(s1, s23):
        nb = names[b]
        if nb and has_nonlatin(nb) and not has_nonlatin(names[a]):
            tb, ta = clean(nb).split(), clean(names[a]).split()
            if len(tb) == len(ta):
                for x, y in zip(tb, ta):
                    tok_cnt[x] += 1
                    if x != y:
                        tok_pair[(x, y)] += 1
        ab = addrs[b]
        if ab and has_nonlatin(ab):
            cb = [c for c in ab.split(",") if c.strip()]
            ca = [c for c in addrs[a].split(",") if c.strip()]
            for x_raw in cb:
                if not has_nonlatin(x_raw):
                    continue
                x = clean(x_raw)
                if not x:
                    continue
                ph_cnt[x] += 1
                for y_raw in ca:
                    y = clean(y_raw)
                    if y and y != x and is_geo_like(y):
                        ph_pair[(x, y)] += 1

    def select(pairs, cnt):
        best = {}
        for (x, y), c in pairs.items():
            if c >= min_count and c / cnt[x] >= min_precision and (c, y) > (best.get(x, ("", 0))[1], best.get(x, ("", 0))[0]):
                best[x] = (y, c)
        return {x: y for x, (y, _) in best.items()}

    return {"tokens": select(tok_pair, tok_cnt), "phrases": select(ph_pair, ph_cnt)}


def count_substitutions(A, B, sub, resid):
    """Residual tokens of a true pair are aligned by plausibility (abbreviation / spelling)."""
    sa, sb = set(A), set(B)
    ra, rb = sa - sb, sb - sa
    for b in rb:
        resid[b] += 1
    if not ra or not rb or len(ra) > 6 or len(rb) > 6:
        return
    ra = [a for a in ra if not _DIGIT.search(a)]
    for b in rb:
        if _DIGIT.search(b):
            continue
        cands = [a for a in ra if _plausible(a, b)]
        if len(cands) == 1:
            sub[(b, cands[0])] += 1


def _plausible(a, b):
    """Abbreviation (letters of the short form appear in order in the long one, same first letter) or a spelling variant (Jaro-Winkler >= 0.85)."""
    s, l = (a, b) if len(a) <= len(b) else (b, a)
    if s and s[0] == l[0]:
        it = iter(l)
        if all(ch in it for ch in s):
            return True
    return JaroWinkler.similarity(a, b) >= 0.85


def select_alias(sub, resid, s1_freq, min_support, min_share, word_freq=50):
    """Accepted substitutions (strongest first) are merged with union-find; every member maps to its group's most frequent S1 spelling."""
    par, anchor = {}, {}

    def find(x):
        while par.get(x, x) != x:
            x = par[x]
        return x

    def anc(r):
        return anchor.get(r, r)

    for (b, a), c in sorted(sub.items(), key=lambda kv: (-kv[1], kv[0])):
        if c >= min_support and c / max(resid[b], 1) >= min_share and _plausible(a, b):
            ra, rb = find(a), find(b)
            if ra == rb:
                continue
            wa, wb = anc(ra), anc(rb)
            if s1_freq.get(wa, 0) >= word_freq and s1_freq.get(wb, 0) >= word_freq:
                continue
            par[rb] = ra
            anchor[ra] = wa if s1_freq.get(wa, 0) >= s1_freq.get(wb, 0) else wb
    groups = defaultdict(list)
    for x in list(par):
        groups[find(x)].append(x)
    out = {}
    for root, mem in groups.items():
        mem = set(mem) | {root}
        canon = max(sorted(mem), key=lambda t: s1_freq.get(t, 0))
        out.update({m: canon for m in mem if m != canon})
    return out


class CountryStats:
    """S1-side counts for one country (accumulated over train and test S1)."""

    def __init__(self):
        self.n = 0
        self.name_df, self.addr_df, self.vocab, self.cooc = Counter(), Counter(), Counter(), Counter()
        self.name_tf, self.addr_tf = Counter(), Counter()
        self.names = Counter()
        self.streets = Counter()

    def add(self, name_toks, comps):
        self.n += 1
        self.name_df.update(set(name_toks))
        self.name_tf.update(name_toks)
        self.names[tuple(name_toks)] += 1
        at = [t for c in comps for t in c.split()]
        self.addr_df.update(set(at))
        self.addr_tf.update(at)
        geo = sorted({c for c in comps if is_geo_like(c)})
        self.vocab.update(geo)
        self.streets.update({" ".join(t for t in c.split() if not _DIGIT.search(t)) for c in comps
                             if not is_geo_like(c)} - {""})
        for x in geo:
            for y in geo:
                if x != y:
                    self.cooc[(x, y)] += 1


def s1_stats(names, addrs, tm, pm, ph, name_alias, addr_alias, stats=None):
    st = stats or CountryStats()
    for n, a in zip(names, addrs):
        main, _, _ = name_tokens(n, tm, name_alias)
        comps, _ = addr_components(a, tm, pm, ph, addr_alias)
        st.add(main, comps)
    return st


def pair_counts(pairs, tm, pm, ph, name_alias, addr_alias, vocab=None):
    """Substitution counters (and component co-occurrence) from (s1 name, s1 addr, x name, x addr) pairs."""
    ns, nr, as_, ar, cc, cb = Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
    for n1, a1, nx, ax in pairs:
        A, _, _ = name_tokens(n1, tm, name_alias)
        B, _, _ = name_tokens(nx, tm, name_alias)
        count_substitutions(A, B, ns, nr)
        ca, _ = addr_components(a1, tm, pm, ph, addr_alias)
        cx, _ = addr_components(ax, tm, pm, ph, addr_alias)
        count_substitutions([t for c in ca for t in c.split()], [t for c in cx for t in c.split()], as_, ar)
        if vocab is not None:
            ga = {c for c in ca if c in vocab}
            for b in {c for c in cx if is_geo_like(c)}:
                cb[b] += 1
                for a in ga:
                    cc[(b, a)] += 1
    return ns, nr, as_, ar, cc, cb


def tail_generic(st, gdf, share, iters=4):
    freq = {t for t, c in st.name_df.items() if c >= gdf * max(st.n, 1)}
    T = set()
    for _ in range(iters):
        tail = Counter()
        for toks, k in st.names.items():
            for i, x in enumerate(toks):
                if x in freq and all(y in T for y in toks[i + 1:]):
                    tail[x] += k
        new = {x for x in freq if tail[x] >= share * st.name_tf[x]}
        if new == T:
            break
        T = new
    return sorted(T)


def finalize_country(st, name_alias, addr_alias, cc, cb, ncfg, labelled=True):
    n = max(st.n, 1)
    gdf = float(ncfg.get("generic_df", 0.005))
    vmin = int(ncfg.get("vocab_min", 10))
    strict = (not labelled) and bool(ncfg.get("strict_generic_unlabelled", True))
    generic = tail_generic(st, gdf, float(ncfg.get("tail_share", 0.8)), 1 if strict else 4)
    addr_generic = sorted(t for t, c in st.addr_df.items() if c >= gdf * n)
    vocab = {c: int(k) for c, k in st.vocab.items() if k >= vmin}
    parent = {}
    pshare = float(ncfg.get("parent_share", 0.8))
    best = {}
    for (x, y), k in st.cooc.items():
        if x in vocab and y in vocab and vocab[y] > vocab[x] and k >= pshare * vocab[x]:
            if (k, y) > (best.get(x, ("", 0))[1], best.get(x, ("", 0))[0]):
                best[x] = (y, k)
    parent = {x: y for x, (y, _) in best.items()}
    canon = {}
    cmin, cshare = int(ncfg.get("canon_min", 5)), float(ncfg.get("canon_share", 0.5))
    bestc = {}
    for (b, a), k in cc.items():
        if b == a or k < cmin or k < cshare * cb[b] or st.streets.get(b, 0) >= 2:
            continue
        vs = ncfg.get("canon_vocab_share")
        if b in vocab and (vs is None or vocab[b] >= float(vs) * vocab.get(a, 0)):
            continue
        if (k, a) > (bestc.get(b, ("", 0))[1], bestc.get(b, ("", 0))[0]):
            bestc[b] = (a, k)
    canon = {b: a for b, (a, _) in bestc.items()}
    return {"n_s1": st.n, "generic": generic, "addr_generic": addr_generic,
            "name_alias": name_alias, "addr_alias": addr_alias,
            "vocab": vocab, "parent": parent, "canon": canon}


def anchor_pairs(s1_names, s1_addrs, x_names, x_addrs, tm, pm, ph, generic, max_block):
    """Near-certain pairs for a country without labels."""
    def keys(names, addrs):
        out = []
        for nm, ad in zip(names, addrs):
            main, _, _ = name_tokens(nm, tm, {})
            core = sorted({t for t in main if t not in generic})
            comps, _ = addr_components(ad, tm, pm, ph, {})
            nums = sorted({re.sub(r"^0+(?=\d)", "", d) for c in comps for d in re.findall(r"\d+", c)})
            out.append(" ".join(core) + "#" + " ".join(nums) if core and nums else "")
        return np.asarray(out, dtype=object)

    k1, kx = keys(s1_names, s1_addrs), keys(x_names, x_addrs)
    c1, cx = Counter(k1[k1 != ""]), Counter(kx[kx != ""])
    idx1 = {k: i for i, k in enumerate(k1) if k and c1[k] == 1 and cx.get(k, 0) and cx[k] <= max_block}
    return [(idx1[k], j) for j, k in enumerate(kx) if k in idx1]


def select_placeholders(pool_cnt, s1_comps, canon_keys, min_count):
    """Generator artefacts: frequent in every country's S2/S3 pool, never seen in S1."""
    groups = list(pool_cnt.values())
    common = set.intersection(*[{c for c, k in g.items() if k >= min_count} for g in groups]) if groups else set()
    cand = {c for c in common if c not in s1_comps and c.isascii() and len(c) <= 4 and is_geo_like(c)}
    return sorted(set(SEED_PLACEHOLDERS) | (cand - set(canon_keys)))


def run_lexicon(cfg):
    from . import data
    from .config import work
    from .utils import save_json, timer

    ncfg = cfg["normalize"]
    seed = int(cfg["runtime"]["seed"])
    rng = np.random.default_rng(seed)
    ph0 = set(SEED_PLACEHOLDERS)
    n_pairs = int(ncfg.get("mine_pairs", 1_000_000))
    a_sup, a_share = int(ncfg.get("alias_min_support", 20)), float(ncfg.get("alias_min_share", 0.3))
    stats, pairc, pool_cnt, s1_comps = {}, {}, defaultdict(Counter), set()
    labelled = set()

    with timer("lexicon: train"):
        raw = data.load_raw(cfg, "train")
        gt = data.build_gt_pairs(cfg, raw, "train")
        names, addrs = raw["name_raw"].to_numpy(object), raw["addr_raw"].to_numpy(object)
        country, src = raw["country"].to_numpy(object), raw["src"].to_numpy()
        if n_pairs < len(gt):
            gt = gt.iloc[np.sort(rng.choice(len(gt), n_pairs, replace=False))]
        s1r, sxr = gt["s1"].to_numpy(), gt["s23"].to_numpy()
        tr = learn_translit(names, addrs, s1r, sxr, int(ncfg.get("lexicon_min_count", 3)),
                            float(ncfg.get("lexicon_min_precision", 0.5)))
        tm, pm = tr["tokens"], tr["phrases"]
        LOG.info(f"  translit: {len(tm):,} token maps, {len(pm):,} phrase maps")
        _pool_counts(addrs, country, src, tm, pm, ph0, pool_cnt, rng)
        aliases = {}
        for c in sorted(set(country[s1r])):
            m = country[s1r] == c
            pr = list(zip(names[s1r[m]], addrs[s1r[m]], names[sxr[m]], addrs[sxr[m]]))
            ns, nr, as_, ar, _, _ = pair_counts(pr, tm, pm, ph0, {}, {})
            s1m = (src == 1) & (country == c)
            pre = s1_stats(names[s1m], addrs[s1m], tm, pm, ph0, {}, {})
            na = select_alias(ns, nr, pre.name_tf, a_sup, a_share)
            aa = select_alias(as_, ar, pre.addr_tf, a_sup, a_share)
            st = s1_stats(names[s1m], addrs[s1m], tm, pm, ph0, na, aa)
            vocab = {v for v, k in st.vocab.items() if k >= int(ncfg.get("vocab_min", 10))}
            *_, cc, cb = pair_counts(pr, tm, pm, ph0, na, aa, vocab)
            stats[c], aliases[c], pairc[c] = st, (na, aa), (cc, cb)
            labelled.add(c)
            s1_comps |= set(st.vocab)
            LOG.info(f"  {c}: {len(pr):,} pairs -> {len(na):,} name aliases, {len(aa):,} address aliases")
        del raw, names, addrs

    with timer("lexicon: test"):
        raw = data.load_raw(cfg, "test")
        names, addrs = raw["name_raw"].to_numpy(object), raw["addr_raw"].to_numpy(object)
        country, src = raw["country"].to_numpy(object), raw["src"].to_numpy()
        _pool_counts(addrs, country, src, tm, pm, ph0, pool_cnt, rng)
        for c in sorted(set(country[src == 1])):
            s1m, xm = (src == 1) & (country == c), (src != 1) & (country == c)
            if c in stats:
                na, aa = aliases[c]
                s1_stats(names[s1m], addrs[s1m], tm, pm, ph0, na, aa, stats[c])
                s1_comps |= set(stats[c].vocab)
                continue
            pre = s1_stats(names[s1m], addrs[s1m], tm, pm, ph0, {}, {})
            gen = set(tail_generic(pre, float(ncfg.get("generic_df", 0.005)), float(ncfg.get("tail_share", 0.8)),
                                   1 if ncfg.get("strict_generic_unlabelled", True) else 4))
            n1, a1, nx, ax = names[s1m], addrs[s1m], names[xm], addrs[xm]
            anc = anchor_pairs(n1, a1, nx, ax, tm, pm, ph0, gen, int(ncfg.get("anchor_max_block", 2)))
            pr = [(n1[i], a1[i], nx[j], ax[j]) for i, j in anc]
            ns, nr, as_, ar, _, _ = pair_counts(pr, tm, pm, ph0, {}, {})
            sup = max(3, int(a_sup * min(1.0, len(pr) / 200_000)))
            na = select_alias(ns, nr, pre.name_tf, sup, a_share)
            aa = select_alias(as_, ar, pre.addr_tf, sup, a_share)
            st = s1_stats(n1, a1, tm, pm, ph0, na, aa)
            vocab = {v for v, k in st.vocab.items() if k >= int(ncfg.get("vocab_min", 10))}
            *_, cc, cb = pair_counts(pr, tm, pm, ph0, na, aa, vocab)
            stats[c], aliases[c], pairc[c] = st, (na, aa), (cc, cb)
            s1_comps |= set(st.vocab)
            LOG.info(f"  {c} (no labels): {len(pr):,} anchor pairs -> {len(na):,} name aliases, "
                     f"{len(aa):,} address aliases")
        del raw, names, addrs

    lex = {"translit": tr, "countries": {}}
    for c, st in stats.items():
        cc, cb = pairc.get(c, (Counter(), Counter()))
        lex["countries"][c] = finalize_country(st, *aliases[c], cc, cb, ncfg, labelled=c in labelled)
    canon_keys = {b for cl in lex["countries"].values() for b in cl["canon"]}
    lex["placeholders"] = select_placeholders(pool_cnt, s1_comps, canon_keys,
                                              int(ncfg.get("placeholder_min", 50)))
    for c, cl in lex["countries"].items():
        cl["canon"] = {b: a for b, a in cl["canon"].items() if b not in lex["placeholders"]}
    save_json(lex, work(cfg, "models", "lexicon.json"))
    rep = {"placeholders": lex["placeholders"]}
    for c, cl in lex["countries"].items():
        rep[c] = {"n_s1": cl["n_s1"], "generic": cl["generic"][:60], "n_generic": len(cl["generic"]),
                  "name_alias": dict(list(cl["name_alias"].items())[:60]),
                  "addr_alias": dict(list(cl["addr_alias"].items())[:60]),
                  "n_vocab": len(cl["vocab"]), "n_parent": len(cl["parent"]), "n_canon": len(cl["canon"]),
                  "canon_sample": dict(list(cl["canon"].items())[:60])}
        LOG.info(f"  {c}: generic={len(cl['generic'])} vocab={len(cl['vocab'])} parent={len(cl['parent'])} "
                 f"canon={len(cl['canon'])}")
    LOG.info(f"  placeholders: {lex['placeholders']}")
    save_json(rep, work(cfg, "reports", "lexicon_report.json"))
    return lex


def _pool_counts(addrs, country, src, tm, pm, ph, cnt, rng, n=300_000):
    for c in sorted(set(country[src != 1])):
        idx = np.flatnonzero((src != 1) & (country == c))
        for a in addrs[rng.choice(idx, min(n, len(idx)), replace=False)]:
            comps, _ = addr_components(a, tm, pm, ph, {})
            cnt[c].update(set(comps))


def load_lexicon(cfg):
    from .config import work
    from .utils import load_json
    p = work(cfg, "models", "lexicon.json")
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run the `lexicon` stage first")
    return load_json(p)


def country_lex(lex, country):
    """Per-country lexicon with sets/dicts ready for normalisation. Unknown labels get empty maps."""
    cl = lex["countries"].get(country, {})
    vocab = cl.get("vocab", {})
    parent = cl.get("parent", {})

    def top(g):
        for _ in range(6):
            if g not in parent:
                return g
            g = parent[g]
        return g

    kids = Counter(parent.values())
    admin = {g for g in vocab if g not in parent and kids[g] >= 5}
    return {
        "admin": admin,
        "generic": set(cl.get("generic", [])), "addr_generic": set(cl.get("addr_generic", [])),
        "name_alias": cl.get("name_alias", {}), "addr_alias": cl.get("addr_alias", {}),
        "vocab": vocab, "canon": cl.get("canon", {}), "top": {g: top(g) for g in vocab},
        "tok": lex["translit"]["tokens"], "phrase": lex["translit"]["phrases"],
        "placeholders": set(lex["placeholders"]),
    }


if __name__ == "__main__":
    assert merge_single_letters(["l", "l", "c", "xy"]) == ["llc", "xy"]
    assert dedupe(["a", "a", "b", "a"]) == ["a", "b", "a"]
    assert name_parts("BROLTIN.TEST") == ([], "broltin")
    assert name_parts("BROLTIN BAKERY | www.broltin.test") == (["BROLTIN BAKERY"], "broltin")
    assert name_parts("Broltin dba A+ Quemmel Inc")[0] == ["Broltin", "A+ Quemmel Inc"]
    assert name_parts("Dr.Quemmel Dental")[1] == ""
    assert has_nonlatin("हिन्दी") and has_nonlatin("తెలుగు") and not has_nonlatin("Crème Brûlée à la Façon")
    sub, res = Counter(), Counter()
    for _ in range(30):
        count_substitutions(["41", "quemmel", "circle"], ["41", "quemmel", "cir"], sub, res)
    assert select_alias(sub, res, {"circle": 5}, 20, 0.3) == {"cir": "circle"}
    assert _plausible("pvt", "private") and _plausible("ltd", "limited") and not _plausible("enterprises", "limited")
    sub, res = Counter(), Counter()
    for _ in range(30):
        count_substitutions("41 quemmel circle broltin or".split(), "41 quemmel cir broltin oregon".split(), sub, res)
    assert select_alias(sub, res, {"circle": 5, "or": 5}, 20, 0.3) == {"cir": "circle", "oregon": "or"}, sub
    sub = Counter({("st", "street"): 100, ("st", "saint"): 40})
    al = select_alias(sub, Counter({"st": 150}), {"street": 900, "saint": 300}, 20, 0.2)
    assert al == {"st": "street"}, al
    print("lexicons selftest OK")
