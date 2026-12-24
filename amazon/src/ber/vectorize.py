"""Memory-lean TF-IDF spaces built on the stateless HashingVectorizer."""
import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


def _hv(analyzer, ngram, n_features, binary):
    return HashingVectorizer(analyzer=analyzer, ngram_range=tuple(ngram), n_features=n_features,
                             alternate_sign=False, norm=None, lowercase=False, dtype=np.float32,
                             binary=binary, token_pattern=r"(?u)\b\w+\b")


def _df_block(texts, params):
    X = _hv(**params).transform(texts)
    return np.bincount(X.indices, minlength=params["n_features"]).astype(np.int64)


def _weighted_block(texts, params, w, sublinear, l2):
    X = _hv(**params).transform(texts).tocsr()
    if sublinear and not params["binary"]:
        np.log(X.data, out=X.data)
        X.data += 1.0
    X.data *= w[X.indices]
    X.eliminate_zeros()
    return normalize(X, norm="l2", copy=False) if l2 else X


def _blocks(texts, block):
    return [texts[i:i + block] for i in range(0, len(texts), block)]


class TfidfSpace:
    def __init__(self, analyzer="char_wb", ngram=(3, 3), n_features=2 ** 20, max_df_frac=0.02,
                 min_df=1, max_df_abs=None, sublinear=True, binary=False):
        self.analyzer, self.ngram = analyzer, tuple(ngram)
        self.n_features, self.max_df_frac, self.min_df = int(n_features), max_df_frac, int(min_df)
        self.max_df_abs, self.sublinear, self.binary = max_df_abs, sublinear, binary
        self.w = None

    @property
    def params(self):
        return {"analyzer": self.analyzer, "ngram": self.ngram, "n_features": self.n_features,
                "binary": self.binary}

    def fit(self, texts, n_jobs=1, block=100_000):
        texts = list(texts)
        parts = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_df_block)(b, self.params) for b in _blocks(texts, block))
        df = np.sum(parts, axis=0)
        n = len(texts)
        idf = np.log((1.0 + n) / (1.0 + df)) + 1.0
        keep = df >= self.min_df
        if self.max_df_frac:
            keep &= df <= max(self.max_df_frac * n, 50)
        if self.max_df_abs:
            keep &= df <= self.max_df_abs
        self.w = (idf * keep).astype(np.float32)
        return self

    def transform(self, texts, n_jobs=1, l2=True, block=100_000):
        texts = list(texts)
        if n_jobs == 1 or len(texts) <= block:
            return _weighted_block(texts, self.params, self.w, self.sublinear, l2)
        parts = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_weighted_block)(b, self.params, self.w, self.sublinear, l2) for b in _blocks(texts, block))
        return sp.vstack(parts, format="csr")

    def save(self, path):
        np.savez_compressed(path, w=self.w, analyzer=self.analyzer, ngram=np.array(self.ngram),
                            n_features=self.n_features, sublinear=self.sublinear, binary=self.binary)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        s = cls(analyzer=str(z["analyzer"]), ngram=tuple(int(v) for v in z["ngram"]),
                n_features=int(z["n_features"]), sublinear=bool(z["sublinear"]), binary=bool(z["binary"]))
        s.w = z["w"]
        return s


def rowwise_dot(A, ia, B, ib, batch=1_000_000):
    """sum(A[ia[k]] * B[ib[k]]) for every k, in batches to bound memory."""
    out = np.empty(len(ia), np.float32)
    for s in range(0, len(ia), batch):
        out[s:s + batch] = np.asarray(A[ia[s:s + batch]].multiply(B[ib[s:s + batch]]).sum(axis=1)).ravel()
    return out


def row_norms(A):
    return np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel()).astype(np.float32)


def word_pair_features(W, ia, ib, batch=1_000_000):
    """Cosine, max shared-token idf and idf-weighted Jaccard for each pair of binary word rows."""
    nrm = row_norms(W)
    rs = np.asarray(W.sum(axis=1)).ravel()
    n = len(ia)
    cos, mx, jac = (np.full(n, np.nan, np.float32) for _ in range(3))
    for s in range(0, n, batch):
        a, b = ia[s:s + batch], ib[s:s + batch]
        B = W[b]
        B.data[:] = 1.0
        shared = W[a].multiply(B).tocsr()
        sh = np.asarray(shared.sum(axis=1)).ravel()
        sq = np.asarray(shared.multiply(shared).sum(axis=1)).ravel()
        den = nrm[a] * nrm[b]
        cos[s:s + batch] = np.where(den > 0, sq / np.maximum(den, 1e-12), np.nan)
        mx[s:s + batch] = shared.max(axis=1).toarray().ravel()
        un = rs[a] + rs[b] - sh
        jac[s:s + batch] = np.where(un > 0, sh / np.maximum(un, 1e-12), np.nan)
    return cos, mx, jac
