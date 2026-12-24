"""Optional stage (GPU recommended)."""
import numpy as np
import pandas as pd

from . import data
from .blocking import block_path
from .config import work
from .utils import LOG, timer, write_parquet


def _encode(model, texts, bs):
    return model.encode(texts, batch_size=bs, convert_to_numpy=True, normalize_embeddings=True,
                        show_progress_bar=True).astype(np.float32)


def run_embed(cfg, split, force=False):
    import torch
    from sentence_transformers import SentenceTransformer

    ecfg = cfg["embeddings"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        LOG.warning("No GPU found - embedding on CPU will be very slow at full scale.")
    model = SentenceTransformer(ecfg["model"], device=dev)
    model.max_seq_length = int(ecfg.get("max_seq_length", 64))
    if dev == "cuda":
        model.half()
    meta = data.load_meta(cfg, split)
    pca_path = work(cfg, "models", "emb_pca.npz")
    dim, bs, top_n = int(ecfg.get("dim", 64)), int(ecfg.get("batch_size", 512)), int(ecfg.get("top_n", 20))
    if split != "train" and not pca_path.exists():
        raise FileNotFoundError("run `embed --split train` first (fits the PCA projection)")

    for country, cm in meta["countries"].items():
        out = work(cfg, split, "emb", f"{cm['file']}.npy")
        bpath = block_path(cfg, split, meta, country, "emb")
        if out.exists() and bpath.exists() and not force:
            continue
        df = data.load_country(cfg, split, meta, country, columns=["name_raw", "addr_raw"])
        texts = ("query: " + df["name_raw"].astype(str) + ", " + df["addr_raw"].astype(str)).tolist()
        with timer(f"embed[{split}/{country}] {len(texts):,} texts on {dev}"):
            E = _encode(model, texts, bs)
        if not pca_path.exists():
            rng = np.random.default_rng(cfg["runtime"]["seed"])
            S = E[rng.choice(len(E), min(len(E), 200_000), replace=False)]
            mu = S.mean(0)
            _, _, vt = np.linalg.svd(S - mu, full_matrices=False)
            np.savez(pca_path, mu=mu, comp=vt[:dim])
        z = np.load(pca_path)
        R = (E - z["mu"]) @ z["comp"].T
        R /= np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
        R = R.astype(np.float16)
        np.save(out, R)
        del E
        n1 = cm["n_s1"]
        if n1 == 0 or cm["n_s23"] == 0:
            write_parquet(pd.DataFrame({"s1": np.array([], np.int32), "s23": np.array([], np.int32),
                                        "score": np.array([], np.float32), "rank": np.array([], np.int16)}), bpath)
            continue
        with timer(f"emb ANN [{split}/{country}] top-{top_n}"):
            dt = torch.float16 if dev == "cuda" else torch.float32
            X = torch.from_numpy(R[n1:]).to(dev, dtype=dt)
            rows, cols, vals = [], [], []
            chunk = int(ecfg.get("query_chunk", 256))
            k = min(top_n, X.shape[0])
            for st in range(0, n1, chunk):
                Q = torch.from_numpy(R[st:st + chunk]).to(dev, dtype=dt)
                v, ix = torch.topk(Q @ X.T, k, dim=1)
                rows.append(np.repeat(np.arange(st, st + Q.shape[0]), k))
                cols.append(ix.cpu().numpy().ravel())
                vals.append(v.float().cpu().numpy().ravel())
            r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
            rank = np.tile(np.arange(k, dtype=np.int16), n1)
            lo = cm["lo"]
            write_parquet(pd.DataFrame({"s1": (r + lo).astype(np.int32), "s23": (c + lo + n1).astype(np.int32),
                                        "score": np.clip(v, 0, 1).astype(np.float32), "rank": rank}), bpath)
            del X
