"""Config loading: YAML file + ``key.sub=value`` command-line overrides."""
import copy
import os
from pathlib import Path

import yaml


def _set_dotted(d, dotted, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(value)


def cpu_count():
    """CPUs actually usable."""
    n = os.cpu_count() or 1
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if q != "max":
            n = min(n, max(1, int(-(-int(q) // int(p)))))
    except (OSError, ValueError):
        pass
    return n


def load_config(path, overrides=()):
    path = Path(path).resolve()
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    for ov in overrides or ():
        k, _, v = ov.partition("=")
        _set_dotted(cfg, k.strip(), v.strip())
    base = path.parent
    for k, v in cfg["paths"].items():
        if v and not os.path.isabs(v):
            cfg["paths"][k] = str((base / v).resolve())
    rt = cfg.setdefault("runtime", {})
    if int(rt.get("n_jobs", -1)) <= 0:
        rt["n_jobs"] = cpu_count()
    return cfg


def work(cfg, *parts, mkdir=True):
    """Path inside work_dir; parent directories are created on demand."""
    p = Path(cfg["paths"]["work_dir"]).joinpath(*parts)
    if mkdir:
        (p if p.suffix == "" else p.parent).mkdir(parents=True, exist_ok=True)
    return p


def emb_enabled(cfg):
    return bool(cfg.get("embeddings", {}).get("enabled", False))
