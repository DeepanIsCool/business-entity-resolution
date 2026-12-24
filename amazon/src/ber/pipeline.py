"""Stage dispatcher used by the CLI (run.py)."""
from .config import load_config, work
from .utils import LOG, setup_logging, timer

STAGES = ["eda", "lexicon", "prep", "embed", "block", "prune_fit", "prune", "features", "train", "tune", "loco",
          "predict", "veto", "token_rates", "xenc_train", "xenc_score", "stack", "decode"]

ALL = [("lexicon", None), ("prep", "train"), ("prep", "test"), ("block", "train"), ("block", "test"),
       ("prune_fit", None), ("prune", "train"), ("prune", "test"), ("features", None),
       ("train", None), ("predict", "test"), ("decode", "test")]


def run_stage(cfg, stage, split=None, force=False):
    if stage == "eda":
        from .eda import run_eda
        return run_eda(cfg)
    if stage == "lexicon":
        from .lexicons import run_lexicon
        return run_lexicon(cfg)
    if stage == "prep":
        from .normalize import run_prep
        return run_prep(cfg, split or "train")
    if stage == "embed":
        from .embeddings import run_embed
        return run_embed(cfg, split or "train", force)
    if stage == "block":
        from .blocking import run_block
        return run_block(cfg, split or "train", force)
    if stage == "prune_fit":
        from .prune import run_prune_fit
        return run_prune_fit(cfg, force)
    if stage == "prune":
        from .prune import run_prune
        return run_prune(cfg, split or "train", force)
    if stage == "features":
        from .features import run_features
        return run_features(cfg, force)
    if stage == "train":
        from .train import run_train
        return run_train(cfg, force)
    if stage == "tune":
        from .train import run_hasmatch_and_tune
        return run_hasmatch_and_tune(cfg)
    if stage == "loco":
        from .train import run_loco
        return run_loco(cfg)
    if stage == "predict":
        from .inference import run_predict
        return run_predict(cfg, split or "test", force)
    if stage == "veto":
        from .inference import run_veto
        return run_veto(cfg, force)
    if stage == "token_rates":
        from .xenc import run_token_rates
        return run_token_rates(cfg, force)
    if stage == "xenc_train":
        from .xenc import run_xenc_train
        return run_xenc_train(cfg, force)
    if stage == "xenc_score":
        from .xenc import run_xenc_score
        return run_xenc_score(cfg, split or "test", force)
    if stage == "stack":
        from .xenc import run_stack
        return run_stack(cfg)
    if stage == "decode":
        from .inference import run_decode
        return run_decode(cfg, split or "test")
    raise ValueError(f"unknown stage {stage!r}; choose from {STAGES + ['all']}")


def run_all(cfg, force=False):
    steps = list(ALL)
    if cfg.get("xenc", {}).get("enabled", False):
        steps[-1:-1] = [("xenc_train", None), ("xenc_score", "train"), ("xenc_score", "test"), ("stack", None)]
    if cfg.get("embeddings", {}).get("enabled", False):
        steps[2:2] = [("embed", "train"), ("embed", "test")]
    for stage, split in steps:
        with timer(f"STAGE {stage}{'[' + split + ']' if split else ''}"):
            run_stage(cfg, stage, split, force)


def init(config_path, overrides=()):
    cfg = load_config(config_path, overrides)
    setup_logging(work(cfg, "logs"))
    LOG.info(f"config: {config_path}  work_dir={cfg['paths']['work_dir']}  n_jobs={cfg['runtime']['n_jobs']}")
    return cfg
