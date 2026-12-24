"""Command-line entry point."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ber.pipeline import STAGES, init, run_all, run_stage


def main():
    ap = argparse.ArgumentParser(description="Business entity resolution pipeline")
    ap.add_argument("stage", choices=STAGES + ["all", "selftest"])
    ap.add_argument("--split", choices=["train", "test"], default=None)
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.yaml"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set prune.top_k=30")
    ap.add_argument("--force", action="store_true", help="recompute even if outputs exist")
    a = ap.parse_args()
    if a.stage == "selftest":
        from ber.metrics import selftest
        print(selftest())
        return
    cfg = init(a.config, a.set)
    if a.stage == "all":
        run_all(cfg, a.force)
    else:
        run_stage(cfg, a.stage, a.split, a.force)


if __name__ == "__main__":
    main()
