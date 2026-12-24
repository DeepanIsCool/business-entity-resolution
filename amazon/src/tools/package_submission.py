"""Build <team>_submission.zip in the structure required by the challenge."""
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXCLUDE_DIRS = {"submissions", "__pycache__", ".ipynb_checkpoints", ".venv", ".pytest_cache"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", required=True)
    ap.add_argument("--output-dir", default=str(ROOT / "output"))
    ap.add_argument("--doc", help="the methodology document that goes into the zip")
    ap.add_argument("--dest", default=str(ROOT.parent))
    a = ap.parse_args()
    out = Path(a.dest) / f"{a.team}_submission.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("matching_results.tsv", "candidate_pairs.tsv"):
            p = Path(a.output_dir) / name
            if not p.exists():
                raise SystemExit(f"missing {p} - run the pipeline (decode stage) first")
            z.write(p, f"output/{name}")
        for p in ROOT.rglob("*"):
            rel = p.relative_to(ROOT)
            if (p.is_file() and not (set(rel.parts) & EXCLUDE_DIRS) and not rel.parts[0].startswith(("work", "output")) and p.suffix not in (".pyc", ".log", ".out")
                    and not p.name.startswith((".DS_Store", "._"))):
                z.write(p, f"code/business_entity_resolution/{rel.as_posix()}")
        z.write(ROOT / "requirements.txt", "code/requirements.txt")
        if a.doc:
            z.write(a.doc, Path(a.doc).name)
        else:
            print("WARNING: no --doc given - add your methodology document to the zip")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
