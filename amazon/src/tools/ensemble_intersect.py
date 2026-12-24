"""Final ensemble."""
import argparse


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            s1, _, ids = line.rstrip("\n").partition("\t")
            rows.append((s1, ids.split(",") if ids else []))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", required=True)
    ap.add_argument("--secondary", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sec = {s: set(ids) for s, ids in load(a.secondary)}
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("source1_entity_id\tmatched_entity_ids\n")
        for s1, ids in load(a.primary):
            f.write(s1 + "\t" + ",".join(x for x in ids if x in sec.get(s1, ())) + "\n")


if __name__ == "__main__":
    main()
