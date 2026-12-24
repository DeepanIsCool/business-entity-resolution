"""Write a small MADE-UP dataset in the challenge's file layout, for smoke tests.

No record here comes from the challenge files; only the kinds of noise are imitated. Business, street and town names are
invented from syllables; only the state and region names are real. Every id contains FAKE, and a note saying so is
written next to the data.
A score on this data says nothing about the real task.
"""
import argparse
import codecs
import random
import re
from pathlib import Path

NOTE = ("MADE-UP DATA for smoke tests, written by src/tools/make_synthetic_dataset.py.\n"
        "No record comes from the challenge. A score on these files says nothing about the real task.\n")
HEADER = ("entity_id", "business_name", "business_address", "country")

ONSETS = ["b", "br", "c", "cl", "d", "dr", "f", "fl", "g", "gr", "h", "j", "k", "l", "m", "n", "p", "pr", "qu", "r",
          "s", "st", "t", "tr", "v", "w", "y", "z"]
VOWELS = ["a", "e", "i", "o", "u", "ai", "ea", "ou"]
CODAS = ["", "l", "m", "n", "r", "s", "x", "nd", "rk", "lt", "ck"]

# Per country: trades, legal forms (S1 spelling -> other spellings), street types, regions, address shape.
COUNTRIES = {
    "US": {
        "trades": ["Bakery", "Dental", "Logistics", "Books", "Plumbing", "Roofing", "Seafood", "Florist"],
        "legal": {"LLC": ["L.L.C.", "llc"], "Inc": ["Inc.", "Incorporated"], "Corp": ["Corporation", "Corp."]},
        "streets": {"Road": "Rd", "Street": "St", "Avenue": "Ave", "Drive": "Dr"},
        "regions": {"TX": "Texas", "OH": "Ohio", "OR": "Oregon"},
        "shape": "{num} {street} {kind}, {town}, {region}",
    },
    "India": {
        "trades": ["Foods", "Textiles", "Traders", "Motors", "Steel", "Travels", "Pharma", "Plastics"],
        "legal": {"Private Limited": ["Pvt Ltd", "Pvt. Ltd.", "PVT LIMITED"], "LLP": ["L.L.P.", "llp"]},
        "streets": {"Road": "Rd", "Marg": "Marg", "Nagar": "Ngr", "Colony": "Col"},
        "regions": {"Maharashtra": "महाराष्ट्र", "Rajasthan": "राजस्थान", "Punjab": "पंजाब"},
        "shape": "Plot No {num} {street} {kind}, {town}, {region}",
    },
    # Test split only, like the unseen country of the real task.
    "France": {
        "trades": ["Boulangerie", "Librairie", "Garage", "Menuiserie", "Fromagerie", "Imprimerie"],
        "legal": {"SARL": ["S.A.R.L.", "sarl"], "SAS": ["S.A.S", "sas"]},
        "streets": {"Rue": "R.", "Avenue": "Av", "Boulevard": "Bd"},
        "regions": {"Bretagne": "BRETAGNE", "Normandie": "NORMANDIE", "Occitanie": "OCCITANIE"},
        "shape": "{num} {kind} {street}, {town}, {region}",
    },
}
NATIVE_WORDS = {"Foods": "फूड्स", "Traders": "ट्रेडर्स", "Motors": "मोटर्स", "Private": "प्राइवेट", "Limited": "लिमिटेड"}
QUALIFIERS = ["Central", "Riverside", "Partners", "Junction", "Express", "Annex"]
TRADES = sorted({trade.lower() for spec in COUNTRIES.values() for trade in spec["trades"]})
# Random syllables can spell something rude. No made-up word may hold one of these runs of letters, collected from English,
# French, Hindi and a few other languages. They are in ROT13 so that this file does not print them.
RUDE = re.compile(r"\brand|" + codecs.decode(
    "nany|nahf|nefruby|nffuby|onqnf|onvf|onzobhy|onfgne|ovpbg|ovgr|ovgg|obyybp|obzo|obare|obbo|obeqry|"
    "oenay|ohz|pnpn|pnapre|puhg|pyvg|pbpx|pbx|pbaqbz|pbaa|pbab|pbhpx|penc|phpx|phx|phy|phz|pha|"
    "qnza|qrnq|qrovy|qvp|qvx|qhznf|qlxr|snpx|snt|snvpx|sneg|srnpx|srpny|srpr|srpx|srff|svpx|svtn|"
    "sbpx|sbhpx|sbhg|shp|shx|shk|tnaq|tnl|tbanq|thq|unenz|uryy|urecr|uvgy|ubne|ubzb|uber|uher|vfvf|"
    "wnpxnf|wnc|wrex|wrj|wvm|xnxn|xnzva|xvx|xvyy|xbpx|xbx|xenc|xhpx|xhag|xhg|yrfo|ybqn|ybhqn|yhyyv|"
    "yhaq|znqne|zntv|zreq|zbqv|zbyr|zbeba|zheq|anmv|arte|avt|avdh|ahq|ahah|cnxv|crq|crav|cvwn|cvcv|"
    "cvff|cbyyn|cbea|cbeen|cevp|cevx|chxr|chf|chg|dhvz|encr|encv|ergne|evgny|fnybc|fngna|fpebg|"
    "frzra|frk|funt|fung|fuvg|fxnax|fynt|fyhg|fzhg|fabg|fcrez|fcvp|fgnyva|fhpx|fhfh|gnzcba|gneq|"
    "gngv|greebe|grfgv|grgn|gvg|genaa|ghzbe|gheq|int|iretn|ivetv|ibzv|ihyi|jnax|jbt|jbc|lvq|lbhc|"
    "mvmv|mbo", "rot13"))


def rude(text):
    return RUDE.search(text.lower()) is not None


def spell(rng):
    return "".join(rng.choice(ONSETS) + rng.choice(VOWELS) + rng.choice(CODAS) for _ in range(2))


class Maker:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.drawn, self.used = set(), set()
        self.next_id = {1: 0, 2: 0, 3: 0}
        self.towns = {(c, r): [self.word() for _ in range(6)] for c, spec in COUNTRIES.items() for r in spec["regions"]}

    def word(self):
        """A pronounceable invented word that has not been used before."""
        while True:
            w = spell(self.rng)
            if len(w) >= 5 and w not in self.drawn:
                self.drawn.add(w)
                return self.fit(w).title()

    def fit(self, word):
        """The word, or another of the same length if it is rude, alone or with a trade joined to it as in a web address.

        The other word has a random generator of its own, so everything drawn after it stays the same.
        """
        other, w = random.Random(word), word
        while len(w) != len(word) or w in self.used or any(rude(w + trade) for trade in TRADES):
            w = spell(other)
        self.used.add(w)
        return w

    def new_id(self, src):
        self.next_id[src] += 1
        return f"S{src}-FAKE{self.next_id[src]:06d}"

    def business(self, country, same_name_as=None):
        rng, spec = self.rng, COUNTRIES[country]
        region = rng.choice(list(spec["regions"]))
        name = same_name_as or {"brand": self.word(), "trade": rng.choice(spec["trades"])}
        return {"country": country, "brand": name["brand"], "trade": name["trade"],
                "legal": rng.choice(list(spec["legal"])), "num": rng.randint(1, 1999), "street": self.word(),
                "kind": rng.choice(list(spec["streets"])), "town": rng.choice(self.towns[country, region]),
                "region": region}

    @staticmethod
    def name(b):
        return f"{b['brand']} {b['trade']} {b['legal']}"

    @staticmethod
    def address(b):
        return COUNTRIES[b["country"]]["shape"].format(**b)

    def typo(self, s):
        """One letter lost, or two swapped. A typo that would be rude moves to the next letter."""
        i, lost = self.rng.randrange(1, len(s) - 1), self.rng.random() < 0.5
        for i in (*range(i, len(s) - 1), *range(1, i)):
            t = s[:i] + s[i + 1:] if lost else s[:i] + s[i + 1] + s[i] + s[i + 2:]
            if not rude(t):
                return t
        return s

    def noisy_name(self, b):
        rng, spec = self.rng, COUNTRIES[b["country"]]
        r = rng.random()
        if r < 0.03:
            return f"{self.word()} {self.word()}"  # renamed: only the address still matches
        if r < 0.08:
            return f"www.{b['brand']}{b['trade']}.test".lower().replace(" ", "-")  # .test is a reserved domain
        brand = self.typo(b["brand"]) if rng.random() < 0.15 else b["brand"]
        legal = rng.choice([b["legal"], b["legal"], "", *spec["legal"][b["legal"]]])
        words = [legal, brand, b["trade"]] if rng.random() < 0.1 else [brand, b["trade"], legal]
        name = " ".join(w for w in words if w)
        if b["country"] == "India" and rng.random() < 0.15:
            name = " ".join(NATIVE_WORDS.get(w, w) for w in f"{brand} {b['trade']} {b['legal']}".split())
        if rng.random() < 0.3:
            name = name.upper()
        return name.replace(" ", "  ", 1) if rng.random() < 0.05 else name

    def noisy_address(self, b):
        rng, spec = self.rng, COUNTRIES[b["country"]]
        if rng.random() < 0.08:
            return rng.choice(["", "nan"])
        a = dict(b)
        if rng.random() < 0.5:
            a["kind"] = spec["streets"][b["kind"]]
        if rng.random() < 0.3:
            a["region"] = spec["regions"][b["region"]]
        parts = self.address(a).split(", ")
        if rng.random() < 0.1:
            parts.pop(-2)  # the town is missing
        if rng.random() < 0.1:
            parts.insert(-1, "N/A")
        if rng.random() < 0.1:
            parts = parts[-1:] + parts[:-1]
        text = ", ".join(parts)
        if rng.random() < 0.3:
            text = text.upper()
        return "##" + text if rng.random() < 0.05 else text

    def split(self, countries, n):
        """n Source 1 businesses, their noisy Source 2/3 copies, and lookalikes that match nothing."""
        rng = self.rng
        rows, truth, made = {1: [], 2: [], 3: []}, [], {c: [] for c in countries}

        def pool(b):
            src = rng.choice([2, 3])
            rows[src].append((self.new_id(src), self.noisy_name(b), self.noisy_address(b), b["country"]))
            return rows[src][-1][0]

        for i in range(n):
            country = countries[i % len(countries)]
            # Some businesses share a name and differ only in the address.
            b = self.business(country, rng.choice(made[country]) if made[country] and rng.random() < 0.2 else None)
            made[country].append(b)
            s1 = self.new_id(1)
            rows[1].append((s1, self.name(b), self.address(b), country))
            copies = 0 if rng.random() < 0.06 else rng.choice([1, 2, 2, 3, 3, 4, 5])
            truth.append((s1, ",".join(pool(b) for _ in range(copies))))
            if rng.random() < 0.15:  # a nearby branch: one more word in the name, another house number
                near = {**b, "trade": f"{b['trade']} {rng.choice(QUALIFIERS)}", "num": b["num"] + rng.randint(1, 30)}
                for _ in range(rng.randint(1, 2)):
                    pool(near)
            if rng.random() < 0.1:  # another business at the same address
                pool({**b, "brand": self.word()})
            for _ in range(rng.choice([0, 1, 1, 2])):  # unrelated records
                pool(self.business(country))
        for r in rows.values():
            rng.shuffle(r)
        return rows, truth


def write_tsv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in (header, *rows):
            f.write("\t".join(row) + "\n")


def make(out, n_train=2400, n_test=600, seed=0):
    out, maker = Path(out), Maker(seed)
    for split, countries, n in (("train", ["US", "India"], n_train), ("test", ["US", "India", "France"], n_test)):
        rows, truth = maker.split(countries, n)
        for src, r in rows.items():
            write_tsv(out / split / f"{split}_source{src}.tsv", HEADER, r)
        # The real test split has no ground truth; here it lets the run report a score.
        write_tsv(out / split / f"{split}_ground_truth.tsv", ("source1_entity_id", "matched_entity_ids"), truth)
        print(f"{split}: " + " ".join(f"S{src}={len(r):,}" for src, r in rows.items()) + " made-up records")
    (out / "MADE_UP_DATA.txt").write_text(NOTE, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Write a small made-up dataset for smoke tests")
    ap.add_argument("--out", default="../dataset_made_up")
    ap.add_argument("--n-train", type=int, default=2400)
    ap.add_argument("--n-test", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    make(a.out, a.n_train, a.n_test, a.seed)


if __name__ == "__main__":
    main()
