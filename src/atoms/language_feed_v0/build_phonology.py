# -*- coding: utf-8 -*-
"""Extract Chinese phonology atoms (initials/finals/tones) from real CC-CEDICT
pinyin. Candidate atoms, needs review; not automatically merged; no release."""
import gzip, json, re, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINYIN_RE = re.compile(r"^([a-zA-Züv:]+)([1-5])$")
INITIALS = ["zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k",
            "h", "j", "q", "x", "r", "z", "c", "s", "y", "w"]


def parse_syllable(s):
    s = s.strip().lower().replace("u:", "ü").replace("v", "ü")
    m = PINYIN_RE.match(s)
    if not m: return None
    base, tone = m.group(1), int(m.group(2))
    # remove common tone marks if any (CEDICT is numbered, but be tolerant)
    for k, v in {"ā": "a", "á": "a", "ǎ": "a", "à": "a", "ē": "e", "é": "e",
                 "ě": "e", "è": "e", "ī": "i", "í": "i", "ǐ": "i", "ì": "i",
                 "ō": "o", "ó": "o", "ǒ": "o", "ò": "o", "ū": "u", "ú": "u",
                 "ǔ": "u", "ù": "u", "ǖ": "ü", "ǘ": "ü", "ǚ": "ü", "ǜ": "ü"}.items():
        base = base.replace(k, v)
    ini = ""
    for x in INITIALS:
        if base.startswith(x):
            ini = x; break
    fin = base[len(ini):] if ini else base
    return ini, fin, tone


def main():
    counts = {"ini": Counter(), "fin": Counter(), "tone": Counter()}
    entries = 0; syllables = 0; bad = 0
    with gzip.open(HERE / "cedict_entries.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            e = json.loads(line); entries += 1
            for part in e["pinyin"].split():
                p = parse_syllable(part)
                if p is None:
                    bad += 1; continue
                ini, fin, tone = p
                syllables += 1
                if ini: counts["ini"][ini] += 1
                counts["fin"][fin] += 1
                counts["tone"][tone] += 1
    rows = []
    for ini, n in counts["ini"].most_common():
        rows.append({"id": "lang.phoneme.initial." + ini, "domain": "language", "modality": "language",
                     "kind": "phoneme", "name": ini, "statement": f"拼音声母 {ini}（最小音段候选）",
                     "atomic": True, "can_split_into": [], "status": "needs_review",
                     "source": "CC-CEDICT pinyin", "source_ref": "cedict_entries.jsonl.gz", "notes": f"count={n}; y/w 按拼写声母处理"})
    for fin, n in counts["fin"].most_common():
        rows.append({"id": "lang.phoneme.final." + fin, "domain": "language", "modality": "language",
                     "kind": "phoneme", "name": fin, "statement": f"拼音韵母 {fin}（最小音段候选）",
                     "atomic": True, "can_split_into": [], "status": "needs_review",
                     "source": "CC-CEDICT pinyin", "source_ref": "cedict_entries.jsonl.gz", "notes": f"count={n}"})
    for tone, n in counts["tone"].most_common():
        rows.append({"id": "lang.phoneme.tone.%d" % tone, "domain": "language", "modality": "language",
                     "kind": "phoneme", "name": "tone%d" % tone, "statement": f"声调 {tone}（1阴平/2阳平/3上声/4去声/5轻声）",
                     "atomic": True, "can_split_into": [], "status": "needs_review",
                     "source": "CC-CEDICT pinyin", "source_ref": "cedict_entries.jsonl.gz", "notes": f"count={n}"})
    with open(HERE / "language_phonology_atoms.jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    inv = {"entries": entries, "syllables": syllables, "bad_pinyin": bad,
           "initials": counts["ini"].most_common(), "finals": counts["fin"].most_common(),
           "tones": [(str(k), v) for k, v in counts["tone"].most_common()],
           "atom_candidates": len(rows), "status": "phoneme candidates; source=CC-CEDICT pinyin; needs review; not merged into validated atom table"}
    (HERE / "phonology_inventory.json").write_text(json.dumps(inv, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"entries": entries, "syllables": syllables, "bad": bad,
                      "initials": len(counts["ini"]), "finals": len(counts["fin"]),
                      "tones": len(counts["tone"]), "atoms": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
