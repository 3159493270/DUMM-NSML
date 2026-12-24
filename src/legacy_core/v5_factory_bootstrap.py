# -*- coding: utf-8 -*-
"""Build factory toy v5 checkpoints: model weights + EMPTY local NSML pages,
no assistant/teacher/external NSML/RAG files. Toy only.
"""
import json, os, torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "nsml_reload_ckpts")
FACT = os.path.join(HERE, "factory_toy_v5")
SEEDS = [20262901, 20262902, 20262903]


def main():
    os.makedirs(FACT, exist_ok=True)
    files = []
    for seed in SEEDS:
        src = os.path.join(SRC, "seed_%d.pt" % seed)
        ckpt = torch.load(src, map_location="cpu")
        sd = ckpt["state_dict"]
        sd["nsml_pages"] = torch.full((8000, 8), -1, dtype=torch.long)
        sd["nsml_count"] = torch.zeros(1, dtype=torch.long)
        sd["mem_field"] = torch.zeros(8, dtype=torch.long)
        dst = os.path.join(FACT, "seed_%d.pt" % seed)
        torch.save({"seed": seed, "t2_seed": ckpt.get("t2_seed"), "state_dict": sd}, dst)
        files.append(os.path.basename(dst))
    manifest = {
        "model": "DUMM-toy-v5-factory",
        "assistant": "none",
        "teacher": "none",
        "external_nsml": False,
        "rag": False,
        "nsml_initial": "empty (nsml_count=0, nsml_pages all -1)",
        "files": files + ["factory_manifest.json"],
        "note": "toy factory artifact; 386,977+arc; NOT 6.8M/full T3/T4/T5/release; no Qwen/assistant/teacher",
    }
    with open(os.path.join(FACT, "factory_manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(json.dumps({"factory_dir": os.path.basename(FACT), "files": manifest["files"],
                      "size_bytes": sum(os.path.getsize(os.path.join(FACT, x)) for x in manifest["files"])},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
