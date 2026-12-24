#!/usr/bin/env python
"""Download the public text used for calibration and testing, at pinned revisions.

  python texts.py --out DATADIR

WikiText-2 (Salesforce/wikitext) and OPUS-100 (Helsinki-NLP/opus-100). The code sample is not downloaded: the modules
listed below are copied from the standard library of the running interpreter (CPython 3.12.3 in the published runs).
"""
import argparse, json, os, sysconfig
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

WIKI, OPUS = "b08601e04326c79dfdd32d625aee71d232d685c3", "805090dc28bf78897da9641cdf08b61287580df9"
LANGS = ("he", "ar", "zh", "ru", "fr", "de", "es", "ja", "hi", "tr")
CODE = {"calib": ["heapq.py", "textwrap.py", "csv.py", "bisect.py", "fractions.py"],
        "test": ["shlex.py", "sched.py", "graphlib.py", "queue.py"]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for split in ("train", "test"):
        p = hf_hub_download("Salesforce/wikitext", f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet", repo_type="dataset", revision=WIKI)
        open(os.path.join(a.out, f"wiki_{split}.txt"), "w", encoding="utf-8").write("".join(pq.read_table(p).column("text").to_pylist()))
    for l in LANGS:
        pair = "-".join(sorted(("en", l)))
        for split in ("validation", "test"):
            p = hf_hub_download("Helsinki-NLP/opus-100", f"{pair}/{split}-00000-of-00001.parquet", repo_type="dataset", revision=OPUS)
            open(os.path.join(a.out, f"opus_{split}_{l}.txt"), "w", encoding="utf-8").write(
                "\n".join(r[l] for r in pq.read_table(p).column("translation").to_pylist()))
    lib = sysconfig.get_paths()["stdlib"]
    json.dump({k: [open(os.path.join(lib, n), encoding="utf-8").read() for n in v] for k, v in CODE.items()},
              open(os.path.join(a.out, "code.json"), "w"))
    print("wrote", a.out, "from", lib)
