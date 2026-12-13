"""
aqqd_windows.py  -  counts the 4-s analysis windows of every AQQD recording (Set A and Set B).

Why. The binomial model of window correctness and the zero-padding check need, for each recording,
the number of windows and whether it was zero-padded. Both depend only on the length of the audio.
This script reads lengths only; it trains nothing and changes no result.

    python aqqd_windows.py

Writes aqqd_windows.json to OUTPUT_DIR. Put this file next to audit.py.
"""
import json
import os
import sys

import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit as A  # noqa: E402

SR = 16000
WIN, HOP = int(A.WIN_S * SR), int(A.HOP_S * SR)


def n_windows(n):
    return 1 if n < WIN else len(range(0, n - WIN + 1, HOP))


out = {}
ds = A.datasets()
for d in ("set_a", "set_b"):
    rows = []
    for i, p in enumerate(ds[d]):
        y = A.read_raw(p)[0]
        n = len(y)
        cache = os.path.join(A.CACHE, "published", d, "full_pipeline", f"{i:04d}.wav")
        if os.path.exists(cache):
            n = min(n, sf.info(cache).frames)
        rows.append(dict(file=os.path.basename(p), samples=int(n), seconds=round(n / SR, 3),
                         windows=n_windows(n), padded=bool(n < WIN), cache_used=os.path.exists(cache)))
    out[d] = rows
    print(d, "files", len(rows), "windows", sum(r["windows"] for r in rows),
          "padded", sum(r["padded"] for r in rows), "cache used", sum(r["cache_used"] for r in rows))

fp = os.path.join(A.cfg["output_dir"], "aqqd_windows.json")
with open(fp, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print("written:", fp)
