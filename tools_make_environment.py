"""Writes environment.yml from the package versions recorded by `audit_q1.py suppdata`
(the versions of the machine that produced the archived results)."""
import json
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "data", "audit_results.json"), encoding="utf-8"))
v = res["q1_v3"]["suppdata"]["package_versions"]
pip_names = {"scikit-learn": "scikit-learn", "nara_wpe": "nara_wpe", "panns_inference": "panns_inference"}
lines = ["name: quranic-audit", "channels:", "  - conda-forge", "dependencies:", f"  - python={v['python']}", "  - pip", "  - pip:"]
for k, ver in v.items():
    if k in ("python", "SRMRpy", "gammatone") or ver is None:
        continue
    lines.append(f"      - {pip_names.get(k, k)}=={ver}")
lines += ["# not on PyPI (install after creating the environment):",
          "#   pip install https://github.com/detly/gammatone/archive/master.zip",
          "#   pip install --no-deps https://github.com/jfsantos/SRMRpy/archive/master.zip",
          "# torch: install the CUDA build that matches your driver, same version as above."]
open(os.path.join(REPO, "environment.yml"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
