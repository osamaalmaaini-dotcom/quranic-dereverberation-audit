"""One entry point for every audio analysis of the study.

    python reproduce.py all          run every step below, in order (hours; needs the audio and a GPU)
    python reproduce.py <step>       run one step: audit, analysis, windows, grouping, session,
                                     corpus8, corpus24, corpus24b, swap

Paths to the audio are set in code/study_config.py (or the PRIMARY_DIR / AQQD_DIR environment
variables). Fresh results are written to results/ (or OUTPUT_DIR); the archived results are in data/.
Every step is resumable.
"""
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(REPO, "code")
PY = sys.executable

STEPS = {
    "audit": [("audit.py", c) for c in ("verify", "phase3", "phase2", "phase4", "phase5",
                                         "phase6", "phase7", "phase8", "phase9")]
             + [("audit_q1.py", c) for c in ("stage4ctx", "panns", "synth", "dnsmos", "asr",
                                              "suppdata", "generality")],
    "analysis": [("../analysis/" + s + ".py", None) for s in ("phase1_padding", "phase2_reverb",
                                                               "phase3_stats", "phase3b_binomial")],
    "windows": [("aqqd_windows.py", None)],
    "grouping": [("grouping_check.py", c) for c in ("cnn", "probe", "stats")],
    "session": [("session_generality.py", c) for c in ("energy", "cnn", "probe", "stats")],
    "corpus8": [("regen8_v2.py", c) for c in ("check", "corpus", "cnn", "probe", "metrics", "stats")],
    "corpus24": [("replication24.py", c) for c in ("select", "corpus", "cnn", "probe", "stats")],
    "corpus24b": [("dereverb24.py", c) for c in ("select", "corpus", "wave", "cnn", "probe", "stats")],
    "swap": [("estimator_swap.py", c) for c in ("check", "cnn", "probe", "stats")],
}
ORDER = ["audit", "analysis", "windows", "grouping", "session", "corpus8", "corpus24", "corpus24b", "swap"]


def run_step(name):
    for script, cmd in STEPS[name]:
        args = [PY, script] + ([cmd] if cmd else [])
        print("\n>>>", " ".join(args), flush=True)
        subprocess.run(args, cwd=CODE, check=True)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "all":
        for s in ORDER:
            run_step(s)
    elif step in STEPS:
        run_step(step)
    else:
        sys.exit(__doc__)
