"""
regen8_v2_parallel.py  -  runs the 'probe' and 'metrics' steps of regen8_v2.py on several CPU cores.

Nothing in the analysis changes. Each worker calls exactly the same functions as regen8_v2.py
(output -> audit.window_pairs for the probe; audit_q1.intrusive for the metrics) on one recording, in float64,
and the results are put back in the original recording order. Only the work is shared out over cores.
The PANNs embedding still runs on the GPU and the probe fit is unchanged.
Results go to the same regen8_v2_results.json, and both steps resume where they stopped.

    python regen8_v2_parallel.py probe   [workers]     # default 4 workers
    python regen8_v2_parallel.py metrics [workers]
    python regen8_v2_parallel.py stats                 # same as regen8_v2.py stats

Put this file next to regen8_v2.py.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import regen8_v2 as R          # noqa: E402

A, log = R.A, R.log


# ───────────── worker functions (top level, so Windows can start them in new processes) ─────────────
def _pairs(job):
    it, system = job
    if system == "metricgan":
        import audit_q1  # noqa: F401  (registers the MetricGAN+ system, as regen8_v2 does)
    import audit_q1 as Q
    return A.window_pairs(*R.output(it, system), R.SR, Q.MODE)[0]


def _metric_row(job):
    it, ref_path, peak = job
    import soundfile as sf
    import audit_q1 as Q
    d = Q.load16(ref_path)
    ref = np.concatenate([np.zeros(peak), d])[:len(d)]
    sig = {"raw": sf.read(it["raw"])[0], "oracle": sf.read(it["oracle"])[0]}
    for s in R.METRIC_SYSTEMS[1:]:
        sig[s] = R.processed(it, s)
    m = min([len(ref)] + [len(v) for v in sig.values()])
    row = dict(rt60=it["rt60"], gain=it["gain"], source=it["source"], base=f"{it['rt60']}_{it['source']}")
    for lab, v in sig.items():
        for mk, val in Q.intrusive(ref[:m], np.asarray(v[:m], dtype=np.float64)).items():
            row[f"{lab}|{mk}"] = val
    return row


# ───────────────────────────── commands ─────────────────────────────
def cmd_probe(workers):
    import pandas as pd
    import audit_q1 as Q
    st = R.init()
    items, _ = R.corpus(A.datasets(), st)
    for system in R.SYSTEMS:
        if system in R.load().get("probe", {}):
            log(f"probe | {system}: already done, skipped")
            continue
        log(f"\n=== probe | {system} | window pairs on {workers} cores ===")
        with ProcessPoolExecutor(max_workers=workers) as ex:
            ppr = list(ex.map(_pairs, [(it, system) for it in items], chunksize=4))
        log(f"   {len(ppr)} recordings ready; embedding (GPU) and probe fit")
        E, y, rec, grp = Q.embed_pairs(f"{R.TAG}|{system}", ppr, R.SR, groups_of_rec=[it["source"] for it in items])
        r = Q.probe(E, y, rec, grp)
        rows = Q.synthetic_rows_from_probe(r, items)
        df = pd.DataFrame(rows)
        st = R.load()
        st.setdefault("probe", {})[system] = dict(
            mean=r["mean"], per_recording_table=rows,
            rt60_means={str(rt): float(df[df.rt60 == rt].acc.mean()) for rt in R.cfg["rt60_levels"]},
            gain_means={str(g): float(df[df.gain == g].acc.mean()) for g in R.cfg["noise_gain_levels"]},
            stats=A.synthetic_stats(df))
        R.save(st)
        log(f"probe | {system}: mean {r['mean']:.4f}")


def cmd_metrics(workers):
    st = R.init()
    ds = A.datasets()
    items, info = R.corpus(ds, st)
    pool = {os.path.basename(p): p for p in ds["set_a"] + ds["set_b"]}
    srcs = R.load()["assignment"]["sources"]
    rows = st.setdefault("metric_rows", [])
    done = {(r["rt60"], r["gain"], r["source"]) for r in rows}
    todo = [it for it in items if (it["rt60"], it["gain"], it["source"]) not in done]
    log(f"metrics: {len(rows)} done, {len(todo)} to do, on {workers} cores")
    jobs = [(it, pool[srcs[it["source"]]], info[str(it["rt60"])]["peak"]) for it in todo]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, row in enumerate(ex.map(_metric_row, jobs, chunksize=2), 1):   # results come back in item order
            rows.append(row)
            if k % 10 == 0:
                R.save(st)
                log(f"   metrics {len(rows)}/{len(items)}")
    R.save(st)
    log(f"metrics: {len(rows)}/{len(items)} done")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if cmd == "probe":
        cmd_probe(n)
    elif cmd == "metrics":
        cmd_metrics(n)
    elif cmd == "stats":
        R.cmd_stats()
    else:
        sys.exit(__doc__)
