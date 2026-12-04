"""Summarize the live episodes (data/phaseB_episodes_*.jsonl) per arm."""

import json
from collections import defaultdict

import numpy as np

import glob, sys
files = sys.argv[1:] or sorted(glob.glob("data/phaseB_episodes*.jsonl"))
eps = [json.loads(l) for f in files for l in open(f)]
print("files:", files)
print(f"{len(eps)} episodes, model={eps[0].get('model') if eps else '?'}")

by_arm = defaultdict(list)
for e in eps:
    by_arm[e["arm"]].append(e)

STEP_COST = 0.05
rows = {}
for arm, es in sorted(by_arm.items()):
    succ = np.array([bool(e.get("success")) for e in es], float)
    calls = np.array([e.get("calls", 0) for e in es], float)
    wasted = np.array([e.get("wasted", e.get("calls", 0)) for e in es], float)
    toks = np.array([e.get("tokens", 0) for e in es], float)
    inj = np.array([e.get("injected", 0) for e in es], float)
    org = np.array([e.get("organic", 0) for e in es], float)
    n = len(es)
    br = np.random.default_rng(5)
    idx = br.integers(0, n, size=(1000, n))
    s_ci = np.percentile(succ[idx].mean(1), [2.5, 97.5])
    loss = (1 - succ) + STEP_COST * calls
    rows[arm] = dict(n=n, success=succ.mean(), s_ci=s_ci, calls=calls.mean(),
                     wasted=wasted.mean(), tokens=toks.mean(),
                     inj=inj.mean(), org=org.mean(), loss=loss.mean())
    print(f"  {arm:12s} n={n:4d} success={succ.mean():.3f} "
          f"[{s_ci[0]:.3f},{s_ci[1]:.3f}]  calls={calls.mean():.1f}  "
          f"wasted={wasted.mean():.2f}  tok/ep={toks.mean():.0f}  "
          f"inj/ep={inj.mean():.2f}  organic/ep={org.mean():.2f}")

if rows:
    ref = min(rows.values(), key=lambda r: r["loss"])["loss"]
    print("\nERR (loss vs best arm, lambda_c=0.05 on calls):")
    for arm, r in sorted(rows.items(), key=lambda kv: kv[1]["loss"]):
        print(f"  {arm:12s} {r['loss'] - ref:+.3f}")

n_flog = sum(len(e.get("failure_events", [])) for e in eps)
print(f"\nharvested failure events: {n_flog}")
