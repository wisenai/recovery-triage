"""Phase B runner: live Qwen2.5-7B (Ollama) on SciAgentGym tasks, 4 arms.

Usage:  <venv-python> run_phaseB.py [--reps N] [--smoke]

Appends one JSON line per episode to data/phaseB_episodes_<model>.jsonl and skips
episodes already present, so an interrupted overnight run resumes cleanly.
Each episode line embeds its harvested failure events (real-run failure
logs for the sim-to-real retraining check).
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time
import zlib

import numpy as np

import controller as ctl
from sciagentgym_tasks import load_runnable_tasks
from orchestrator_baseline import policy_rule_orchestrator
import live_agent as la

def _slug(m):
    import re as _re
    return _re.sub(r"[^a-z0-9]+", "-", m.lower()).strip("-")

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--smoke", action="store_true", help="1 task, 1 rep, 2 arms")
ap.add_argument("--parallel", type=int,
                default=4 if la.BACKEND == "openrouter" else 1)
args = ap.parse_args()

EP_FILE = f"data/phaseB_episodes_{_slug(la.MODEL)}.jsonl"
print(f"backend: {la.BACKEND}  model: {la.MODEL}  parallel: {args.parallel}  "
      f"cost cap: ${la.MAX_USD}  episodes: {EP_FILE}")
with contextlib.redirect_stdout(io.StringIO()):
    tasks = load_runnable_tasks()
print(f"{len(tasks)} tasks loaded")

print("training controller on phase-1 synthetic logs...")
rng = np.random.default_rng(7)
snaps = ctl.collect_snapshots(rng, "A", 3000)
labels = [ctl.label_snapshot(rng, s)[0] for s in snaps]
model = ctl.Controller("full").fit([s.obs for s in snaps], labels)
ctl_policy = model.policy()

ARMS = {
    "native": None,
    "controller": ctl_policy,
    "rules": policy_rule_orchestrator(),
    "llm_sup": la.make_llm_supervisor(),
    "controller_defer": ctl_policy,   # abort -> surface error to agent
}
if os.environ.get("PHASEB_ARMS"):
    keep = os.environ["PHASEB_ARMS"].split(",")
    ARMS = {k: v for k, v in ARMS.items() if k in keep}

if args.smoke:
    tasks = tasks[:1]
    args.reps = 1
    ARMS = {k: ARMS[k] for k in ("native", "controller")}

os.makedirs("results", exist_ok=True)
done = set()
if os.path.exists(EP_FILE):
    for line in open(EP_FILE):
        try:
            e = json.loads(line)
            done.add((e["arm"], e["task_id"], e["rep"]))
        except json.JSONDecodeError:
            pass
print(f"{len(done)} episodes already done; resuming")

t0 = time.time()
pending = [(arm, task, rep)
           for rep in range(args.reps)
           for arm in ARMS
           for task in tasks
           if (arm, task["id"], rep) not in done]
total = len(ARMS) * len(tasks) * args.reps
n = len(done)
print(f"{len(pending)} episodes to run")

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
wlock = threading.Lock()


def run_one(arm, task, rep):
    key = (arm, task["id"], rep)
    erng = np.random.default_rng(zlib.crc32(repr(key).encode()))
    try:
        res = la.run_episode(erng, task, arm, decide=ARMS[arm])
    except Exception as e:
        res = dict(error=f"episode crashed: {type(e).__name__}: {e}",
                   success=False)
    res.update(arm=arm, task_id=task["id"], rep=rep,
               subject=task["subject"], gold_len=len(task["chain"]),
               model=la.MODEL)
    return res


with open(EP_FILE, "a") as out, ThreadPoolExecutor(args.parallel) as pool:
    futs = {pool.submit(run_one, a, t, r): (a, t, r) for a, t, r in pending}
    for fut in as_completed(futs):
        res = fut.result()
        with wlock:
            out.write(json.dumps(res) + "\n")
            out.flush()
            n += 1
            el = time.time() - t0
            c = la.COST
            print(f"[{n}/{total}] {res['arm']:10s} task={res['task_id']:<4} "
                  f"rep={res['rep']} success={res.get('success')} "
                  f"calls={res.get('calls')} inj={res.get('injected')} "
                  f"err={res.get('error', '')[:40]} "
                  f"(${c['usd']:.2f}, {c['cache_hits']} cached, "
                  f"{el/60:.1f} min)", flush=True)

c = la.COST
print(f"\ntotal spend: ${c['usd']:.2f}  api calls: {c['calls']}  "
      f"cache hits: {c['cache_hits']}  tokens: {c['prompt_toks']}+{c['compl_toks']}")
print("done. summarize with: python3 summarize_phaseB.py")
