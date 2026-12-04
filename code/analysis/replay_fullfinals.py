"""Reruns every live episode from the response cache and saves the agents'
full final answers (the episode logs keep only the first 400 characters).
The grading checks need the full text. Network access is blocked: a cache
miss raises an error instead of calling the API. Output goes to
results/robustness/.

Usage, from the repository root:
    python code/analysis/replay_fullfinals.py <model-id>
SCIAGENTGYM_REPO must point at a SciAgentGym checkout.
"""
import json, os, sys, zlib

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
PILOT = ROOT
OUTDIR = PILOT + "/results/robustness"
MODEL = sys.argv[1]
os.environ["PHASEB_BACKEND"] = "openrouter"
os.environ["PHASEB_MODEL"] = MODEL

sys.path.insert(0, PILOT + "/code")
os.chdir(PILOT)  # run from the repo root so data/llm_cache resolves

import numpy as np

# --- import live_agent with the final-text truncation lifted -----------------
src = open(PILOT + "/code/live_agent.py").read()
assert "final=final_text[:400]" in src
src = src.replace("final=final_text[:400]", "final=final_text[:100000]")
import types
la = types.ModuleType("live_agent_full")
la.__file__ = PILOT + "/code/live_agent.py"
sys.modules["live_agent_full"] = la
exec(compile(src, PILOT + "/code/live_agent.py", "exec"), la.__dict__)

# --- hard-block the network: cache misses must raise, never call the API -----
class _NoNet:
    def post(self, *a, **k):
        raise RuntimeError("CACHE MISS - network blocked for replay")
    def __getattr__(self, name):
        raise RuntimeError("CACHE MISS - network blocked for replay")
la.requests = _NoNet()

import controller as ctl
from sciagentgym_tasks import load_runnable_tasks
from orchestrator_baseline import policy_rule_orchestrator

import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    tasks = load_runnable_tasks()
print(f"{len(tasks)} tasks loaded; ids={[t['id'] for t in tasks]}", flush=True)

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
    "controller_defer": ctl_policy,
}

os.makedirs(OUTDIR, exist_ok=True)
OUT = OUTDIR + f"/replay_fullfinals_{MODEL.replace('/','-').replace('.','-')}.jsonl"
done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        try:
            e = json.loads(line)
            done.add((e["arm"], e["task_id"], e["rep"]))
        except json.JSONDecodeError:
            pass

n = miss = 0
with open(OUT, "a") as out:
    for rep in range(10):
        for arm in ARMS:
            for task in tasks:
                key = (arm, task["id"], rep)
                if key in done:
                    continue
                erng = np.random.default_rng(zlib.crc32(repr(key).encode()))
                try:
                    res = la.run_episode(erng, task, arm, decide=ARMS[arm])
                except Exception as e:
                    res = dict(error=f"{type(e).__name__}: {e}", success=False)
                    if "CACHE MISS" in str(e):
                        miss += 1
                rec = dict(arm=arm, task_id=task["id"], rep=rep, model=MODEL,
                           gold_len=len(task["chain"]),
                           success=res.get("success"), aborted=res.get("aborted"),
                           calls=res.get("calls"), final=res.get("final", ""),
                           error=res.get("error"))
                out.write(json.dumps(rec) + "\n")
                n += 1
                if n % 200 == 0:
                    print(f"{n} episodes", flush=True)
print(f"done: {n} episodes -> {OUT}", flush=True)
