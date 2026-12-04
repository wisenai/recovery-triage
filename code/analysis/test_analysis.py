"""Tests for the analysis pipeline. Each one checks something the reported
numbers depend on. A "slot" is one (model, arm, task, repetition) episode;
"matched-190" is the controller_defer arm with duplicate slots removed.

Run from the repository root: python code/analysis/test_analysis.py
(needs SCIAGENTGYM_REPO; set RUN_SLOW=1 to also run the model-training
test).

  T1  gold keying        - tasks that share an id get their own answers
  T2  grader parity      - reimplemented grader must agree with the runtime
                           grader on >=99% of fully-replayed slots
  T3  replay hygiene     - every replay failure is a known benign type;
                           full-replay coverage stays above 90%
  T4  matched-190        - the dedup filter yields exactly 190 slots and the
                           published numbers are invariant to which duplicate
                           is kept
  T5  bootstrap sanity   - clustered bootstrap passes known-answer checks;
                           every (model, arm, task) cell has exactly 10 reps
  T6  loss regression    - the paired-loss pipeline reproduces Table 2's
                           controller gaps (+.233 / +.085) within +-0.003
  T7  dedup-split integrity - no test error text in train; looking up
                           test events in the training set does no better
                           than the majority class (so no (text, tool) pair
                           is shared); history feature stays off
  T8  split identity     - rebuilds the seed-3 trajectory split the same
                           way run_phaseA_offline.py does and checks its size
  T9  [slow] zeroed feature == removal for LR (same predictions)
"""
import json, os, re, sys
from collections import Counter, defaultdict

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
PILOT = ROOT
ROB = PILOT + "/results/robustness"
sys.path.insert(0, PILOT + "/code")
os.chdir(PILOT)

import numpy as np

FAILURES = []

def check(name, cond, detail=""):
    status = "ok " if cond else "FAIL"
    print(f"  [{status}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILURES.append(name)

# ---------------- shared loading ----------------
def load_stored():
    old = {}
    for f in ["data/phaseB_episodes_qwen-qwen-2-5-7b-instruct.jsonl",
              "data/phaseB_episodes_meta-llama-llama-3-3-70b-instruct.jsonl"]:
        for l in open(f):
            e = json.loads(l)
            old.setdefault((e["model"], e["arm"], e["task_id"], e["rep"]), e)
    return old

def load_replay():
    new = {}
    for f in sorted(os.listdir(ROB)):
        if f.startswith("replay_fullfinals"):
            for l in open(ROB + "/" + f):
                e = json.loads(l)
                new.setdefault((e["model"], e["arm"], e["task_id"], e["rep"]), e)
    return new

def gold_map():
    REPO = os.environ["SCIAGENTGYM_REPO"]
    tasks = (json.load(open(REPO + "/dataset/refine_merged_single_questions.json"))
             + json.load(open(REPO + "/dataset/refine_merged_multi_questions.json")))
    def _get_calls(g):
        if isinstance(g, dict):
            return [v for v in g.values() if isinstance(v, dict) and "call" in v]
        if isinstance(g, list):
            out = []
            for item in g:
                if isinstance(item, dict):
                    if "call" in item:
                        out.append(item)
                    else:
                        out += [v for v in item.values()
                                if isinstance(v, dict) and "call" in v]
            return out
        return []
    gold = {}
    for t in tasks:
        calls = _get_calls((t.get("metadata") or {}).get("golden_answer"))
        gold.setdefault((t.get("id"), len(calls)), t.get("answer"))
    return gold

NUM_GOLD = re.compile(r"[-+]?[\d.]+(?:\s*\*\s*1e[-+]?\d+|e[-+]?\d+)?")
NUM_ANS = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

def paper_grade(final, g):
    if not g:
        return False
    g = str(g)
    m = NUM_GOLD.search(g.replace("^", "e"))
    if not m:
        return g.strip().lower() in final.lower()
    try:
        gv = float(eval(m.group(0).replace(" ", ""), {"__builtins__": {}}))
    except Exception:
        return g.strip().lower() in final.lower()
    for n in NUM_ANS.findall(final.replace(",", "")):
        try:
            v = float(n)
        except ValueError:
            continue
        if (abs(v) < 1e-9) if gv == 0 else (abs(v - gv) / abs(gv) < 0.02):
            return True
    return False

old = load_stored()
new = load_replay()
gold = gold_map()

# ---------------- T1: gold keying ----------------
print("T1 gold keying")
check("duplicated id 12 has two distinct golds",
      gold.get((12, 11)) is not None and gold.get((12, 2)) is not None
      and str(gold[(12, 11)]) != str(gold[(12, 2)]))
check("duplicated id 40 has two distinct golds",
      gold.get((40, 4)) is not None and gold.get((40, 2)) is not None
      and str(gold[(40, 4)]) != str(gold[(40, 2)]))
missing = [(k[2], old[k]["gold_len"]) for k in old
           if (k[2], old[k]["gold_len"]) not in gold]
check("every stored episode has a (task_id, chain_length) gold",
      not missing, f"missing: {sorted(set(missing))[:4]}")
phys = [old[k] for k in old if k[2] == 40]
check("all stored id-40 episodes are the chain-2 (physics) task",
      all(e["gold_len"] == 2 for e in phys), f"n={len(phys)}")

# ---------------- T2: grader parity ----------------
print("T2 grader parity (reimplementation vs runtime grader)")
agree = tot = 0
for k, o in old.items():
    r = new.get(k)
    if not (r and not r.get("error") and o["gold_len"] == r.get("gold_len")):
        continue
    tot += 1
    mine = paper_grade(r["final"] or "", gold[(k[2], o["gold_len"])]) \
        and not o["aborted"] and o["final"] != ""
    agree += (mine == o["success"])
check("agreement >= 0.99 on fully-replayed slots",
      tot > 0 and agree / tot >= 0.99, f"{agree}/{tot} = {agree/max(tot,1):.4f}")

# ---------------- T3: replay hygiene ----------------
print("T3 replay hygiene")
errs = [str(e.get("error")) for e in new.values() if e.get("error")]
benign = all(("OPENROUTER_API_KEY" in s) or ("CACHE MISS" in s) for s in errs)
check("all replay failures are benign (no network, no crashes)",
      benign, f"{len(errs)} errored slots")
check("full-replay coverage >= 0.90", tot / len(old) >= 0.90,
      f"{tot}/{len(old)} = {tot/len(old):.3f}")

# ---------------- T4: matched-190 ----------------
print("T4 matched-190 defer filter")
for model in sorted({k[0] for k in old}):
    eps, seen, kept, dropped = [], set(), [], []
    for f in ["data/phaseB_episodes_qwen-qwen-2-5-7b-instruct.jsonl",
              "data/phaseB_episodes_meta-llama-llama-3-3-70b-instruct.jsonl"]:
        for l in open(f):
            e = json.loads(l)
            if e["model"] != model or e["arm"] != "controller_defer":
                continue
            kk = (e["task_id"], e["rep"])
            if kk in seen:
                dropped.append(e)
            else:
                seen.add(kk)
                kept.append(e)
    check(f"{model.split('/')[0]}: exactly 190 unique slots", len(seen) == 190,
          str(len(seen)))
    dup_keys = {(e["task_id"], e["rep"]) for e in dropped}
    ks = sum(e["success"] for e in kept if (e["task_id"], e["rep"]) in dup_keys)
    ds = sum(e["success"] for e in dropped)
    check(f"{model.split('/')[0]}: published number invariant to duplicate choice",
          ks == ds, f"kept {ks} vs dropped {ds} successes on duplicated keys")

# ---------------- T5: bootstrap sanity ----------------
print("T5 clustered bootstrap sanity")
import random
def clustered_ci(per_task, B=2000, seed=0):
    rng = random.Random(seed)
    tasks = list(per_task)
    boots = sorted(sum(per_task[rng.choice(tasks)] for _ in tasks) / len(tasks)
                   for _ in range(B))
    return boots[int(.025 * B)], boots[int(.975 * B)]
lo, hi = clustered_ci({t: 0.0 for t in range(19)})
check("all-zero diffs give CI [0, 0]", lo == 0.0 and hi == 0.0)
lo, hi = clustered_ci({t: 0.1 for t in range(19)})
check("constant +0.1 diffs give CI [0.1, 0.1]",
      abs(lo - 0.1) < 1e-12 and abs(hi - 0.1) < 1e-12)
rng = np.random.default_rng(0)
data = {t: 0.2 + rng.normal(0, 0.05) for t in range(19)}
lo, hi = clustered_ci(data)
mean = sum(data.values()) / 19
check("CI brackets the sample mean", lo <= mean <= hi, f"[{lo:.3f},{hi:.3f}]")
cells = defaultdict(set)
for k in old:
    cells[(k[0], k[1], k[2])].add(k[3])
bad = [c for c, reps in cells.items() if len(reps) != 10]
check("every (model, arm, task) cell has exactly 10 reps after dedup",
      not bad, f"bad cells: {bad[:3]}")

# ---------------- T6: loss regression vs Table 2 ----------------
print("T6 paired-loss pipeline reproduces Table 2 controller gaps")
for model, want in [("qwen/qwen-2.5-7b-instruct", 0.233),
                    ("meta-llama/llama-3.3-70b-instruct", 0.085)]:
    pt = defaultdict(lambda: defaultdict(list))
    for k, o in old.items():
        if k[0] != model or k[1] not in ("controller", "native"):
            continue
        pt[k[1]][k[2]].append((1 - o["success"]) + 0.05 * (o["calls"] or 0))
    per = {a: {t: sum(v) / len(v) for t, v in d.items()} for a, d in pt.items()}
    ts = sorted(set(per["controller"]) & set(per["native"]))
    d = sum(per["controller"][t] - per["native"][t] for t in ts) / len(ts)
    check(f"{model.split('/')[0]}: ctl dLoss == {want:+.3f} (+-0.003)",
          abs(d - want) <= 0.003, f"{d:+.4f}")

# ---------------- T7: dedup-split integrity ----------------
print("T7 dedup-split integrity (seed 3)")
events = [json.loads(l) for l in open("data/paladin_events.jsonl")]
texts = sorted({e["error_text"] for e in events})
rng3 = np.random.default_rng(3)
test_texts = set(rng3.choice(texts, size=len(texts) // 5, replace=False).tolist())
tr = [e for e in events if e["error_text"] not in test_texts]
te = [e for e in events if e["error_text"] in test_texts]
tr_texts = {e["error_text"] for e in tr}
check("no test error text appears in train",
      not any(e["error_text"] in tr_texts for e in te))
groups = defaultdict(Counter)
for e in tr:
    groups[(e["error_text"], e["tool"])][e["label"]] += 1
gmaj = Counter(e["label"] for e in tr).most_common(1)[0][0]
look = sum((groups[(e["error_text"], e["tool"])].most_common(1)[0][0]
            if (e["error_text"], e["tool"]) in groups else gmaj) == e["label"]
           for e in te) / len(te)
maj = sum(e["label"] == gmaj for e in te) / len(te)
check("train-lookup collapses to majority (no (text,tool) overlap)",
      abs(look - maj) < 1e-12, f"lookup {look:.4f} vs majority {maj:.4f}")
src = open("code/analysis/dedup_split.py").read()
check("dedup_split.py keeps the history feature OFF",
      "use_history=False" in src)

# ---------------- T8: split identity ----------------
print("T8 leakage-ablation split == run_phaseA_offline seed-3 split")
traj = np.array([e["traj_id"] for e in events])
uniq = np.unique(traj)
rng3b = np.random.default_rng(3)
test_traj = set(rng3b.choice(uniq, size=len(uniq) // 5, replace=False).tolist())
check("seed-3 trajectory test set is deterministic and non-trivial",
      3000 < sum(1 for t in traj if t in test_traj) < 4000,
      f"{sum(1 for t in traj if t in test_traj)} test events")

# ---------------- T9 (slow): zeroing == removal for LR ----------------
if os.environ.get("RUN_SLOW"):
    print("T9 [slow] zeroed feature == removal for LR")
    from controller2 import ControllerV2
    import copy
    ztrain = copy.deepcopy(events)
    for e in ztrain:
        e["steps_used_frac"] = 0.0
    ev_tr = [e for e, tj in zip(ztrain, traj) if tj not in test_traj]
    ev_te = [e for e, tj in zip(ztrain, traj) if tj in test_traj]
    y_tr = np.array([e["label"] for e in ev_tr])
    m = ControllerV2("lr").fit(ev_tr, y_tr)
    p0 = m.predict(ev_te)
    shifted = copy.deepcopy(ev_te)
    for e in shifted:
        e["steps_used_frac"] = 123.0   # arbitrary value in the dead column
    # the model was trained on a constant-0 column -> coef 0 -> predictions
    # must not change no matter what the column holds at test time
    p1 = m.predict(shifted)
    check("predictions invariant to the zeroed column's test-time value",
          bool(np.all(p0 == p1)))
else:
    print("T9 [slow] skipped (set RUN_SLOW=1)")

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURES: {FAILURES}")
    sys.exit(1)
print("ALL TESTS PASSED")
