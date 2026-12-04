"""Phase A offline evaluation on the 16k real PALADIN failure events.

Controller v2 (tool-context features) vs v1, capacity ablation (LR/GBT/MLP),
feature ablations, and the two non-learned baselines (PALADIN retrieval,
rule-based orchestrator). Trajectory-level 80/20 split as before.
Ceilings from pilot: error text alone .602, text+tool .807.
"""

import json
import time
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix

import env as sim_env
from paladin_baseline import policy_paladin_retrieval
from orchestrator_baseline import policy_rule_orchestrator
from controller2 import ControllerV2
import controller as ctl

events = [json.loads(l) for l in open("data/paladin_events.jsonl")]
rng = np.random.default_rng(3)
traj = np.array([e["traj_id"] for e in events])
uniq = np.unique(traj)
test_traj = set(rng.choice(uniq, size=len(uniq) // 5, replace=False).tolist())
te = np.array([t in test_traj for t in traj])
tr = ~te
y = np.array([e["label"] for e in events])
ev_tr = [e for e, k in zip(events, tr) if k]
ev_te = [e for e, k in zip(events, te) if k]
yt = y[te]
print(f"{len(events)} events; train {tr.sum()} / test {te.sum()}")

# honest deployable ceiling: memorize majority label per (error_text, tool)
# group FROM TRAIN ONLY, predict it on test (global majority for unseen keys)
from collections import Counter, defaultdict
groups = defaultdict(Counter)
for e, l in zip(ev_tr := [e for e, k in zip(events, tr) if k], y[tr]):
    groups[(e["error_text"], e["tool"])][l] += 1
gmaj = max(set(y[tr]), key=list(y[tr]).count)
memo_pred = np.array([
    groups[(e["error_text"], e["tool"])].most_common(1)[0][0]
    if (e["error_text"], e["tool"]) in groups else gmaj
    for e in [e for e, k in zip(events, te) if k]])
print(f"ceilings: leaky full-data text+tool .807 | "
      f"train-memorization on test: {np.mean(memo_pred == y[te]):.3f}\n")

results = {}


def report(name, pred):
    acc = float(np.mean(pred == yt))
    mf1 = float(f1_score(yt, pred, average="macro"))
    rec = {c: float(np.mean(pred[yt == c] == c)) for c in ("retry", "switch", "abort")}
    print(f"  {name:38s} acc={acc:.3f}  macroF1={mf1:.3f}  "
          f"recall r/s/a={rec['retry']:.2f}/{rec['switch']:.2f}/{rec['abort']:.2f}")
    results[name] = {"acc": acc, "macro_f1": mf1, "recall": rec}
    return pred


def to_obs(e):
    return sim_env.FailureObservation(
        e["error_text"], e["retries_so_far"], e["steps_used_frac"], True)


print("== non-learned baselines ==")
pal = policy_paladin_retrieval()
report("PALADIN keyword retrieval", np.array([pal(to_obs(e)) for e in ev_te]))
orc = policy_rule_orchestrator()
report("rule orchestrator (2606.01416 port)", np.array([orc(to_obs(e)) for e in ev_te]))
maj = max(set(y[tr]), key=list(y[tr]).count)
report("majority class", np.array([maj] * len(ev_te)))

print("\n== v1 (pilot) reference ==")
v1 = ctl.Controller("full").fit([to_obs(e) for e in ev_tr], y[tr])
report("v1: LR word-ngrams+context", v1.predict([to_obs(e) for e in ev_te]))

print("\n== v2 feature ablation (LR) ==")
for use_tool, use_hist, name in [
    (False, False, "v2: +char-ngrams only"),
    (True, False, "v2: +tool tokens"),
    (False, True, "v2: +tool history"),
    (True, True, "v2: full (tokens+history)"),
]:
    t0 = time.time()
    m = ControllerV2("lr", use_tool=use_tool, use_history=use_hist).fit(ev_tr, y[tr])
    report(name, m.predict(ev_te))

print("\n== capacity ablation (full v2 features) ==")
for model in ("lr", "gbt", "mlp"):
    t0 = time.time()
    m = ControllerV2(model).fit(ev_tr, y[tr])
    pred = report(f"v2 {model}", m.predict(ev_te))
    print(f"      ({time.time()-t0:.0f}s train+predict)")
    if model == "gbt":
        cm = confusion_matrix(yt, pred, labels=["retry", "switch", "abort"])
        results["confusion_gbt"] = cm.tolist()

with open("results/phaseA_offline.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nwrote results/phaseA_offline.json")
