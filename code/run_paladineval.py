"""Open-loop evaluation on REAL PALADIN/ToolBench failure events.

16k failure events extracted from PALADIN's released 50k-trajectory dataset:
real injected API errors and the recovery action the annotated (expert /
recovery-competent) trajectory actually took next. Question: can a lightweight
frozen classifier reproduce that decision — i.e. distill the retry/switch/abort
part of PALADIN's recovery policy without any fine-tuning?

Split is BY TRAJECTORY (error texts repeat heavily across the dataset).
No LLM calls anywhere.
"""

import json
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix

import env as sim_env
import controller as ctl
from paladin_baseline import policy_paladin_retrieval

rng = np.random.default_rng(3)

events = [json.loads(l) for l in open("data/paladin_events.jsonl")]
print(f"{len(events)} events")

# observation objects compatible with the Controller
def to_obs(e):
    # ToolBench agents virtually always had alternative tools available
    return sim_env.FailureObservation(
        e["error_text"], e["retries_so_far"], e["steps_used_frac"], True)

obs = [to_obs(e) for e in events]
y = np.array([e["label"] for e in events])
traj = np.array([e["traj_id"] for e in events])

# trajectory-level 80/20 split
uniq = np.unique(traj)
test_traj = set(rng.choice(uniq, size=len(uniq) // 5, replace=False).tolist())
te = np.array([t in test_traj for t in traj])
tr = ~te
print(f"train events: {tr.sum()}, test events: {te.sum()}")

def report(name, pred, yt):
    acc = float(np.mean(pred == yt))
    mf1 = f1_score(yt, pred, average="macro")
    per = {c: float(np.mean(pred[yt == c] == c)) for c in ("retry", "switch", "abort")}
    print(f"  {name:34s} acc={acc:.3f}  macroF1={mf1:.3f}  "
          f"recall retry/switch/abort = {per['retry']:.2f}/{per['switch']:.2f}/{per['abort']:.2f}")
    return {"acc": acc, "macro_f1": float(mf1), "recall": per}

results = {}
yt = y[te]
obs_te = [o for o, m in zip(obs, te) if m]

print("\n== predicting the annotated recovery action (real ToolBench errors) ==")
# 1. majority class
maj = np.array([max(set(y[tr]), key=list(y[tr]).count)] * te.sum())
results["majority"] = report("majority class", maj, yt)

# 2. PALADIN's own retrieval mechanism (frozen keyword matching -> action)
pol = policy_paladin_retrieval()
pal = np.array([pol(o) for o in obs_te])
results["paladin_retrieval"] = report("PALADIN keyword retrieval", pal, yt)

# 3. our controller trained on SYNTHETIC sim only (zero-shot on real errors)
srng = np.random.default_rng(7)
snaps = ctl.collect_snapshots(srng, "A", 3000)
slabels = [ctl.label_snapshot(srng, s)[0] for s in snaps]
zs = ctl.Controller("full").fit([s.obs for s in snaps], slabels)
results["ours_zeroshot_synthetic"] = report(
    "ours, zero-shot (synthetic-trained)", zs.predict(obs_te), yt)

# 4. our controller trained on the real PALADIN training split
obs_tr = [o for o, m in zip(obs, tr) if m]
for mode in ("full", "text_only", "context_only"):
    m = ctl.Controller(mode).fit(obs_tr, y[tr])
    results[f"ours_{mode}"] = report(f"ours, trained on PALADIN logs ({mode})",
                                     m.predict(obs_te), yt)

full = ctl.Controller("full").fit(obs_tr, y[tr])
cm = confusion_matrix(yt, full.predict(obs_te), labels=["retry", "switch", "abort"])
print("\nconfusion (rows=true retry/switch/abort):\n", cm)

with open("results/paladineval_results.json", "w") as f:
    json.dump({"n_events": len(events), "n_test": int(te.sum()),
               "label_dist": {c: int((y == c).sum()) for c in ("retry", "switch", "abort")},
               "results": results,
               "confusion_full": cm.tolist()}, f, indent=2)
print("\nwrote results/paladineval_results.json")
