"""Pilot experiment runner. Usage: python3 run_pilot.py

Trains the controller on backbone A failure logs, then evaluates all policies
from the proposal's experimental setup on backbones A and B, reporting task
success, wasted steps, cost, success-per-step, per-failure-type breakdown,
classifier accuracy/transfer, and feature ablations. Writes results/ outputs.
"""

import json
import time
import numpy as np

import env
import controller as ctl

N_TRAIN = 3000
N_LABEL_TEST = 800
N_EPISODES = 1500
N_BOOT = 1000
SEED = 7

rng = np.random.default_rng(SEED)
t0 = time.time()

# ------------------------------------------------------------------ training
print("== collecting + labeling failure snapshots (backbone A) ==")
snaps_A = ctl.collect_snapshots(rng, "A", N_TRAIN)
labeled_A = [ctl.label_snapshot(rng, s) for s in snaps_A]
labels_A = [l[0] for l in labeled_A]
obs_A = [s.obs for s in snaps_A]
from collections import Counter
print("label distribution:", Counter(labels_A))
print("label/kind cross-tab:")
kinds = list(env.KIND_PROBS)
for k in kinds:
    c = Counter(l for s, l in zip(snaps_A, labels_A) if s.kind == k)
    print(f"  {k:18s} {dict(c)}")

models = {}
for mode in ("full", "text_only", "context_only"):
    models[mode] = ctl.Controller(mode).fit(obs_A, labels_A)
model = models["full"]

# held-out labeled sets for classifier accuracy (A) and transfer (B)
def labeled_set(backbone, n):
    snaps = ctl.collect_snapshots(rng, backbone, n)
    labs = [ctl.label_snapshot(rng, s)[0] for s in snaps]
    return [s.obs for s in snaps], labs, snaps

obs_At, labs_At, _ = labeled_set("A", N_LABEL_TEST)
obs_Bt, labs_Bt, snaps_Bt = labeled_set("B", N_LABEL_TEST)

acc = {}
for mode, m in models.items():
    acc[mode] = {
        "A_heldout": float(np.mean(m.predict(obs_At) == np.array(labs_At))),
        "B_transfer": float(np.mean(m.predict(obs_Bt) == np.array(labs_Bt))),
    }
    print(f"classifier[{mode:12s}] acc  A(held-out)={acc[mode]['A_heldout']:.3f}  "
          f"B(transfer, no retrain)={acc[mode]['B_transfer']:.3f}")

# controller retrained on B logs = transfer upper reference
snaps_B = ctl.collect_snapshots(rng, "B", N_TRAIN)
labels_B = [ctl.label_snapshot(rng, s)[0] for s in snaps_B]
model_B = ctl.Controller("full").fit([s.obs for s in snaps_B], labels_B)
acc["full_trained_on_B"] = {"B_heldout": float(np.mean(model_B.predict(obs_Bt) == np.array(labs_Bt)))}
print(f"classifier[trained-on-B ] acc  B(held-out)={acc['full_trained_on_B']['B_heldout']:.3f}")
print(f"(labeling+training took {time.time()-t0:.0f}s)")

# ---------------------------------------------------------------- evaluation
def evaluate(policy_factory, backbone, n=N_EPISODES, seed=1234):
    r = np.random.default_rng(seed)
    results = [env.run_episode(r, policy_factory(r), backbone) for _ in range(n)]
    succ = np.array([e.success for e in results], float)
    steps = np.array([e.total_steps for e in results], float)
    wasted = np.array([e.wasted_steps for e in results], float)
    # bootstrap CIs
    br = np.random.default_rng(99)
    idx = br.integers(0, n, size=(N_BOOT, n))
    s_ci = np.percentile(succ[idx].mean(1), [2.5, 97.5])
    w_ci = np.percentile(wasted[idx].mean(1), [2.5, 97.5])
    # per-failure-kind resolution rate
    kind_res = {}
    for e in results:
        for k, res in e.per_failure:
            kind_res.setdefault(k, []).append(res)
    return {
        "success": float(succ.mean()), "success_ci": [float(x) for x in s_ci],
        "wasted_steps": float(wasted.mean()), "wasted_ci": [float(x) for x in w_ci],
        "steps": float(steps.mean()),
        "success_per_step": float(succ.sum() / steps.sum()),
        "resolution_by_kind": {k: float(np.mean(v)) for k, v in kind_res.items()},
        "n_failures_per_ep": float(np.mean([e.n_failures for e in results])),
    }

POLICIES = {
    "default_agent (blind retry)": lambda r: env.policy_default_agent(r),
    "fixed_retry_cap (cap=2)":     lambda r: env.policy_fixed_cap(2),
    "always_retry":                lambda r: env.policy_always("retry"),
    "always_switch":               lambda r: env.policy_always("switch"),
    "always_abort":                lambda r: env.policy_always("abort"),
    "controller (ours)":           lambda r: model.policy(),
    "controller text_only":        lambda r: models["text_only"].policy(),
    "controller context_only":     lambda r: models["context_only"].policy(),
    "oracle (upper bound)":        lambda r: env.policy_oracle(),
}

all_results = {}
for backbone in ("A", "B"):
    print(f"\n== evaluating on backbone {backbone} ({N_EPISODES} episodes/policy) ==")
    all_results[backbone] = {}
    for name, factory in POLICIES.items():
        m = evaluate(factory, backbone)
        all_results[backbone][name] = m
        print(f"  {name:28s} success={m['success']:.3f} "
              f"[{m['success_ci'][0]:.3f},{m['success_ci'][1]:.3f}]  "
              f"wasted={m['wasted_steps']:.2f} [{m['wasted_ci'][0]:.2f},{m['wasted_ci'][1]:.2f}]  "
              f"steps={m['steps']:.1f}  succ/step={m['success_per_step']:.4f}")

# controller retrained on B, evaluated on B (transfer upper reference)
m = evaluate(lambda r: model_B.policy(), "B")
all_results["B"]["controller retrained_on_B"] = m
print(f"  {'controller retrained_on_B':28s} success={m['success']:.3f}  "
      f"wasted={m['wasted_steps']:.2f}  steps={m['steps']:.1f}  succ/step={m['success_per_step']:.4f}")

all_results["classifier_accuracy"] = acc
all_results["config"] = {
    "n_train": N_TRAIN, "n_episodes": N_EPISODES, "seed": SEED,
    "p_fail": env.P_FAIL, "retry_success": env.RETRY_SUCCESS,
    "switch_success": env.SWITCH_SUCCESS, "p_alt": env.P_ALT_EXISTS,
}

import os
os.makedirs("results", exist_ok=True)
with open("results/pilot_results.json", "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\nwrote results/pilot_results.json  (total {time.time()-t0:.0f}s)")
