"""Replay dynamics sweep: does the Table-1 policy ranking survive changes to
the injector's authored constants? CPU-only."""
import itertools, json
import numpy as np
import env as sim_env
import controller as ctl
from run_gym_pilot import evaluate as gym_eval  # not used; we sweep the fast sim
import env

rng = np.random.default_rng(7)
snaps = ctl.collect_snapshots(rng, "A", 3000)
labels = [ctl.label_snapshot(rng, s)[0] for s in snaps]
model = ctl.Controller("full").fit([s.obs for s in snaps], labels)
from orchestrator_baseline import policy_rule_orchestrator

def run(policy_factory, seed=123, n=1500):
    r = np.random.default_rng(seed)
    res = [env.run_episode(r, policy_factory(r), "A") for _ in range(n)]
    succ = np.mean([e.success for e in res])
    steps = np.mean([e.total_steps for e in res])
    return succ, steps, (1 - succ) + 0.05 * steps

CONFIGS = list(itertools.product([0.3, 0.7], [0.3, 0.7], [0.5, 0.9]))
out = {}
for p_trans, p_alt, p_switch in CONFIGS:
    env.RETRY_SUCCESS[env.TRANSIENT] = p_trans
    env.P_ALT_EXISTS = p_alt
    env.SWITCH_SUCCESS[env.STRUCTURAL] = p_switch
    row = {}
    for name, f in [("native", lambda r: env.policy_default_agent(r)),
                    ("rules", lambda r: policy_rule_orchestrator()),
                    ("controller", lambda r: model.policy()),
                    ("always_retry", lambda r: env.policy_always("retry"))]:
        s, st, loss = run(f)
        row[name] = round(loss, 3)
    ranking = sorted(row, key=row.get)
    out[f"trans={p_trans},alt={p_alt},switch={p_switch}"] = {
        "loss": row, "best": ranking[0],
        "controller_beats_rules": row["controller"] < row["rules"],
        "controller_beats_native": row["controller"] < row["native"]}
    print(f"trans={p_trans} alt={p_alt} switch={p_switch}: "
          + " ".join(f"{k}={v}" for k, v in row.items())
          + f"  best={ranking[0]}")
json.dump(out, open("results/dynamics_sweep.json", "w"), indent=2)
print("wrote results/dynamics_sweep.json")
