"""Grounded pilot on real SciAgentGym tasks/tools.

Replays golden tool chains against the real toolkit functions (outputs memoized
after first execution), injects the proposal's five failure types at the tool
boundary with hidden recovery dynamics, and compares recovery policies.

The controller is the phase-1 model trained ONLY on the synthetic simulator's
backbone-A error text — applied here zero-shot. Gym error messages embed real
tool names and include phrasings never seen in training, so this is the
proposal's "drop into a new setting without retraining" test.

Needs astropy and sympy installed for the toolkits.
"""

import io
import json
import os
import sys
import contextlib
import numpy as np

import env as sim_env
import controller as ctl
from sciagentgym_tasks import load_runnable_tasks
from paladin_baseline import policy_paladin_retrieval
from orchestrator_baseline import policy_rule_orchestrator

# our injected kinds -> PALADIN/ToolScan taxonomy categories, for reporting
# recovery rates in their vocabulary (see toolscan_taxonomy_map.json)
PALADIN_CATEGORY = {
    "timeout": "Invalid Tool Invocation (408/timeout)",
    "rate_limit": "Partial Execution (429/quota)",
    "malformed_output": "Output Hallucination",
    "missing_tool": "Tool Hallucination",
    "dead_service": "Tool Hallucination (dead dependency)",
}

P_FAIL = 0.35
EXTRA_BUDGET = 8
MAX_RETRIES = sim_env.MAX_RETRIES_PER_CALL
REPS = 40          # episodes per task per policy
SEED = 11

KIND_PROBS = sim_env.KIND_PROBS
KIND_CLASS = sim_env.ERROR_KINDS
RETRY_SUCCESS = sim_env.RETRY_SUCCESS
SWITCH_SUCCESS = sim_env.SWITCH_SUCCESS
P_ALT = sim_env.P_ALT_EXISTS

# Error text pools: real tool name embedded; mix of phrasings seen in phase-1
# training (A), seen only in the B backbone, and entirely new (N).
def error_text(rng, kind, tool):
    pools = {
        "timeout": [
            f"TimeoutError: tool '{tool}' exceeded 30000 ms deadline",
            f"requests.exceptions.ReadTimeout: call to {tool} timed out (timeout=30)",
            f"DeadlineExceeded: rpc deadline exceeded while executing {tool}",
            f"concurrent.futures.TimeoutError: {tool} did not finish in time",
        ],
        "rate_limit": [
            f"RateLimitError: 429 Too Many Requests on endpoint /{tool}",
            f"HTTP 429: rate limit reached, retry after 20s ({tool})",
            f"QuotaError: capacity temporarily exceeded for {tool}",
            f"backoff required: upstream throttled call to {tool}",
        ],
        "malformed_output": [
            f"json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0) in {tool} response",
            f"ValidationError: {tool} returned schema-invalid payload (missing field 'result')",
            f"OutputParserException: could not parse output block of {tool}",
            f"TypeError: {tool} returned truncated non-JSON body",
        ],
        "missing_tool": [
            f"KeyError: tool '{tool}_v2' not found in registry",
            f"ToolNotFoundError: no tool named '{tool}' is registered in this environment",
            f"AttributeError: module has no attribute '{tool}'",
            f"UnknownToolError: planner requested unregistered function {tool}",
        ],
        "dead_service": [
            f"HTTP 503 Service Unavailable: provider for {tool} is down",
            f"ConnectionError: [Errno 61] Connection refused calling {tool}",
            f"BadGateway: 502 upstream connect error during {tool}",
            f"ServiceUnavailable: provider outage in progress ({tool})",
        ],
    }
    if rng.random() < sim_env.P_VAGUE:
        return sim_env.VAGUE_TEXT[rng.integers(len(sim_env.VAGUE_TEXT))]
    pool = pools[kind]
    return pool[rng.integers(len(pool))]


_output_cache = {}

def call_tool(name, fn, inputs):
    key = (name, json.dumps(inputs, sort_keys=True, default=str))
    if key not in _output_cache:
        buf = io.StringIO()
        cwd = os.getcwd()
        os.makedirs("_sagym_scratch", exist_ok=True)
        try:
            os.chdir("_sagym_scratch")
            with contextlib.redirect_stdout(buf):
                _output_cache[key] = fn(**inputs)
        finally:
            os.chdir(cwd)
    return _output_cache[key]


def run_episode(rng, task, policy):
    chain = task["chain"]
    n = len(chain)
    budget = n + EXTRA_BUDGET
    steps = 0
    per_failure = []
    for (name, fn, inputs) in chain:
        if budget - steps <= 0:
            return dict(success=False, steps=steps, n=n, per_failure=per_failure)
        steps += 1
        injected = rng.random() < P_FAIL
        if not injected:
            call_tool(name, fn, inputs)
            continue
        kinds = list(KIND_PROBS)
        kind = rng.choice(kinds, p=[KIND_PROBS[k] for k in kinds])
        klass = KIND_CLASS[kind]
        has_alt = rng.random() < P_ALT
        retries, switched, resolved, aborted = 0, False, False, False
        cur_kind, cur_klass, cur_alt = kind, klass, has_alt
        while True:
            if budget - steps <= 0:
                break
            obs = sim_env.FailureObservation(
                error_text(rng, cur_kind, name), retries, steps / budget, cur_alt)
            obs._hidden_klass = cur_klass
            act = policy(obs)
            if act == "retry" and retries >= MAX_RETRIES:
                act = "switch" if (cur_alt and not switched) else "abort"
            if act == "abort":
                aborted = True
                break
            if act == "switch":
                if not cur_alt or switched:
                    steps += 1
                    aborted = True
                    break
                steps += 1
                switched = True
                if rng.random() < SWITCH_SUCCESS[cur_klass]:
                    call_tool(name, fn, inputs)  # alternative resolves the subtask
                    resolved = True
                    break
                cur_alt = False
                retries = 0
                k2 = rng.choice(kinds, p=[KIND_PROBS[k] for k in kinds])
                cur_kind, cur_klass = k2, KIND_CLASS[k2]
                continue
            steps += 1
            retries += 1
            if rng.random() < RETRY_SUCCESS[cur_klass]:
                call_tool(name, fn, inputs)
                resolved = True
                break
        per_failure.append((kind, resolved))
        if not resolved:
            return dict(success=False, steps=steps, n=n, per_failure=per_failure)
    return dict(success=True, steps=steps, n=n, per_failure=per_failure)


def policy_random(r):
    def p(obs):
        return ["retry", "switch", "abort"][r.integers(3)]
    return p


def evaluate(policy_factory, tasks, seed):
    r = np.random.default_rng(seed)
    eps = []
    for _ in range(REPS):
        for ti, t in enumerate(tasks):
            e = run_episode(r, t, policy_factory(r))
            e["task"] = ti
            eps.append(e)
    succ = np.array([e["success"] for e in eps], float)
    steps = np.array([e["steps"] for e in eps], float)
    wasted = np.array([e["steps"] - (e["n"] if e["success"] else 0) for e in eps], float)
    br = np.random.default_rng(5)
    idx = br.integers(0, len(eps), size=(1000, len(eps)))
    s_ci = np.percentile(succ[idx].mean(1), [2.5, 97.5])
    w_ci = np.percentile(wasted[idx].mean(1), [2.5, 97.5])
    kind_res = {}
    for e in eps:
        for k, res in e["per_failure"]:
            kind_res.setdefault(k, []).append(res)
    return {
        "per_episode": [(e["task"], e["success"], e["steps"]) for e in eps],
        "success": float(succ.mean()), "success_ci": [float(x) for x in s_ci],
        "wasted_steps": float(wasted.mean()), "wasted_ci": [float(x) for x in w_ci],
        "steps": float(steps.mean()),
        "success_per_step": float(succ.sum() / steps.sum()),
        "resolution_by_kind": {k: float(np.mean(v)) for k, v in kind_res.items()},
    }


def main():
    print("== loading runnable SciAgentGym tasks ==")
    with contextlib.redirect_stdout(io.StringIO()):
        tasks = load_runnable_tasks()
    print(f"{len(tasks)} tasks, {sum(len(t['chain']) for t in tasks)} real tool calls total")

    print("== training controller on phase-1 synthetic logs (backbone A only) ==")
    rng = np.random.default_rng(7)
    snaps = ctl.collect_snapshots(rng, "A", 3000)
    labels = [ctl.label_snapshot(rng, s)[0] for s in snaps]
    model = ctl.Controller("full").fit([s.obs for s in snaps], labels)

    policies = {
        "default_agent (blind retry)": lambda r: sim_env.policy_default_agent(r),
        "fixed_retry_cap (cap=2)":     lambda r: sim_env.policy_fixed_cap(2),
        "always_retry":                lambda r: sim_env.policy_always("retry"),
        "always_switch":               lambda r: sim_env.policy_always("switch"),
        "always_abort":                lambda r: sim_env.policy_always("abort"),
        "random_action (same caps)":   lambda r: policy_random(r),
        "paladin_retrieval (frozen)":  lambda r: policy_paladin_retrieval(),
        "rule_orchestrator (2606.01416)": lambda r: policy_rule_orchestrator(),
        "controller (zero-shot)":      lambda r: model.policy(),
        "oracle (upper bound)":        lambda r: sim_env.policy_oracle(),
    }
    results = {}
    print(f"== evaluating on real chains ({REPS} reps x {len(tasks)} tasks per policy) ==")
    for nm, f in policies.items():
        m = evaluate(f, tasks, seed=SEED)
        results[nm] = m
        print(f"  {nm:28s} success={m['success']:.3f} "
              f"[{m['success_ci'][0]:.3f},{m['success_ci'][1]:.3f}]  "
              f"wasted={m['wasted_steps']:.2f} [{m['wasted_ci'][0]:.2f},{m['wasted_ci'][1]:.2f}]  "
              f"steps={m['steps']:.1f}  succ/step={m['success_per_step']:.4f}")

    # ERR / ES (definitions from arXiv 2601.22352, first-order approximation):
    # per-episode loss L = (1 - success) + STEP_COST * steps (undiscounted,
    # matching the labeling objective); ERR(pi) ~ mean L(pi) - mean L(oracle)
    # on identically-seeded episodes. ES = RR / (1 + lambda * C / C_max).
    STEP_COST, LAM = 0.05, 1.0
    cmax = max(m["steps"] for m in results.values())

    def task_losses(m):
        d = {}
        for t, sc, st in m["per_episode"]:
            d.setdefault(t, []).append((1 - sc) + STEP_COST * st)
        return {t: float(np.mean(v)) for t, v in d.items()}

    o_tl = task_losses(results["oracle (upper bound)"])
    br = np.random.default_rng(17)
    ntasks = len(o_tl)
    idx = br.integers(0, ntasks, size=(2000, ntasks))
    def err_ci(m):
        tl = task_losses(m)
        diffs = np.array([tl[t] - o_tl[t] for t in range(ntasks)])
        boots = diffs[idx].mean(1)
        return [float(x) for x in np.percentile(boots, [2.5, 97.5])]
    print("\n== ERR / Efficiency Score (arXiv 2601.22352 approximations) ==")
    oracle_loss = ((1 - results["oracle (upper bound)"]["success"])
                   + STEP_COST * results["oracle (upper bound)"]["steps"])
    for nm, m in results.items():
        loss = (1 - m["success"]) + STEP_COST * m["steps"]
        m["ERR"] = round(loss - oracle_loss, 4)
        m["ERR_ci"] = err_ci(m)
        m["ES"] = round(m["success"] / (1 + LAM * m["steps"] / cmax), 4)
        print(f"  {nm:32s} ERR={m['ERR']:+.3f} "
              f"[{m['ERR_ci'][0]:+.3f},{m['ERR_ci'][1]:+.3f}]  ES={m['ES']:.3f}")

    c_tl = task_losses(results["controller (zero-shot)"])
    r_tl = task_losses(results["rule_orchestrator (2606.01416)"])
    pd = np.array([c_tl[t] - r_tl[t] for t in range(ntasks)])
    pboots = pd[idx].mean(1)
    print(f"  paired ERR diff controller-rule: {pd.mean():+.3f} "
          f"[{np.percentile(pboots,2.5):+.3f},{np.percentile(pboots,97.5):+.3f}]")
    for m in results.values():
        m.pop("per_episode", None)

    print("\n== recovery rate by PALADIN/ToolScan category ==")
    show = ["default_agent (blind retry)", "paladin_retrieval (frozen)",
            "controller (zero-shot)", "oracle (upper bound)"]
    kinds = list(KIND_PROBS)
    print(f"{'':30s}" + "".join(f"{PALADIN_CATEGORY[k][:20]:>22s}" for k in kinds))
    for nm in show:
        d = results[nm]["resolution_by_kind"]
        print(f"{nm:30s}" + "".join(f"{d.get(k, 0):22.3f}" for k in kinds))

    os.makedirs("results", exist_ok=True)
    with open("results/gym_pilot_results.json", "w") as f:
        json.dump({"tasks": len(tasks), "reps": REPS,
                   "paladin_category_map": PALADIN_CATEGORY,
                   "results": results}, f, indent=2)
    print("wrote results/gym_pilot_results.json")


if __name__ == "__main__":
    main()
