"""Re-grades every live episode under four answer-matching rules.

SciAgentGym uses the ids 12 and 40 for two different tasks each, so
reference answers are keyed by (task_id, chain_length), and each episode is
graded against the answer for its stored chain length (gold_len).

For each model it prints:
  - success per arm under each grader (any number vs. the last number in the
    answer, at 2% and 0.5% relative tolerance), and whether native beats
    every external arm;
  - each arm's mean per-task loss minus native's, where
    loss = (1 - success) + 0.05 * tool calls;
  - the same table without fallback episodes, i.e. those whose full final
    answer could not be regenerated and are graded on the stored
    400-character answer instead;
  - the same table without tasks 12 and 40;
  - controller_defer success over all 200 logged episodes and over the 190
    unique (task, repetition) slots.

Usage, from the repository root: python code/analysis/grader_robustness.py
SCIAGENTGYM_REPO must point at a SciAgentGym checkout.
"""
import json, os, re
from collections import defaultdict

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
PILOT = ROOT
REPO = os.environ["SCIAGENTGYM_REPO"]
ROB = PILOT + "/results/robustness"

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

NUM_GOLD = re.compile(r"[-+]?[\d.]+(?:\s*\*\s*1e[-+]?\d+|e[-+]?\d+)?")
NUM_ANS = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

def gold_value(g):
    if not g:
        return None, None
    g = str(g)
    m = NUM_GOLD.search(g.replace("^", "e"))
    if not m:
        return None, g
    try:
        return float(eval(m.group(0).replace(" ", ""), {"__builtins__": {}})), g
    except Exception:
        return None, g

def match(final, gv, graw, tol, last_only):
    if gv is None:
        return graw is not None and graw.strip().lower() in final.lower()
    ns = []
    for n in NUM_ANS.findall(final.replace(",", "")):
        try:
            ns.append(float(n))
        except ValueError:
            pass
    if last_only:
        ns = ns[-1:]
    return any((abs(v) < 1e-9) if gv == 0 else (abs(v - gv) / abs(gv) < tol)
               for v in ns)

GRADERS = {"paper(any,2%)": (0.02, False), "last,2%": (0.02, True),
           "any,0.5%": (0.005, False), "last,0.5%": (0.005, True)}

new, old = {}, {}
for f in sorted(os.listdir(ROB)):
    if f.startswith("replay_fullfinals"):
        for l in open(ROB + "/" + f):
            e = json.loads(l)
            new.setdefault((e["model"], e["arm"], e["task_id"], e["rep"]), e)
for f in ["data/phaseB_episodes_qwen-qwen-2-5-7b-instruct.jsonl",
          "data/phaseB_episodes_meta-llama-llama-3-3-70b-instruct.jsonl"]:
    for l in open(PILOT + "/" + f):
        e = json.loads(l)
        old.setdefault((e["model"], e["arm"], e["task_id"], e["rep"]), e)

def graded(k, tol, lo, exclude_fallback=False):
    o = old[k]
    r = new.get(k)
    fb = not (r and not r.get("error") and o.get("gold_len") == r.get("gold_len"))
    if exclude_fallback and fb:
        return None
    final = (r["final"] if (r and not r.get("error")
                            and o.get("gold_len") == r.get("gold_len"))
             else o["final"]) or ""
    gv, graw = gold_value(gold.get((k[2], o["gold_len"])))
    return match(final, gv, graw, tol, lo) and not o["aborted"] and o["final"] != ""

def report(exclude_fallback=False, exclude_tasks=()):
    tag = (" EXCL-FALLBACK" if exclude_fallback else "") + \
          (f" EXCL-TASKS{list(exclude_tasks)}" if exclude_tasks else "")
    for model in sorted({k[0] for k in old}):
        print(f"== {model}{tag} ==")
        for gname, (tol, lo) in GRADERS.items():
            succ, taskloss = {}, defaultdict(lambda: defaultdict(list))
            for arm in ("native", "controller", "controller_defer", "rules", "llm_sup"):
                vals = []
                for k in old:
                    if k[0] != model or k[1] != arm or k[2] in exclude_tasks:
                        continue
                    s = graded(k, tol, lo, exclude_fallback)
                    if s is None:
                        continue
                    vals.append(s)
                    taskloss[arm][k[2]].append((1 - s) + 0.05 * (old[k]["calls"] or 0))
                succ[arm] = sum(vals) / len(vals)
            per = {a: {t: sum(v)/len(v) for t, v in d.items()} for a, d in taskloss.items()}
            line = f"  {gname:14s}"
            for arm in ("native", "controller", "controller_defer", "rules", "llm_sup"):
                line += f" {arm.replace('controller_','c-')[:6]}={succ[arm]:.3f}"
            ext = max(succ[a] for a in ("controller", "rules", "llm_sup"))
            line += f"  nat>ext:{succ['native'] > ext}"
            for arm in ("controller", "controller_defer", "rules", "llm_sup"):
                ts = sorted(set(per[arm]) & set(per["native"]))
                d = sum(per[arm][t] - per["native"][t] for t in ts) / len(ts)
                line += f" dL[{arm.replace('controller_','c-')[:6]}]={d:+.3f}"
            print(line)
        print()

print("### full set")
report()
print("### excluding replay-fallback slots")
report(exclude_fallback=True)
print("### excluding duplicate-id tasks 12 and 40")
report(exclude_tasks=(12, 40))

# matched-190 defer
for model in sorted({k[0] for k in old}):
    seen, filt, alldf = set(), [], []
    for f in ["data/phaseB_episodes_qwen-qwen-2-5-7b-instruct.jsonl",
              "data/phaseB_episodes_meta-llama-llama-3-3-70b-instruct.jsonl"]:
        for l in open(PILOT + "/" + f):
            e = json.loads(l)
            if e["model"] != model or e["arm"] != "controller_defer":
                continue
            alldf.append(e)
            kk = (e["task_id"], e["rep"])
            if kk not in seen:
                seen.add(kk)
                filt.append(e)
    print(f"{model} defer: all {len(alldf)} = "
          f"{sum(e['success'] for e in alldf)/len(alldf):.3f}; "
          f"matched {len(filt)} = {sum(e['success'] for e in filt)/len(filt):.3f}")
