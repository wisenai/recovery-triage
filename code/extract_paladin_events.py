"""Extract (error, context, annotated recovery action) events from the PALADIN
trajectory dataset (E-k-O/PaladinData gemma_ready.jsonl, 49,875 real ToolBench
trajectories with failure injection + recovery annotation).

Label = what the annotated trajectory actually did right after the error:
  retry  - next assistant Action is the same tool again
  switch - next assistant Action is a different tool
  abort  - next assistant Action is Finish (give up / terminate with answer)

Writes data/paladin_events.jsonl with one event per line.
"""

import json
import re
import sys

SRC = sys.argv[1] if len(sys.argv) > 1 else (
    "./data/paladin_data.jsonl")
OUT = "data/paladin_events.jsonl"

ACTION_RE = re.compile(r"Action:\s*([^\n]+)")
ERROR_RE = re.compile(r'"error"\s*:\s*"([^"]{3,400})')


def text(m):
    c = m["content"]
    return " ".join(x.get("text", "") for x in c) if isinstance(c, list) else str(c)


def main():
    n_traj = n_events = 0
    with open(SRC) as f, open(OUT, "w") as out:
        for line in f:
            n_traj += 1
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            msgs = d["messages"]
            # ordered assistant actions with message indices
            acts = []
            for j, m in enumerate(msgs):
                if m["role"] == "assistant":
                    am = ACTION_RE.search(text(m))
                    if am:
                        acts.append((j, am.group(1).strip()))
            n_assist = len(acts)
            for j, m in enumerate(msgs):
                if m["role"] != "function":
                    continue
                em = ERROR_RE.search(text(m))
                if not em:
                    continue
                err = em.group(1).strip()
                if not err:
                    continue
                prev = [(k, a) for k, a in acts if k < j]
                nxt = [(k, a) for k, a in acts if k > j]
                if not prev or not nxt:
                    continue
                prev_tool = prev[-1][1]
                next_tool = nxt[0][1]
                if next_tool == "Finish":
                    label = "abort"
                elif next_tool == prev_tool:
                    label = "retry"
                else:
                    label = "switch"
                # consecutive same-tool attempts immediately before this error
                retries = 0
                for _, a in reversed(prev[:-1]):
                    if a == prev_tool:
                        retries += 1
                    else:
                        break
                out.write(json.dumps({
                    "error_text": err,
                    "retries_so_far": retries,
                    "steps_used_frac": len(prev) / max(n_assist, 1),
                    "tool": prev_tool,
                    "label": label,
                    "traj_id": n_traj,
                }) + "\n")
                n_events += 1
    print(f"trajectories: {n_traj}, extracted events: {n_events} -> {OUT}")


if __name__ == "__main__":
    main()
