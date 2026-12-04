"""Load SciAgentGym tasks whose golden tool chains execute locally.

A task = ordered list of (tool_name, callable, golden_inputs). We replay the
golden chain against the real toolkit functions; the failure injector wraps
each call. Matplotlib is forced to Agg and plt.show is disabled so plotting
tools run headless.
"""

import glob
import importlib.util
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.show = lambda *a, **k: None

REPO = os.environ.get(
    "SCIAGENTGYM_REPO",
    "./SciAgentGYM")


def _tool_index():
    idx = {}
    for f in glob.glob(os.path.join(REPO, "toolkits/**/*.py"), recursive=True):
        src = open(f, encoding="utf-8", errors="ignore").read()
        for m in re.finditer(r"^def ([a-zA-Z_]\w*)\s*\(", src, re.M):
            idx.setdefault(m.group(1), f)
    return idx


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


_module_cache = {}


def _load_module(path):
    if path in _module_cache:
        return _module_cache[path]
    name = "sagym_" + re.sub(r"\W", "_", os.path.relpath(path, REPO))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # may raise (missing deps etc.)
    _module_cache[path] = mod
    return mod


def load_runnable_tasks(max_tasks=None, verbose=False):
    """Return list of dicts: {id, subject, chain: [(name, fn, inputs), ...]}.

    Only tasks whose full golden chain imports AND executes without error
    (dry run, golden inputs) are kept.
    """
    idx = _tool_index()
    tasks = (json.load(open(os.path.join(REPO, "dataset/refine_merged_single_questions.json")))
             + json.load(open(os.path.join(REPO, "dataset/refine_merged_multi_questions.json"))))
    runnable = []
    os.makedirs("_sagym_scratch", exist_ok=True)
    cwd = os.getcwd()
    for t in tasks:
        meta = t.get("metadata") or {}
        calls = _get_calls(meta.get("golden_answer"))
        if len(calls) < 2 or not all(c["call"] in idx for c in calls):
            continue
        chain = []
        try:
            os.chdir(os.path.join(cwd, "_sagym_scratch"))
            for c in calls:
                fn = getattr(_load_module(idx[c["call"]]), c["call"], None)
                if fn is None:
                    raise ImportError(c["call"])
                fn(**(c.get("inputs") or {}))  # dry run
                chain.append((c["call"], fn, c.get("inputs") or {}))
        except BaseException as e:
            if verbose:
                print(f"  skip task {t.get('id')}: {type(e).__name__}: {str(e)[:80]}")
            continue
        finally:
            os.chdir(cwd)
            plt.close("all")
        runnable.append({"id": t.get("id"), "subject": meta.get("subject"),
                         "question": t.get("question"),
                         "answer": t.get("answer"), "chain": chain})
        if max_tasks and len(runnable) >= max_tasks:
            break
    return runnable


if __name__ == "__main__":
    ts = load_runnable_tasks(verbose=True)
    print(f"\nrunnable tasks: {len(ts)}")
    from collections import Counter
    print(Counter(t["subject"] for t in ts))
    print("chain lengths:", sorted(len(t["chain"]) for t in ts))
