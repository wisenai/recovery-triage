"""Phase B: live-LLM closed loop on SciAgentGym tasks (local Ollama backbone).

The agent is a real LLM (default qwen2.5:7b-instruct via Ollama) that plans
freely over the task's registered tools. Real toolkit functions execute the
calls. The injector wraps each first attempt of a call with probability
P_FAIL, using the same hidden failure dynamics as the replay pilots. Organic
failures (the model passing bad arguments -> real Python exceptions) are NOT
injected; they are logged separately and always surfaced to the model, since
argument repair is execution, which belongs to the agent.

Recovery arms (what happens when an INJECTED failure fires):
  native      - error text is returned to the model as the tool result; the
                model does whatever it does (measures native behavior).
  controller  - the phase-1-trained classifier picks retry/switch/abort.
  rules       - the rule-orchestrator port picks the action.
  llm_sup     - the same local LLM, prompted with the error + context, picks
                the action (the "why not just ask an LLM" baseline).
Action semantics: retry -> re-attempt (dynamics decide if the failure clears;
on clear, the real function result is returned); switch -> if an alternative
exists (P_ALT) it succeeds per SWITCH_SUCCESS and returns the real result;
abort -> the episode ends as failure. Safety caps apply to every arm.

Success = final answer matches the dataset answer (loose numeric match).
Episodes append to a JSONL so an interrupted overnight run resumes.
"""

import inspect
import io
import json
import os
import re
import contextlib
import urllib.request

import time as _time

import numpy as np

import env as sim_env
from run_gym_pilot import error_text, KIND_PROBS, KIND_CLASS, RETRY_SUCCESS, \
    SWITCH_SUCCESS, P_ALT, P_FAIL
from orchestrator_baseline import policy_rule_orchestrator

P_FAIL = float(os.environ.get("PHASEB_PFAIL", P_FAIL))

OLLAMA_URL = "http://localhost:11434/api/chat"
BACKEND = os.environ.get("PHASEB_BACKEND", "ollama")   # ollama | openrouter
MODEL = os.environ.get(
    "PHASEB_MODEL",
    "qwen/qwen-2.5-7b-instruct" if BACKEND == "openrouter" else "qwen2.5:7b-instruct")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
CACHE_DIR = "data/llm_cache"
MAX_USD = float(os.environ.get("PHASEB_MAX_USD", 25.0))
# $/M tokens (input, output) for cost accounting; conservative defaults
PRICES = {
    "qwen/qwen-2.5-7b-instruct": (0.10, 0.20),
    "meta-llama/llama-3.3-70b-instruct": (0.10, 0.32),
}
MAX_TURNS = 25
EPISODE_TIME_CAP = float(os.environ.get("PHASEB_TIME_CAP", 480))  # seconds
MAX_RETRIES = sim_env.MAX_RETRIES_PER_CALL

SYSTEM = """You are a scientific assistant. Solve the task using the provided
tools; call them with correct arguments, then give the final numeric answer.
When you are done, reply with FINAL ANSWER: <value with units> and nothing
else. If a tool errors, you may retry it, adjust arguments, or proceed
without it."""

SUPERVISOR_PROMPT = """A tool call in an automated pipeline just failed.
Error: {error}
Tool: {tool}. Retries so far on this call: {retries}. Budget used:
{frac:.0%}. An alternative tool may exist.
Reply with exactly one word - retry, switch, or abort - choosing the action
most likely to finish the task with the fewest wasted steps."""


import hashlib
import threading

_cost_lock = threading.Lock()
COST = {"prompt_toks": 0, "compl_toks": 0, "usd": 0.0, "calls": 0, "cache_hits": 0}


def _cache_key(backend, model, messages, tools, temperature):
    blob = json.dumps([backend, model, messages, tools, temperature],
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _cache_get(key):
    p = os.path.join(CACHE_DIR, key + ".json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


def _cache_put(key, value):
    os.makedirs(CACHE_DIR, exist_ok=True)
    p = os.path.join(CACHE_DIR, key + ".json")
    tmp = p + f".tmp{os.getpid()}{threading.get_ident()}"
    with open(tmp, "w") as f:
        json.dump(value, f)
    os.replace(tmp, p)


def openrouter_chat(messages, tools=None, temperature=0.0):
    """OpenRouter call, disk-cached, normalized to the ollama response shape."""
    key = _cache_key("openrouter", MODEL, messages, tools, temperature)
    cached = _cache_get(key)
    if cached is not None:
        with _cost_lock:
            COST["cache_hits"] += 1
        return cached
    with _cost_lock:
        if COST["usd"] >= MAX_USD:
            raise RuntimeError(f"cost guard: spend ${COST['usd']:.2f} >= cap ${MAX_USD}")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY not set")
    body = {"model": MODEL, "messages": messages, "temperature": temperature}
    if tools:
        body["tools"] = tools
    data = json.dumps(body).encode()
    last_err = None
    for attempt in range(6):
        req = urllib.request.Request(
            OPENROUTER_URL, data,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                raw = json.loads(r.read())
            if "choices" not in raw:
                raise RuntimeError(f"bad response: {str(raw)[:200]}")
            break
        except Exception as e:
            last_err = e
            wait = min(2 ** (attempt + 1), 45)
            ra = getattr(e, "headers", None)
            if ra is not None and ra.get("Retry-After"):
                try:
                    wait = max(wait, min(float(ra.get("Retry-After")), 60))
                except ValueError:
                    pass
            _time.sleep(wait)
    else:
        raise RuntimeError(f"openrouter unreachable after retries: {last_err}")
    msg = raw["choices"][0]["message"]
    usage = raw.get("usage", {})
    pin, pout = PRICES.get(MODEL, (0.5, 0.5))
    out = {"message": msg,
           "prompt_eval_count": usage.get("prompt_tokens", 0),
           "eval_count": usage.get("completion_tokens", 0)}
    with _cost_lock:
        COST["calls"] += 1
        COST["prompt_toks"] += out["prompt_eval_count"]
        COST["compl_toks"] += out["eval_count"]
        COST["usd"] += (out["prompt_eval_count"] * pin
                        + out["eval_count"] * pout) / 1e6
    _cache_put(key, out)
    return out


def get_chat():
    return openrouter_chat if BACKEND == "openrouter" else ollama_chat


def ollama_chat(messages, tools=None, temperature=0.0):
    body = {"model": MODEL, "messages": messages, "stream": False,
            "options": {"temperature": temperature, "num_ctx": 8192}}
    if tools:
        body["tools"] = tools
    data = json.dumps(body).encode()
    last_err = None
    for attempt in range(2):
        req = urllib.request.Request(
            OLLAMA_URL, data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=150) as r:
                return json.loads(r.read())
        except Exception as e:
            last_err = e
    raise RuntimeError(f"ollama unreachable after retry: {last_err}")


def tool_spec(name, fn):
    sig = inspect.signature(fn)
    props, required = {}, []
    for pname, p in sig.parameters.items():
        if pname in ("args", "kwargs"):
            continue
        t = "number"
        if p.annotation in (str,) or "str" in str(p.annotation):
            t = "string"
        elif p.annotation in (bool,) or "bool" in str(p.annotation):
            t = "boolean"
        elif "List" in str(p.annotation) or "list" in str(p.annotation):
            t = "array"
        props[pname] = {"type": t}
        if p.default is inspect.Parameter.empty:
            required.append(pname)
    doc = (inspect.getdoc(fn) or name).split("\n\n")[0][:400]
    return {"type": "function",
            "function": {"name": name, "description": doc,
                         "parameters": {"type": "object", "properties": props,
                                        "required": required}}}


def _tool_msg(name, content, tc_id=None):
    m = {"role": "tool", "name": name, "content": content}
    if tc_id:
        m["tool_call_id"] = tc_id
    return m


_tool_memo = {}
_tool_memo_lock = threading.Lock()


def _run_in_thread(fn, kwargs, timeout=60):
    box = {}
    def target():
        try:
            box["out"] = (True, fn(**kwargs))
        except BaseException as e:
            box["out"] = (False, f"{type(e).__name__}: {e}")
    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(timeout)
    if "out" not in box:
        return False, "ToolTimeout: tool execution exceeded 60s"
    return box["out"]


import signal


class _ToolTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise _ToolTimeout("tool execution exceeded 60s")


def run_real(fn, kwargs):
    """Execute a real toolkit function headlessly with a 60s hard timeout;
    memoized on (fn name, args); thread-safe; return (ok, payload)."""
    memo_key = (getattr(fn, "__name__", str(fn)),
                json.dumps(kwargs, sort_keys=True, default=str))
    with _tool_memo_lock:
        if memo_key in _tool_memo:
            return _tool_memo[memo_key]
    buf = io.StringIO()
    cwd = os.getcwd()
    os.makedirs("_sagym_scratch", exist_ok=True)
    is_main = threading.current_thread() is threading.main_thread()
    try:
        os.chdir("_sagym_scratch")
        if is_main:
            old = signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(60)
            try:
                with contextlib.redirect_stdout(buf):
                    out = fn(**kwargs)
                res = (True, out)
            except BaseException as e:
                res = (False, f"{type(e).__name__}: {e}")
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old)
        else:
            with contextlib.redirect_stdout(buf):
                res = _run_in_thread(fn, kwargs)
    finally:
        os.chdir(cwd)
    with _tool_memo_lock:
        _tool_memo[memo_key] = res
    return res


def serialize(out, limit=1500):
    try:
        s = json.dumps(out, default=str)
    except TypeError:
        s = str(out)
    return s[:limit]


def answer_match(final_text, gold):
    """Loose numeric match: any number in the reply within 2% of the gold
    answer's leading numeric expression."""
    if not gold:
        return False
    m = re.search(r"[-+]?[\d.]+(?:\s*\*\s*1e[-+]?\d+|e[-+]?\d+)?", gold.replace("^", "e"))
    if not m:
        return gold.strip().lower() in final_text.lower()
    try:
        gv = float(eval(m.group(0).replace(" ", ""), {"__builtins__": {}}))
    except Exception:
        return gold.strip().lower() in final_text.lower()
    for n in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", final_text.replace(",", "")):
        try:
            v = float(n)
        except ValueError:
            continue
        if gv == 0:
            if abs(v) < 1e-9:
                return True
        elif abs(v - gv) / abs(gv) < 0.02:
            return True
    return False


class Injector:
    """Per-episode failure injector with the replay pilots' hidden dynamics."""

    def __init__(self, rng):
        self.rng = rng
        self.active = {}   # tool name -> dict(kind, klass, retries, has_alt, switched)

    def maybe_fail(self, tool):
        st = self.active.get(tool)
        if st is None:
            if self.rng.random() >= P_FAIL:
                return None
            kinds = list(KIND_PROBS)
            kind = self.rng.choice(kinds, p=[KIND_PROBS[k] for k in kinds])
            st = dict(kind=kind, klass=KIND_CLASS[kind], retries=0,
                      has_alt=bool(self.rng.random() < P_ALT), switched=False)
            self.active[tool] = st
            return st
        # an unresolved failure persists until retry clears it
        return st

    def try_retry(self, tool):
        st = self.active[tool]
        st["retries"] += 1
        if self.rng.random() < RETRY_SUCCESS[st["klass"]]:
            del self.active[tool]
            return True
        return False

    def try_switch(self, tool):
        st = self.active[tool]
        if not st["has_alt"] or st["switched"]:
            return False
        st["switched"] = True
        if self.rng.random() < SWITCH_SUCCESS[st["klass"]]:
            del self.active[tool]
            return True
        st["has_alt"] = False
        return False


def run_episode(rng, task, arm, decide=None, model_call=None):
    """One live episode. decide(obs)->action for controller/rules/llm_sup."""
    chain_names = []
    tools_by_name = {}
    for (name, fn, _inp) in task["chain"]:
        if name not in tools_by_name:
            tools_by_name[name] = fn
            chain_names.append(name)
    specs = [tool_spec(n, f) for n, f in tools_by_name.items()]
    budget = max(2 * len(task["chain"]), len(task["chain"]) + 8)

    if model_call is None:
        model_call = get_chat()
    injector = Injector(rng)
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": task["question"]}]
    flog = []   # harvested failure events (real-run logs for retraining)
    calls = injected = organic = 0
    tokens = 0
    aborted = False
    final_text = ""
    t_start = _time.time()

    for _ in range(MAX_TURNS):
        if _time.time() - t_start > EPISODE_TIME_CAP:
            return dict(success=False, calls=calls, injected=injected,
                        organic=organic, tokens=tokens, aborted=False,
                        final="", timed_out=True, failure_events=flog,
                        secs=round(_time.time() - t_start, 1))
        try:
            out = model_call(msgs, tools=specs)
        except Exception as e:
            return dict(error=f"backbone call failed: {e}", success=False,
                        calls=calls, injected=injected, organic=organic,
                        tokens=tokens, aborted=False, final="",
                        failure_events=flog)
        tokens += out.get("prompt_eval_count", 0) + out.get("eval_count", 0)
        msg = out.get("message", {})
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            final_text = msg.get("content", "")
            break
        # sanitize before echoing back: providers reject null content and
        # unknown fields; arguments must be a JSON string
        clean_tcs = []
        for _tc in tool_calls:
            _fn = _tc.get("function", {})
            _args = _fn.get("arguments")
            # models sometimes emit malformed arguments (e.g. two concatenated
            # JSON objects); echoing them back 400s on strict providers.
            # Normalize: parse the first valid object and re-serialize.
            if isinstance(_args, str):
                try:
                    _parsed, _ = json.JSONDecoder().raw_decode(_args.strip())
                    if not isinstance(_parsed, dict):
                        _parsed = {}
                except (json.JSONDecodeError, ValueError):
                    _parsed = {}
            else:
                _parsed = _args or {}
            clean_tcs.append({"id": _tc.get("id") or f"call_{len(clean_tcs)}",
                              "type": "function",
                              "function": {"name": _fn.get("name", ""),
                                           "arguments": json.dumps(_parsed)}})
        msgs.append({"role": "assistant", "content": msg.get("content") or "",
                     "tool_calls": clean_tcs})
        tool_calls = clean_tcs
        for tc in tool_calls:
            tc_id = tc.get("id")
            fname = tc["function"]["name"]
            fargs = tc["function"].get("arguments") or {}
            if isinstance(fargs, str):
                try:
                    fargs = json.loads(fargs)
                except json.JSONDecodeError:
                    fargs = {}
            calls += 1
            if calls > budget:
                return dict(success=False, calls=calls, injected=injected,
                            organic=organic, tokens=tokens, aborted=False,
                            final="", budget_exhausted=True,
                            failure_events=flog)
            fn = tools_by_name.get(fname)
            if fn is None:
                content = f"ToolNotFoundError: no tool named '{fname}'"
                organic += 1
                msgs.append(_tool_msg(fname, content, tc_id))
                continue

            st = injector.maybe_fail(fname)
            if st is None:
                ok, payload = run_real(fn, fargs)
                if ok:
                    content = serialize(payload)
                else:
                    organic += 1
                    flog.append(dict(kind="organic", tool=fname,
                                     error=str(payload)[:300]))
                    content = str(payload)[:600]
                msgs.append(_tool_msg(fname, content, tc_id))
                continue

            injected += 1
            flog.append(dict(kind=st["kind"], tool=fname,
                             retries=st["retries"], has_alt=st["has_alt"]))
            if decide is None:  # native arm: surface the error, agent copes
                etxt = error_text(rng, st["kind"], fname)
                st["retries"] += 1  # a native re-call counts as a retry
                if self_clear := (rng.random() < RETRY_SUCCESS[st["klass"]]):
                    del injector.active[fname]
                msgs.append(_tool_msg(fname, etxt, tc_id))
                # on clear the NEXT call succeeds; this one still errored
                continue

            # external recovery loop
            defer_mode = arm.endswith("_defer")
            deferred = False
            resolved = False
            while True:
                obs = sim_env.FailureObservation(
                    error_text(rng, st["kind"], fname), st["retries"],
                    min(calls / budget, 1.0), st["has_alt"])
                obs._hidden_klass = st["klass"]
                act = decide(obs)
                if act not in ("retry", "switch", "abort"):
                    act = "retry"
                if act == "retry" and st["retries"] >= MAX_RETRIES:
                    act = "switch" if (st["has_alt"] and not st["switched"]) else "abort"
                if act == "abort":
                    if defer_mode:
                        deferred = True   # hand the error to the agent instead
                        break
                    aborted = True
                    break
                calls += 1
                if calls > budget:
                    break
                if act == "retry":
                    if injector.try_retry(fname):
                        resolved = True
                        break
                else:  # switch
                    if injector.try_switch(fname):
                        resolved = True
                        break
                    if not st["has_alt"]:
                        continue  # next decision sees no-alt observation
            if aborted or calls > budget:
                return dict(success=False, calls=calls, injected=injected,
                            organic=organic, tokens=tokens, aborted=aborted,
                            final="", failure_events=flog)
            if deferred:
                # surface the raw error text; the agent copes natively from here
                msgs.append(_tool_msg(fname, error_text(rng, st["kind"], fname),
                                      tc_id))
                continue
            if resolved:
                ok, payload = run_real(fn, fargs)
                content = serialize(payload) if ok else str(payload)[:600]
                msgs.append(_tool_msg(fname, content, tc_id))

    gold_len = len(task["chain"])
    return dict(secs=round(_time.time() - t_start, 1),
                success=answer_match(final_text, task["answer"]),
                calls=calls, wasted=max(0, calls - gold_len),
                injected=injected, organic=organic, tokens=tokens,
                aborted=aborted, final=final_text[:400],
                failure_events=flog)


def make_llm_supervisor(model_call=None):
    if model_call is None:
        model_call = get_chat()
    def decide(obs):
        prompt = SUPERVISOR_PROMPT.format(
            error=obs.error_text, tool="(see error)",
            retries=obs.retries_so_far, frac=obs.steps_used_frac)
        try:
            out = model_call([{"role": "user", "content": prompt}])
            word = out.get("message", {}).get("content", "").strip().lower()
        except Exception:
            return "retry"
        for a in ("retry", "switch", "abort"):
            if a in word:
                return a
        return "retry"
    return decide
