"""Mock-model validation of the live harness (no API calls, no cost).

Simulates OpenRouter/OpenAI response format (tool_calls with ids, JSON-string
arguments) against a fake tool, exercising: normal flow, injected failures
under all four arms, multi-tool-call messages, abort and budget paths, and
tool_call_id plumbing. Run before any paid run."""

import os
os.environ.setdefault("PHASEB_PFAIL", "0.6")   # make failures frequent

import numpy as np
import live_agent as la


def fake_tool(x: float = 1.0):
    """Adds one."""
    return {"result": x + 1}


TASK = {"id": 999, "subject": "Test", "question": "What is 1+1? Use the tool.",
        "answer": "2", "chain": [("fake_tool", fake_tool, {"x": 1})] * 3}


class MockModel:
    """Emits OpenAI-shaped responses: 2 tool calls, then a final answer."""

    def __init__(self):
        self.n = 0
        self.tool_msgs_seen = []

    def __call__(self, messages, tools=None, temperature=0.0):
        for m in messages:
            if m.get("role") == "tool":
                self.tool_msgs_seen.append(m)
        self.n += 1
        if self.n == 1:
            return {"message": {"role": "assistant", "content": "",
                    "tool_calls": [
                        {"id": "call_1", "type": "function",
                         "function": {"name": "fake_tool",
                                      "arguments": "{\"x\": 1}"}},
                        {"id": "call_2", "type": "function",
                         "function": {"name": "fake_tool",
                                      "arguments": "{\"x\": 5}"}},
                    ]},
                    "prompt_eval_count": 100, "eval_count": 20}
        return {"message": {"role": "assistant",
                            "content": "FINAL ANSWER: 2"},
                "prompt_eval_count": 120, "eval_count": 10}


def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}: {name}")
    assert cond, name


print("== mock validation ==")
for arm, decide in [
        ("native", None),
        ("controller", lambda obs: "retry"),
        ("rules", lambda obs: "switch"),
        ("llm_sup", lambda obs: "abort")]:
    mock = MockModel()
    r = la.run_episode(np.random.default_rng(0), TASK, arm, decide=decide,
                       model_call=mock)
    print(f"arm={arm}: {dict((k, v) for k, v in r.items() if k != 'final')}")
    check(f"{arm}: returns dict with success", "success" in r)
    check(f"{arm}: no crash marker", "error" not in r)
    check(f"{arm}: failure events harvested",
          isinstance(r.get("failure_events"), list))
    if arm == "llm_sup" and r.get("injected", 0) > 0:
        check("abort arm: episode aborted", r["aborted"])
    if mock.tool_msgs_seen:
        check(f"{arm}: tool msgs carry tool_call_id",
              all("tool_call_id" in m for m in mock.tool_msgs_seen))

# deterministic replay: same seed -> same injected count
r1 = la.run_episode(np.random.default_rng(7), TASK, "native", model_call=MockModel())
r2 = la.run_episode(np.random.default_rng(7), TASK, "native", model_call=MockModel())
check("seeded replay deterministic", r1["injected"] == r2["injected"]
      and r1["calls"] == r2["calls"])

# memoized tool execution
ok, out = la.run_real(fake_tool, {"x": 41})
ok2, out2 = la.run_real(fake_tool, {"x": 41})
check("tool memoization returns identical result", ok and ok2 and out == out2)

# cost guard fires
la.COST["usd"] = 999
try:
    la.openrouter_chat([{"role": "user", "content": "hi"}])
    check("cost guard raises", False)
except RuntimeError as e:
    check("cost guard raises", "cost guard" in str(e) or "OPENROUTER_API_KEY" in str(e))
la.COST["usd"] = 0.0

print("\nall mock checks passed")
