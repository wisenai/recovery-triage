"""Rule-based orchestrator baseline — port of the Self-Healing Agentic
Orchestrator's Table-3 failure->recovery mapping (arXiv 2606.01416) into our
retry/switch/abort action space and observation interface.

Their policy principle: "local, low-cost repairs before global recovery" —
retry/repair first when the failure is narrow, substitution next, termination
when budgets are exhausted. Budgets: per-call retry budget b_r, one
substitution b_s, escalation/termination when exhausted. This is the
"is learning worth anything over well-designed rules" baseline.
"""

RETRY_BUDGET = {          # b_r per failure class (their "retry with backoff")
    "timeout_unavailable": 2,   # timeout / rate limit / unavailable endpoint
    "schema_argument": 2,       # repair arguments and resend
    "malformed_output": 1,      # request corrected output once, then alternate
    "tool_selection": 0,        # wrong/missing tool: replan/substitute directly
    "unknown": 1,
}

SIGNALS = {
    "timeout_unavailable": ["timeout", "timed out", "deadline", "429",
                            "too many requests", "rate limit", "throttl",
                            "quota", "overload", "503", "504", "unavailable",
                            "backoff", "hang up"],
    "schema_argument": ["argument", "invalid parameter", "bad request", "400",
                        "keyerror", "valueerror", "type mismatch"],
    "malformed_output": ["json", "schema", "parse", "malformed", "truncated",
                         "unexpected token", "missing field", "field missing",
                         "invalid payload", "expecting value"],
    "tool_selection": ["not found", "unregistered", "undefined", "no such tool",
                       "unknown", "no handler", "has no attribute",
                       "connection refused", "econnrefused", "dns", "502",
                       "bad gateway", "outage", "down"],
}


def classify(error_text):
    low = error_text.lower()
    best, best_score = "unknown", 0
    for cls, trigs in SIGNALS.items():
        score = sum(1 for t in trigs if t in low)
        if score > best_score:
            best, best_score = cls, score
    return best


def policy_rule_orchestrator():
    """Stateless per-observation policy for the pilot envs.

    retries_so_far in the observation carries the per-failure retry budget
    state; has_alternative gates the single substitution.
    """
    def p(obs):
        cls = classify(obs.error_text)
        if obs.retries_so_far < RETRY_BUDGET[cls]:
            return "retry"
        # local repair exhausted -> one substitution if available, else terminate
        return "switch" if obs.has_alternative else "abort"
    return p
