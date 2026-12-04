"""PALADIN-style recovery baseline (frozen mechanism, no fine-tuning).

Reimplements PALADIN's inference-time recovery from their released artifact
(github.com/33k0/PALADIN-Framework):
  1. keyword-match the unseen error text to a ToolScan taxonomy category
     (their `match_error` logic + toolscan_taxonomy_map.json vocabulary),
  2. execute the recovery action the matched category's recovery-dictionary
     paths prescribe (repair-and-resend == retry; tool-not-found == switch),
  3. after the primary action keeps failing, hand off (== abort), mirroring
     the dictionary's terminal "fail" paths.

This is the proposal's "retrieval-based lookup" controller variant — and it is
PALADIN's mechanism minus the LoRA fine-tuning (their trained weights are not
released). It gives a faithful static-taxonomy comparison point for the
learned classifier.
"""

# category -> keyword triggers, merged from PALADIN's KNOWN_ERRORS demo and
# the error-name vocabulary in data/toolscan_taxonomy_map.json (lowercased)
CATEGORY_TRIGGERS = {
    "Tool Hallucination": [
        "no such tool", "not found in registry", "unregistered", "undefined",
        "no handler", "unknown function", "unknowntoolerror", "toolnotfounderror",
        "dns", "connection refused", "econnrefused", "bad gateway", "502",
        "servicedependency", "modulenotfound", "importerror", "has no attribute",
    ],
    "Partial Execution": [
        "429", "too many requests", "rate limit", "throttle", "quota",
        "capacity", "503", "504", "unavailable", "overloaded", "backoff",
        "resourcelimit", "outofmemory",
    ],
    "Invalid Tool Invocation": [
        "timeout", "timed out", "deadline", "408", "500", "internal error",
        "toolexecutionerror", "permissiondenied", "certificate", "ioerror",
        "uncaught", "hang up",
    ],
    "Output Hallucination": [
        "json", "schema", "parse", "malformed", "truncated", "invalid payload",
        "unexpected token", "invalidcontenttype", "field missing",
        "missing field", "zoderror", "expecting value",
    ],
    "Argument Hallucination": [
        "invalid parameter", "argument", "keyerror", "valueerror",
        "attributeerror", "bad request", "400",
    ],
}

# what the matched category's recovery-dictionary paths do first
CATEGORY_ACTION = {
    "Tool Hallucination": "switch",      # tool/endpoint unusable -> use another
    "Partial Execution": "retry",        # backoff and resend
    "Invalid Tool Invocation": "retry",  # repair call and resend
    "Output Hallucination": "retry",     # re-request / re-parse
    "Argument Hallucination": "retry",   # fix args and resend
    "UnknownError": "retry",
}

HANDOFF_AFTER = 2  # failed attempts of the primary action before hand_off


def match_category(error_text: str) -> str:
    low = error_text.lower()
    best, best_score = "UnknownError", 0
    for cat, trigs in CATEGORY_TRIGGERS.items():
        score = sum(1 for t in trigs if t in low)
        if score > best_score:
            best, best_score = cat, score
    return best


def policy_paladin_retrieval():
    """Stateless per-observation policy compatible with the pilot envs."""
    def p(obs):
        cat = match_category(obs.error_text)
        act = CATEGORY_ACTION[cat]
        if act == "retry" and obs.retries_so_far >= HANDOFF_AFTER:
            # dictionary "fail" path: escalate; try the alternate route once
            return "switch" if obs.has_alternative else "abort"
        if act == "switch" and not obs.has_alternative:
            return "abort"
        return act
    return p
