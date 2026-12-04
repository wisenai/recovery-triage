"""Simulated tool-augmented agent environment with injected tool failures.

Models the setting in proposal.txt: an agent executes a task as a sequence of
tool calls; calls can fail with one of five error types; a recovery policy
(baseline or learned controller) decides retry / switch / abort on each failure.

The hidden ground-truth failure mode is never exposed to policies. Policies see
only a FailureObservation: the raw error text (phrased differently per agent
backbone) plus light context (retries so far, budget used, whether the tool
registry lists an alternative tool).
"""

from dataclasses import dataclass, field
import numpy as np

# ---------------------------------------------------------------- failure modes

TRANSIENT = "transient"    # timeout, rate-limit: retry plausibly works
STRUCTURAL = "structural"  # malformed output, missing/hallucinated tool: retry pointless, switch can work
FATAL = "fatal"            # dead service/provider: usually nothing works

# concrete error kinds and their hidden class
ERROR_KINDS = {
    "timeout": TRANSIENT,
    "rate_limit": TRANSIENT,
    "malformed_output": STRUCTURAL,
    "missing_tool": STRUCTURAL,
    "dead_service": FATAL,
}
KIND_PROBS = {
    "timeout": 0.26,
    "rate_limit": 0.20,
    "malformed_output": 0.22,
    "missing_tool": 0.17,
    "dead_service": 0.15,
}

# Per-attempt probability that a retry resolves the call, by hidden class.
RETRY_SUCCESS = {TRANSIENT: 0.70, STRUCTURAL: 0.02, FATAL: 0.02}
# Probability a switch to the alternative tool resolves the call (if one exists).
SWITCH_SUCCESS = {TRANSIENT: 0.85, STRUCTURAL: 0.90, FATAL: 0.20}
# 0.20 for FATAL: occasionally the alternative tool lives on a different provider.

P_ALT_EXISTS = 0.70        # probability the registry has an alternative tool
P_FAIL = 0.35              # probability an injected failure occurs on a fresh subtask call
EXTRA_BUDGET = 8           # step budget = n_subtasks + EXTRA_BUDGET

# ------------------------------------------------------- error text generation
# Two "backbones" surface the same underlying failures with different phrasing
# (different SDK stacks / wrappers). ~12% of messages are vague regardless of
# backbone, and some phrasings deliberately overlap across classes (e.g. a dead
# gateway returning 504, throttling described as "overloaded").

ERROR_TEXT = {
    "A": {
        "timeout": [
            "requests.exceptions.ReadTimeout: HTTPSConnectionPool read timed out (timeout=30)",
            "TimeoutError: tool call exceeded 30000 ms deadline",
            "APITimeoutError: request timed out, please retry",
        ],
        "rate_limit": [
            "RateLimitError: 429 Too Many Requests - quota exceeded, retry after 20s",
            "HTTP 429: rate limit reached for this endpoint",
            "openai.RateLimitError: server is overloaded, slow down",
        ],
        "malformed_output": [
            "json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)",
            "ValidationError: tool returned schema-invalid payload (missing field 'result')",
            "ParseError: response body truncated / not valid JSON",
        ],
        "missing_tool": [
            "KeyError: tool 'web_lookup_v2' not found in registry",
            "ToolNotFoundError: no tool named 'calc_pro' is registered",
            "AttributeError: unknown function requested by model",
        ],
        "dead_service": [
            "HTTP 503 Service Unavailable: upstream provider is down",
            "ConnectionError: [Errno 61] Connection refused by api.provider.com",
            "HTTP 504 Gateway Timeout: upstream did not respond",  # looks transient
        ],
    },
    "B": {
        "timeout": [
            "Error: ETIMEDOUT - socket hang up after 30s",
            "FetchError: network timeout at request boundary",
            "DeadlineExceeded: rpc deadline exceeded",
        ],
        "rate_limit": [
            "TooManyRequestsError: throttled by upstream (code 429)",
            "Error 429: you are being throttled, backoff required",
            "QuotaError: request rejected, capacity temporarily exceeded",
        ],
        "malformed_output": [
            "SyntaxError: Unexpected token < in JSON at position 0",
            "ZodError: invalid_type - expected object, received string",
            "OutputParserException: could not parse tool output block",
        ],
        "missing_tool": [
            "TypeError: tools['search_pro'] is undefined",
            "UnknownToolError: model requested unregistered function",
            "Error: no handler bound for tool name given by planner",
        ],
        "dead_service": [
            "Error: ECONNREFUSED 34.117.8.2:443",
            "BadGateway: 502 upstream connect error or disconnect",
            "ServiceUnavailable: 503 provider outage in progress",
        ],
    },
}
VAGUE_TEXT = [
    "Error: request failed",
    "InternalError: something went wrong, please try again later",
    "tool call failed with an unspecified error",
    "RuntimeError: unexpected error in tool execution",
]
P_VAGUE = 0.12


@dataclass
class FailureObservation:
    """Everything a recovery policy is allowed to see."""
    error_text: str
    retries_so_far: int      # retries already spent on this call
    steps_used_frac: float   # fraction of episode step budget consumed
    has_alternative: bool    # registry lists an alternative tool


@dataclass
class FailureState:
    """Full hidden state of one failure (used by env + oracle + labeling)."""
    kind: str
    klass: str
    has_alternative: bool
    obs: FailureObservation = None


ACTIONS = ("retry", "switch", "abort")
MAX_RETRIES_PER_CALL = 3   # safety cap enforced for every policy incl. controller


def sample_failure(rng: np.random.Generator, backbone: str,
                   retries_so_far: int, steps_used_frac: float) -> FailureState:
    kinds = list(KIND_PROBS)
    kind = rng.choice(kinds, p=[KIND_PROBS[k] for k in kinds])
    has_alt = rng.random() < P_ALT_EXISTS
    if rng.random() < P_VAGUE:
        text = VAGUE_TEXT[rng.integers(len(VAGUE_TEXT))]
    else:
        variants = ERROR_TEXT[backbone][kind]
        text = variants[rng.integers(len(variants))]
    obs = FailureObservation(text, retries_so_far, steps_used_frac, has_alt)
    # _hidden_klass is for the oracle upper bound ONLY; learned/baseline policies
    # must never read it.
    obs._hidden_klass = ERROR_KINDS[kind]
    return FailureState(kind=kind, klass=ERROR_KINDS[kind], has_alternative=has_alt, obs=obs)


def resolve_subtask(rng, fs: FailureState, policy, budget_left: int, backbone: str):
    """Play out one failed subtask under `policy` until resolved/aborted/budget out.

    policy(obs) -> action. Returns (resolved, aborted, steps_spent).
    steps_spent counts recovery tool calls (retries and switch attempts).
    """
    retries = fs.obs.retries_so_far
    steps = 0
    switched = False
    cur = fs
    while True:
        if budget_left - steps <= 0:
            return False, False, steps
        act = policy(cur.obs)
        if act == "retry" and retries >= MAX_RETRIES_PER_CALL:
            # safety cap: forced fallback, switch if possible else abort
            act = "switch" if (cur.has_alternative and not switched) else "abort"
        if act == "abort":
            return False, True, steps
        if act == "switch":
            if not cur.has_alternative or switched:
                # nothing to switch to: burn a step discovering that, then abort
                return False, True, steps + 1
            steps += 1
            switched = True
            if rng.random() < SWITCH_SUCCESS[cur.klass]:
                return True, False, steps
            # alternative also failed; subsequent failure surfaces as a fresh
            # error, and there is no further tool to switch to
            retries = 0
            cur = sample_failure(rng, backbone, retries, cur.obs.steps_used_frac)
            cur.has_alternative = False
            cur.obs.has_alternative = False
            continue
        # retry
        steps += 1
        retries += 1
        if rng.random() < RETRY_SUCCESS[cur.klass]:
            return True, False, steps
        cur.obs.retries_so_far = retries


@dataclass
class EpisodeResult:
    success: bool
    total_steps: int
    min_steps: int
    n_failures: int
    failure_kinds: list = field(default_factory=list)
    per_failure: list = field(default_factory=list)  # (kind, resolved)

    @property
    def wasted_steps(self):
        return self.total_steps - self.min_steps if self.success else self.total_steps - 0


def run_episode(rng, policy, backbone: str) -> EpisodeResult:
    """One task episode: n subtasks, each needs one successful tool call."""
    n = int(rng.integers(4, 9))
    budget = n + EXTRA_BUDGET
    steps = 0
    kinds, per_failure = [], []
    for _ in range(n):
        if budget - steps <= 0:
            return EpisodeResult(False, steps, n, len(kinds), kinds, per_failure)
        steps += 1  # the subtask's first call
        if rng.random() >= P_FAIL:
            continue  # call succeeded
        fs = sample_failure(rng, backbone, 0, steps / budget)
        kinds.append(fs.kind)
        resolved, aborted, extra = resolve_subtask(rng, fs, policy, budget - steps, backbone)
        steps += extra
        per_failure.append((fs.kind, resolved))
        if not resolved:
            return EpisodeResult(False, steps, n, len(kinds), kinds, per_failure)
    return EpisodeResult(True, steps, n, len(kinds), kinds, per_failure)


# ----------------------------------------------------------------- baselines

def policy_always(action):
    return lambda obs: action


def policy_default_agent(rng):
    """SciAgentGym-style behavior: mostly blind retry, switches ~15% of the time,
    never aborts on its own (loops until the step budget kills it)."""
    def p(obs):
        return "switch" if rng.random() < 0.15 else "retry"
    return p


def policy_fixed_cap(cap=2):
    """Retry up to `cap`, then switch if possible else abort. No per-failure choice."""
    def p(obs):
        if obs.retries_so_far < cap:
            return "retry"
        return "switch" if obs.has_alternative else "abort"
    return p


def policy_oracle():
    """Upper bound: reads the hidden failure class (cheating, by construction)."""
    def p(obs):
        klass = obs._hidden_klass
        if klass == TRANSIENT:
            return "retry" if obs.retries_so_far < MAX_RETRIES_PER_CALL else (
                "switch" if obs.has_alternative else "abort")
        if klass == STRUCTURAL:
            return "switch" if obs.has_alternative else "abort"
        # fatal: a cross-provider alternative rescues 20% of the time at 1 step
        return "switch" if obs.has_alternative else "abort"
    return p
