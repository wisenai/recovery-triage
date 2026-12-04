"""Lightweight retry/switch/abort controller (proposal's core method).

Training recipe follows the proposal: log failure snapshots, label each with the
action that actually resolved the failure with the fewest extra steps (estimated
here by Monte-Carlo counterfactual rollouts of all three actions), then fit a
standard lightweight classifier (logistic regression) on error-text bag-of-words
plus light context features.
"""

import copy
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

import env

STEP_COST = 0.05  # trade-off weight: value = P(resolve) - STEP_COST * E[steps]


def collect_snapshots(rng, backbone, n):
    """Sample failure states covering fresh failures and mid-recovery states."""
    snaps = []
    retry_dist = ([0] * 6 + [1] * 3 + [2] * 1)
    for _ in range(n):
        r = retry_dist[rng.integers(len(retry_dist))]
        frac = float(rng.uniform(0.05, 0.95))
        snaps.append(env.sample_failure(rng, backbone, r, frac))
    return snaps


def label_snapshot(rng, fs, n_rollouts=25, budget=8):
    """Hindsight label: MC-evaluate each first action, follow-on = fixed-cap policy."""
    values = {}
    for action in env.ACTIONS:
        if action == "abort":
            values[action] = 0.0
            continue
        resolved_n, steps_sum = 0, 0.0
        for _ in range(n_rollouts):
            fs_c = copy.deepcopy(fs)
            first = {"done": False}

            def pol(obs, _action=action, _first=first):
                if not _first["done"]:
                    _first["done"] = True
                    return _action
                return env.policy_fixed_cap(cap=2)(obs)

            resolved, _, steps = env.resolve_subtask(rng, fs_c, pol, budget, "A")
            resolved_n += resolved
            steps_sum += steps
        values[action] = resolved_n / n_rollouts - STEP_COST * steps_sum / n_rollouts
    return max(values, key=values.get), values


class Controller:
    def __init__(self, mode="full"):
        # word unigrams+bigrams; token pattern keeps status codes like 429/503
        self.vec = CountVectorizer(binary=True, lowercase=True,
                                   token_pattern=r"[A-Za-z0-9_]+",
                                   ngram_range=(1, 2), min_df=2)
        self.clf = LogisticRegression(max_iter=2000, C=1.0)
        self.mode = mode  # full | text_only | context_only

    def _context(self, obs_list):
        return csr_matrix(np.array(
            [[o.retries_so_far, o.steps_used_frac, float(o.has_alternative)]
             for o in obs_list]))

    def _featurize(self, obs_list, fit=False):
        texts = [o.error_text for o in obs_list]
        if self.mode == "context_only":
            return self._context(obs_list)
        X = self.vec.fit_transform(texts) if fit else self.vec.transform(texts)
        if self.mode == "text_only":
            return X
        return hstack([X, self._context(obs_list)]).tocsr()

    def fit(self, obs_list, labels):
        self.clf.fit(self._featurize(obs_list, fit=True), labels)
        return self

    def predict(self, obs_list):
        return self.clf.predict(self._featurize(obs_list))

    def policy(self):
        def p(obs):
            return self.predict([obs])[0]
        return p
