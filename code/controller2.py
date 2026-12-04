"""Controller v2 — adds tool-context features (Phase A).

Pilot phase 3 showed error text alone caps at ~60% on real failure logs while
text+tool context has an ~81% ceiling. v2 features:
  - word 1-2 grams + char 3-5 grams of the error text (phrasing robustness)
  - tool-name tokens (ToolBench names encode API + category semantics)
  - per-tool recovery history: smoothed empirical label distribution for this
    tool computed from the TRAINING split only (global prior for unseen tools)
  - episode context: retries_so_far, steps_used_frac
Capacity ablation: logistic regression vs gradient-boosted trees vs MLP.
"""

import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

ACTIONS = ("retry", "switch", "abort")
SMOOTH = 10.0


def tool_tokens(tool):
    return " ".join(tool.lower().split("_"))


class ToolHistory:
    """Per-tool smoothed action-label distribution from training events only."""

    def fit(self, events):
        self.prior = np.array([np.mean([e["label"] == a for e in events])
                               for a in ACTIONS])
        self.stats = {}
        for e in events:
            c = self.stats.setdefault(e["tool"], np.zeros(len(ACTIONS)))
            c[ACTIONS.index(e["label"])] += 1
        return self

    def features(self, events):
        rows = []
        for e in events:
            c = self.stats.get(e["tool"])
            if c is None:
                dist, n = self.prior, 0.0
            else:
                n = c.sum()
                dist = (c + SMOOTH * self.prior) / (n + SMOOTH)
            rows.append(np.concatenate([dist, [np.log1p(n)]]))
        return csr_matrix(np.array(rows))


class ControllerV2:
    def __init__(self, model="lr", use_tool=True, use_history=True):
        self.word_vec = CountVectorizer(binary=True, lowercase=True,
                                        token_pattern=r"[A-Za-z0-9_]+",
                                        ngram_range=(1, 2), min_df=3)
        self.char_vec = CountVectorizer(binary=True, lowercase=True,
                                        analyzer="char_wb", ngram_range=(3, 5),
                                        min_df=5, max_features=30000)
        self.tool_vec = CountVectorizer(binary=True, min_df=2)
        self.history = ToolHistory()
        self.use_tool, self.use_history = use_tool, use_history
        self.clf = {
            "lr": LogisticRegression(max_iter=3000, C=1.0),
            "gbt": HistGradientBoostingClassifier(max_iter=300,
                                                  learning_rate=0.1,
                                                  max_leaf_nodes=63,
                                                  random_state=0),
            "mlp": MLPClassifier(hidden_layer_sizes=(128,), max_iter=80,
                                 early_stopping=True, random_state=0),
        }[model]
        # trees need dense input: reduce the sparse stack with truncated SVD
        self._svd = None
        if model == "gbt":
            from sklearn.decomposition import TruncatedSVD
            self._svd = TruncatedSVD(n_components=256, random_state=0)

    def _featurize(self, events, fit=False):
        texts = [e["error_text"] for e in events]
        tools = [tool_tokens(e["tool"]) for e in events]
        tf = self.word_vec.fit_transform if fit else self.word_vec.transform
        cf = self.char_vec.fit_transform if fit else self.char_vec.transform
        blocks = [tf(texts), cf(texts)]
        if self.use_tool:
            gf = self.tool_vec.fit_transform if fit else self.tool_vec.transform
            blocks.append(gf(tools))
        if self.use_history:
            blocks.append(self.history.features(events))
        blocks.append(csr_matrix(np.array(
            [[e["retries_so_far"], e["steps_used_frac"]] for e in events])))
        X = hstack(blocks).tocsr()
        if self._svd is not None:
            return self._svd.fit_transform(X) if fit else self._svd.transform(X)
        return X

    def fit(self, events, labels):
        if self.use_history:
            self.history.fit(events)
        # int-encode labels (sklearn MLP early-stopping chokes on strings)
        self._classes = sorted(set(labels))
        y = np.array([self._classes.index(l) for l in labels])
        self.clf.fit(self._featurize(events, fit=True), y)
        return self

    def predict(self, events):
        pred = self.clf.predict(self._featurize(events))
        return np.array([self._classes[int(i)] for i in pred])
