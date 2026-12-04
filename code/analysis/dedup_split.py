"""Offline agreement on error texts the model has never seen.

Splits the failure events 80/20 by error text, so no test message appears
in training, and compares logistic regression against the majority class
over five split seeds. The per-tool history feature is turned off here: it
summarizes training labels per tool, and with a text-based split one
trajectory can land on both sides, which would leak labels into the test
set. The steps-elapsed feature is zeroed because it is only known in
hindsight.

Usage, from the repository root: python code/analysis/dedup_split.py
"""
import json, sys
import numpy as np
from collections import Counter
from sklearn.metrics import f1_score

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
sys.path.insert(0, ROOT + "/code")
import os
os.chdir(ROOT)
from controller2 import ControllerV2

events = [json.loads(l) for l in open("data/paladin_events.jsonl")]
for e in events:
    e["steps_used_frac"] = 0.0
texts = sorted({e["error_text"] for e in events})

accs, majs, f1s, edges = [], [], [], []
for seed in range(5):
    rng = np.random.default_rng(seed)
    test_texts = set(rng.choice(texts, size=len(texts)//5, replace=False).tolist())
    tr = [e for e in events if e["error_text"] not in test_texts]
    te = [e for e in events if e["error_text"] in test_texts]
    ytr = np.array([e["label"] for e in tr])
    yt = np.array([e["label"] for e in te])
    gmaj = Counter(ytr).most_common(1)[0][0]
    maj = float(np.mean(yt == gmaj))
    m = ControllerV2("lr", use_tool=True, use_history=False).fit(tr, ytr)
    pred = m.predict(te)
    acc = float(np.mean(pred == yt))
    f1 = float(f1_score(yt, pred, average="macro"))
    accs.append(acc); majs.append(maj); f1s.append(f1); edges.append(acc - maj)
    print(f"seed {seed}: n_test={len(te)} LR={acc:.3f} majority={maj:.3f} "
          f"(+{acc-maj:.3f}) macroF1={f1:.3f}", flush=True)

print(f"\nmean+-sd over 5 seeds: LR {np.mean(accs):.3f}+-{np.std(accs):.3f}, "
      f"majority {np.mean(majs):.3f}+-{np.std(majs):.3f}, "
      f"edge +{np.mean(edges):.3f}+-{np.std(edges):.3f} "
      f"(positive on {sum(e>0 for e in edges)}/5 seeds, "
      f"range {min(edges):+.3f} to {max(edges):+.3f}), "
      f"macroF1 {np.mean(f1s):.3f}+-{np.std(f1s):.3f}")
