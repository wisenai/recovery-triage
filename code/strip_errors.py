"""Remove episodes whose TOP-LEVEL 'error' key is set (真 failures), keeping
valid episodes that merely harvested failure events."""
import glob, json, os
for f in glob.glob("data/phaseB_episodes_*.jsonl"):
    keep, drop = [], 0
    for l in open(f):
        try:
            e = json.loads(l)
        except json.JSONDecodeError:
            drop += 1
            continue
        if "error" in e:      # top-level key = episode actually failed
            drop += 1
        else:
            keep.append(l)
    if drop:
        os.replace(f, f + ".bak2")
        open(f, "w").writelines(keep)
    print(f"{f}: kept {len(keep)}, dropped {drop}")
