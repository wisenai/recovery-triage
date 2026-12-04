# recovery-triage

Code and data for **Recovery Is a Decision—But Whose? Live Agents Overturn
Replay Evaluations of Tool-Failure Triage** (Sathvik Subramanian, Newark
Academy & WisenAI), Evaluation of Interactive Agents workshop at NeurIPS
2026.

When a tool call fails, an LLM agent has to decide whether to retry, switch
to another tool, or give up. We trained a small logistic-regression
"triage controller" to make that call from the error message. It looks good
on logged failures and wins when tasks are replayed from fixed scripts. But
when the same evaluation runs with live agents, every external triage
policy we tried, ours included, does worse than just letting the agent
handle the error itself. A scripted replay can't route around a failure, so
aborting looks free there; a live agent often could have finished the task.

The code and data here reproduce that result end to end, and every model
response from the live runs is cached, so you can rerun the whole live
evaluation without an API key or any cost.

## Quick start

You need Python 3.10 or newer, plus a checkout of the SciAgentGym
benchmark, which supplies the tasks and their reference answers.

    pip install numpy scipy scikit-learn matplotlib sympy astropy pandas
    git clone https://github.com/CMarsRover/SciAgentGYM
    export SCIAGENTGYM_REPO=./SciAgentGYM
    python code/analysis/test_analysis.py

Run every command from the repository root. Inputs live in `data/` and
outputs go to `results/`. If the last command prints `ALL TESTS PASSED`,
your setup matches ours.

## What's in here

    code/                experiment code (one script per experiment)
    code/analysis/       robustness checks and their regression tests
    data/                failure events, live episodes, and the response cache
    results/             the result files behind every table and figure

The file names use two internal labels: **Phase A** is the offline study on
logged failures, and **Phase B** is the live-agent study.

## Reproducing the paper

**Offline study (Section 5.1).** The 16,163 failure events are already in
`data/paladin_events.jsonl`, extracted from PALADIN's ToolBench corpus
(HuggingFace `E-k-O/PaladinData`). To rebuild them yourself, download the
corpus to `data/paladin_data.jsonl` and run
`python code/extract_paladin_events.py`. Then:

    python code/run_phaseA_offline.py       # agreement, ablations, baselines
    python code/analysis/dedup_split.py     # split with no shared error text

**Replay on SciAgentGym (Section 5.2).**

    python code/run_gym_pilot.py            # Table 1
    python code/sweep_dynamics.py           # injector-parameter sweep
    python code/run_pilot.py                # synthetic simulator

**Live agents (Section 5.3).** The episodes are already in `data/`, so
the quickest check is:

    python code/summarize_phaseB.py         # the numbers in Table 2

To rerun the episodes yourself, move the two `data/phaseB_episodes_*`
files somewhere else (the runner skips episodes it has already logged),
then run:

    PHASEB_BACKEND=openrouter python code/run_phaseB.py --reps 10

Model responses come from `data/llm_cache/`, so this needs no API key.
A small share of episodes call local science tools whose output can vary
across machines; those may miss the cache and need a key to finish. To run
completely fresh episodes, set `OPENROUTER_API_KEY`. Our full run cost
under $0.50 using `qwen/qwen-2.5-7b-instruct` and
`meta-llama/llama-3.3-70b-instruct` at temperature 0.

**Robustness checks (Section 5.3).**

    python code/analysis/replay_fullfinals.py qwen/qwen-2.5-7b-instruct
    python code/analysis/replay_fullfinals.py meta-llama/llama-3.3-70b-instruct
    python code/analysis/grader_robustness.py

The first two regenerate the agents' full final answers from the cache; the
third re-grades every episode under four answer-matching rules.

**Figures.** `python code/gen_figures.py` and `python code/gen_overview.py`.

## The data

- `data/paladin_events.jsonl`: one logged failure per line, with the error
  text, the failing tool, retries so far, and the recovery action the agent
  took next (retry, switch, or abort).
- `data/phaseB_episodes_<model>.jsonl`: one live episode per line, with the
  arm, task, repetition, success, tool calls, tokens, and every failure the
  episode ran into. The arm says who handles an injected tool failure:
  `native` returns the error to the agent; `controller` lets our classifier
  pick retry, switch, or abort; `controller_defer` is the same classifier
  but hands the error to the agent instead of aborting; `rules` is a
  rule-based orchestrator; `llm_sup` asks the same LLM to pick the action. The two files together hold 6,007 failure events.
- `data/llm_cache/`: every model response from the live runs, keyed by a
  SHA-256 hash of the request.
- `results/robustness/`: the regenerated full final answers used by the
  grading checks.

Randomness is seeded throughout. Each live episode's seed is the CRC32 of
its (arm, task, repetition), so reruns hit the cache exactly.

## A note on the task data

Two different SciAgentGym tasks share the id 12, and two share the id 40.
The analysis scripts tell them apart by the length of their reference tool
chain, so each episode is graded against its own task's answer.

The `controller_defer` arm has 200 rows per model rather than 190
because ten (task, repetition) slots appear twice. The analysis keeps the
first copy of each, and `test_analysis.py` checks that keeping the other
copy would give the same numbers.

## Citation

    @inproceedings{subramanian2026recovery,
      title     = {Recovery Is a Decision---But Whose? Live Agents Overturn
                   Replay Evaluations of Tool-Failure Triage},
      author    = {Subramanian, Sathvik},
      booktitle = {NeurIPS 2026 Workshop on Evaluation of Interactive Agents},
      year      = {2026}
    }

## License

MIT. See `LICENSE`.
