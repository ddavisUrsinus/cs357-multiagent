# CS357 Multi-Agent Lab (code path)

Path: **code** (Python + local Ollama).

## Model / environment
- Model: `llama3.2` (Ollama at `http://localhost:11434/api/chat`)
- Python: 3.12.3
- Package versions (`pip show`):
  - requests 2.32.3
  - sentence-transformers 3.4.1
  - scikit-learn 1.9.1
  - numpy 2.1.3

## Files
- `config.json` — model/run settings
- `rubric.json`, `rubric_spotify.json` — Part A rubrics
- `critique_refine.py` — Part A generator + JSON critic + critique/refine loop
- `lab4.py` — Part B debate + Part C clustering/synthesis
- `run_a.py`, `run_b.py`, `run_c.py` — entry scripts
- `practice_*.txt`, `tryit_*.txt`, `changed_*.txt` — saved outputs

## Commands run
```bash
python3 -m venv .venv
. .venv/bin/activate
pip install requests sentence-transformers scikit-learn numpy

python3 run_a.py | tee practice_a.txt
python3 run_b.py | tee practice_b.txt
python3 run_c.py | tee practice_c.txt

# Try It
python3 run_a.py rubric_spotify.json "Write a Python docstring for a function that calls the Spotify Web API to return the current user's top tracks." | tee tryit_a.txt
python3 run_b.py "Is having a girlfriend good for productivity? Give yes/no/depends with one-line reason and end with ANSWER: line." | tee tryit_b.txt
python3 run_c.py "What habits make a solo developer most productive at night?" | tee tryit_c.txt
```

## Changed-setting runs (one run each, then reverted)
- Part A: `round_budget` 5 -> 1 (`changed_a.txt`). Result: 1 round, stopping reason `accepted` (no revision loop possible).
- Part B: `debate.num_agents` 3 -> 5 (`changed_b.txt`). Result: 11 debate model calls total (5 agents x 2 rounds + 1 judge); majority vote `laptop, charger, water bottle`, judge ANSWER included snack (`laptop, charger, water bottle, snack`).
- Part C: `consensus.distance_threshold` 0.3 -> 0.5 (`changed_c.txt`). Result: 1 cluster (higher threshold merged samples).

Config was reverted to spec values after changed-setting runs (`round_budget=5`, `num_agents=3`, `distance_threshold=0.3`).

## Try It results (call counts)
- Part A (Spotify docstring): critic uses strict JSON `{"verdict":"accept|revise","issues":[...]}`; 2 model calls per round (generator + critic) plus 1 baseline call. Try It run: 5 rounds, budget_exhausted (10 loop calls + 1 baseline = 11 calls). Practice run: 2 rounds, accepted (4 loop calls + 1 baseline = 5 calls).
- Part B (girlfriend/productivity): 3 agents x 2 rounds + 1 judge = 7 model calls. Final majority/judge: `Yes`.
- Part C (solo developer at night): 6 samples + 1 synthesizer = 7 model calls. Result: 1 cluster synthesized.

## AI-use disclosure
OpenCode (big-pickle) wrote the code under Hermes supervision.
