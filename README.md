# CS357 Multi-Agent Lab (code path)

## Files
- `config.json` — model/run settings
- `rubric.json`, `rubric_spotify.json` — Part A rubrics
- `critique_refine.py` — Part A generator + critic + loop
- `lab4.py` — Part B debate + Part C clustering/synthesis
- `run_a.py`, `run_b.py`, `run_c.py` — entry scripts
- `practice_*.txt`, `tryit_*.txt`, `changed_*.txt` — saved outputs

## Commands
```bash
python3 -m venv .venv
. .venv/bin/activate
pip install requests sentence-transformers scikit-learn numpy

python3 run_a.py | tee practice_a.txt
python3 run_b.py | tee practice_b.txt
python3 run_c.py | tee practice_c.txt

python3 run_a.py rubric_spotify.json "Write a Python docstring for a function that calls the Spotify Web API to return the current user's top tracks. Return only the docstring (triple-quoted)." | tee tryit_a.txt
python3 run_b.py "Is having a girlfriend good for productivity? Give a yes/no/depends answer with a one-line reason and end with ANSWER: line." | tee tryit_b.txt
python3 run_c.py "What habits make a solo developer most productive at night?" | tee tryit_c.txt
```

## Versions
- Python 3.12.3
- requests 2.32.3
- sentence-transformers 3.4.1
- scikit-learn 1.9.1
- numpy 2.1.3
- Ollama model: llama3.2 (local)

## Changed settings (one run each, then reverted)
- Part A: `round_budget` 5 -> 1 (`changed_a.txt`: 1 round, accepted)
- Part B: `debate.num_agents` 3 -> 5 (`changed_b.txt`: 11 model calls total incl. judge; majority/judge showed ANSWER parsing warning behavior unchanged)
- Part C: `consensus.distance_threshold` 0.3 -> 0.5 (`changed_c.txt`: 1 cluster)
