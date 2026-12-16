# TASK: Build the CS357 multi-agent lab (code path). Work in this directory only.

Keep all scratch files inside this repo (e.g. ./.scratch/), never /tmp.
Use the Python venv in ./.venv (create it: python3 -m venv .venv; then pip install requests sentence-transformers scikit-learn numpy).
Ollama runs at http://localhost:11434/api/chat with model llama3.2 (already pulled). Do NOT pull or run other models.

## Files to create

1. config.json
{
  "model": "llama3.2",
  "provider_url": "http://localhost:11434/api/chat",
  "api_key": null,
  "generator_temp_first": 0.8,
  "generator_temp_revise": 0.3,
  "critic_temp": 0.0,
  "critic_seed": 42,
  "round_budget": 5,
  "rubric_file": "rubric.json",
  "debate": {"num_agents": 3, "num_rounds": 2, "temperature_schedule": [0.7, 0.4], "seed_base": 100},
  "consensus": {"num_samples": 6, "sample_temperature": 0.8, "synthesizer_temperature": 0.1,
                "distance_threshold": 0.3, "embed_model": "all-MiniLM-L6-v2"}
}

2. rubric.json: the four docstring criteria C1 Purpose, C2 Parameters, C3 Return value, C4 Example, with task "function_docstring" and accept_threshold "All four criteria must be met for a verdict of 'accept'." (descriptors as the lab text).

3. rubric_spotify.json: same shape, task about a docstring for a Python function that calls the Spotify Web API (get the current user's top tracks). Keep ids C1-C4, same accept_threshold line.

4. critique_refine.py: complete the # TODO lines in critique_refine_loop only (set draft via generate_draft(task_description, previous_draft=draft, critique=critique, config=config); critique via critic(draft, rubric, config); return (draft, critique, round_num, "accepted") on accept). Keep the rest of the file exactly as given. Every model call must be inside try/except that prints a located [lab3:...] message and a traceback.

5. lab4.py: contains agent_respond, extract_answer, run_debate, majority_vote, judge_aggregate, sample_drafts, cluster_drafts, synthesize, run_consensus. Fill the TODOs:
   - extract_answer: re.findall(r"ANSWER:\s*(.+)", text, re.IGNORECASE); return last match .strip(); else print "[lab4:extract_answer] WARNING: Agent {agent_id}, round {round_num}: no ANSWER: line found." and return None.
   - majority_vote: Counter(final_answers.values()).most_common(1)[0][0].
   - cluster_drafts loop: centroid = normed[indices].mean(axis=0); centroid = centroid / np.linalg.norm(centroid); similarities = [normed[i] @ centroid for i in indices]; best_idx = indices[int(np.argmax(similarities))].
   - Add the missing imports (requests, traceback) at top. Every model/embedding call gets its own try/except with a located message and traceback.

6. run_a.py (Part A): TASK = the merge_sorted_lists docstring task from the lab; RUBRIC_FILE = "rubric.json"; run single call then loop; print results. Also support a second run with RUBRIC_FILE from an env var or argv so Try It can use rubric_spotify.json.

7. run_b.py (Part B): QUESTION = the backpack question; single call, run_debate, majority_vote, judge_aggregate, print "Debate model calls: calls + 1". Use argv or env var for question override so Try It can use "Is having a girlfriend good for productivity?"

8. run_c.py (Part C): QUESTION = "What makes a great study group, and what are the biggest pitfalls to avoid?" single call then run_consensus; print clusters and synthesis. Accept question override via argv.

9. README.md: path = code; list commands; list versions (pip show ...); three changed-setting lines (see below).

## Settings
Practice runs use config.json as written above.
Changed settings (run once, record in readme, then REVERT to the values above):
- Part A: round_budget 5 -> 1
- Part B: num_agents 3 -> 5
- Part C: distance_threshold 0.3 -> 0.5
Save each changed run to changed_a.txt, changed_b.txt, changed_c.txt.

## Outputs to produce (run them, save stdout with tee)
- python3 run_a.py | tee practice_a.txt
- python3 run_b.py | tee practice_b.txt
- python3 run_c.py | tee practice_c.txt
- Try It (no edits to the spec; pass the question via argv):
  - Part A: python3 run_a.py rubric_spotify.json "Write a Python docstring for a function that calls the Spotify Web API to return the current user's top tracks." | tee tryit_a.txt
  - Part B: python3 run_b.py "Is having a girlfriend good for productivity? Give a yes/no/depends answer with a one-line reason and end with ANSWER: line." | tee tryit_b.txt
  - Part C: python3 run_c.py "What habits make a solo developer most productive at night?" | tee tryit_c.txt

## Rules
- A missing ANSWER: line must show as a WARNING, never a silent guess.
- Do not commit .venv, .scratch, __pycache__ (add .gitignore).
- When finished, run the three practice scripts, confirm the files exist and are non-empty, then git init (if needed), git add -A, commit "CS357 multi-agent lab: code, practice runs, Try It", and push to origin main (create repo with gh repo create ddavisUrsinus/cs357-multiagent --public --source=. --remote=origin --push if no remote exists).
- Report back in <=10 lines: commit SHA, which files were created, the output of each practice run's last line (stopping reason / majority + judge / cluster count), and any errors.
