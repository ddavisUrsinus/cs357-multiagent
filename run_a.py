import os
import sys

from critique_refine import critique_refine_loop, generate_draft, load_json


DEFAULT_TASK = """Write a Python docstring for this function. Return only the docstring (triple-quoted).

def merge_sorted_lists(a, b):
    \"\"\"???\"\"\"
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i]); i += 1
        else:
            out.append(b[j]); j += 1
    out.extend(a[i:]); out.extend(b[j:])
    return out
"""


def main():
    config = load_json("config.json")
    rubric_file = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("RUBRIC_FILE", config.get("rubric_file", "rubric.json"))
    task = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("TASK_DESCRIPTION", DEFAULT_TASK)
    rubric = load_json(rubric_file)

    print("=== Part A: Single generator call (baseline) ===")
    try:
        baseline = generate_draft(task, previous_draft=None, critique=None, config=config)
        print(baseline)
    except Exception:
        print("[run_a] Baseline generation failed.")

    print("\n=== Part A: Critique-refine loop ===")
    draft, critique, rounds, status = critique_refine_loop(task, rubric, config)

    print("\n=== Part A Summary ===")
    print(f"Rubric: {rubric_file}")
    print(f"Rounds run: {rounds}")
    print(f"Stopping reason: {status}")
    if critique:
        print(f"Verdict: {critique.get('verdict')}")
        issues = critique.get("issues", [])
        if issues:
            print("Issues:")
            for issue in issues:
                print(f"  - {issue}")
        else:
            print("Issues: none")
    print("\nFinal draft:")
    print(draft)


if __name__ == "__main__":
    main()
