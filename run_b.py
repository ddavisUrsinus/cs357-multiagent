import os
import sys

from lab4 import judge_aggregate, load_config, majority_vote, run_debate, call_llm


DEFAULT_QUESTION = (
    "A student can only carry 3 items in a backpack for a day on campus: "
    "laptop, charger, notebook, water bottle, snack. Which 3 should they pick and why? "
    "Give a clear recommendation and end with a final line exactly in the form: ANSWER: <items>"
)


def single_call(question, config):
    messages = [
        {"role": "system", "content": "Answer clearly and end with a final line exactly in the form: ANSWER: <your answer>"},
        {"role": "user", "content": question},
    ]
    return call_llm(messages, temperature=0.7, seed=99, config=config)


def main():
    config = load_config("config.json")
    question = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("QUESTION", DEFAULT_QUESTION)

    print("=== Part B: Single model call (baseline) ===")
    try:
        baseline = single_call(question, config)
        print(baseline)
    except Exception as e:
        print(f"[run_b] Baseline call failed: {e}")

    print("\n=== Part B: Debate ===")
    final_answers, transcript, all_rounds, calls = run_debate(question, config)
    majority = majority_vote(final_answers)
    judge_answer, judge_text = judge_aggregate(question, transcript, final_answers, config)

    print("\n=== Part B Summary ===")
    print(f"Question: {question}")
    print("Final parsed answers:")
    for agent_id, ans in final_answers.items():
        print(f"  - Agent {agent_id}: {ans}")
    print(f"Majority vote: {majority}")
    print("Judge aggregation:")
    print(judge_text)
    print(f"Judge ANSWER: {judge_answer}")
    print(f"Debate model calls: {calls + 1}")


if __name__ == "__main__":
    main()
