import os
import sys

from lab4 import call_llm, load_config, run_consensus


DEFAULT_QUESTION = "What makes a great study group, and what are the biggest pitfalls to avoid?"


def single_call(question, config):
    messages = [
        {"role": "system", "content": "Answer clearly and concretely."},
        {"role": "user", "content": question},
    ]
    return call_llm(messages, temperature=0.7, seed=199, config=config)


def main():
    config = load_config("config.json")
    question = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("QUESTION", DEFAULT_QUESTION)

    print("=== Part C: Single model call (baseline) ===")
    try:
        baseline = single_call(question, config)
        print(baseline)
    except Exception as e:
        print(f"[run_c] Baseline call failed: {e}")

    print("\n=== Part C: Self-consistency / clustering ===")
    drafts, clusters, synthesis = run_consensus(question, config)

    print("\n=== Part C Summary ===")
    print(f"Question: {question}")
    print(f"Number of samples: {len(drafts)}")
    print(f"Number of clusters: {len(clusters)}")
    for c in clusters:
        print(f"- Cluster {c['label']}: size={c['size']} samples={c['indices']} representative_sample={c.get('representative_sample')}")
    print("\nSynthesis:")
    print(synthesis)


if __name__ == "__main__":
    main()
