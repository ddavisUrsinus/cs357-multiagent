import json
import re
import traceback
from collections import Counter

import numpy as np
import requests
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering


def call_llm(messages, temperature, seed, config):
    url = config["provider_url"]
    model = config["model"]
    headers = {"Content-Type": "application/json"}
    if config.get("api_key"):
        headers["Authorization"] = f"Bearer {config['api_key']}"
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "seed": seed},
    }
    response = requests.post(url, headers=headers, json=payload, timeout=120)
    response.raise_for_status()
    data = response.json()
    return data["message"]["content"]


def agent_respond(question, agent_id, round_num, transcript, config):
    debate = config["debate"]
    temps = debate.get("temperature_schedule", [0.7])
    temperature = temps[min(round_num - 1, len(temps) - 1)]
    seed = debate.get("seed_base", 100) + agent_id * 10 + round_num
    if round_num == 1 or not transcript:
        user = (
            f"Question:\n{question}\n\n"
            "Give your answer with brief reasoning. End with a final line exactly in the form:\n"
            "ANSWER: <your answer>"
        )
    else:
        user = (
            f"Question:\n{question}\n\n"
            f"Transcript so far:\n{transcript}\n\n"
            "Consider the other agents' responses, then give your updated answer. "
            "End with a final line exactly in the form:\nANSWER: <your answer>"
        )
    messages = [
        {"role": "system", "content": f"You are Agent {agent_id} in a multi-agent debate. Be clear and decisive."},
        {"role": "user", "content": user},
    ]
    try:
        return call_llm(messages, temperature=temperature, seed=seed, config=config)
    except Exception as e:
        print(f"[lab4:agent_respond] ERROR: Agent {agent_id}, round {round_num} model call failed ({e}).")
        traceback.print_exc()
        return f"ERROR: agent {agent_id} round {round_num} failed.\nANSWER: ERROR"


def extract_answer(text, agent_id=None, round_num=None):
    matches = re.findall(r"ANSWER:\s*(.+)", text, re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    print(f"[lab4:extract_answer] WARNING: Agent {agent_id}, round {round_num}: no ANSWER: line found.")
    return None


def run_debate(question, config):
    debate = config["debate"]
    num_agents = int(debate["num_agents"])
    num_rounds = int(debate["num_rounds"])
    transcript = ""
    all_rounds = []
    final_answers = {}

    for round_num in range(1, num_rounds + 1):
        print(f"\n=== Debate Round {round_num} ===")
        round_answers = {}
        for agent_id in range(1, num_agents + 1):
            response = agent_respond(question, agent_id, round_num, transcript, config)
            answer = extract_answer(response, agent_id=agent_id, round_num=round_num)
            round_answers[agent_id] = {"response": response, "answer": answer}
            print(f"\n--- Agent {agent_id} ---")
            print(response)
            print(f"[parsed] Agent {agent_id} round {round_num} ANSWER: {answer}")
            transcript += f"\nAgent {agent_id} (round {round_num}):\n{response}\n"
        all_rounds.append(round_answers)
        if round_num == num_rounds:
            for agent_id, info in round_answers.items():
                if info["answer"] is not None:
                    final_answers[agent_id] = info["answer"]

    calls = num_agents * num_rounds
    return final_answers, transcript, all_rounds, calls


def majority_vote(final_answers):
    if not final_answers:
        print("[lab4:majority_vote] WARNING: no valid ANSWER lines to vote on.")
        return None
    return Counter(final_answers.values()).most_common(1)[0][0]


def judge_aggregate(question, transcript, final_answers, config):
    answers_text = "\n".join(f"- Agent {agent_id}: {ans}" for agent_id, ans in final_answers.items()) or "(no valid answers)"
    messages = [
        {"role": "system", "content": "You are a neutral judge aggregating a multi-agent debate. Be concise and decisive."},
        {"role": "user", "content": (
            f"Question:\n{question}\n\n"
            f"Final parsed answers:\n{answers_text}\n\n"
            f"Debate transcript:\n{transcript}\n\n"
            "Give a short aggregated judgment and end with a final line exactly in the form:\n"
            "ANSWER: <your answer>"
        )},
    ]
    try:
        text = call_llm(messages, temperature=0.1, seed=config.get("critic_seed", 42), config=config)
    except Exception as e:
        print(f"[lab4:judge_aggregate] ERROR: judge model call failed ({e}).")
        traceback.print_exc()
        return None, f"ERROR: {e}"
    answer = extract_answer(text, agent_id="judge", round_num="final")
    return answer, text


def sample_drafts(question, config):
    consensus = config["consensus"]
    n = int(consensus["num_samples"])
    temperature = float(consensus["sample_temperature"])
    drafts = []
    for i in range(1, n + 1):
        messages = [
            {"role": "system", "content": "You are a thoughtful assistant. Answer clearly and concretely."},
            {"role": "user", "content": question},
        ]
        seed = 200 + i
        try:
            text = call_llm(messages, temperature=temperature, seed=seed, config=config)
            drafts.append(text)
            print(f"\n--- Sample {i} ---")
            print(text)
        except Exception as e:
            print(f"[lab4:sample_drafts] ERROR: sample {i} model call failed ({e}).")
            traceback.print_exc()
            drafts.append(f"[ERROR sample {i}: {e}]")
    return drafts


def cluster_drafts(drafts, config):
    consensus = config["consensus"]
    model_name = consensus.get("embed_model", "all-MiniLM-L6-v2")
    threshold = float(consensus.get("distance_threshold", 0.3))
    try:
        model = SentenceTransformer(model_name)
        embeddings = model.encode(drafts, normalize_embeddings=True)
    except Exception as e:
        print(f"[lab4:cluster_drafts] ERROR: embedding/clustering setup failed ({e}).")
        traceback.print_exc()
        return [{"label": 0, "indices": list(range(len(drafts))), "representative": drafts[0] if drafts else "", "size": len(drafts)}]

    normed = np.asarray(embeddings, dtype=float)
    # Defensive normalization
    norms = np.linalg.norm(normed, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed = normed / norms

    n = len(drafts)
    if n == 0:
        return []
    if n == 1:
        return [{"label": 0, "indices": [0], "representative": drafts[0], "size": 1}]

    try:
        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=threshold,
            metric="cosine",
            linkage="average",
        )
        labels = clustering.fit_predict(normed)
    except Exception as e:
        print(f"[lab4:cluster_drafts] ERROR: clustering failed ({e}).")
        traceback.print_exc()
        labels = np.zeros(n, dtype=int)

    clusters = []
    for label in sorted(set(labels)):
        indices = [i for i, l in enumerate(labels) if l == label]
        centroid = normed[indices].mean(axis=0)
        centroid_norm = np.linalg.norm(centroid)
        if centroid_norm == 0:
            centroid_norm = 1.0
        centroid = centroid / centroid_norm
        similarities = [float(normed[i] @ centroid) for i in indices]
        best_idx = indices[int(np.argmax(similarities))]
        clusters.append({
            "label": int(label),
            "indices": [i + 1 for i in indices],  # 1-based sample numbers for display
            "representative": drafts[best_idx],
            "representative_sample": best_idx + 1,
            "size": len(indices),
        })
    # sort largest first
    clusters.sort(key=lambda c: (-c["size"], c["label"]))
    return clusters


def synthesize(question, clusters, config):
    consensus = config["consensus"]
    parts = []
    for c in clusters:
        parts.append(f"Cluster {c['label']} (size {c['size']}, samples {c['indices']}):\n{c['representative']}")
    cluster_text = "\n\n".join(parts) if parts else "(no clusters)"
    messages = [
        {"role": "system", "content": "You synthesize multiple draft answers into one clear, balanced answer."},
        {"role": "user", "content": (
            f"Question:\n{question}\n\n"
            f"Cluster representatives:\n{cluster_text}\n\n"
            "Synthesize these into one strong answer. Note common ground and important differences. "
            "Be concrete and practical."
        )},
    ]
    try:
        return call_llm(messages, temperature=float(consensus.get("synthesizer_temperature", 0.1)),
                        seed=config.get("critic_seed", 42), config=config)
    except Exception as e:
        print(f"[lab4:synthesize] ERROR: synthesizer model call failed ({e}).")
        traceback.print_exc()
        return f"ERROR: synthesis failed ({e})"


def run_consensus(question, config):
    drafts = sample_drafts(question, config)
    clusters = cluster_drafts(drafts, config)
    synthesis = synthesize(question, clusters, config)
    return drafts, clusters, synthesis


def load_config(path="config.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
