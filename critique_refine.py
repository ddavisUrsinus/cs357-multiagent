import json
import requests
import traceback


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


def build_rubric_text(rubric):
    lines = [f"Task: {rubric['task']}", "Criteria:"]
    for c in rubric["criteria"]:
        lines.append(f"- {c['id']} {c['name']}: {c['descriptor']}")
    lines.append(f"Threshold: {rubric['accept_threshold']}")
    return "\n".join(lines)


def generate_draft(task_description, previous_draft=None, critique=None, config=None):
    temperature = config["generator_temp_first"] if previous_draft is None else config["generator_temp_revise"]
    seed = config.get("critic_seed", 42)
    if previous_draft is None or critique is None:
        messages = [
            {"role": "system", "content": "You are a careful Python developer. Produce the requested artifact directly."},
            {"role": "user", "content": task_description},
        ]
    else:
        messages = [
            {"role": "system", "content": "You are a careful Python developer revising a draft to satisfy a rubric critique."},
            {"role": "user", "content": (
                f"Task:\n{task_description}\n\n"
                f"Previous draft:\n{previous_draft}\n\n"
                f"Critic feedback (JSON):\n{json.dumps(critique, indent=2)}\n\n"
                "Revise the draft to address every failing or unclear criterion. Return only the revised draft."
            )},
        ]
    try:
        return call_llm(messages, temperature=temperature, seed=seed, config=config)
    except Exception as e:
        print(f"[lab3:generator] ERROR: model call failed ({e}).")
        traceback.print_exc()
        raise


def critic(draft, rubric, config):
    rubric_text = build_rubric_text(rubric)
    criteria_ids = [c["id"] for c in rubric["criteria"]]
    schema_hint = {
        "criteria": [{"id": cid, "met": True, "evidence": "...", "suggestion": "..."} for cid in criteria_ids],
        "overall": "accept or revise",
    }
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict rubric critic. Return ONLY valid JSON. "
                "For each criterion include id, met (boolean), evidence (string), suggestion (string). "
                "Set overall to 'accept' only if every criterion is met; otherwise 'revise'. "
                "Do not include markdown fences."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Rubric:\n{rubric_text}\n\n"
                f"Draft:\n{draft}\n\n"
                f"Return JSON with this shape:\n{json.dumps(schema_hint)}"
            ),
        },
    ]
    try:
        raw = call_llm(messages, temperature=config["critic_temp"], seed=config["critic_seed"], config=config)
    except Exception as e:
        print(f"[lab3:critic] ERROR: model call failed ({e}).")
        traceback.print_exc()
        raise

    try:
        result = json.loads(raw)
    except Exception:
        # Try to recover JSON object from noisy output
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                result = json.loads(raw[start:end + 1])
            except Exception as e:
                print(f"[lab3:critic] ERROR: could not parse critic JSON ({e}). Raw output:\n{raw}")
                traceback.print_exc()
                raise
        else:
            print(f"[lab3:critic] ERROR: critic did not return JSON. Raw output:\n{raw}")
            raise ValueError("Critic output was not valid JSON")

    # Minimal structural validation/repair
    by_id = {item.get("id"): item for item in result.get("criteria", []) if isinstance(item, dict)}
    normalized = []
    for cid in criteria_ids:
        item = by_id.get(cid, {})
        normalized.append({
            "id": cid,
            "met": bool(item.get("met", False)),
            "evidence": str(item.get("evidence", "")),
            "suggestion": str(item.get("suggestion", "")),
        })
    all_met = all(c["met"] for c in normalized)
    overall = "accept" if all_met else "revise"
    return {"criteria": normalized, "overall": overall, "raw": result}


def format_critique(critique):
    lines = [f"Overall: {critique['overall']}"]
    for c in critique["criteria"]:
        mark = "PASS" if c["met"] else "FAIL"
        lines.append(f"- {c['id']}: {mark} | evidence: {c['evidence']} | suggestion: {c['suggestion']}")
    return "\n".join(lines)


def critique_refine_loop(task_description, rubric, config):
    budget = int(config["round_budget"])
    draft = None
    critique = None
    round_num = 0

    for round_num in range(1, budget + 1):
        print(f"\n=== Round {round_num} ===")
        try:
            if draft is None:
                draft = generate_draft(task_description, previous_draft=None, critique=None, config=config)
            else:
                draft = generate_draft(task_description, previous_draft=draft, critique=critique, config=config)
        except Exception:
            return (draft, critique, round_num, "error")

        print("\n--- Draft ---")
        print(draft)

        try:
            critique = critic(draft, rubric, config)
        except Exception:
            return (draft, critique, round_num, "error")

        print("\n--- Critique ---")
        print(format_critique(critique))

        if critique.get("overall") == "accept":
            return (draft, critique, round_num, "accepted")

    return (draft, critique, round_num, "budget_exhausted")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
