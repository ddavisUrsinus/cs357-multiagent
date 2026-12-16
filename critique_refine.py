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


def strip_code_fences(text):
    if text is None:
        return text
    stripped = text.strip()
    if stripped.startswith("```"):
        # remove opening fence like ```python or ```
        first_newline = stripped.find("\n")
        if first_newline != -1:
            stripped = stripped[first_newline + 1:]
        else:
            stripped = ""
        if stripped.rstrip().endswith("```"):
            stripped = stripped.rstrip()[:-3]
    return stripped.strip()


def generate_draft(task_description, previous_draft=None, critique=None, config=None):
    temperature = config["generator_temp_first"] if previous_draft is None else config["generator_temp_revise"]
    seed = config.get("critic_seed", 42)
    if previous_draft is None or critique is None:
        messages = [
            {"role": "system", "content": "You are a careful Python developer. Produce the requested artifact directly."},
            {"role": "user", "content": task_description},
        ]
    else:
        issues = critique.get("issues", []) if isinstance(critique, dict) else []
        issues_text = "\n".join(f"- {issue}" for issue in issues) if issues else "- Address all rubric criteria."
        messages = [
            {"role": "system", "content": "You are a careful Python developer revising a draft to satisfy a rubric critique."},
            {"role": "user", "content": (
                f"Task:\n{task_description}\n\n"
                f"Previous draft:\n{previous_draft}\n\n"
                f"Critic verdict: {critique.get('verdict', 'revise') if isinstance(critique, dict) else 'revise'}\n"
                f"Issues to fix:\n{issues_text}\n\n"
                "Revise the draft to address every issue. Return only the revised draft."
            )},
        ]
    try:
        draft = call_llm(messages, temperature=temperature, seed=seed, config=config)
        return strip_code_fences(draft)
    except Exception as e:
        print(f"[lab3:generator] ERROR: model call failed ({e}).")
        traceback.print_exc()
        raise


def critique_draft(draft, rubric, config):
    rubric_text = build_rubric_text(rubric)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict rubric critic. Return ONLY JSON with this exact schema: "
                '{"verdict": "accept" or "revise", "issues": ["..."]}. '
                "Use verdict \"accept\" only if all rubric criteria are fully met. "
                "If any criterion is missing or unclear, use verdict \"revise\" and list concrete issues. "
                "Do not include markdown fences or extra keys."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Rubric:\n{rubric_text}\n\n"
                f"Draft:\n{draft}\n\n"
                "Return ONLY JSON."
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
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            first_newline = cleaned.find("\n")
            cleaned = cleaned[first_newline + 1:] if first_newline != -1 else ""
            if cleaned.rstrip().endswith("```"):
                cleaned = cleaned.rstrip()[:-3]
            cleaned = cleaned.strip()
        result = json.loads(cleaned)
        assert isinstance(result, dict)
        assert "verdict" in result and "issues" in result
        assert result["verdict"] in ("accept", "revise")
        assert isinstance(result["issues"], list)
        result["issues"] = [str(i) for i in result["issues"]]
        return result
    except Exception:
        print("[lab3:critique_draft:json_parse] ERROR: could not parse critic JSON; returning revise.")
        return {"verdict": "revise", "issues": [f"[JSON parse failure] Raw output: {raw}"]}


# Backward-compatible alias
critic = critique_draft


def format_critique(critique):
    verdict = critique.get("verdict", "revise")
    lines = [f"Verdict: {verdict}"]
    issues = critique.get("issues", [])
    if issues:
        lines.append("Issues:")
        for issue in issues:
            lines.append(f"- {issue}")
    else:
        lines.append("Issues: none")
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
            critique = critique_draft(draft, rubric, config)
        except Exception:
            return (draft, critique, round_num, "error")

        print("\n--- Critique ---")
        print(format_critique(critique))

        if critique.get("verdict") == "accept":
            return (draft, critique, round_num, "accepted")

    return (draft, critique, round_num, "budget_exhausted")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
