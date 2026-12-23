import openai
import time
import os
import json


# ── LLM Call ──────────────────────────────────────────────────────────────────

def ChatGPT_API(
    model: str,
    prompt: str,
    api_key: str = None,
    base_url: str = None,
    temperature: float = 0,
    max_tokens: int = None,
) -> str:
    max_retries = 10
    base_url_to_use = base_url or os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1")
    api_key_to_use = api_key or os.getenv("OPENAI_API_KEY") or "lm-studio"

    client = openai.OpenAI(api_key=api_key_to_use, base_url=base_url_to_use)

    for i in range(max_retries):
        try:
            messages = [{"role": "user", "content": prompt}]

            api_kwargs = {"model": model, "messages": messages, "temperature": temperature}
            if max_tokens is not None:
                api_kwargs["max_tokens"] = max_tokens

            response = client.chat.completions.create(**api_kwargs)
            content = response.choices[0].message.content
            return content if content is not None else ""
        except Exception:
            if i < max_retries - 1:
                time.sleep(1)
            else:
                raise RuntimeError("LLM API failed after all retries")


# ── JSON Extraction ────────────────────────────────────────────────────────────

def _normalize_for_json(text: str) -> str:
    text = text.replace(": N/A", ": null")
    text = text.replace(": True",  ": true").replace(": False", ": false").replace(": None", ": null")
    text = text.replace(",}", "}").replace(",]", "]")
    text = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    text = " ".join(text.split())
    return text


def _try_parse(text: str):
    return json.loads(_normalize_for_json(text))


def extract_json(content: str):
    if content is None:
        return {}

    candidates = []

    json_start = content.find("```json")
    if json_start != -1:
        json_end = content.find("```", json_start + 7)
        if json_end != -1:
            candidates.append(content[json_start + 7 : json_end].strip())

    generic_start = content.find("```")
    if generic_start != -1:
        generic_end = content.find("```", generic_start + 3)
        if generic_end != -1:
            candidates.append(content[generic_start + 3 : generic_end].strip())

    brace_start = content.find("{")
    brace_end   = content.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        candidates.append(content[brace_start : brace_end + 1])

    bracket_start = content.find("[")
    bracket_end   = content.rfind("]")
    if bracket_start != -1 and bracket_end > bracket_start:
        candidates.append(content[bracket_start : bracket_end + 1])

    candidates.append(content.strip())

    for candidate in candidates:
        if not candidate:
            continue
        try:
            return _try_parse(candidate)
        except Exception:
            pass

    return {}
