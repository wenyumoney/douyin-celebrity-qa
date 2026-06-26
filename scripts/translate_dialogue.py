"""Translate dialogue to Chinese and add text_zh fields."""
import json, os, sys
import requests

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)
from celebrities import topic_slug


def translate_dialogue(slug: str) -> dict:
    """Add Chinese translations (text_zh) to all rounds in dialogue.json."""
    dialogue_path = os.path.join(_PROJECT_ROOT, "temp", slug, "dialogue.json")
    with open(dialogue_path, encoding="utf-8") as f:
        dialogue = json.load(f)

    # Skip if already translated
    if all(r.get("text_zh", "").strip() for r in dialogue["rounds"]):
        print("All rounds already have text_zh — skipping translation")
        return dialogue

    texts = [r["text"] for r in dialogue["rounds"]]
    speaker_names = {
        "trump": "Trump (bombastic, boastful)",
        "obama": "Obama (eloquent, thoughtful)",
        "biden": "Biden (folksy, plain-spoken)",
        "musk": "Musk (technical, first-principles)",
        "freeman": "Freeman (narrative, philosophical)",
    }

    prompt_parts = [
        "Translate the following English debate lines to natural, colloquial Chinese (简体中文).",
        "Match each speaker's style:",
        "- Trump: bombastic, boastful, dramatic. Use short punchy Chinese.",
        "- Obama: eloquent, thoughtful, measured. Use refined Chinese.",
        "- Biden: folksy, plain-spoken, uses 'look' and 'c'mon'. Use down-to-earth Chinese.",
        "- Musk: technical, first-principles, engineering mindset. Use precise Chinese.",
        "- Freeman: narrative, philosophical, deep voice feel. Use elegant Chinese.",
        "",
        "Return ONLY a JSON array of strings, same order as input:",
    ]

    for i, r in enumerate(dialogue["rounds"]):
        spk = r["speaker"]
        style = speaker_names.get(spk, spk)
        prompt_parts.append(f"{i}. [{style}] {r['text']}")

    prompt = "\n".join(prompt_parts)

    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        print("ERROR: DEEPSEEK_API_KEY not set", file=sys.stderr)
        sys.exit(1)

    resp = requests.post(
        "https://api.deepseek.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
            "max_tokens": 4096,
        },
        timeout=120,
    )

    body = resp.json()
    raw = body["choices"][0]["message"]["content"]

    # Strip markdown code fences
    for fence in ["```json", "```"]:
        if fence in raw:
            raw = raw.split(fence)[1]
            break

    translations = json.loads(raw.strip())

    if len(translations) != len(dialogue["rounds"]):
        print(f"WARNING: got {len(translations)} translations, expected {len(dialogue['rounds'])}", file=sys.stderr)

    for i, zh in enumerate(translations):
        if i < len(dialogue["rounds"]):
            dialogue["rounds"][i]["text_zh"] = zh

    # Save
    with open(dialogue_path, "w", encoding="utf-8") as f:
        json.dump(dialogue, f, ensure_ascii=False, indent=2)

    # Update markdown too
    from steps.dialogue import _write_dialogue_md
    _write_dialogue_md(dialogue, os.path.dirname(dialogue_path))

    print(f"Translated {len(translations)} rounds -> {dialogue_path}")
    return dialogue


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--slug", required=True)
    args = parser.parse_args()
    translate_dialogue(args.slug)
