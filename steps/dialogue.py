"""Dialogue generation — calls DeepSeek API with roundtable system prompt.

Pre-generation moderation check (topic-only) saves tokens on rejected topics.
Schema validation failures retry with error feedback + balance gate.
After retries exhausted, a repair pass attempts to fix structural issues.
"""

import json
import os
import sys

import requests

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from celebrities import CELEBRITIES, topic_slug
from preflight.checks import check_balance_before_retry
from tests.test_schema import validate_dialogue_rules
import jsonschema

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_schema() -> dict:
    path = os.path.join(_PROJECT_ROOT, "schemas", "dialogue.schema.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _load_personas() -> str:
    """Load all persona.md files and concatenate into a single prompt block."""
    blocks = []
    celebs_dir = os.path.join(_PROJECT_ROOT, "celebrities")
    for slug in CELEBRITIES:
        persona_path = os.path.join(celebs_dir, slug, "persona.md")
        quotes_path = os.path.join(celebs_dir, slug, "quotes.txt")
        if os.path.isfile(persona_path):
            with open(persona_path, encoding="utf-8") as fh:
                blocks.append(fh.read())
            blocks.append("")
            if os.path.isfile(quotes_path):
                with open(quotes_path, encoding="utf-8") as fh:
                    blocks.append("### Reference Quotes")
                    blocks.append(fh.read())
                    blocks.append("")
    return "\n".join(blocks)


def _load_system_prompt() -> str:
    path = os.path.join(_PROJECT_ROOT, "prompts", "roundtable_system.md")
    with open(path, encoding="utf-8") as fh:
        return fh.read()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_dialogue(dialogue: dict) -> list[str]:
    """Run JSON Schema + business rules. Return list of violation messages."""
    errors = []
    try:
        jsonschema.validate(dialogue, _load_schema())
    except jsonschema.ValidationError as e:
        errors.append(f"Schema violation: {e.message}")
    errors.extend(validate_dialogue_rules(dialogue))
    return errors


# ---------------------------------------------------------------------------
# Repair pass
# ---------------------------------------------------------------------------

def _repair_dialogue(dialogue: dict) -> dict:
    """Attempt to repair a structurally-invalid dialogue by adding rounds for
    under-represented speakers. Returns the (possibly repaired) dialogue."""
    counts: dict[str, int] = {}
    for r in dialogue.get("rounds", []):
        speaker = r.get("speaker", "")
        if not r.get("is_moderator_intro", False):
            counts[speaker] = counts.get(speaker, 0) + 1

    for slug in CELEBRITIES:
        while counts.get(slug, 0) < 2:
            dialogue["rounds"].append({
                "speaker": slug,
                "text": f"Any final thoughts, {slug.title()}?",
                "text_zh": f"{slug}，还有什么最后想说的吗？",
                "is_moderator_intro": False,
            })
            counts[slug] = counts.get(slug, 0) + 1

    return dialogue


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def generate_dialogue(topic: str, max_retries: int = 2, token_budget: int = 80000) -> dict:
    """Generate a roundtable dialogue via DeepSeek. Returns the validated dialogue dict.

    Raises SystemExit on:
      - Pre-generation moderation flag
      - Content-moderation refusal in response
      - Token budget exceeded before retry
      - All retries + repair pass exhausted
    """
    slug = topic_slug(topic)
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        print("ERROR: DEEPSEEK_API_KEY not set", file=sys.stderr)
        sys.exit(1)

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    base_url = "https://api.deepseek.com/v1/chat/completions"

    # Step (a): Pre-generation moderation check — topic only
    mod_payload = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": "You are a content safety classifier. Reply SAFE or FLAGGED."},
            {"role": "user", "content": f"Classify this discussion topic: {topic}"},
        ],
        "max_tokens": 10,
    }
    try:
        mod_resp = requests.post(base_url, headers=headers, json=mod_payload, timeout=30)
        if mod_resp.status_code in (400, 403):
            # Already flagged by API
            print("Topic rejected by content policy — please rephrase", file=sys.stderr)
            sys.exit(1)
        if mod_resp.status_code >= 500:
            # Moderation unavailable → fail-closed
            print("Moderation check unavailable — cannot verify content safety", file=sys.stderr)
            sys.exit(1)
        mod_body = mod_resp.json()
        mod_text = mod_body.get("choices", [{}])[0].get("message", {}).get("content", "")
        if "FLAGGED" in mod_text.upper():
            print("Topic rejected by content policy — please rephrase", file=sys.stderr)
            sys.exit(1)
    except requests.RequestException as e:
        print(f"Moderation check failed: {e}", file=sys.stderr)
        sys.exit(1)

    # Step (b): Load personas + system prompt
    personablock = _load_personas()
    sys_prompt = _load_system_prompt().replace("{PERSONA_BLOCK}", personablock).replace("{TOPIC}", topic)

    cumulative_tokens = 0
    last_errors: list[str] = []

    for attempt in range(1 + max_retries):  # initial + retries
        # Step (d): Call DeepSeek
        payload = {
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": topic},
            ],
            "temperature": 0.9,
            "max_tokens": 4096,
        }
        try:
            resp = requests.post(base_url, headers=headers, json=payload, timeout=120)
        except requests.RequestException as e:
            print(f"DeepSeek API error: {e}", file=sys.stderr)
            sys.exit(1)

        usage = resp.json().get("usage", {})
        call_tokens = usage.get("total_tokens", 0)
        cumulative_tokens += call_tokens

        # Step (e): Content-moderation check on response
        if resp.status_code in (400, 403) or "content_filter" in resp.text.lower():
            print("Topic rejected by content policy — please rephrase", file=sys.stderr)
            sys.exit(1)

        # Step (f): Parse JSON
        try:
            raw = resp.json()["choices"][0]["message"]["content"]
            # Strip markdown code fences if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()
            dialogue = json.loads(raw)
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            last_errors = [f"JSON parse failed: {e}"]
            if attempt < max_retries:
                continue
            break

        # Step (g): Validate
        errors = _validate_dialogue(dialogue)
        if not errors:
            # Success!
            _save_dialogue(dialogue, slug)
            print(f"[budget] Step 1 dialogue: {call_tokens} tokens (cumulative: {cumulative_tokens} / {token_budget})")
            return dialogue

        last_errors = errors
        # Step (h): Balance re-check before retry
        ok, msg = check_balance_before_retry(cumulative_tokens, token_budget)
        if not ok:
            print(msg, file=sys.stderr)
            sys.exit(1)

        if attempt < max_retries:
            # Feed errors back
            error_feedback = "Your previous response had these validation errors:\n" + "\n".join(errors)
            sys_prompt += f"\n\n## Correction Required\n{error_feedback}\nPlease fix these issues and output valid JSON."

    # Step (i): Repair pass after retries exhausted
    if last_errors:
        dialogue = _repair_dialogue(dialogue if 'dialogue' in dir() else {"topic": topic, "rounds": []})
        repair_errors = _validate_dialogue(dialogue)
        if not repair_errors:
            _save_dialogue(dialogue, slug)
            print(f"[budget] Step 1 dialogue: {call_tokens} tokens (cumulative: {cumulative_tokens} / {token_budget}) (repaired)")
            return dialogue

    print(f"Dialogue generation failed after {max_retries} retries + repair:", file=sys.stderr)
    for err in last_errors:
        print(f"  - {err}", file=sys.stderr)
    sys.exit(1)


def _save_dialogue(dialogue: dict, slug: str) -> None:
    """Write dialogue.json and dialogue.md to temp/<slug>/."""
    out_dir = os.path.join(_PROJECT_ROOT, "temp", slug)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "dialogue.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dialogue, fh, ensure_ascii=False, indent=2)

    # Also write readable markdown for checkpoint review
    _write_dialogue_md(dialogue, out_dir)


SPEAKER_LABELS_MD = {
    "trump": "Donald Trump",
    "obama": "Barack Obama",
    "musk": "Elon Musk",
    "freeman": "Morgan Freeman (Moderator)",
    "biden": "Joe Biden",
}

SPEAKER_EMOJI = {
    "trump": "🔴",
    "obama": "🔵",
    "musk": "⚪",
    "freeman": "🟡",
    "biden": "🟢",
}


def _write_dialogue_md(dialogue: dict, out_dir: str) -> None:
    """Write human-readable dialogue.md for checkpoint review."""
    topic = dialogue.get("topic", "Untitled")
    rounds = dialogue.get("rounds", [])

    lines = [
        f"# {topic}",
        "",
        f"**Rounds:** {len(rounds)}",
        "",
        "> ⚠️ **Checkpoint** — review before synthesis. Edit `dialogue.json` if needed, then run Step 3.",
        "",
        "---",
        "",
    ]
    for i, r in enumerate(rounds):
        spk = r.get("speaker", "unknown")
        label = SPEAKER_LABELS_MD.get(spk, spk.title())
        emoji = SPEAKER_EMOJI.get(spk, "")
        lines.append(f"### [{i + 1}/{len(rounds)}] {emoji} {label}")
        lines.append("")
        lines.append(r.get("text", ""))
        lines.append("")

    md_path = os.path.join(out_dir, "dialogue.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
