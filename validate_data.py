"""Validate dataset.jsonl and split it 90/10 into train.jsonl and val.jsonl."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

REQUIRED_ROLES = ("system", "user", "assistant")

TASK_PREFIXES = {
    "Explain Concept": "explain the concept:",
    "Answer Question": "answer the question:",
    "Generate Example": "generate a worked example:",
}


def classify_task(user_content: str) -> str:
    """Classify a row into one of the three tutor task types."""
    normalized = user_content.strip().lower()
    for task_name, prefix in TASK_PREFIXES.items():
        if normalized.startswith(prefix):
            return task_name
    if "example" in normalized or "worked" in normalized or "implement" in normalized:
        return "Generate Example"
    if normalized.startswith("explain"):
        return "Explain Concept"
    return "Answer Question"


def validate_row(line_num: int, raw_line: str) -> tuple[dict, str, str]:
    """Parse and validate a single JSONL record."""
    try:
        record = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Line {line_num}: Invalid JSON ({exc})") from exc

    if not isinstance(record, dict) or "messages" not in record:
        raise ValueError(f"Line {line_num}: Missing top-level 'messages' key")

    messages = record["messages"]
    if not isinstance(messages, list):
        raise ValueError(f"Line {line_num}: 'messages' must be a list")

    roles_in_order: list[str] = []
    role_map: dict[str, str] = {}
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError(f"Line {line_num}, message {idx}: Must be an object")
        role = msg.get("role")
        content = msg.get("content")
        if not isinstance(role, str) or not role.strip():
            raise ValueError(f"Line {line_num}, message {idx}: Missing or empty 'role'")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Line {line_num}, message {idx} ({role}): Empty 'content'")
        roles_in_order.append(role)
        role_map[role] = content.strip()

    missing_roles = [r for r in REQUIRED_ROLES if r not in role_map]
    if missing_roles:
        raise ValueError(f"Line {line_num}: Missing required roles: {missing_roles}")

    if tuple(roles_in_order) != REQUIRED_ROLES:
        raise ValueError(
            f"Line {line_num}: Expected role order {list(REQUIRED_ROLES)}, got {roles_in_order}"
        )

    user_prompt = role_map["user"]
    task_type = classify_task(user_prompt)
    return record, task_type, user_prompt


def stratified_split(
    records_with_tasks: list[tuple[dict, str]],
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Split records into train and validation sets preserving task distribution."""
    rng = random.Random(seed)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record, task_type in records_with_tasks:
        grouped[task_type].append(record)

    train_records: list[dict] = []
    val_records: list[dict] = []

    for task_type in sorted(grouped):
        items = grouped[task_type]
        rng.shuffle(items)
        val_count = max(1, round(len(items) * val_ratio))
        val_records.extend(items[:val_count])
        train_records.extend(items[val_count:])

    rng.shuffle(train_records)
    rng.shuffle(val_records)
    return train_records, val_records


def write_jsonl(path: Path, records: list[dict]) -> None:
    """Write a list of records to a JSONL file."""
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    root = Path(__file__).resolve().parent
    dataset_path = root / "dataset.jsonl"
    train_path = root / "train.jsonl"
    val_path = root / "val.jsonl"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    records_with_tasks: list[tuple[dict, str]] = []
    class_counts: Counter[str] = Counter()
    seen_prompts: dict[str, int] = {}

    with dataset_path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            record, task_type, user_prompt = validate_row(line_num, stripped)
            prompt_key = user_prompt.lower()
            if prompt_key in seen_prompts:
                raise ValueError(
                    f"Line {line_num}: Duplicate user prompt (first seen on line {seen_prompts[prompt_key]}): {user_prompt}"
                )
            seen_prompts[prompt_key] = line_num
            records_with_tasks.append((record, task_type))
            class_counts[task_type] += 1

    total = len(records_with_tasks)
    if total == 0:
        raise ValueError("dataset.jsonl contains 0 valid records.")

    print(f"Validated {total} unique records in {dataset_path.name} (0 errors).")
    print("\nClass distribution across task types:")
    for task_type in ("Explain Concept", "Answer Question", "Generate Example"):
        count = class_counts.get(task_type, 0)
        pct = (count / total) * 100
        print(f"  - {task_type:<18}: {count:2d} ({pct:5.1f}%)")

    train_records, val_records = stratified_split(records_with_tasks, val_ratio=0.10, seed=42)
    write_jsonl(train_path, train_records)
    write_jsonl(val_path, val_records)

    print(
        f"\nSplit complete (90/10): {len(train_records)} train -> {train_path.name}, "
        f"{len(val_records)} val -> {val_path.name}"
    )


if __name__ == "__main__":
    main()
