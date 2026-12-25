"""Active-learning CLI: cluster opt-in missed questions and draft KB entry skeletons."""

import argparse
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_LOG_PATH = BASE_DIR / "data" / "logs" / "unanswered.jsonl"


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9_]+", text.lower()))


def cluster_misses(records: list[dict], similarity_threshold: float = 0.72) -> list[list[dict]]:
    clusters: list[list[dict]] = []
    reps: list[str] = []
    for rec in records:
        q_norm = _normalize(rec.get("question", ""))
        if not q_norm:
            continue
        placed = False
        for idx, rep in enumerate(reps):
            if SequenceMatcher(None, q_norm, rep).ratio() >= similarity_threshold:
                clusters[idx].append(rec)
                placed = True
                break
        if not placed:
            clusters.append([rec])
            reps.append(q_norm)
    clusters.sort(key=len, reverse=True)
    return clusters


def draft_kb_skeletons(clusters: list[list[dict]], min_count: int = 1) -> list[dict]:
    drafts: list[dict] = []
    for idx, group in enumerate(clusters, start=1):
        if len(group) < min_count:
            continue
        questions = [g["question"].strip() for g in group if g.get("question")]
        unique_qs = list(dict.fromkeys(questions))
        closest_ids = [g["closest_entry_id"] for g in group if g.get("closest_entry_id")]
        top_related = [cid for cid, _ in Counter(closest_ids).most_common(2)]
        primary = unique_qs[0]
        variations = unique_qs[1:5]
        while len(variations) < 3:
            variations.append(f"{primary} (variation {len(variations) + 1})")

        drafts.append(
            {
                "id": f"draft_topic_{idx:03d}",
                "topic": "Draft Topic",
                "level": "beginner",
                "python_version": "3.11+",
                "question": primary,
                "variations": variations,
                "answer": "TODO: Write a concise verified explanation from docs.python.org/3/.",
                "code": "print('TODO: add runnable example')",
                "raises_error": False,
                "related": top_related,
                "source_url": "https://docs.python.org/3/",
                "occurrences": len(group),
            }
        )
    return drafts


def main() -> None:
    parser = argparse.ArgumentParser(description="Triage logged unanswered questions into KB draft skeletons")
    parser.add_argument("--input", type=Path, default=DEFAULT_LOG_PATH, help="Path to unanswered.jsonl")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output file path")
    parser.add_argument("--min-count", type=int, default=1, help="Minimum cluster frequency to include")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"No log file found at {args.input}. Enable opt-in logging first.")
        return

    records = []
    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    clusters = cluster_misses(records)
    drafts = draft_kb_skeletons(clusters, min_count=args.min_count)
    output_text = json.dumps(drafts, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output_text, encoding="utf-8")
        print(f"Wrote {len(drafts)} draft KB skeletons from {len(records)} records to {args.output}")
    else:
        print(output_text)


if __name__ == "__main__":
    main()
