"""Tune confidence thresholds on validation.json and evaluate Approaches A, B, and C."""

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from app.services.chatbot import ChatbotService, ThresholdConfig
from app.services.matcher import ApproachName, MatchingEngine, load_kb_entries

BASE_DIR = Path(__file__).resolve().parent.parent
KB_PATH = BASE_DIR / "data" / "knowledge_base.json"
VAL_PATH = BASE_DIR / "data" / "eval" / "validation.json"
TEST_PATH = BASE_DIR / "data" / "eval" / "test.json"


def check_no_leakage(entries: list[dict], eval_items: list[dict], name: str) -> None:
    stored = set()
    for e in entries:
        stored.add(e["question"].strip().lower())
        for v in e.get("variations", []):
            stored.add(v.strip().lower())
    overlap = [item["question"] for item in eval_items if item["question"].strip().lower() in stored]
    if overlap:
        raise ValueError(f"{name} contains leaked KB variations: {overlap}")


def evaluate_raw_ranking(
    engine: MatchingEngine,
    items: list[dict],
    approach: ApproachName,
) -> dict:
    """Measure Top-1, Top-3, and latency on answerable (paraphrase + typo) questions."""
    answerable = [x for x in items if x["expected_outcome"] == "answer"]
    top1 = 0
    top3 = 0
    latencies: list[float] = []
    misses: list[dict] = []

    for item in answerable:
        t0 = time.perf_counter()
        res = engine.match(item["question"], approach=approach, top_k=5)
        latencies.append((time.perf_counter() - t0) * 1000)
        ranked_ids = [c.entry_id for c in res.candidates]
        expected = item["expected_id"]
        if ranked_ids and ranked_ids[0] == expected:
            top1 += 1
        else:
            misses.append(
                {
                    "question": item["question"],
                    "category": item["category"],
                    "expected": expected,
                    "got": ranked_ids[:3],
                    "top_score": round(res.top_score, 4),
                    "margin": round(res.margin, 4),
                }
            )
        if expected in ranked_ids[:3]:
            top3 += 1

    n = len(answerable)
    return {
        "count": n,
        "top1_acc": round(top1 / n, 4) if n else 0.0,
        "top3_acc": round(top3 / n, 4) if n else 0.0,
        "mean_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "p95_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
        "ranking_misses": misses,
    }


def evaluate_end_to_end(
    entries: list[dict],
    engine: MatchingEngine,
    items: list[dict],
    approach: ApproachName,
    cfg: ThresholdConfig,
) -> dict:
    """Evaluate full ChatbotService outcomes (answer, clarify, reject) with thresholds."""
    bot = ChatbotService(
        entries=entries,
        engine=engine,
        thresholds={approach: cfg},
    )

    answerable = [x for x in items if x["expected_outcome"] == "answer"]
    rejectable = [x for x in items if x["expected_outcome"] == "reject"]
    ambiguous = [x for x in items if x["expected_outcome"] == "clarify"]

    correct_answers = 0
    wrong_answers = 0
    false_rejections = 0
    clarified_answerables = 0
    correct_rejections = 0
    ambiguous_handled = 0
    failures: list[dict] = []
    latencies: list[float] = []

    for item in answerable:
        res = bot.answer(item["question"], approach=approach)
        latencies.append(res.latency_ms)
        if res.status == "answer":
            if res.entry_id == item["expected_id"]:
                correct_answers += 1
            else:
                wrong_answers += 1
                failures.append(
                    {
                        "question": item["question"],
                        "category": item["category"],
                        "expected": item["expected_id"],
                        "actual": f"answer:{res.entry_id}",
                    }
                )
        elif res.status == "clarify":
            clarified_answerables += 1
            sugg_ids = [s.id for s in res.suggestions]
            if item["expected_id"] not in sugg_ids:
                failures.append(
                    {
                        "question": item["question"],
                        "category": item["category"],
                        "expected": item["expected_id"],
                        "actual": f"clarify:{sugg_ids}",
                    }
                )
        else:
            false_rejections += 1
            failures.append(
                {
                    "question": item["question"],
                    "category": item["category"],
                    "expected": item["expected_id"],
                    "actual": res.status,
                }
            )

    for item in rejectable:
        res = bot.answer(item["question"], approach=approach)
        latencies.append(res.latency_ms)
        if res.status in ("not_found", "off_topic"):
            correct_rejections += 1
        elif res.status == "answer":
            wrong_answers += 1
            failures.append(
                {
                    "question": item["question"],
                    "category": item["category"],
                    "expected": "reject",
                    "actual": f"answer:{res.entry_id}",
                }
            )
        else:
            # clarify on uncovered/off_topic is not a wrong answer, still not a clean rejection
            failures.append(
                {
                    "question": item["question"],
                    "category": item["category"],
                    "expected": "reject",
                    "actual": res.status,
                }
            )

    for item in ambiguous:
        res = bot.answer(item["question"], approach=approach)
        latencies.append(res.latency_ms)
        sugg_ids = {s.id for s in res.suggestions}
        expected_set = set(item.get("acceptable_ids", []))
        if res.status == "clarify" and (not expected_set or bool(sugg_ids & expected_set)):
            ambiguous_handled += 1
        elif res.status == "answer" and res.entry_id in expected_set:
            ambiguous_handled += 1
        else:
            failures.append(
                {
                    "question": item["question"],
                    "category": item["category"],
                    "expected": f"clarify:{sorted(expected_set)}",
                    "actual": f"{res.status}:{res.entry_id or [s.id for s in res.suggestions]}",
                }
            )

    total_answered_attempts = len(answerable) + len(rejectable)
    return {
        "answerable_count": len(answerable),
        "rejectable_count": len(rejectable),
        "ambiguous_count": len(ambiguous),
        "exact_answer_rate": round(correct_answers / len(answerable), 4),
        "clarify_on_answerable_rate": round(clarified_answerables / len(answerable), 4),
        "wrong_answer_rate": round(wrong_answers / total_answered_attempts, 4),
        "correct_rejection_rate": round(correct_rejections / len(rejectable), 4),
        "false_rejection_rate": round(false_rejections / len(answerable), 4),
        "ambiguous_success_rate": round(ambiguous_handled / len(ambiguous), 4) if ambiguous else 0.0,
        "mean_e2e_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "failures": failures,
    }


def tune_thresholds(
    entries: list[dict],
    engine: MatchingEngine,
    val_items: list[dict],
    approach: ApproachName,
) -> ThresholdConfig:
    """Grid-search thresholds on validation data optimizing accuracy and rejection safety."""
    best_cfg = ThresholdConfig(answer_score=0.4, clarify_score=0.25, min_margin=0.04)
    best_utility = -1e9

    # Precompute raw match results once per validation item for fast threshold sweep
    cached_matches = {
        idx: engine.match(item["question"], approach=approach, top_k=5)
        for idx, item in enumerate(val_items)
    }

    class _CachedEngine:
        def __init__(self, real_engine: MatchingEngine):
            self.default_approach = approach
            self.semantic_ready = real_engine.semantic_ready

        def match(self, query: str, approach: ApproachName | None = None, top_k: int = 5):
            # Fallback shouldn't be hit because we look up by query text
            return query_map[query]

    query_map = {
        item["question"].strip(): cached_matches[idx]
        for idx, item in enumerate(val_items)
    }
    cached_engine = _CachedEngine(engine)

    ans_grid = [round(x, 2) for x in np.arange(0.39, 0.72, 0.03)]
    clar_grid = [round(x, 2) for x in np.arange(0.28, 0.56, 0.03)]
    margin_grid = [0.02, 0.04, 0.06]
    sem_floor_grid = [0.46, 0.48, 0.52] if approach == "hybrid" else [0.0]

    for ans_t in ans_grid:
        for clar_t in clar_grid:
            if clar_t >= ans_t - 0.05:
                continue
            for m_t in margin_grid:
                for sem_floor in sem_floor_grid:
                    cfg = ThresholdConfig(
                        answer_score=ans_t,
                        clarify_score=clar_t,
                        min_margin=m_t,
                        min_semantic_for_answer=sem_floor,
                    )
                    metrics = evaluate_end_to_end(entries, cached_engine, val_items, approach, cfg)  # type: ignore[arg-type]
                    # Penalize wrong answers heavily, reward exact answers, rejections, and ambiguous clarifies
                    utility = (
                        2.0 * metrics["exact_answer_rate"]
                        + 1.8 * metrics["correct_rejection_rate"]
                        + 0.8 * metrics["ambiguous_success_rate"]
                        - 3.5 * metrics["wrong_answer_rate"]
                        - 2.0 * metrics["false_rejection_rate"]
                    )
                    if utility > best_utility:
                        best_utility = utility
                        best_cfg = cfg
    return best_cfg


def main() -> None:
    entries = load_kb_entries(KB_PATH)
    with VAL_PATH.open("r", encoding="utf-8") as f:
        val_items = json.load(f)
    with TEST_PATH.open("r", encoding="utf-8") as f:
        test_items = json.load(f)

    check_no_leakage(entries, val_items, "validation.json")
    check_no_leakage(entries, test_items, "test.json")

    engine = MatchingEngine(entries=entries, enable_semantic=True)
    approaches: list[ApproachName] = ["tfidf"]
    if engine.semantic_ready:
        approaches.extend(["semantic", "hybrid"])
    else:
        print("Semantic model unavailable; evaluating TF-IDF only.")

    report: dict = {
        "kb_count": len(entries),
        "validation_count": len(val_items),
        "test_count": len(test_items),
        "approaches": {},
    }

    for approach in approaches:
        print(f"\n=== Evaluating Approach: {approach} ===")
        tuned_cfg = tune_thresholds(entries, engine, val_items, approach)
        val_rank = evaluate_raw_ranking(engine, val_items, approach)
        val_e2e = evaluate_end_to_end(entries, engine, val_items, approach, tuned_cfg)
        test_rank = evaluate_raw_ranking(engine, test_items, approach)
        test_e2e = evaluate_end_to_end(entries, engine, test_items, approach, tuned_cfg)

        print("Tuned thresholds:", asdict(tuned_cfg))
        print(f"Test Top-1: {test_rank['top1_acc']:.1%} | Top-3: {test_rank['top3_acc']:.1%} | Mean latency: {test_rank['mean_ms']} ms")
        print(
            f"Test E2E -> Exact Answer: {test_e2e['exact_answer_rate']:.1%}, "
            f"Wrong Answer: {test_e2e['wrong_answer_rate']:.1%}, "
            f"Correct Rejection: {test_e2e['correct_rejection_rate']:.1%}, "
            f"False Rejection: {test_e2e['false_rejection_rate']:.1%}, "
            f"Ambiguous: {test_e2e['ambiguous_success_rate']:.1%}"
        )
        if test_e2e["failures"]:
            print(f"Failed questions ({len(test_e2e['failures'])}):")
            for fail in test_e2e["failures"]:
                print(f"  - [{fail['category']}] {fail['question']} | expected={fail['expected']} got={fail['actual']}")

        report["approaches"][approach] = {
            "tuned_thresholds": asdict(tuned_cfg),
            "validation_ranking": val_rank,
            "validation_e2e": val_e2e,
            "test_ranking": test_rank,
            "test_e2e": test_e2e,
        }

    out_path = BASE_DIR / "data" / "eval" / "evaluation_report.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full evaluation report to {out_path}")


if __name__ == "__main__":
    main()
