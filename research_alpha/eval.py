"""Stanford 5-dimension LLM-as-Judge evaluation for candidate ideas.

Uses the rubric from "Can LLMs Generate Novel Research Ideas?"
(Si et al., 2024, https://arxiv.org/abs/2409.04109):
  Novelty / Excitement / Feasibility / Expected Effectiveness / Overall.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from research_alpha.json_utils import parse_llm_json


EVAL_SYSTEM_PROMPT = """You are an expert AI/ML researcher acting as a top-tier venue reviewer (ICLR/NeurIPS/ICML).
Evaluate the research idea on five dimensions from "Can LLMs Generate Novel Research Ideas?" (Si et al., 2024).

Scoring rubric (1-10):
- Novelty: Is the idea creative and different from existing work?
  1=not novel, incremental; 10=very creative, new direction.
- Excitement: How exciting and impactful if executed well?
  1=unlikely to influence field; 10=could significantly advance field.
- Feasibility: Can it be executed with current public models, datasets, compute?
  1=completely infeasible; 10=straightforward to implement.
- Expected Effectiveness: How likely to achieve its stated goals?
  1=very unlikely to work; 10=very likely to succeed.
- Overall Score: Considering all factors.
  1=strong reject; 5=borderline; 7=accept; 10=strong accept.

Return strict JSON only:
{
  "novelty": {"score": <int>, "justification": "one sentence"},
  "excitement": {"score": <int>, "justification": "one sentence"},
  "feasibility": {"score": <int>, "justification": "one sentence"},
  "expected_effectiveness": {"score": <int>, "justification": "one sentence"},
  "overall": {"score": <int>, "justification": "one sentence"}
}"""

DIMENSIONS = [
    "novelty",
    "excitement",
    "feasibility",
    "expected_effectiveness",
    "overall",
]


def build_eval_prompt(idea_row: Any) -> str:
    """Build a user prompt from a ``candidate_ideas`` database row."""
    content_json = idea_row["content_json"]
    payload: Dict[str, Any] = (
        json.loads(content_json) if isinstance(content_json, str) else content_json
    )

    title = idea_row["title"] if idea_row["title"] else payload.get("idea_title", "")
    query = idea_row["query"] if idea_row["query"] else ""

    parts: List[str] = [
        f"Research Direction: {query}",
        f"Title: {title}",
    ]

    optional_keys = [
        ("core_hypothesis", "Core Hypothesis"),
        ("paper_angle", "Paper Angle"),
        ("trend_support", "Trend Support"),
        ("frontier_gap", "Frontier Gap"),
        ("why_now", "Why Now"),
        ("novelty", "Novelty Claim"),
        ("value", "Value Claim"),
        ("key_risk", "Key Risk"),
        ("evaluation_outline", "Evaluation Outline"),
    ]
    for key, label in optional_keys:
        value = payload.get(key, "")
        if value:
            parts.append(f"{label}: {value}")

    experiments = payload.get("first_experiments")
    if experiments:
        parts.append(f"First Experiments: {json.dumps(experiments, ensure_ascii=False)}")

    return "Evaluate this research idea:\n\n" + "\n".join(parts)


def parse_eval_response(text: str) -> Dict[str, Any]:
    """Parse the judge LLM response and validate all five dimensions."""
    data = parse_llm_json(text, response_name="Eval response")
    if not isinstance(data, dict):
        raise ValueError("Eval response must be a JSON object")

    missing = [d for d in DIMENSIONS if d not in data]
    if missing:
        raise ValueError(f"Eval response missing dimensions: {', '.join(missing)}")

    for dim in DIMENSIONS:
        entry = data[dim]
        if not isinstance(entry, dict) or "score" not in entry:
            raise ValueError(f"Dimension '{dim}' must have a 'score' field")
        score = int(entry["score"])
        if not 1 <= score <= 10:
            raise ValueError(f"Dimension '{dim}' score {score} out of range 1-10")
        entry["score"] = score
    return data


def evaluate_idea(
    idea_row: Any,
    llm_client: Any,
    *,
    num_reviews: int = 3,
    temperature: float = 0.4,
) -> Dict[str, Any]:
    """Run *num_reviews* independent reviews and aggregate scores."""
    prompt = build_eval_prompt(idea_row)
    reviews: List[Dict[str, Any]] = []

    for _ in range(num_reviews):
        response = llm_client.chat(
            prompt=prompt,
            system_prompt=EVAL_SYSTEM_PROMPT,
            temperature=temperature,
            json_mode=True,
        )
        review = parse_eval_response(response.text)
        reviews.append(review)

    aggregated: Dict[str, Any] = {}
    for dim in DIMENSIONS:
        scores = [r[dim]["score"] for r in reviews]
        aggregated[dim] = {
            "mean": round(sum(scores) / len(scores), 1),
            "scores": scores,
            "justifications": [r[dim].get("justification", "") for r in reviews],
        }

    return {
        "idea_id": idea_row["id"],
        "idea_title": idea_row["title"] or "",
        "num_reviews": num_reviews,
        "reviews": reviews,
        "aggregated": aggregated,
    }


def evaluate_batch(
    idea_rows: List[Any],
    llm_client: Any,
    *,
    num_reviews: int = 3,
    temperature: float = 0.4,
) -> List[Dict[str, Any]]:
    """Evaluate multiple ideas and sort by overall mean descending."""
    results = [
        evaluate_idea(row, llm_client, num_reviews=num_reviews, temperature=temperature)
        for row in idea_rows
    ]
    results.sort(key=lambda r: r["aggregated"]["overall"]["mean"], reverse=True)
    return results


def format_eval_report(results: List[Dict[str, Any]]) -> str:
    """Return a human-readable Markdown report."""
    lines = ["# Idea Evaluation Report (Stanford 5-Dimension)", ""]
    for i, r in enumerate(results, 1):
        agg = r["aggregated"]
        lines.append(f"## #{i}  {r['idea_title']}  (id={r['idea_id']})")
        lines.append("")
        lines.append("| Dimension | Mean | Scores |")
        lines.append("|-----------|------|--------|")
        for dim in DIMENSIONS:
            d = agg[dim]
            lines.append(f"| {dim} | {d['mean']} | {d['scores']} |")
        lines.append("")
    return "\n".join(lines)
