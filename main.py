"""
Candidate Ranker — main entrypoint.

Usage:
    python main.py

Runs the full hybrid pipeline:
  1. Load / generate data
  2. Parse the JD into structured requirements
  3. Retrieve candidates via embedding similarity (recall-oriented)
  4. Judge each candidate with LLM-style reasoning (precision-oriented)
  5. Blend into a final ranked shortlist
  6. Write output/ranked_candidates.csv

Set ANTHROPIC_API_KEY in your environment to use real LLM judgment; without
it, the pipeline runs end-to-end using a transparent heuristic fallback
(see src/llm_rank.py) so the repo works out of the box for review.
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from src.mock_data import save_mock_dataset, JOB_DESCRIPTION
from src.extract import parse_job_description, load_candidates_from_json
from src.retrieval import retrieve_top_candidates
from src.llm_rank import judge_candidate
from src.scoring import build_candidate_scores

DATA_DIR = "data/mock"
OUTPUT_PATH = "output/ranked_candidates.csv"

# How many candidates the embedding stage passes through to the (costlier)
# LLM judgment stage. In a real large candidate pool this is the key lever
# for cost/latency control — set None to score everyone.
RETRIEVAL_TOP_K = None


def main():
    print("=== Candidate Ranker Pipeline ===\n")

    # 1. Data
    if not os.path.exists(os.path.join(DATA_DIR, "candidates.json")):
        print("[1/5] No dataset found — generating mock dataset...")
        save_mock_dataset(DATA_DIR)
    else:
        print("[1/5] Using existing dataset in data/mock/")

    candidates = load_candidates_from_json(os.path.join(DATA_DIR, "candidates.json"))
    print(f"      Loaded {len(candidates)} candidate profiles.")

    # 2. JD understanding
    print("\n[2/5] Parsing job description...")
    jd = parse_job_description(JOB_DESCRIPTION.raw_text, JOB_DESCRIPTION.title)
    print(f"      Title: {jd.title}")
    print(f"      Must-have skills detected: {jd.must_have_skills}")
    print(f"      Nice-to-have skills detected: {jd.nice_to_have_skills}")
    print(f"      Seniority: {jd.seniority} | Min experience: {jd.min_experience_years}y | Domain: {jd.domain_context}")

    # 3. Retrieval (embedding similarity)
    print("\n[3/5] Running embedding retrieval (TF-IDF cosine similarity)...")
    retrieved = retrieve_top_candidates(jd, candidates, top_k=RETRIEVAL_TOP_K)
    print(f"      Retrieved {len(retrieved)} candidates for LLM judgment.")

    # 4. LLM judgment
    using_llm = bool(os.environ.get("ANTHROPIC_API_KEY"))
    print(f"\n[4/5] Running fit judgment ({'Anthropic LLM' if using_llm else 'heuristic fallback — set ANTHROPIC_API_KEY for real LLM reasoning'})...")
    scored_pairs = []
    for candidate, retrieval_score in retrieved:
        verdict = judge_candidate(jd, candidate)
        scored_pairs.append((candidate, retrieval_score, verdict))
        print(f"      {candidate.name:<20} overall={verdict.overall_fit_score:>5.1f}  (llm={'yes' if verdict.used_llm else 'no'})")

    # 5. Final blended ranking + output
    print("\n[5/5] Blending scores and writing output...")
    ranked = build_candidate_scores(scored_pairs)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "rank", "candidate_id", "name", "final_score", "llm_fit_score",
            "skill_match_score", "trajectory_score", "retrieval_score",
            "strengths", "concerns", "justification",
        ])
        for r in ranked:
            writer.writerow([
                r.rank, r.candidate_id, r.name, r.final_score, r.llm_fit_score,
                r.skill_match_score, r.trajectory_score, r.retrieval_score,
                " | ".join(r.strengths), " | ".join(r.concerns), r.justification,
            ])

    print(f"\nDone. Ranked shortlist written to {OUTPUT_PATH}\n")
    print("Top 5:")
    for r in ranked[:5]:
        print(f"  #{r.rank} {r.name} — {r.final_score}/100 — {r.justification}")


if __name__ == "__main__":
    main()
