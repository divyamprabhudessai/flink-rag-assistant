"""Evaluate retrieval (vs a TF-IDF keyword baseline), the similarity guardrail and latency."""
import json
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import rag

ROOT = Path(__file__).parent


def retrieval_metrics(rows, search):
    ranks = []
    for row in rows:
        found = [h["source"] for h in search(row["question"])]
        ranks.append(next((i for i, s in enumerate(found, 1) if s in row["sources"]), 0))
    return {"questions": len(rows),
            "hit_at_1": round(sum(r == 1 for r in ranks) / len(ranks), 3),
            "hit_at_4": round(sum(0 < r <= 4 for r in ranks) / len(ranks), 3),
            "mrr_at_4": round(sum(1 / r for r in ranks if 0 < r <= 4) / len(ranks), 3)}


def main():
    questions = json.loads((ROOT / "eval_questions.json").read_text())
    index = rag.Index()
    tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english")
    matrix = tfidf.fit_transform(c["text"] for c in index.chunks)

    def keyword_search(question):
        scores = (matrix @ tfidf.transform([question]).T).toarray().ravel()
        return [index.chunks[i] for i in np.argsort(-scores)[:rag.TOP_K]]

    top = {q["question"]: index.search(q["question"], 1)[0]["score"] for q in questions}
    dev = [q for q in questions if q["split"] == "dev"]
    test = [q for q in questions if q["split"] == "test"]

    def balanced_accuracy(rows, threshold):
        answered = [top[q["question"]] >= threshold for q in rows if q["sources"]]
        refused = [top[q["question"]] < threshold for q in rows if not q["sources"]]
        return (np.mean(answered) + np.mean(refused)) / 2

    grid = [round(float(t), 2) for t in np.arange(0.20, 0.71, 0.01)]
    scores = [balanced_accuracy(dev, t) for t in grid]
    best = [t for t, s in zip(grid, scores) if s == max(scores)]
    chosen = best[len(best) // 2]

    answerable = [q for q in test if q["sources"]]
    unanswerable = [q for q in test if not q["sources"]]
    latency = []
    for q in questions * 3:
        start = time.perf_counter()
        index.search(q["question"])
        latency.append((time.perf_counter() - start) * 1000)

    report = {
        "documents": len({c["source"] for c in index.chunks}),
        "chunks": len(index.chunks),
        "vector_retrieval_test": retrieval_metrics(answerable, index.search),
        "keyword_baseline_test": retrieval_metrics(answerable, keyword_search),
        "guardrail_test": {
            "threshold_chosen_on_dev": chosen,
            "threshold_used_by_app": rag.THRESHOLD,
            "out_of_scope_blocked": f"{sum(top[q['question']] < rag.THRESHOLD for q in unanswerable)}/{len(unanswerable)}",
            "in_scope_wrongly_blocked": f"{sum(top[q['question']] < rag.THRESHOLD for q in answerable)}/{len(answerable)}",
        },
        "retrieval_latency_ms": {"p50": round(float(np.percentile(latency, 50)), 1),
                                 "p95": round(float(np.percentile(latency, 95)), 1)},
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
