# Flink Docs Assistant (RAG)

Ask questions about Apache Flink 1.20 Table/SQL. The app retrieves documentation chunks from a Chroma vector store and asks Gemini to answer from them, with citations.

## Run
Python 3.12 or 3.13.

    pip install -r requirements.txt
    streamlit run app.py      # set GEMINI_API_KEY first to get generated answers
    python evaluate.py        # reproduces results/metrics.json

Never commit your API key.

## How it works
- 91 Markdown pages, split by heading into 1,939 chunks.
- Embeddings: all-MiniLM-L6-v2 (Chroma default), cosine similarity, top 4 chunks.
- Guardrails: (1) refuse without calling the model if the best similarity is below 0.50; (2) refuse if the model reports the context is insufficient; (3) refuse answers with missing or invalid citations.
- Cost and latency: 4 chunks of context, capped output, token count and timings shown per question.

## Evaluation (test split)
| Retrieval, 20 questions | hit@1 | hit@4 | MRR@4 |
|---|---|---|---|
| TF-IDF keyword baseline | 0.45 | 0.80 | 0.58 |
| Vector search | **0.80** | **0.90** | **0.85** |

Similarity guardrail: blocked 9 of 10 out-of-scope questions, and wrongly blocked 2 of 20 in-scope ones. The threshold was chosen on a separate dev split.

Median retrieval latency was about 185 ms on the machine used for evaluation.

## Limitations
- Small question set, written with AI assistance. A page counts as correct, not a specific passage.
- Generated answers have not been evaluated for faithfulness. The citation check confirms that a cited source exists, not that it supports the claim.

## Data
Documentation from [apache/flink](https://github.com/apache/flink) (branch release-1.20), Apache License 2.0; see `docs/LICENSE` and `docs/NOTICE`.
