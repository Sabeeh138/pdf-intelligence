# PDF question-answering evaluation

This comparison uses 14 questions across two fictional, three-page garden permit policies. The cases cover direct and follow-up questions, shared requirements, conflicting terms, exact identifiers, missing information, and single- and multi-document searches. [Case definitions](../examples/evaluation_cases.json)

## Setup

| Component | Configuration |
| --- | --- |
| Machine | Windows 11 Pro, Python 3.11.9, Intel Core i5-1145G7, 4 cores and 8 logical processors, 15.7 GiB usable RAM |
| Inference | Ollama 0.40.26 on CPU, `qwen2.5:1.5b`, temperature 0, top-p 0.9, maximum 512 output tokens |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Baseline | Chroma MMR with four passages sent to the answer model |
| Reranking | MMR candidates reranked with `cross-encoder/ms-marco-MiniLM-L-6-v2`, with four passages sent to the answer model |

With the local model running, run the comparison from the repository root. An output file includes each rewrite, retrieved excerpt, answer, citation, and timing.

```powershell
uv run --locked python benchmark.py --output .cache/permit-evaluation.json
```

The benchmark builds an isolated index from the two sample PDFs. It warms both retrieval paths, then alternates which mode runs first for each question. Both modes use the app’s prompts, retrieval, and citation validation. Index creation, model downloads, warm-up queries, and browser rendering are outside the timed region.

## Scoring

- A case passes when each expected fact appears with its expected PDF and page, or when the app abstains on a question with no answer in scope.
- Evidence-page coverage counts the expected PDF and page pairs returned by retrieval. Citation accuracy counts displayed citations that point to a listed evidence page. The denominator counts citations, including those on unexpected pages.
- Unsupported answers are checked by reading the displayed claims against their cited passages. The benchmark also flags a cited answer produced for a deliberately unanswerable question.
- First-answer time runs from the start of rewriting or retrieval to the first visible answer text. For an abstention, the first visible text is the completed abstention. Total time ends when the final answer and citations are resolved.

## Results

| Metric | MMR baseline | MMR with reranking |
| --- | ---: | ---: |
| Cases passed | 14 of 14 | 13 of 14 |
| Expected evidence pages retrieved | 15 of 15 | 15 of 15 |
| Citations to expected pages | 15 of 15 | 15 of 17 |
| Correct abstentions | 2 of 2 | 2 of 2 |
| Answers with unsupported claims, manually reviewed | 0 of 14 | 0 of 14 |
| Median first-answer time | 5.19 s | 5.39 s |
| Median total query time | 7.87 s | 8.71 s |
| Slowest total query time | 16.81 s | 14.26 s |

For the Cedar renewal follow-up, the reranked run rewrote the question to ask about renewal duration and retrieved page 2 first. The answer omitted the 45-day duration and cited fees, the initial permit term, and the record code. The cited pages supported those details. Two of the three citations pointed to pages unrelated to the requested renewal duration.

An earlier sequential comparison passed all 14 cases in both modes. Its median total times were 7.17 s for baseline and 6.50 s with reranking. The latency order changed between runs.

MMR remains the default. It retrieved every expected page and passed all cases in both runs. The reranker stays available as an opt-in setting. MMR also passed every exact identifier case, so hybrid retrieval stays out of scope for this milestone.

## Questions and expected evidence

| Case | Expected answer or behavior | Evidence |
| --- | --- | --- |
| Cedar initial term | 30 days in Cedar-only scope | Cedar p. 1 |
| Birch initial term | 120 days in Birch-only scope | Birch p. 1 |
| Cedar renewal follow-up | 45 days after asking about the initial term | Cedar p. 2 |
| Birch renewal follow-up | 90 days after asking about the initial term | Birch p. 2 |
| Cedar renewal fee | $6 | Cedar p. 2 |
| Birch renewal deadline | At least 14 days before expiry | Birch p. 2 |
| Compare renewals | Cedar 45 days and Birch 90 days | Cedar p. 2 and Birch p. 2 |
| Compare initial terms | Cedar 30 days and Birch 120 days | Cedar p. 1 and Birch p. 1 |
| Shared eligibility | Both require proof of residency | Cedar p. 1 and Birch p. 1 |
| Cedar application code | `CGP-1042` | Cedar p. 1 |
| Cedar renewal record code | `CGP-RN-045` | Cedar p. 3 |
| Find policy by record code | Birch uses `BGP-RN-090` | Birch p. 3 |
| Missing email address | Abstain | — |
| Missing refund policy | Abstain | — |
