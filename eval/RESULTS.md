# Retrieval evaluation results

Date: 2026-12-17

## Setup

- Corpus: 3 open-access papers (Haugen 2022, Oliveira 2024, Stöggl 2015), references removed, headers and hyphenation cleaned.
- Chunks: 205 (79 + 67 + 59), target 1000 characters (600-1200), 150 characters of overlap.
- Embeddings: `gemini-embedding-001`, 768 dimensions, normalized, exact cosine search (FAISS `IndexFlatIP`).
- Baseline: BM25 (`rank-bm25`), lowercase word tokens, with and without stop-word removal
- Questions: 10, written by hand, each labelled with a source, pages and an evidence sentence (checked automatically by `eval/check_questions.py`).
- Hit criterion: a result is correct if its source matches and its pages overlap a labelled page. The rank of the first correct result is recorded per question.

## Rank of the first correct result

| Question | Embeddings | BM25 (naive) | BM25 (without stop words) |
|---|---|---| --- |
| q01 | 1 | 4 | 2 |
| q02 | 1 | 5 | 3 |
| q03 | 1 | not in top 20 | 12 |
| q04 | 1 | 2 | 1 |
| q05 | 2 | 10 | not in top 20 |
| q06 | 1 | 17 | 9 |
| q07 | 2 | 1 | 3 |
| q08 | 2 | 3 | 1 |
| q09 | 1 | 10 | 6 |
| q10 | 1 | 3 | 3 |

## Metrics (counts out of 10 questions)

| Method | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|
| Embeddings | 7/10 | 10/10 | 10/10 | 10/10 | 0.85 |
| BM25 (naive) | 1/10 | 4/10 | 6/10 | 8/10 | 0.29 |
| BM25 (stop words removed) | 2/10 | 6/10 | 6/10 | 8/10 | 0.39 |

## Reading

- Embeddings are better than or equal to BM25 on 9 questions out of 10. The only exception is q07, whose wording shares exact terms with the passage ("10 km", "polarized", "threshold"), the case where keyword search works well.
- q03 ("benefits of low intensity training") is not found by BM25 at all: question and passage share almost no words.
- Removing stop words gives better results for 7 questions, worse for 3 questions.

## Limitations

- 10 questions only: the direction of the gap is reliable, its size is not. Embeddings are at 100% from k=3, so they can no longer be compared with each other at k >= 3.
- Questions are paraphrased on purpose, which favours embeddings over keyword search.
- The page-overlap criterion favours longer chunks, so a chunk-size ablation will need a stricter criterion (the chunk must contain the evidence).
- Table chunks (Oliveira, Stöggl) are unreadable in the cleaned text and are still in the index: planned ablation.


## Agent behaviour (tool routing and citations)

Date: 2026-12-19. Model: `gemini-3.5-flash-lite`. 12 hand-written cases (3 per type), 3 runs each (36 runs).

### Labelling rule (written after a first run, see limitations)

A tool is *required* when the answer depends on it and *forbidden* when it is useless or misleading.

| Type | Required | Forbidden |
|---|---|---|
| research | `search_literature` | `get_recent_training` |
| own_data | `get_recent_training` | none |
| mixed | both | none |
| general | none | both |

### Routing

| Type | OK runs |
|---|---|
| research | 9/9 |
| own_data | 9/9 |
| mixed | 6/9 |
| general | 3/9 |
| **Total** | **27/36** |

- q08 ("how much can I increase my training load"): `get_recent_training` is never called (3/3), although the prompt asks for it.
- q11 and q12 (general definitions): `search_literature` is called (3/3). The answers of q11 say honestly that the excerpts do not cover the topic.
- A first run used exact-set labels (22/36). The two scores are not comparable: labels were changed after seeing the first run, and the first run was not re-scored.

### Citations (automatic check)

Every cited `(source, pages)` pair must be among the results returned by the logged `search_literature` queries.

| Run | Citations | Invalid | Searched without citing |
|---|---|---|---|
| Before 3 prompt rules | 74 | 6 (q11, q12: `p.8-10`, `p.1-12`, `p.20-19`) | 3 (2 were false positives) |
| After | 86 | 2 (q11, `p.8-10`) | 1 (q11) |

Runs are non-deterministic and there are only 3 per case: the improvement cannot be attributed with certainty to the prompt rules.

### Limitations

- The check validates the *format* of citations, not their *content*. Examples seen by reading the answers: q02 attributes a body-mass loss to polarized training, whereas the source (Stöggl 2015, p.12) refers to condensed high-intensity training over 9 weeks; q12 presents a passage on lactate transporters as the definition of "lactate shuttle training", a topic absent from the corpus.
- Content faithfulness would be measured at scale with an LLM judge calibrated on a small hand-labelled set; not done here.
- 12 cases and 3 runs: differences of one or two runs are noise (q06 and q08 changed between runs before the relabelling).
- Tool-routing cases depend on the tools, not on the articles: add 3 to 4 cases per new tool.