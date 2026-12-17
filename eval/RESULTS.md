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

| Question | Embeddings | BM25 |
|---|---|---|
| q01 | 1 | 4 |
| q02 | 1 | 5 |
| q03 | 1 | not in top 20 |
| q04 | 1 | 2 |
| q05 | 2 | 10 |
| q06 | 1 | 17 |
| q07 | 2 | 1 |
| q08 | 2 | 3 |
| q09 | 1 | 10 |
| q10 | 1 | 3 |

## Metrics (counts out of 10 questions)

| Method | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|
| Embeddings | 7/10 | 10/10 | 10/10 | 10/10 | 0.85 |
| BM25 (naive) | 1/10 | 4/10 | 6/10 | 8/10 | 0.29 |
| BM25 (stop words removed) | 2/10 | 6/10 | 6/10 | 8/10 | 0.39 |

## Reading

- Embeddings are better than or equal to BM25 on 9 questions out of 10. The only exception is q07, whose wording shares exact terms with the passage ("10 km", "polarized", "threshold"), the case where keyword search works well.
- q03 ("benefits of low intensity training") is not found by BM25 at all: question and passage share almost no words.
- Without stop words: gives better results for 7, worth for 3

## Limitations

- 10 questions only: the direction of the gap is reliable, its size is not. Embeddings are at 100% from k=3, so they can no longer be compared with each other at k >= 3.
- Questions are paraphrased on purpose, which favours embeddings over keyword search.
- The page-overlap criterion favours longer chunks, so a chunk-size ablation will need a stricter criterion (the chunk must contain the evidence).
- Table chunks (Oliveira, Stöggl) are unreadable in the cleaned text and are still in the index: planned ablation.