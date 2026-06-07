# Hybrid Retrieval and Reranking

Pure dense vector search looks impressive in demos but fails silently in
production on a specific class of queries. Because a dense embedding pools an
entire passage into one fixed-size vector, it loses lexical identity for exact
strings such as error codes, product identifiers, and configuration flags. A
user searching for a literal token can get plausible but wrong results.

Hybrid retrieval fixes this by running two retrievers in parallel. A sparse
BM25 retriever handles exact lexical matches, while a dense retriever handles
semantic and paraphrase matches. Each returns its own ranked list of
candidates.

The two ranked lists cannot simply be merged by raw score, because BM25 scores
and cosine similarities live on completely different scales. Reciprocal Rank
Fusion solves this elegantly. For each document, RRF sums one divided by a
constant plus its rank across every list. Documents that rank highly in either
retriever rise to the top, and no score normalization is needed.

After fusion, a precision stage called cross-encoder reranking is applied to
the small candidate pool. Unlike a bi-encoder, which embeds the query and
document separately, a cross-encoder processes the query and document together
through a transformer, allowing fine-grained interaction between the two. It is
far more accurate but too slow to run over a whole corpus, so it only reranks
the top candidates.

To know whether the pipeline actually works, you must measure retrieval
quality. Recall at k checks whether a relevant document appears in the top k
results. Mean Reciprocal Rank rewards placing the first correct result as high
as possible. Normalized Discounted Cumulative Gain gives rank-weighted credit.
Published ablations consistently show hybrid fusion with reranking outperforming
any single retriever.
