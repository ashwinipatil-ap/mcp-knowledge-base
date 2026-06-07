# Retrieval Augmented Generation Basics

Retrieval Augmented Generation, or RAG, is a technique that grounds a language
model's answers in an external knowledge source. Instead of relying only on
parameters learned during training, a RAG system retrieves relevant passages
at query time and supplies them to the model as context.

A typical RAG pipeline has four stages. First, documents are split into chunks
small enough to fit comfortably in a context window. Overlapping chunks help
preserve meaning that would otherwise be cut at a boundary. Second, each chunk
is converted into a numeric vector by an embedding model. Third, the vectors
are stored in an index that supports fast similarity search. Fourth, at query
time the question is embedded and the most similar chunks are retrieved.

Cosine similarity is the standard metric for comparing embedding vectors. When
vectors are normalized to unit length, the cosine similarity is simply their
dot product, which makes ranking efficient.
