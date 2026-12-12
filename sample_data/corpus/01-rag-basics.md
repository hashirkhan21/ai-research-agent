---
url: https://docs.example.com/guides/retrieval-augmented-generation
title: Retrieval-augmented generation explained
---
Retrieval-augmented generation (RAG) combines a language model with a search step over your own documents. When a user asks a question, the system retrieves the most relevant passages from a knowledge base and places them in the prompt. The model then answers using those passages instead of relying only on what it memorised during training.

The knowledge base is usually split into chunks, embedded as vectors and stored in a vector database. Keyword search such as BM25 is often combined with vector search, an approach called hybrid retrieval, because exact product names and error codes are easier to match with keywords.

Because answers are built from retrieved text, RAG systems can show citations that point back to the source document. This makes it easier for users and reviewers to check an answer. Updating the assistant's knowledge only requires re-indexing documents, with no model training.
