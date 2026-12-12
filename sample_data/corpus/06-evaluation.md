---
url: https://ml-notes.example.org/evaluating-rag
title: How to evaluate a RAG system
---
A RAG system should be evaluated in two parts: retrieval quality and answer quality. Retrieval quality asks whether the right passages were found, measured with metrics such as recall@k and mean reciprocal rank on a set of test questions with known answer documents.

Answer quality asks whether the response is correct, complete and supported by the retrieved passages. Faithfulness checks compare each claim in an answer with the cited text to catch hallucinations. A small, hand-labelled test set of real customer questions is more useful than a large synthetic one.
