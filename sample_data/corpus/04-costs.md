---
url: https://ai-economics.example.com/rag-vs-fine-tuning-costs
title: Comparing the cost of RAG and fine-tuning
---
The cost of a RAG system is mostly ongoing: embedding documents, running a vector database, and sending longer prompts because retrieved passages are added to every request. Longer prompts increase per-request token costs and latency.

Fine-tuning has a larger upfront cost: preparing and labelling training data, running training jobs, and evaluating each new model version. Once trained, a fine-tuned smaller model can be cheaper per request than a large model with long retrieved prompts.

For most small and mid-sized businesses, the main cost driver is engineering and data preparation time rather than compute. Starting with RAG lets a team ship sooner and collect real user questions, which later become training data if fine-tuning is needed.
