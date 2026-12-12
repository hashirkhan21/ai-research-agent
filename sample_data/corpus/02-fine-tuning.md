---
url: https://ml-notes.example.org/fine-tuning-llms
title: When fine-tuning a language model makes sense
---
Fine-tuning continues training a pre-trained model on examples from your own domain. It changes the model's weights, so it is good at teaching a consistent style, a fixed output format, or a narrow task such as classifying support tickets.

Fine-tuning is a poor way to add facts that change often. Every time prices, policies or product features change, the model has to be trained again, and it may still mix old and new facts. Fine-tuned models also cannot point to where an answer came from, because the knowledge is stored in weights rather than documents.

Parameter-efficient methods such as LoRA reduce the compute needed for fine-tuning by training a small number of extra parameters. They still require a curated dataset of good examples, which is often the most expensive part of the work.
