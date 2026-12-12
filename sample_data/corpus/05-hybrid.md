---
url: https://docs.example.com/guides/combining-rag-and-fine-tuning
title: Combining retrieval and fine-tuning
---
Retrieval and fine-tuning are not mutually exclusive. A common pattern is to use retrieval for knowledge and fine-tuning for behaviour: the retrieved documents supply current facts, while a fine-tuned model follows the company's tone, escalation rules and output format.

Teams typically start with retrieval and careful prompting. They consider fine-tuning only when prompt instructions alone cannot produce reliable formatting or tone, or when they need a smaller, faster model for high request volumes.
