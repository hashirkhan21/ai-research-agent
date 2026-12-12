---
url: https://security.example.io/llm-app-risks
title: Security risks in LLM applications
---
Retrieval systems can expose documents a user should not see if access control is not applied at retrieval time. Permissions should be filtered before passages reach the model, not after the answer is generated.

Prompt injection is another risk: a retrieved document or user message may contain instructions that try to override the system prompt. Treating retrieved text as data, limiting tool permissions, and logging model actions reduce this risk.
