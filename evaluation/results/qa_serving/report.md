# Selected QA checkpoint and local verification

The predeclared validation-only comparison selected **the 31M foundation plus QA adaptation**. The same validation questions, decoding and selection formula were used for both QA branches. Both passed the retention gate.

| QA branch | Validation generation score |
|---|---:|
| qa_recovery | 0.065995 |
| qa_recovery_31m | 0.125910 |

This is a lexical/repetition selection score, not semantic accuracy. Final public direct QA remained **0/28 exact**, and all **20 reviewed public/authored outputs were incorrect or irrelevant**. The model remains experimental.

## Actual local checks

- **52 Python tests passed**, including QA/legacy prompt tokenization through both chat routes, retention-aware validation selection, training, data, concurrency and cancellation tests.
- **Five frontend prompt-format tests passed** and the production build passed.
- The launcher verified the checkpoint hash before starting the independent CPU API on **http://127.0.0.1:8003**.
- The frontend on **http://127.0.0.1:5173** proxies to that backend. The proxy model response reports 13,891,584 parameters, vocabulary 8,192, the selected path, QA metadata and 31M Wikipedia targets.
- Three real concurrent HTTP streams completed. Each stream matched deterministic non-streaming output. A client disconnected after its first event; readiness and a subsequent request succeeded. This observes HTTP behavior rather than directly inspecting scheduler memory.
- Native and OpenAI-compatible chat answers matched the same correctly formatted generation prompt. Prometheus metrics were reachable.

Known training-prompt examples from the live proxy:

| Prompt | Observed model answer |
|---|---|
| hi | Hello! How can I help you with a technical question? |
| What is Python? | Python is a high-level programming language used for scripting, automation, web development and data analysis. |
| How do I parse a JSON string in Python? | Use json.loads() to parse a JSON string. |

These are functional checks on known training prompts, not a load benchmark or held-out accuracy test.

## Reproduce and evidence

- [Frozen serving protocol](selection_protocol.json) and [selected checkpoint/hash](selection.json)
- [Live HTTP receipt](local_verification.json) and [local verification summary](verification_summary.json)
- [Full final QA benchmark and failures](../qa_recovery_31m/report.md)
- [Startup and verification commands](../../../docs/local_qa_playground.md)
- [Local model card](../../../docs/qa_recovery_model_card.md)

Older checkpoints and services are preserved. The Hugging Face v3 release is a separate older artifact; these QA weights remain local.
