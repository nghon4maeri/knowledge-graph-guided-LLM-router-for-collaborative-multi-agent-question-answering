# newsqa — test results (100 questions, 24 agents, seeds [0, 1, 2])

Cache: 48000 pairs from answers_gpt_oss_20b.jsonl, answers_llama3_8b_lite.jsonl, answers_mixtral_8x7b.jsonl, answers_qwen2p5_7b_turbo.jsonl. Best LLM = qwen2p5_7b_turbo, best agent = BACKBONE::llama3_8b_lite::AGENT::cot (chosen on val).

| Method | F1 | EM |
| --- | --- | --- |
| Average | 58.46 | 36.33 |
| Majority vote | 61.32 | 41.00 |
| Best LLM | 61.30 | 40.83 |
| Best agent | 61.28 | 41.00 |
| Oracle | 76.90 | 59.00 |
| A1 fixed prior, K=17 (val) | 61.49 | 42.00 |
| A1 fixed prior, K=24 | 62.39 | 42.00 |
| AgentRouter, K chosen on val (18,21,8) | 61.71 ± 0.49 | 41.33 ± 0.58 |
| AgentRouter, K=24 | 61.70 ± 0.36 | 41.00 ± 0.00 |
| A2 no message passing, K chosen on val (11,20,18) | 62.35 ± 0.33 | 42.33 ± 0.58 |
| A2 no message passing, K=24 | 62.11 ± 1.07 | 42.00 ± 1.00 |
| A3 no agent→entity edges, K chosen on val (23,18,9) | 62.13 ± 0.48 | 41.00 ± 1.00 |
| A3 no agent→entity edges, K=24 | 62.02 ± 0.33 | 41.00 ± 1.00 |
| A4 CE loss, K chosen on val (4,22,18) | 61.41 ± 0.18 | 40.33 ± 1.15 |
| A4 CE loss, K=24 | 61.69 ± 0.45 | 41.33 ± 0.58 |

