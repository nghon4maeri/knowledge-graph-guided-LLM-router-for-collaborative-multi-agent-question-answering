# 2wiki — test results (100 questions, 24 agents, seeds [0, 1, 2])

Cache: 48000 pairs from answers_gpt_oss_20b.jsonl, answers_llama3_8b_lite.jsonl, answers_mixtral_8x7b.jsonl, answers_qwen2p5_7b_turbo.jsonl. Best LLM = gpt_oss_20b, best agent = BACKBONE::gpt_oss_20b::AGENT::summary (chosen on val).

| Method | F1 | EM |
| --- | --- | --- |
| Average | 55.88 | 46.71 |
| Majority vote | 57.62 | 49.00 |
| Best LLM | 74.22 | 65.00 |
| Best agent | 75.74 | 67.00 |
| Oracle | 86.32 | 81.00 |
| A1 fixed prior, K=7 (val) | 77.20 | 68.00 |
| A1 fixed prior, K=24 | 69.89 | 61.00 |
| AgentRouter, K chosen on val (3,3,3) | 75.08 ± 0.00 | 65.00 ± 0.00 |
| AgentRouter, K=24 | 77.20 ± 0.00 | 68.00 ± 0.00 |
| A2 no message passing, K chosen on val (1,7,5) | 75.90 ± 1.13 | 66.67 ± 1.15 |
| A2 no message passing, K=24 | 74.60 ± 1.97 | 65.67 ± 1.53 |
| A3 no agent→entity edges, K chosen on val (3,3,7) | 76.12 ± 1.80 | 66.33 ± 2.31 |
| A3 no agent→entity edges, K=24 | 77.20 ± 0.00 | 68.00 ± 0.00 |
| A4 CE loss, K chosen on val (3,3,3) | 75.08 ± 0.00 | 65.00 ± 0.00 |
| A4 CE loss, K=24 | 77.20 ± 0.00 | 68.00 ± 0.00 |

