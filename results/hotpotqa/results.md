# hotpotqa — test results (100 questions, 24 agents, seeds [0, 1, 2])

Cache: 48000 pairs from answers_gpt_oss_20b.jsonl, answers_llama3_8b_lite.jsonl, answers_mixtral_8x7b.jsonl, answers_qwen2p5_7b_turbo.jsonl. Best LLM = gpt_oss_20b, best agent = BACKBONE::gpt_oss_20b::AGENT::summary (chosen on val).

| Method | F1 | EM |
| --- | --- | --- |
| Average | 54.41 | 41.75 |
| Majority vote | 59.87 | 48.00 |
| Best LLM | 63.37 | 50.00 |
| Best agent | 64.39 | 49.00 |
| Oracle | 77.35 | 67.00 |
| A1 fixed prior, K=13 (val) | 64.71 | 52.00 |
| A1 fixed prior, K=24 | 61.25 | 50.00 |
| AgentRouter, K chosen on val (1,1,9) | 64.12 ± 0.65 | 51.33 ± 1.15 |
| AgentRouter, K=24 | 64.89 ± 0.58 | 51.33 ± 0.58 |
| A2 no message passing, K chosen on val (12,16,3) | 64.09 ± 2.11 | 52.00 ± 1.00 |
| A2 no message passing, K=24 | 65.47 ± 1.99 | 52.67 ± 1.53 |
| A3 no agent→entity edges, K chosen on val (3,8,4) | 64.19 ± 0.28 | 51.33 ± 1.15 |
| A3 no agent→entity edges, K=24 | 64.56 ± 0.00 | 51.00 ± 0.00 |
| A4 CE loss, K chosen on val (8,1,8) | 64.07 ± 0.36 | 50.67 ± 1.15 |
| A4 CE loss, K=24 | 64.56 ± 0.00 | 51.00 ± 0.00 |

