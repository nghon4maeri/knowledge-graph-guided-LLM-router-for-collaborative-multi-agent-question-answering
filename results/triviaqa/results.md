# triviaqa — test results (100 questions, 24 agents, seeds [0, 1, 2])

Cache: 48000 pairs from answers_gpt_oss_20b.jsonl, answers_llama3_8b_lite.jsonl, answers_mixtral_8x7b.jsonl, answers_qwen2p5_7b_turbo.jsonl. Best LLM = llama3_8b_lite, best agent = BACKBONE::llama3_8b_lite::AGENT::cot (chosen on val).

| Method | F1 | EM |
| --- | --- | --- |
| Average | 46.07 | 35.29 |
| Majority vote | 50.27 | 39.00 |
| Best LLM | 47.72 | 37.67 |
| Best agent | 47.24 | 37.00 |
| Oracle | 68.94 | 57.00 |
| A1 fixed prior, K=13 (val) | 48.68 | 36.00 |
| A1 fixed prior, K=24 | 51.22 | 40.00 |
| AgentRouter, K chosen on val (18,19,17) | 51.37 ± 0.61 | 39.33 ± 0.58 |
| AgentRouter, K=24 | 51.06 ± 1.46 | 39.33 ± 0.58 |
| A2 no message passing, K chosen on val (18,19,18) | 48.87 ± 2.25 | 37.33 ± 2.52 |
| A2 no message passing, K=24 | 49.21 ± 2.21 | 37.67 ± 2.52 |
| A3 no agent→entity edges, K chosen on val (20,18,18) | 50.57 ± 0.38 | 39.00 ± 0.00 |
| A3 no agent→entity edges, K=24 | 50.53 ± 0.43 | 39.00 ± 0.00 |
| A4 CE loss, K chosen on val (18,22,13) | 50.71 ± 1.98 | 38.67 ± 1.53 |
| A4 CE loss, K=24 | 50.54 ± 3.22 | 39.00 ± 2.00 |

