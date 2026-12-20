# Kết quả

| Thư mục | Nội dung |
| --- | --- |
| `hotpotqa/`, `2wiki/`, `newsqa/`, `triviaqa/` | Kết quả chính: 4 backbone chung (Qwen2.5-7B, Llama-3-8B, Mixtral-8x7B GPTQ, gpt-oss-20b), baseline, AgentRouter, ablation A1–A4, seed 0/1/2 |
| `CHECKPOINTS.md` | Link Kaggle và cách tải 48 checkpoint RouterGNN của kết quả chính |
| `triviaqa_pr11/` | Lượt chạy TriviaQA riêng của PR #11 với bộ backbone khác (Falcon3-7B và Mistral-7B thay cho gpt-oss và Mixtral), seed 42–44 |

Bảng tổng hợp và phân tích: [`docs/BAO_CAO.md`](../docs/BAO_CAO.md). Cách chạy lại: [`docs/QUY_TRINH_CHUNG.md`](../docs/QUY_TRINH_CHUNG.md).
