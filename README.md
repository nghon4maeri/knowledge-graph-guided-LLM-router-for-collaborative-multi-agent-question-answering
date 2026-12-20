# AgentRouter — tái lập

Tái lập paper *AgentRouter: A Knowledge-Graph-Guided LLM Router for Collaborative Multi-Agent Question Answering* (ACL 2026) trên HotpotQA, 2Wiki, NewsQA và TriviaQA, chạy trên Kaggle 2× T4.

- **Báo cáo kết quả**: [`docs/BAO_CAO.md`](docs/BAO_CAO.md)
- **Quy trình chạy của nhóm** (cấu hình, lệnh từng bước, khác biệt so với paper): [`docs/QUY_TRINH_CHUNG.md`](docs/QUY_TRINH_CHUNG.md)
- **Hướng dẫn gốc của tác giả** (dựng graph, train router): [`docs/ORIGINAL_README.md`](docs/ORIGINAL_README.md)

## Kết quả chính (F1 trên test, 100 câu, 24 agent, 3 seed)

| Phương pháp | HotpotQA | 2Wiki | NewsQA | TriviaQA |
| --- | --- | --- | --- | --- |
| Majority vote | 59.87 | 57.62 | 61.32 | 50.27 |
| Best agent | 64.39 | 75.74 | 61.28 | 47.24 |
| AgentRouter, K chọn trên val | 64.12 ± 0.65 | 75.08 ± 0.00 | 61.71 ± 0.49 | 51.37 ± 0.61 |
| A1: prior cố định, không graph | 64.71 | 77.20 | 61.49 | 48.68 |
| Oracle | 77.35 | 86.32 | 76.90 | 68.94 |

Bảng đầy đủ (EM, K = 24, ablation A2–A4): [`results/`](results/). Checkpoint của 48 router đã train: [`results/CHECKPOINTS.md`](results/CHECKPOINTS.md) (Kaggle `namnguynnnn/agentrouter-router-checkpoints`).

## Cấu trúc repo

```
agentrouter_train/   (gốc) RouterGNN, gọi LLM, chuẩn hóa đáp án và tính EM/F1
graph_build/         (gốc) tải dữ liệu, NER, dựng graph câu hỏi–entity–agent, embedding
prompts/             (gốc) 24 agent (roles.json) và question type theo dataset
scripts/             (gốc + nhóm) các bước của pipeline, chạy từ thư mục gốc của repo
notebooks/           notebook Kaggle/Colab cho từng bước
results/             kết quả theo dataset
docs/                báo cáo, quy trình, README gốc
agentrouter/, tests/ bản viết lại gọn của pipeline (CLI `python -m agentrouter`) và test
```

### `scripts/`

| Bước | Script |
| --- | --- |
| 1–3. Dựng graph | `build_graph_all.py`, `enrich_question_type.py`, `enrich_question_type_llm.py`, `reembed_json_to_pt.py` |
| 4. Sinh câu trả lời của 24 agent | `precompute_cache_vllm.py` (vLLM), `precompute_cache_llamacpp.py` (llama.cpp, cho gpt-oss trên T4) |
| 5. Train router | `train_router.py` (gốc), `AgentTrainer.py` (gốc) |
| 6. Đánh giá và ablation | `run_router_experiments.py` (chạy cả bước 5–6, A1–A4, nhiều seed), `compute_baselines.py`, `ablation_fixed_prior.py` |
| Kiểm tra nhanh | `smoke_router.py` (graph giả, không cần dữ liệu) |

### `notebooks/`

Tiền tố số ứng với bước trong `docs/QUY_TRINH_CHUNG.md` (00 = chạy thử); notebook không có số là công cụ phụ.

| Notebook | Dùng cho |
| --- | --- |
| `00_pilot_vllm_on_t4.ipynb` | Chạy thử vLLM trên T4 trước bước 4 |
| `04a_answer_generation_qwen_llama.ipynb` | Bước 4 cho Qwen, Llama |
| `04b_answer_generation_mixtral_gptoss.ipynb` | Bước 4 cho Mixtral (GPTQ) và gpt-oss (llama.cpp) |
| `05_router_training_and_ablations.ipynb` | Bước 5–6 và ablation cho cả 4 dataset |
| `kaggle_cli_pipeline_runner.ipynb` | Chạy bản `agentrouter/` trên Kaggle (xem `.claude/skills/kaggle-run/`) |
| `colab_router_training_and_eval.ipynb`, `demo_interactive_router.ipynb` | Train/đánh giá trên Colab; demo router tương tác |

## Cài đặt

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_trf
```

Dữ liệu (`data/`), cache (`cache/`) và lượt chạy (`runs/`) không nằm trong repo. Cache câu trả lời của 24 agent (48.000 cặp) có trên Kaggle: `namnguynnnn/agentrouter-answer-cache`.
