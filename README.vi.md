# AgentRouter — tái lập trên 4 bộ QA

*[English](README.md)*

Tái lập paper *AgentRouter: A Knowledge-Graph-Guided LLM Router for Collaborative Multi-Agent Question Answering* (Zhang et al., ACL 2026; [paper](https://aclanthology.org/2026.acl-long.33/), [code gốc](https://anonymous.4open.science/r/AgentRouter)) trên **HotpotQA, 2WikiMultihopQA, NewsQA và TriviaQA**, với đủ 4 backbone của paper, chạy hoàn toàn trên GPU Kaggle 2× T4.

**Mục lục**: [Phương pháp](#phương-pháp) · [Kết quả](#kết-quả) · [Cài đặt](#cài-đặt) · [Dữ liệu](#dữ-liệu) · [Chạy pipeline](#chạy-pipeline) · [Backbone trên T4](#backbone-trên-t4) · [Tải cache và checkpoint](#tải-cache-và-checkpoint) · [Ghi chú tái lập](#ghi-chú-tái-lập) · [Khác biệt so với paper](#khác-biệt-so-với-paper-và-hạn-chế) · [Cấu trúc repo](#cấu-trúc-repo) · [Trích dẫn](#trích-dẫn) · [License](#license)

---

## Phương pháp

**Agent.** 24 agent = 4 backbone (Qwen2.5-7B, Llama-3-8B, Mixtral-8x7B, gpt-oss-20b) × 6 chiến lược (`raw`, `cot`, `sc` self-consistency, `mad` multi-agent debate, `react_reflect`, `summary`), định nghĩa trong `prompts/roles.json`.

**Knowledge graph cho mỗi câu hỏi.**

| Node | Nội dung | Feature |
| --- | --- | --- |
| `question` | 1 node | Embedding BERT của câu hỏi |
| `entity` | Thực thể có tên trong context (spaCy NER: PERSON, ORG, GPE, DATE…) và node quan hệ `REL` (động từ / quan hệ cú pháp nối 2 entity) | Embedding BERT của tên |
| `agent` | 24 agent | Embedding BERT của tên agent |

| Cạnh | Ý nghĩa |
| --- | --- |
| `q_ref` (question ↔ entity) | Câu hỏi nhắc tới entity |
| `inc:src`, `inc:tgt` (entity → REL → entity) | Hai entity có quan hệ trong cùng một câu |
| `manages`, `managed_by` (agent ↔ entity) | Entity mà agent chú ý tới |
| `q2agent` (question ↔ agent) | Cạnh mục tiêu: router chấm điểm cạnh này |

**RouterGNN.** GNN dị thể (HGT, 2 lớp, `hid_dim` 256) truyền thông tin trên graph, rồi `score(q, a) = MLP(h_q ‖ h_a)` và softmax trên 24 agent. Nhãn là phân phối mềm `softmax(F1 của từng agent / 0.25)`, loss KL. Khi suy luận: lấy K agent điểm cao nhất và bỏ phiếu có trọng số.

---

## Kết quả

Test 100 câu, 24 agent, trung bình ± độ lệch chuẩn qua 3 seed train (0, 1, 2). K chọn trên val. Bảng đầy đủ kèm EM và K từng seed: `results/<dataset>/results.md`. Các bảng tổng hợp sinh bằng `python scripts/make_tables.py` từ các file JSON trong `results/`.

### Kết quả chính (F1)

| Phương pháp | HotpotQA | 2Wiki | NewsQA | TriviaQA |
| --- | --- | --- | --- | --- |
| Average (24 agent) | 54.41 | 55.88 | 58.46 | 46.07 |
| Majority vote | 59.87 | 57.62 | 61.32 | 50.27 |
| Best LLM | 63.37 | 74.22 | 61.30 | 47.72 |
| Best agent (chọn trên val) | 64.39 | 75.74 | 61.28 | 47.24 |
| **AgentRouter, K chọn trên val** | 64.12 ± 0.65 | 75.08 ± 0.00 | 61.71 ± 0.49 | **51.37 ± 0.61** |
| **AgentRouter, K = 24** | 64.89 ± 0.58 | 77.20 ± 0.00 | 61.70 ± 0.36 | 51.06 ± 1.46 |
| Oracle | 77.35 | 86.32 | 76.90 | 68.94 |

EM của AgentRouter (K chọn trên val): HotpotQA 51.33, 2Wiki 65.00, NewsQA 41.33, TriviaQA 39.33.

### So với paper (F1, paper → tái lập)

| | 2Wiki | HotpotQA | NewsQA* | TriviaQA |
| --- | --- | --- | --- | --- |
| Majority vote | 70.12 → 57.62 | 63.27 → 59.87 | 59.11 → 61.32 | 50.16 → 50.27 |
| Best agent | 74.89 → 75.74 | 68.68 → 64.39 | 62.89 → 61.28 | 59.33 → 47.24 |
| AgentRouter, K = 24 | 74.86 → 77.20 | 70.54 → 64.89 | 65.61 → 61.70 | 63.36 → 51.06 |
| Oracle | 92.95 → 86.32 | 90.70 → 77.35 | 81.37 → 76.90 | 71.78 → 68.94 |

\*NewsQA dùng tập test khác paper (xem [Dữ liệu](#dữ-liệu)).

### Ablation (F1, K chọn trên val)

| Cấu hình | HotpotQA | 2Wiki | NewsQA | TriviaQA |
| --- | --- | --- | --- | --- |
| AgentRouter | 64.12 ± 0.65 | 75.08 ± 0.00 | 61.71 ± 0.49 | **51.37 ± 0.61** |
| A1: trọng số cố định `softmax(F1 trung bình trên train / τ)`, không train, không graph | **64.71** | **77.20** | 61.49 | 48.68 |
| A2: không message passing (`--layers 0`) | 64.09 ± 2.11 | 75.90 ± 1.13 | **62.35 ± 0.33** | 48.87 ± 2.25 |
| A3: bỏ cạnh agent ↔ entity (`--drop_edges manages managed_by`) | 64.19 ± 0.28 | 76.12 ± 1.80 | 62.13 ± 0.48 | 50.57 ± 0.38 |
| A4: nhãn one-hot, loss CE (`--loss ce`) | 64.07 ± 0.36 | 75.08 ± 0.00 | 61.41 ± 0.18 | 50.71 ± 1.98 |

### Bộ agent (tập test)

| Dataset | F1 trung bình Qwen / Llama / Mixtral / gpt-oss | Câu 6 chiến lược cùng backbone trả lời giống nhau | Câu chỉ 1 backbone đúng | Câu không agent nào đúng |
| --- | --- | --- | --- | --- |
| HotpotQA | 51.7 / 53.5 / 49.0 / **63.4** | 68% | 11 | 23 |
| 2Wiki | 47.3 / 52.3 / 49.7 / **74.2** | 72% | 17 | 14 |
| NewsQA | **61.3** / 59.7 / 53.5 / 59.3 | 70% | 10 | 22 |
| TriviaQA | 42.0 / 47.7 / 45.4 / **49.2** | 62% | 11 | 30 |

### Nhận xét

1. **Router hơn majority vote** ở HotpotQA (+4.3), 2Wiki (+17.5) và TriviaQA (+1.1), nhưng **chỉ ngang best agent**, trừ TriviaQA (+4.1), nơi không backbone nào trội hẳn. Ngay trong paper, router K = 24 ở 2Wiki cũng thấp hơn best agent (74.86 so với 74.89).
2. **Ablation không cho thấy graph giúp router**: A2–A4 chênh dưới 2 điểm so với AgentRouter, A1 bằng hoặc hơn ở HotpotQA và 2Wiki. Chỉ TriviaQA có dấu hiệu graph có ích (+2.5 so với A1/A2).
3. **Router overfit**: 26/48 checkpoint tốt nhất nằm ở epoch 1. Ở 2Wiki (seed 0, K = 24), train F1 tăng 73.8 → 86.0 qua 20 epoch trong khi val giảm 69.4 → 59.6 và test 77.2 → 63.9; HotpotQA và NewsQA có val F1 gần như không đổi. Kết quả báo cáo vì vậy gần với một router chưa train (≈ A1).
4. **Độ đa dạng đến từ backbone, không từ chiến lược**: 62–72% câu, 6 chiến lược của cùng backbone cho cùng một đáp án. gpt-oss áp đảo ở bộ multi-hop, kéo majority vote xuống dưới best agent.
5. **Độ tin cậy thống kê**: với 100 câu test, khoảng tin cậy 95% (bootstrap) của F1 một phương pháp rộng khoảng ±9 điểm, và chênh lệch giữa hai phương pháp dưới ~4–5 điểm không phân biệt được với nhiễu. Độ lệch chuẩn trong bảng chỉ phản ánh seed train. Paper dùng cùng kích thước test.
6. **Trong cài đặt hiện tại, graph mang ít thông tin riêng cho từng agent**: với `--use_llm 0`, mọi agent được nối tới cùng các entity xuất hiện nhiều nhất (chỉ khác số lượng `top_k`); feature agent là embedding của tên agent; node quan hệ dùng chung theo tên quan hệ cho cả context. Đây là các hướng cần sửa trước khi kết luận về giá trị của graph.

---

## Cài đặt

Đã kiểm tra với Python 3.12. Cài PyTorch cho máy của bạn trước ([pytorch.org](https://pytorch.org)), rồi:

```bash
pip install -r requirements.txt          # dựng graph, train router, đánh giá, test
python -m spacy download en_core_web_trf
pip install -r requirements-gpu.txt      # chỉ cần cho bước 4 (vLLM) và tải từ Kaggle
```

Kiểm tra cài đặt (CPU, không cần dữ liệu): `pytest -q tests && python scripts/smoke_router.py`.

Bước 2 với NewsQA/TriviaQA cần `OPENAI_API_KEY` (tùy chọn).

---

## Dữ liệu

| Dataset | Nguồn Hugging Face |
| --- | --- |
| HotpotQA | `hotpotqa/hotpot_qa`, cấu hình `distractor` |
| 2WikiMultihopQA | `framolfese/2WikiMultihopQA` |
| NewsQA | `elsayed2002/newsqa-dataset` |
| TriviaQA | `mandarjoshi/trivia_qa`, cấu hình `rc` (chỉ tải parquet đầu tiên mỗi split) |

| Phần | Split gốc | Dòng | Số câu |
| --- | --- | --- | --- |
| train | `train` | 0–300 | 300 (paper: 500) |
| val | `validation` | 0–100 | 100 |
| test | `validation` | 100–200 | 100 (giống paper) |

NewsQA có nhiều câu không có đáp án, nên lấy N câu có đáp án đầu tiên: train dòng 0–394, val 0–147, test 149–283 (300 / 100 / 100 câu). Context đưa cho agent bị cắt 3.500 ký tự như code gốc.

Graph đã dựng sẵn (bước 1–3) có trên Kaggle: `namnguynnnn/agentrouter-{hotpotqa,2wiki,newsqa,triviaqa}-graphs`.

---

## Chạy pipeline

```bash
DS=hotpotqa            # hotpotqa | 2wiki | newsqa | triviaqa
D=data/$DS
```

**Bước 1. Dựng graph JSON** (lặp cho train / val / test theo bảng split):

```bash
python -u scripts/build_graph_all.py --task $DS --split train --start 0 --end 300 \
  --out_json $D/train_json_raw --out_pyg "" --embed 0 --use_llm 0 --device cuda --max_workers 1
```

**Bước 2. Gắn question type** (tùy chọn; không có type thì model tự suy từ câu hỏi):

```bash
# HotpotQA / 2Wiki (val/test: --split validation --id_offset 500)
python -u scripts/enrich_question_type.py --dataset $DS --split train \
  --in_dir $D/train_json_raw --out_dir $D/train_json --index_base 1 --id_offset 0
# NewsQA / TriviaQA (cần OPENAI_API_KEY)
python -u scripts/enrich_question_type_llm.py --in_dir $D/train_json_raw --out_dir $D/train_json
```

**Bước 3. Embed thành `.pt`:**

```bash
python -u scripts/reembed_json_to_pt.py --json_dir $D/train_json --out_pt $D/train_pyg.pt \
  --embed 1 --model_name bert-base-uncased --pooling mean --max_length 256 --verify_n 3
```

**Bước 4. Sinh câu trả lời của 24 agent** (một backbone cho cả 4 dataset, mỗi backbone một file cache):

```bash
BB=BACKBONE::qwen2p5_7b_turbo
python -u scripts/precompute_cache_vllm.py \
  --pt_paths  data/{hotpotqa,2wiki,newsqa,triviaqa}/{train,val,test}_pyg.pt \
  --json_dirs data/{hotpotqa,2wiki,newsqa,triviaqa}/{train,val,test}_json \
  --agents_cfg prompts/roles.json --cache_path cache/answers_${BB##*::}.jsonl \
  --only_backbones $BB --tensor_parallel_size 2 --temperature 0.2 --max_tokens 128 --max_tokens_oss 4096
```

gpt-oss-20b trên T4 chạy qua llama.cpp: khởi động `llama-server --jinja -ngl 99 --parallel 16 -c 98304 -m gpt-oss-20b-MXFP4.gguf`, rồi `python scripts/precompute_cache_llamacpp.py ... --backbone BACKBONE::gpt_oss_20b` (cùng prompt, cách làm sạch đáp án và định dạng cache).

**Bước 5–6. Train router, baseline, ablation A1–A4, 3 seed, quét K = 1–24** bằng một lệnh:

```bash
python scripts/run_router_experiments.py --dataset $DS --data_dir $D \
  --cache "cache/answers_*.jsonl" --out_root runs/$DS --configs main A2 A3 A4 --seeds 0 1 2 --device cuda
```

Kết quả: `runs/$DS/results.md`, `results.json`, `baselines.json`, `ablation_a1.json` (chính là các file trong `results/`). Train một router riêng lẻ: `scripts/train_router.py --config configs/router_main.yaml ...` (`--out_dir` phải chứa `agent_answers_cache.jsonl` là các file `cache/answers_*.jsonl` nối lại).

**Công cụ phân tích:**

```bash
python scripts/make_tables.py                                   # sinh bảng README từ results/*.json
python scripts/bootstrap_ci.py --a runs/x/*_test.jsonl          # khoảng tin cậy 95% của một phương pháp
python scripts/bootstrap_ci.py --a runA/*_test.jsonl --b runB/*_test.jsonl   # khoảng tin cậy ghép cặp A - B
```

**Notebook Kaggle** (tiền tố số = bước):

| Notebook | Dùng cho |
| --- | --- |
| `notebooks/00_pilot_vllm_on_t4.ipynb` | Chạy thử vLLM trên T4 trước bước 4 |
| `notebooks/04a_answer_generation_qwen_llama.ipynb` | Bước 4: Qwen, Llama (vLLM) |
| `notebooks/04b_answer_generation_mixtral_gptoss.ipynb` | Bước 4: Mixtral (GPTQ, vLLM) và gpt-oss (llama.cpp), tự chuyển engine khi lỗi |
| `notebooks/05_router_training_and_ablations.ipynb` | Bước 5–6 và ablation cho cả 4 dataset |
| `notebooks/kaggle_cli_pipeline_runner.ipynb` | Chạy bản `agentrouter/` trên Kaggle |
| `notebooks/colab_router_training_and_eval.ipynb`, `notebooks/demo_interactive_router.ipynb` | Train/đánh giá trên Colab; demo router |

Gắn các dataset graph và cache ở trên làm input, chọn GPU T4 ×2, bật Internet, *Save & Run All*.

---

## Backbone trên T4

| Backbone | Model | Engine | Thời gian (4 dataset, 12.000 câu) | Output bị cắt |
| --- | --- | --- | --- | --- |
| Qwen2.5-7B | `Qwen/Qwen2.5-7B-Instruct` | vLLM, fp16, 2 card | 115 phút | 0% |
| Llama-3-8B | `NousResearch/Meta-Llama-3-8B-Instruct` | vLLM, fp16, 2 card | 121 phút | 0% |
| Mixtral-8x7B | `TheBloke/Mixtral-8x7B-Instruct-v0.1-GPTQ` | vLLM, GPTQ 4-bit, `max_model_len` 4096 | 216 phút | 1.7% |
| gpt-oss-20b | `ggml-org/gpt-oss-20b-GGUF` (MXFP4) | llama.cpp, `max_tokens` 4096 | 579 phút | 2.35% |

Không chạy được trên T4 (sm75):
- gpt-oss MXFP4 trên vLLM (cần sm80); bản W4A16 với 2 card lỗi chia hết group size.
- Mixtral AWQ trên vLLM: không báo lỗi nhưng sinh rác ("should should …"). Script kiểm tra câu mẫu phải trả lời "Paris", và notebook loại cache nếu hơn 50% câu trả lời giống nhau.
- Build llama.cpp cần `-DCMAKE_CUDA_ARCHITECTURES=75` và một symlink stub `libcuda.so` (xem notebook 04b).

---

## Tải cache và checkpoint

| Tài nguyên | Kaggle dataset (công khai) |
| --- | --- |
| Câu trả lời của 24 agent, 48.000 cặp (`answers_<backbone>.jsonl`) | [`namnguynnnn/agentrouter-answer-cache`](https://www.kaggle.com/datasets/namnguynnnn/agentrouter-answer-cache) |
| 48 checkpoint RouterGNN (4 dataset × `main`/`A2`/`A3`/`A4` × 3 seed, ~1.6 GB) | [`namnguynnnn/agentrouter-router-checkpoints`](https://www.kaggle.com/datasets/namnguynnnn/agentrouter-router-checkpoints) |
| Graph bước 1–3 | `namnguynnnn/agentrouter-<dataset>-graphs` |

```bash
pip install kaggle   # cần API token trong ~/.kaggle/kaggle.json
kaggle datasets download namnguynnnn/agentrouter-answer-cache -p cache --unzip
kaggle datasets download namnguynnnn/agentrouter-router-checkpoints -p checkpoints --unzip
kaggle datasets download namnguynnnn/agentrouter-router-checkpoints -f hotpotqa__main_s0.ckpt.pt -p checkpoints
```

Checkpoint đặt tên `<dataset>__<cấu hình>_s<seed>.ckpt.pt`, là checkpoint có val F1 cao nhất, gồm `model`, `opt`, `args`, `epoch`, `metadata`, `metrics`; `manifest.json` liệt kê epoch tốt nhất, val F1 và test F1 (K = 24) của từng file.

Đánh giá lại một checkpoint:

```bash
mkdir -p runs/hotpotqa_eval && cat cache/answers_*.jsonl > runs/hotpotqa_eval/agent_answers_cache.jsonl
python scripts/train_router.py --eval_only --resume checkpoints/hotpotqa__main_s0.ckpt.pt \
  --pt_path $D/train_pyg.pt --json_dir $D/train_json --val_pt_path $D/val_pyg.pt --val_json_dir $D/val_json \
  --test_pt_path $D/test_pyg.pt --test_json_dir $D/test_json --out_dir runs/hotpotqa_eval --dataset hotpotqa
```

Checkpoint ablation cần truyền lại đúng tham số lúc train (`--layers 0`, `--drop_edges manages managed_by`, `--loss ce`); xem `args` trong checkpoint.

---

## Ghi chú tái lập

- **Phiên bản code.** Bước 5–6 (mọi số trong `results/`) chạy ở commit `ae19b94` bằng `notebooks/05_router_training_and_ablations.ipynb`. Cache bước 4 sinh bằng các script ở commit `f3a7a02`.
- **Môi trường.** Notebook Kaggle dùng image GPU của Kaggle tháng 12/2026 và cài `vllm` bản mới nhất lúc chạy; phiên bản thư viện chính xác không được ghi lại. `requirements.txt` ghim môi trường mà test và smoke test chạy qua.
- **Ngẫu nhiên.** `--seed` đặt seed cho `random`, NumPy và PyTorch trước khi dựng model. Message passing trên GPU (phép scatter) không tất định tuyệt đối, nên chạy lại trên GPU có thể lệch nhẹ. Câu trả lời của agent lấy mẫu ở temperature 0.2, nên sinh lại bước 4 sẽ không ra y hệt; dùng cache đã công bố để tái tạo đúng các bảng.
- **Giá trị mặc định.** `scripts/train_router.py` mặc định khớp cấu hình đã báo cáo (`hid_dim` 256, `topk_eval` 24, không gọi LLM, không tự resume); `configs/router_main.yaml` ghi đầy đủ cấu hình.

---

## Khác biệt so với paper và hạn chế

| Mục | Paper | Tái lập |
| --- | --- | --- |
| Train | 500 câu | 300 câu |
| Test NewsQA | `validation[100:200]` | 100 câu có đáp án đầu tiên sau val |
| Gọi backbone | API Together | Local trên Kaggle 2× T4 (vLLM, llama.cpp) |
| Qwen / Llama | Bản Turbo / Lite | Bản Instruct, fp16 |
| Mixtral / gpt-oss | Bản đầy đủ | GPTQ 4-bit / GGUF MXFP4 |
| Cạnh agent ↔ entity | LLM chọn entity | Heuristic (`--use_llm 0`) |
| Question type NewsQA, TriviaQA | Quét từ khóa | Không gắn; model suy từ câu hỏi |
| Chọn K | Không nêu rõ | Chọn trên val |

Ngoài ra: `max_tokens` 128 và context 3.500 ký tự làm giảm trần của cả bộ agent (TriviaQA chỉ còn 43–57% câu giữ được đáp án trong context đã cắt); val/test 100 câu khiến việc chọn checkpoint và K nhiễu.

---

## Cấu trúc repo

```
agentrouter_train/   (gốc) RouterGNN, gọi LLM, chuẩn hóa đáp án, EM/F1
graph_build/         (gốc) tải dữ liệu, NER, dựng graph, embedding
prompts/             (gốc) 24 agent (roles.json) và question type theo dataset
scripts/             các bước pipeline và công cụ phân tích (chạy từ thư mục gốc của repo)
configs/             cấu hình router của kết quả đã báo cáo
notebooks/           notebook Kaggle/Colab theo bước
results/<dataset>/   bảng kết quả và JSON (baseline, A1, các lượt chạy router)
docs/ORIGINAL_README.md  README gốc của tác giả
agentrouter/, tests/ bản viết lại gọn phụ trợ (`python -m agentrouter`, Gemini/CPU) và test;
                     không dùng cho kết quả đã báo cáo
```

| Bước | Script |
| --- | --- |
| 1–3 | `build_graph_all.py`, `enrich_question_type.py`, `enrich_question_type_llm.py`, `reembed_json_to_pt.py` |
| 4 | `precompute_cache_vllm.py`, `precompute_cache_llamacpp.py` |
| 5 | `train_router.py`, `AgentTrainer.py` (module trainer mà `train_router.py` dùng) |
| 6 | `run_router_experiments.py`, `compute_baselines.py`, `ablation_fixed_prior.py` |
| Phân tích | `make_tables.py`, `bootstrap_ci.py` |
| Kiểm tra | `smoke_router.py` (graph giả, không cần dữ liệu) |

`data/`, `cache/`, `runs/`, `checkpoints/` không nằm trong repo.

---

## Trích dẫn

Trích dẫn paper gốc (BibTeX trong [README.md](README.md#citation)). Để trích dẫn bản tái lập này (code, cache câu trả lời, checkpoint), dùng [`CITATION.cff`](CITATION.cff) (trên GitHub: *Cite this repository*).

---

## License

Code AgentRouter gốc (`agentrouter_train/`, `graph_build/`, `prompts/`, `docs/ORIGINAL_README.md` và các script gốc liệt kê trong [`LICENSE`](LICENSE)) được tác giả công bố không kèm license; mọi quyền thuộc về tác giả, và code được đưa vào đây cùng các sửa đổi của nhóm chỉ để tái lập nghiên cứu phi thương mại. Toàn bộ phần code còn lại theo MIT License. Chi tiết trong [`LICENSE`](LICENSE).
