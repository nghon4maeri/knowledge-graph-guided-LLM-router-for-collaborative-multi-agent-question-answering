# Checkpoint của RouterGNN

48 checkpoint (4 dataset × 4 cấu hình × 3 seed, tổng ~1,6 GB) quá nặng cho repo, nên được lưu trên Kaggle:

**https://www.kaggle.com/datasets/namnguynnnn/agentrouter-router-checkpoints** (công khai)

## Nội dung

- File: `<dataset>__<cấu hình>_s<seed>.ckpt.pt`, ví dụ `hotpotqa__main_s0.ckpt.pt`.
  - `dataset`: `hotpotqa`, `2wiki`, `newsqa`, `triviaqa`
  - `cấu hình`: `main` (AgentRouter), `A2` (không message passing, `--layers 0`), `A3` (bỏ cạnh agent↔entity), `A4` (loss CE)
  - `seed`: 0, 1, 2
- Mỗi file là checkpoint có F1 trên val cao nhất, gồm `model`, `opt` (trạng thái AdamW, để train tiếp), `args` (toàn bộ tham số lúc train), `epoch`, `metadata` (các loại node/cạnh), `metrics`.
- `manifest.json`: epoch tốt nhất, val F1 và test F1 (K = 24) của từng file. 26/48 checkpoint tốt nhất nằm ở epoch 1: val F1 không tăng sau epoch đầu, và ở 2Wiki train F1 tăng trong khi val/test giảm (router overfit).

Train bằng `notebooks/05_router_training_and_ablations.ipynb` (Kaggle, 2026-12-13), trên graph `namnguynnnn/agentrouter-<dataset>-graphs` và cache `namnguynnnn/agentrouter-answer-cache`.

## Tải về

Cần Kaggle CLI đã đăng nhập (`pip install kaggle`, token trong `~/.kaggle/kaggle.json` hoặc biến `KAGGLE_API_TOKEN`):

```bash
# Toàn bộ (~1,6 GB)
kaggle datasets download namnguynnnn/agentrouter-router-checkpoints -p checkpoints --unzip

# Một file
kaggle datasets download namnguynnnn/agentrouter-router-checkpoints -f hotpotqa__main_s0.ckpt.pt -p checkpoints
```

Trên Kaggle Notebook: **Add Input → Datasets →** tìm `agentrouter-router-checkpoints`; file nằm trong `/kaggle/input/agentrouter-router-checkpoints/`.

Thư mục `checkpoints/` không được commit (xem `.gitignore`).

## Dùng lại

Đánh giá lại trên test, không train (cần graph của dataset tương ứng và cache câu trả lời):

```bash
D=data/hotpotqa   # thư mục có train/val/test_pyg.pt và *_json
python scripts/train_router.py --eval_only --resume checkpoints/hotpotqa__main_s0.ckpt.pt \
  --pt_path $D/train_pyg.pt --json_dir $D/train_json \
  --val_pt_path $D/val_pyg.pt --val_json_dir $D/val_json \
  --test_pt_path $D/test_pyg.pt --test_json_dir $D/test_json \
  --out_dir runs/hotpotqa_eval --dataset hotpotqa --use_llm 0 --eval_allow_llm 0 --topk_eval 24
```

`--out_dir` phải chứa `agent_answers_cache.jsonl`: nối 4 file `answers_*.jsonl` của dataset cache thành một (`cat answers_*.jsonl > runs/hotpotqa_eval/agent_answers_cache.jsonl`). Ablation A2/A3 cần truyền lại đúng tham số lúc train (`--layers 0`, `--drop_edges manages managed_by`); xem `args` trong checkpoint.

Đọc nhanh trong Python:

```python
import torch
ckpt = torch.load("checkpoints/hotpotqa__main_s0.ckpt.pt", map_location="cpu", weights_only=False)
print(ckpt["epoch"], ckpt["metrics"], ckpt["args"]["layers"])
```
