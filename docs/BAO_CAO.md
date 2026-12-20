# Báo cáo tái lập AgentRouter trên 4 dataset

Paper: *AgentRouter: A Knowledge-Graph-Guided LLM Router for Collaborative Multi-Agent Question Answering* (ACL 2026).
Thời gian chạy: 2026-12-09 → 2026-12-14. Phần cứng: Kaggle 2× T4 (bước 4 và 5–6), máy local (bước 1–3).
Quy trình chi tiết và lệnh chạy: `docs/QUY_TRINH_CHUNG.md`. Bảng đầy đủ từng dataset: `results/<dataset>/results.md`.

---

## 1. Tóm tắt

- Đã chạy đủ pipeline (dữ liệu → graph → câu trả lời của 24 agent → train router → đánh giá) cho **HotpotQA, 2Wiki, NewsQA, TriviaQA**, mỗi dataset 300 / 100 / 100 câu train / val / test, 3 seed.
- Giữ được cả 4 backbone như paper (Qwen2.5-7B, Llama-3-8B, Mixtral-8x7B, gpt-oss-20b), chạy local trên T4 thay cho API Together.
- **AgentRouter hơn majority vote** ở HotpotQA (+4,3 F1), 2Wiki (+17,5) và TriviaQA (+1,1), nhưng **chỉ ngang best agent** ở 3/4 dataset. Chỉ ở TriviaQA, nơi không backbone nào trội hẳn, router hơn best agent rõ (+4,1).
- **Ablation chưa cho thấy knowledge graph giúp router**: bỏ message passing (A2), bỏ cạnh agent→entity (A3), đổi loss (A4) chỉ chênh ±1–2 điểm, thường nằm trong độ lệch giữa các seed. Một baseline không train, không graph (A1, trọng số cố định theo F1 trung bình trên train) bằng hoặc hơn AgentRouter ở HotpotQA và 2Wiki.
- Điểm tuyệt đối thấp hơn paper (TriviaQA: 51,1 so với 63,4 ở K = 24), chủ yếu do model 4-bit, `max_tokens` 128 và context bị cắt 3.500 ký tự.

---

## 2. Thiết lập

### 2.1 Dữ liệu

| Dataset | Nguồn | Train / val / test | Context |
| --- | --- | --- | --- |
| HotpotQA | distractor, HF | 300 / 100 / 100 | trung vị ~5.500 ký tự |
| 2Wiki | 2WikiMultihopQA, HF | 300 / 100 / 100 | trung vị ~3.400 ký tự |
| NewsQA | bản HF, chỉ câu có đáp án | 300 / 100 / 100 | ~1.200 ký tự |
| TriviaQA | rc.wikipedia, loader nhẹ | 300 / 100 / 100 | cả trang Wikipedia, trung vị ~26.000 ký tự |

Context đưa cho agent bị cắt 3.500 ký tự như code gốc. Với TriviaQA, đáp án gold chỉ còn trong context đã cắt ở 43–57% câu.

### 2.2 Agent

24 agent = 4 backbone × 6 chiến lược (`raw`, `cot`, `sc`, `mad`, `react_reflect`, `summary`), định nghĩa trong `prompts/roles.json`. Temperature 0,2, top_p 0,95, đáp án tối đa 20 từ.

### 2.3 Graph và router

- NER spaCy `en_core_web_trf`, embedding `bert-base-uncased`, cạnh agent→entity theo heuristic (`--use_llm 0`).
- RouterGNN (HGT): `hid_dim` 256, 2 layer, AdamW lr 1e-4, 20 epoch, nhãn mềm softmax(F1 / 0,25), loss KL.
- Chọn checkpoint theo F1 trên val; chọn K (số agent tham gia vote có trọng số) trên val; báo cáo test tại K đó và tại K = 24.

---

## 3. Bước 4: sinh câu trả lời của agent

Tổng cộng **48.000 cặp** (4 dataset × 500 câu × 24 agent), không thiếu cặp nào. Cache công khai trên Kaggle: `namnguynnnn/agentrouter-answer-cache`.

| Backbone | Model | Engine trên T4 | Thời gian GPU | Output bị cắt |
| --- | --- | --- | --- | --- |
| Qwen2.5-7B | `Qwen/Qwen2.5-7B-Instruct` | vLLM, fp16, 2 card | 115 phút | 0% |
| Llama-3-8B | `NousResearch/Meta-Llama-3-8B-Instruct` | vLLM, fp16, 2 card | 121 phút | 0% |
| Mixtral-8x7B | `TheBloke/Mixtral-8x7B-Instruct-v0.1-GPTQ` | vLLM, GPTQ 4-bit, context 4096 | 216 phút | 1,7% |
| gpt-oss-20b | `ggml-org/gpt-oss-20b-GGUF` (MXFP4) | llama.cpp, 16 slot, `max_tokens` 4096 | 579 phút | 2,35% |

Tỷ lệ "No answer" của gpt-oss: 2Wiki 1,1%, HotpotQA 3,0%, NewsQA 0,1%, TriviaQA 5,2%.

### 3.1 Sự cố và cách xử lý

| Sự cố | Nguyên nhân | Cách xử lý |
| --- | --- | --- |
| gpt-oss không chạy trên vLLM | Kernel MXFP4 cần GPU sm80, T4 là sm75 | Chuyển sang llama.cpp (build `CMAKE_CUDA_ARCHITECTURES=75`), viết `scripts/precompute_cache_llamacpp.py` dùng chung prompt, cách làm sạch đáp án và định dạng cache với script vLLM |
| gpt-oss W4A16 trên 2 card lỗi | Intermediate size mỗi card (1440) không chia hết group size 64 | Bỏ, dùng llama.cpp |
| Build llama.cpp lỗi `CUDA::cuda_driver` | Container Kaggle không có `libcuda.so` lúc build | Tạo symlink stub và truyền `-DCUDA_cuda_driver_LIBRARY` |
| Mixtral AWQ ra rác | Mọi câu trả lời là "should should ..." nhưng vẫn qua sanity check "không rỗng"; mất 9,6 giờ GPU | Sanity check bắt buộc đáp án chứa "Paris"; notebook loại cache nếu hơn 50% câu trả lời giống nhau; chuyển sang GPTQ |

Notebook: `notebooks/04b_answer_generation_mixtral_gptoss.ipynb` (Mixtral, gpt-oss, tự chuyển engine khi lỗi).

---

## 4. Phân tích bộ agent (tập test)

| Dataset | F1 trung bình Qwen / Llama / Mixtral / gpt-oss | Câu mà 6 role cùng backbone trả lời giống nhau | Câu chỉ 1 backbone đúng | Câu không agent nào đúng |
| --- | --- | --- | --- | --- |
| HotpotQA | 51,7 / 53,5 / 49,0 / **63,4** | 68% | 11 | 23 |
| 2Wiki | 47,3 / 52,3 / 49,7 / **74,2** | 72% | 17 | 14 |
| NewsQA | **61,3** / 59,7 / 53,5 / 59,3 | 70% | 10 | 22 |
| TriviaQA | 42,0 / 47,7 / 45,4 / **49,2** | 62% | 11 | 30 |

- **Độ đa dạng đến từ backbone, không từ role**: 62–72% câu, 6 chiến lược của cùng một backbone cho cùng một đáp án. Thực chất bộ 24 agent gần với 4 agent.
- **gpt-oss áp đảo ở dataset multi-hop** (HotpotQA, 2Wiki). Khi đó majority vote bị 3 backbone yếu hơn kéo xuống, thấp hơn best agent 4,5–18 điểm.
- Khoảng cách từ AgentRouter tới oracle lớn (11–18 điểm), nên vẫn còn chỗ cho routing theo từng câu.

---

## 5. Kết quả chính (F1 trên test, trung bình ± độ lệch chuẩn qua seed 0/1/2)

| Phương pháp | HotpotQA | 2Wiki | NewsQA | TriviaQA |
| --- | --- | --- | --- | --- |
| Average (24 agent) | 54,41 | 55,88 | 58,46 | 46,07 |
| Majority vote | 59,87 | 57,62 | 61,32 | 50,27 |
| Best LLM | 63,37 | 74,22 | 61,30 | 47,72 |
| Best agent | 64,39 | 75,74 | 61,28 | 47,24 |
| **AgentRouter, K chọn trên val** | 64,12 ± 0,65 | 75,08 ± 0,00 | 61,71 ± 0,49 | **51,37 ± 0,61** |
| **AgentRouter, K = 24** | 64,89 ± 0,58 | 77,20 ± 0,00 | 61,70 ± 0,36 | 51,06 ± 1,46 |
| Oracle | 77,35 | 86,32 | 76,90 | 68,94 |

EM tương ứng của AgentRouter (K chọn trên val): HotpotQA 51,33, 2Wiki 65,00, NewsQA 41,33, TriviaQA 39,33.

**So với paper (TriviaQA)**

| | Paper | Nhóm |
| --- | --- | --- |
| Majority vote | 50,16 | 50,27 |
| Best agent | 59,33 | 47,24 |
| Oracle | 71,78 | 68,94 |
| AgentRouter, K = 24 | 63,36 | 51,06 |

Majority vote và oracle khá sát paper, nhưng best agent và AgentRouter thấp hơn khoảng 12 điểm. Paper có một agent mạnh hơn hẳn (59,3) mà bộ model 4-bit của nhóm không có, và router của paper vượt best agent khoảng 4 điểm, đúng bằng mức nhóm đo được (+3,8 ở K = 24).

---

## 6. Ablation

| Ablation | HotpotQA | 2Wiki | NewsQA | TriviaQA |
| --- | --- | --- | --- | --- |
| AgentRouter (tham chiếu) | 64,12 ± 0,65 | 75,08 ± 0,00 | 61,71 ± 0,49 | **51,37 ± 0,61** |
| A1: prior cố định, không train, không graph | **64,71** | **77,20** | 61,49 | 48,68 |
| A2: không message passing (`--layers 0`) | 64,09 ± 2,11 | 75,90 ± 1,13 | **62,35 ± 0,33** | 48,87 ± 2,25 |
| A3: bỏ cạnh agent→entity | 64,19 ± 0,28 | 76,12 ± 1,80 | 62,13 ± 0,48 | 50,57 ± 0,38 |
| A4: nhãn one-hot, loss CE | 64,07 ± 0,36 | 75,08 ± 0,00 | 61,41 ± 0,18 | 50,71 ± 1,98 |

Tất cả ở K chọn trên val. Giá trị tại K = 24 xem `results/<dataset>/results.md`.

**Đọc kết quả**
- Ở HotpotQA, 2Wiki, NewsQA, mọi biến thể chênh nhau dưới 2 điểm, không có khác biệt vượt độ lệch giữa các seed. Router không học được gì hơn một prior chung cho cả dataset.
- TriviaQA là dataset duy nhất mà graph có vẻ có ích: AgentRouter hơn A1 2,7 và hơn A2 2,5 điểm, độ lệch giữa seed nhỏ hơn (0,61 so với 2,25).
- Nhãn mềm (KL) so với nhãn cứng (CE) gần như không khác nhau.

---

## 7. Hạn chế của đợt chạy này

1. **Val và test chỉ có 100 câu.** Chọn checkpoint và K rất nhiễu: nhiều lần chạy chọn checkpoint ở epoch 1 (ví dụ 2Wiki, cả 3 seed, độ lệch 0,00), nghĩa là F1 trên val không tăng sau epoch đầu. Khác biệt 1–2 điểm F1 tương ứng 1–2 câu.
2. **Model 4-bit và context ngắn.** Mixtral GPTQ, gpt-oss MXFP4, `max_tokens` 128 (gpt-oss 4096 vì có suy luận), context 3.500 ký tự. Điểm tuyệt đối không so trực tiếp được với paper.
3. **Train 300 câu** thay vì 500 như paper.
4. **Cạnh agent→entity theo heuristic** thay vì để LLM chọn; NewsQA và TriviaQA chưa gắn question type. Đây có thể là lý do graph đóng góp ít.
5. **TriviaQA có hai bộ kết quả**: PR #11 dùng bộ backbone khác (Falcon3, Mistral; seed 42–44). Báo cáo này dùng bộ 4 backbone chung để 4 dataset so sánh được với nhau.

Toàn bộ khác biệt so với paper: mục 11 của `docs/QUY_TRINH_CHUNG.md`.

---

## 8. Hướng tiếp theo và hội nghị mục tiêu

### 8.1 Hướng nghiên cứu

1. **Đánh giá lại giá trị của knowledge graph trong routing** (hướng phân tích): chạy lại ablation với val/test lớn hơn (500 câu), cạnh agent→entity do LLM chọn, và thêm dataset. Mục tiêu: trả lời chắc chắn "graph có giúp router không, khi nào giúp". Kết quả hiện tại (A1 không train bằng router ở 2/4 dataset; chỉ TriviaQA có lợi) đã là điểm khởi đầu.
2. **Chọn bộ agent theo độ bổ trợ** thay vì backbone × role: role gần như không tạo đa dạng, còn khoảng cách tới oracle chủ yếu nằm ở các câu chỉ một backbone trả lời đúng (10–17 câu mỗi dataset).
3. **Routing trước khi gọi LLM, có tính chi phí** (hướng phương pháp): hiện router cần câu trả lời của cả 24 agent rồi mới vote, mỗi câu tốn 24 lần gọi; gpt-oss chiếm phần lớn thời gian (579/1.031 phút GPU). Router chọn agent chỉ từ câu hỏi và graph, đánh đổi F1 với chi phí.
4. **So với các router khác** (LLM-Blender, HybridLLM, GraphRouter, RouterBench-style baselines) trên cùng cache. Bắt buộc cho mọi hướng trên.

### 8.2 Hội nghị còn hạn nộp (tính từ 2026-12-14)

ACL 2027 không còn là mục tiêu. Các hạn dưới đây cần kiểm tra lại trên trang chính thức trước khi lên kế hoạch; những hạn ghi "ước tính" chưa được công bố.

| Hội nghị | Hạn nộp | Còn | Hợp với hướng | Đánh giá |
| --- | --- | --- | --- | --- |
| IJCAI 2027 | Abstract ~4/1, paper ~11/1/2027 (đã công bố) | ~4 tuần | 1 | Quá gấp: chưa có val/test lớn và baseline router khác. Không khuyến nghị |
| ICML 2027 | Abstract 14/1, paper 22/1/2027 (đã công bố, 8 trang) | ~5 tuần | 3 | Gấp; cần phương pháp mới có kết quả vượt baseline rõ. Chỉ nộp nếu hướng 3 có kết quả trước ~10/1 |
| KDD 2027 (cycle 2) | ~25/1 hoặc tháng 2/2027 (chưa xác nhận) | 6–8 tuần | 1, 3 | Hợp chủ đề graph + routing; kiểm tra ngày chính thức |
| COLM 2027 | ~cuối tháng 3/2027 (ước tính) | ~15 tuần | 1, 2 | **Khuyến nghị chính**: đủ thời gian chạy lại với 500 câu val/test và so với router khác; chủ đề LLM routing / multi-agent rất hợp |
| NeurIPS 2027 | ~đầu tháng 5/2027 (ước tính) | ~20 tuần | 2, 3 | Mục tiêu cho bản phương pháp đầy đủ (routing có tính chi phí) |
| EMNLP 2027 (qua ARR) | ~cuối tháng 5/2027 (ước tính) | ~23 tuần | 1, 2 | Dự phòng cho bản phân tích nếu COLM không kịp hoặc bị từ chối |

### 8.3 Kế hoạch đề xuất

- **Đến cuối 12/2026**: mở rộng val/test lên 500 câu mỗi dataset (cache hiện chỉ có 300 + 100 + 100 câu, nên phải sinh thêm khoảng 800 câu × 24 agent mỗi dataset ở bước 4; tốn nhiều giờ GPU nhất là gpt-oss), chạy lại bước 5–6 và A1–A4; thêm GraphRouter và một router dạng classifier trên embedding câu hỏi.
- **Tháng 1/2027**: quyết định có theo ICML / KDD không dựa trên kết quả hướng 3. Nếu router vẫn không vượt A1 rõ ràng, chuyển hẳn sang bài phân tích (hướng 1 + 2).
- **Tháng 2–3/2027**: viết bài cho COLM 2027.
- **Tháng 4–5/2027**: bản phương pháp (hướng 3) cho NeurIPS 2027; EMNLP 2027 làm dự phòng.

Nguồn hạn nộp: [ICML 2027 Call for Papers](https://icml.cc/Conferences/2027/CallForPapers), [IJCAI 2027](https://trybibby.com/conference-deadlines/ai), [KDD/NeurIPS/COLM 2027](https://saiconference.com/blog/ai-conference-deadlines), [EMNLP 2027 (ước tính)](https://trybibby.com/conference-deadlines/emnlp-2027).

---

## 9. Tái lập

| Bước | File |
| --- | --- |
| 1–3: dữ liệu, graph | `docs/QUY_TRINH_CHUNG.md` mục 6; graph trên Kaggle (PR #9) |
| 4: Qwen, Llama | `notebooks/04a_answer_generation_qwen_llama.ipynb` |
| 4: Mixtral, gpt-oss | `notebooks/04b_answer_generation_mixtral_gptoss.ipynb`, `scripts/precompute_cache_llamacpp.py` |
| 5–6 và ablation | `notebooks/05_router_training_and_ablations.ipynb` → `scripts/run_router_experiments.py --configs main A2 A3 A4 --seeds 0 1 2` |
| Cache câu trả lời | Kaggle dataset `namnguynnnn/agentrouter-answer-cache` |
| Kết quả | `results/<dataset>/results.md` |
| Checkpoint router (48 file, ~1,6 GB) | Kaggle dataset `namnguynnnn/agentrouter-router-checkpoints`, hướng dẫn tải: `results/CHECKPOINTS.md` |

Bước 5–6 trên Kaggle (4 dataset × 4 cấu hình × 3 seed) chạy xong trong một session (dưới 12 giờ); chỉ chạy cấu hình chính trên CPU thì khoảng 35 phút mỗi dataset.
