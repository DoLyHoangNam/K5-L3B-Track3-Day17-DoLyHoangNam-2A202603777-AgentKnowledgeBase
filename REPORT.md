# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Do Ly Hoang Nam · **MSSV:** 2A202603777 · **Provider / model:** `LLM_PROVIDER=openai` (Gemini OpenAI-compatible API), `MODEL_STRONG=gemini-3.5-flash-lite`, `MODEL_FAST=gemini-3.1-flash-lite`

## 0. Đọc repo (mục 0.1)

1. Vì sao benchmark công bằng giữa các hệ thống? Token của các thread song song được cộng vào đâu?
   - **Tính công bằng:** Mọi hệ thống (`closed_book`, `flat`, `agentic`, `wiki`, `graph`, `hybrid`) đều gọi LLM qua cùng một client trung tâm `kb/llm.py` (`chat()`) và dùng chung hàm sinh `generate()` / prompt `ANSWER_SYSTEM` (chỉ thay đổi ngữ cảnh đưa vào), cùng model (`MODEL_STRONG` cho trả lời/biên dịch/trích triple/chấm điểm; `MODEL_FAST` cho judge retrieval/ghi chú trang), cùng `max_tokens` (không chỉnh `temperature`), cùng bảng giá và cùng LLM judge; cache hit phát lại đúng `seconds` gốc để latency vẫn so sánh được.
   - **Cộng dồn token song song:** Mỗi luồng worker giữ một bộ đếm `Usage` riêng trong `_local = threading.local()`. Trong `imap()`, khi luồng con hoàn tất, `reset_usage()` lấy phần tiêu thụ của luồng con và dùng `_merge(parent, child)` dưới khóa `_lock` để cộng dồn toàn bộ `calls`, `input_tokens`, `output_tokens`, `seconds` và `by_tier` về đúng bộ đếm `parent` của luồng gọi.

2. Metadata của một trang trong `data/raw/`; `prev/next`, `links`, `symbols` dùng ở phần nào?
   - **Metadata của một trang (`data/raw/*.md`):** Đầu mỗi file Markdown có khối front-matter `---` gồm `url`, `title`, `section`, `prev`, `next`, `links`, `symbols` (khi load bổ sung `slug` và `markdown`).
   - **Mục đích sử dụng:**
     - `prev/next` và `links`: Dùng cho tool `follow_links` trong **Agentic RAG (Part 3)** để mở rộng sang trang kề, và dựng các cạnh `NEXT`, `LINKS_TO` ở lớp deterministic của **Knowledge Graph / GraphRAG (Part 5–6)**.
     - `symbols`: Danh sách API anchor xuất hiện trên trang (như `Chart.load`, `Chart.layout`); dùng để tạo node `sym:`/`obj:` và cạnh `MENTIONS`, `MEMBER_OF` ở lớp deterministic, sau đó suy diễn cạnh `RELATED` giữa các trang cùng nhắc chung symbol (Part 5–6).

3. Các loại câu hỏi trong `questions.json`; loại nào bạn đoán flat RAG sẽ thua (ghi lại để đối chiếu ở mục 7)?
   - Số lượng đo từ `data/questions.json` (25 câu): `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1).
   - **Dự đoán:** `flat` sẽ yếu ở `multi_hop`, `cross_component`, `aggregation` và `conflict` vì chỉ retrieve top-6 một lượt nên dễ thiếu trang thứ hai/thứ ba, thiếu cái nhìn toàn trang để tổng hợp, hoặc không tự đối chiếu được mâu thuẫn giữa các trang. *(Thực tế ở Mục 7: `flat` vượt kỳ vọng ở `multi_hop`/`cross_component`, nhưng đúng như dự đoán bị mất điểm ở `aggregation` (`q07`: 0,5) và `conflict` (`q11`: 0,5).)*

## 1. Khám phá corpus

| Section | Số trang |
|---|---:|
| `timeline-js` | 24 |
| `timeline-react` | 21 |
| `examples` | 13 |
| `features` | 12 |
| `installing` | 10 |
| `basics` | 8 |
| `best-practices` | 7 |
| `integrations` | 6 |
| `about` | 5 |
| `graph-nexus` | 3 |
| `site` | 1 |
| **Tổng** | **110** |

Trang dài nhất / ngắn nhất: `graph-nexus-timeline-js-api` (41.246 ký tự) / `examples-teammessages` (105 ký tự) · Số cặp gần trùng (khác section, 5-shingle Jaccard ≥ 0,5): **16 cặp** (`timeline-js-*` ↔ `timeline-react-*`, cao nhất `handling-time` 0,978, `time-zones` 0,967, `entities` 0,853) · Top symbol: `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), `Chart.merge` / `Graph.neighbours` / `Chart.options` / `Chart.setProperties` / `Chart.expand` (6).

Nhận xét (2–4 câu): đặc điểm nào làm chunk-level retrieval khó?
- **Trùng lặp nội dung giữa hai SDK:** Corpus có tới **16 cặp trang gần trùng** giữa `timeline-js` và `timeline-react` (Jaccard đạt `0,978` ở `handling-time` và `0,967` ở `time-zones`), khiến các đoạn chunk tách rời rất dễ mất ngữ cảnh framework và truy xuất nhầm sang thư viện còn lại.
- **Chênh lệch độ dài trang quá lớn:** Độ dài dao động từ `105` ký tự (`examples-teammessages`) đến `41.246` ký tự (`graph-nexus-timeline-js-api`), làm việc chia chunk cố định dễ cắt ngang bảng tham số/ví dụ code hoặc khiến các trang API dài chiếm áp đảo kết quả tìm kiếm.
- **Mật độ lặp symbol cao:** Các hàm lõi như `Chart.load` (12 trang) hay `Chart.layout` (10 trang) xuất hiện dày đặc trên nhiều trang khác nhau, gây nhiễu điểm tương đồng từ khóa nếu chunk không mang theo ngữ cảnh phân cấp của trang chứa nó.

## 2. Chunking, BM25, flat RAG

Thống kê chunk: `fixed` = 499 chunks (trung vị 1.200 ký tự, max 1.200) · `heading` = 808 chunks (trung vị 386 ký tự, max 3.578). Tổng gold-page recall trong top-6 trên 23 câu có gold: `fixed` = 30/34 (88,2%), `heading` = 31/34 (91,2%).

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| `q01` (single_hop) | `graph-nexus-integrations-webgl` | 1/1 | 1/1 |
| `q06` (multi_hop) | `graph-nexus-features-self-links`, `graph-nexus-features-graph-centrality` | 2/2 | 2/2 |
| `q09` (cross_component) | `graph-nexus-basics-map-mode`, `graph-nexus-basics-combos` | 1/2 | 1/2 |
| `q10` (cross_component) | `graph-nexus-features-3d-view`, `graph-nexus-basics-map-mode` | 1/2 | 1/2 |
| `q11` (conflict) | `graph-nexus-features-pdf-export`, `graph-nexus-about-security`, `graph-nexus-integrations-third-party-libraries` | 2/3 | 3/3 |
| `q18` (multi_hop) | `graph-nexus-about-deprecation-process`, `graph-nexus-installing-upgrading` | 1/2 | 1/2 |

Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25?
- **Vai trò của `breadcrumb`:** Khi tách văn bản theo đề mục, mỗi chunk đều được gắn thêm chuỗi phân cấp ở đầu (ví dụ `Timeline React > Basics > Handling Time`), giúp bảo toàn thông tin về component và chủ đề cha ngay cả với các chunk con ngắn (`trung vị 386 ký tự`), qua đó tránh nhầm lẫn giữa các trang gần trùng và nâng recall ở câu `q11` từ `2/3` lên `3/3`.
- **Vai trò của tokenizer tách `camelCase` và `dotted.names`:** Tài liệu kỹ thuật chứa nhiều định danh ghép như `GraphNexus.webGLSupport()` hay `selfLinks`, trong khi người dùng thường đặt câu hỏi bằng từ ngữ tự nhiên (như *"check WebGL support"*). Việc lập chỉ mục đồng thời cả chuỗi gốc lẫn các từ tách rời (`graphnexus`, `webglsupport`, `web`, `gl`, `support`) giúp BM25 vừa khớp chính xác tên hàm API khi truy vấn nêu đích danh symbol, vừa khớp được từ khóa rời trong câu hỏi mô tả.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---:|---|---|
| `q01` (`single_hop`) | 1 | `answer(...)` | `sufficient=True` ngay sau lượt `search` ban đầu |
| `q07` (`aggregation`) | 2 | `open_page(graph-nexus-features-graph-centrality) -> answer(...)` | `sufficient=True` sau khi đọc đủ toàn trang |
| `q24` (`unanswerable`) | 2 | `search(...) -> search(...)` | Bị kẹt (không thêm chunk mới), `sufficient=False` |
| `q25` (`unanswerable`) | 4 | `search(...) -> search(...) -> open_page(graph-nexus) -> follow_links(graph-nexus)` | Hết `max_steps=4`, `sufficient=False` |

Agentic tốn thêm bao nhiêu lời gọi LLM / token so với flat?
- Số liệu đo: `flat` = **1,0 call/câu**, **1.051 in / 68 out** (**\$0,0001/câu**) · `agentic` = **2,2 calls/câu**, **2.101 in / 136 out** (**\$0,0003/câu**).
- Trung bình `agentic` tốn thêm **+1,2 lời gọi/câu** và gấp **~2× số token** (gấp 3× chi phí/câu), đổi lại cứu được câu tổng hợp dài như `q07` (từ 0,5 lên 1,0 nhờ gọi `open_page` đọc trọn trang) trong khi vẫn dừng ngay ở bước 1 cho các câu đơn như `q01`.

## 4. Compiled wiki

- Dòng `CONFLICT:` tìm được (trích nguyên văn từ `data/wiki/_lint.md`):
  - `CONFLICT: PDF export requires no external dependencies [graph-nexus-features-pdf-export] vs PDF export requires the PDFKit library [graph-nexus-integrations-third-party-libraries].`
  - `CONFLICT: SVG-to-PDFKit is an optional library for PDF export [graph-nexus-integrations-third-party-libraries] vs PDF chart export requires the PDFKit and SVG-to-PDFKit third-party plugins [graph-nexus-about-security].`
- Kết quả kiểm tra trên trang gốc (`data/raw/`): `graph-nexus-features-pdf-export.md` ghi `"None. The PDF writer is built into Nexus, so there is nothing extra to install..."`, còn `graph-nexus-about-security.md` ghi `"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins."` → **Mâu thuẫn có thật 100% trên tài liệu gốc**; nhờ gom sự kiện từ nhiều trang vào cùng mục *Conflicts and caveats*, `wiki` là hệ thống duy nhất đạt **1,0** ở `q11`.
- Chi phí index wiki (`out/index_costs.json`): **132 lời gọi**, **190.868 token vào / 45.954 token ra**, **746,4s**, **\$0,0375**.

## 5. Knowledge graph

Tổng: **642 nodes** (`Symbol`: 266, `Page`: 110, `Option`: 73, `Feature`: 45, `Method`: 39, `Library`: 26, `Value`: 20, `Event`: 17, `Component`: 17, `Section`: 11, `Object`: 11, `Mode`: 7) · **2.459 edges**.

| Loại quan hệ | Số lượng | Lớp |
|---|---:|---|
| `MENTIONS` | 434 | `deterministic` |
| `LINKS_TO` | 347 | `deterministic` |
| `MEMBER_OF` | 256 | `deterministic` |
| `IN_SECTION` | 110 | `deterministic` |
| `NEXT` | 95 | `deterministic` |
| `CONFIGURED_BY` | 108 | `llm` |
| `PART_OF` | 101 | `llm` |
| `REQUIRES` | 76 | `llm` |
| `DEFAULT_IS` | 35 | `llm` |
| `REPLACED_BY` | 10 | `llm` |
| `ALTERNATIVE_TO` | 9 | `llm` |
| `IGNORES` | 5 | `llm` |
| `INCOMPATIBLE_WITH` | 5 | `llm` |
| `MENTIONED_IN` | 484 | `derived` |
| `RELATED` | 384 | `derived` |

- Chi phí index graph (`out/index_costs.json`): **110 lời gọi**, **120.061 token vào / 27.451 token ra**, **376,5s**, **\$0,0230**.
- Tỉ lệ triple bị loại (trên 350 triple gốc, giữ 349): sai ontology **0,0%** (0/350), sai evidence **0,3%** (1/350).
- 3 triple hữu ích nhất:
  1. `3D view -[INCOMPATIBLE_WITH]-> map mode` `[graph-nexus-features-3d-view]`
  2. `Chart.serialize -[IGNORES]-> aggregate links` `[graph-nexus-features-aggregate-links]`
  3. `PDF Export -[REQUIRES]-> PDFKit` `[graph-nexus-integrations-third-party-libraries]`
- 1 triple sai lọt qua bộ lọc, và vì sao lọt: `WebGL -[DEFAULT_IS]-> WebGL` (`[graph-nexus-basics-architecture]`, trích dẫn `"- WebGL (default)"`) — cùng dạng `expand -[REPLACED_BY]-> Nexus Timeline 2.0` (`[graph-nexus-timeline-react-migration]`). Triple này lọt qua vì tên quan hệ hợp lệ theo `RELATIONS` và chuỗi `evidence` xuất hiện nguyên văn trên trang, nhưng `evidence_ok()` chỉ kiểm tra sự tồn tại của trích dẫn chứ không kiểm chứng tính đúng ngữ nghĩa giữa `head` và `tail` (đầu mút tự trỏ chính nó hoặc bị gán sai đối tượng thay thế).

## 6. GraphRAG

- `q11`: `flat` top-6 lấy đủ **3/3** trang gold (`graph-nexus-integrations-third-party-libraries`, `graph-nexus-about-security`, `graph-nexus-features-pdf-export`). GraphRAG (`HUB_DEGREE=40`) mở rộng được **132 nodes / 330 edges** (chạm 49 trang), nhưng top-6 trang giữ lại ở `textualize` (`graph-nexus`, `graph-nexus-features-pdf-export`, `graph-nexus-integrations-angular-reference`, `graph-nexus-features-chart-export`, `graph-nexus-about-security`, `graph-nexus-installing-upgrading`) chỉ giữ **2/3** trang gold (rơi mất `third-party-libraries`). Nguyên nhân là các trang tổng quan (`graph-nexus`, `angular-reference`, `upgrading`) có nhiều cạnh/fact trỏ tới hơn trong 40 fact đầu nên đẩy `third-party-libraries` ra khỏi top-6.
- Bỏ hub cut-off (`HUB_DEGREE = ∞`): subgraph phình gần gấp đôi từ **132 nodes / 330 edges** lên **242 nodes / 636 edges** do BFS đi xuyên qua các hub bậc cao (`obj:chart`, `page:site`, `ent:nexus`), kéo theo hàng loạt trang không liên quan; top-6 trang giữ lại không cải thiện được `third-party-libraries` mà còn tăng nhiễu trong danh sách facts.

## 7. Benchmark

Bảng chính từ `out/benchmark.md` (25 câu · generator & judge: `gemini-3.5-flash-lite`, fast: `gemini-3.1-flash-lite`, giá: 0,1 / 0,4 USD per 1M tokens):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| `closed_book` | 32% | 0% | 4.01 | 1.0 | 41 / 80 | 0.0000 | 0 |
| `flat` | 96% | 93% | 4.73 | 1.0 | 1051 / 68 | 0.0001 | 0 |
| `agentic` | 98% | 92% | 4.23 | 2.2 | 2101 / 136 | 0.0003 | 0 |
| `wiki` | 70% | 96% | 3.02 | 1.0 | 1898 / 47 | 0.0002 | 0 |
| `graph` | 74% | 65% | 3.94 | 1.0 | 2650 / 45 | 0.0003 | 0 |
| `hybrid` | 82% | 98% | 6.02 | 1.0 | 2898 / 53 | 0.0003 | 0 |

Accuracy theo loại câu (`out/benchmark.md`):

| type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---:|---:|---:|---:|---:|---:|
| `aggregation` (n=2) | 50% | 75% | 100% | 50% | 50% | 50% |
| `conflict` (n=1) | 0% | 50% | 50% | 100% | 50% | 50% |
| `cross_component` (n=3) | 17% | 100% | 100% | 67% | 67% | 67% |
| `multi_hop` (n=4) | 25% | 100% | 100% | 75% | 38% | 75% |
| `single_hop` (n=13) | 35% | 100% | 100% | 65% | 88% | 92% |
| `unanswerable` (n=2) | 50% | 100% | 100% | 100% | 100% | 100% |

Bootstrap 95% CI (1.000 lần lấy mẫu lại 25 câu):
- `agentic − flat`: `+2,0 pp`, 95% CI `[+0,0; +6,0] pp` (chứa 0 → chưa đủ bằng chứng thống kê khác biệt)
- `flat − hybrid`: `+14,0 pp`, 95% CI `[+4,0; +26,0] pp` (có ý nghĩa thống kê)
- `flat − graph`: `+22,0 pp`, 95% CI `[+8,0; +38,0] pp` (có ý nghĩa thống kê)
- `flat − wiki`: `+26,0 pp`, 95% CI `[+8,0; +46,0] pp` (có ý nghĩa thống kê)

1. **Hệ thống thắng ở từng loại câu, và vì sao:**
   - `agentic` dẫn đầu chung cuộc (**98%**) và thắng riêng nhóm `aggregation` (**100%** vs `flat` 75%), cụ thể ở `q07` khi `agentic` gọi `open_page(graph-nexus-features-graph-centrality)` để đọc trọn danh sách các độ đo trung tâm còn `flat` chỉ nhận mảnh chunk thiếu ý.
   - `flat` đạt **96%** — hòa `agentic` **100%** ở `single_hop`, `multi_hop`, `cross_component` và `unanswerable` vì tài liệu ngắn gọn, câu hỏi nhắc rõ thuật ngữ/API nên BM25 + `heading_chunks` đã đưa đúng đoạn cần thiết vào top-6.
   - `wiki` là hệ thống **duy nhất thắng `conflict` (`q11`: 100% vs 50% của mọi hệ khác)** vì quá trình biên dịch trước đã gom và ghi rõ dòng `CONFLICT:` giữa `pdf-export` và `third-party-libraries`/`about-security`.
2. **Recall có giải thích được accuracy không? Trường hợp recall cao mà vẫn sai:**
   - **Không hoàn toàn:** `wiki` đạt recall **96%** nhưng accuracy chỉ **70%**, còn `hybrid` có recall cao nhất (**98%**) nhưng accuracy chỉ **82%** (kém `flat` 96% tới 14 pp).
   - Nguyên nhân: với `wiki` (`q03`, `q21`, `q22`), bài wiki có trích `[slug]` nên được tính recall 1,0 nhưng quá trình tóm tắt làm mất chi tiết gốc (như `organic`/`force-directed` ở `q03`), khiến generator trả `"The documentation does not cover this."`. Với `hybrid` (`q07`, `q14`, `q17`), việc nhồi tới ~2.898 token facts đồ thị + passages dài làm loãng ngữ cảnh và khiến model nhẹ (`flash-lite`) bỏ sót hoặc từ chối sai dù trang đúng nằm trong ngữ cảnh.
3. **Điểm hoà vốn của wiki / graph:**
   - Công thức: số câu hòa vốn $N = \text{index\_cost} / (\text{cost}_{\text{flat}} - \text{cost}_{\text{sys}})$.
   - Tuy nhiên thực đo cho thấy `flat` chỉ tốn **1.051 in / 68 out** (**\$0,0001/câu**), trong khi `wiki` tốn **1.898 in / 47 out** (**\$0,0002/câu**, index **\$0,0375**) và `graph` tốn **2.650 in / 45 out** (**\$0,0003/câu**, index **\$0,0230**). Do chi phí mỗi câu hỏi của `wiki`/`graph` **đều cao hơn `flat`** ($\text{cost}_{\text{flat}} - \text{cost}_{\text{sys}} < 0$), cả hai **không bao giờ hòa vốn** về chi phí token trên cấu hình này.
4. **Kiểm tra tay 5 câu và thiên lệch của LLM-as-judge:**
   - Đối chiếu 5 mẫu (`flat q11` = 0,5 chọn một phía; `wiki q11` = 1,0 nêu đủ 2 phía mâu thuẫn; `hybrid q07` = 0,0 từ chối sai; `wiki q03` = 0,0 từ chối sai; `agentic q07` = 1,0 đủ 3 độ đo): **đồng ý với judge 5/5 (100%)**.
   - Thiên lệch tiềm ẩn khi judge cùng model (`gemini-3.5-flash-lite`) với generator: *self-preference bias* (ưu tiên văn phong/cách diễn đạt của chính mình, Panickssery et al. 2024) và *verbosity bias* (ưu tiên câu trả lời dài hơn, Zheng et al. 2023); ngoài ra `closed_book` đạt 32% một phần do model đoán đúng kiến thức phổ quát (như `q08`, `q12`, `q22`) chứ không biết SDK hư cấu.

**Giới hạn của kết quả:** Cỡ mẫu nhỏ (25 câu, nhóm `conflict` chỉ có $n=1$ nên khoảng tin cậy rộng — với 25 câu chênh lệch nhỏ như +2 pp giữa `agentic` và `flat` chưa có ý nghĩa thống kê); mỗi câu chạy 1 lần; judge cùng model với generator (`gemini-3.5-flash-lite` là model nhẹ nên nhạy với nhiễu ngữ cảnh dài của `graph`/`hybrid`); đơn giá `0,1 / 0,4` USD/1M token là mức tham chiếu để so tương đối (thực tế chạy bằng quota miễn phí AI Studio).

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **`flat` RAG (dùng `heading_chunks` + BM25 tách `camelCase`) làm mặc định, kết hợp nâng cấp có chọn lọc sang `agentic` cho câu phức tạp và chạy lint kiểu `wiki` định kỳ để bắt mâu thuẫn tài liệu** vì **số liệu cho thấy `flat` đạt 96% accuracy với chỉ 1 lần gọi (\$0,0001/câu, 0 chi phí index)**."*

Cụ thể, với corpus tài liệu kỹ thuật cỡ ~100–500 trang mà truy vấn thường nhắc tên tính năng/API, đầu tư dựng Knowledge Graph hay Compiled Wiki chỉ để trả lời hỏi-đáp không đáng tiền index (thua `flat` 14–26 pp với 95% CI có ý nghĩa thống kê và không bao giờ hòa vốn token). Thay vào đó, nên tối ưu chunking theo heading + tokenizer chuyên cho mã nguồn, chỉ bật vòng lặp `agentic` (`open_page`/`follow_links`) khi ngữ cảnh ban đầu chưa đủ để cứu các câu tổng hợp dài như `q07`, và tận dụng bước lint của `wiki` như một công cụ kiểm định chất lượng tài liệu giúp phát hiện mâu thuẫn thực sự (như lỗi PDFKit ở `q11`) để sửa ngay tại nguồn.

## Bonus — Global Summaries (Louvain Community Search, `kb/global_rag.py`)

Cài đặt thêm chế độ **Global Search** theo Microsoft GraphRAG (Edge et al., arXiv:2404.16130) trong `kb/global_rag.py` (không sửa `data/questions.json`):
- **Phân cụm cộng đồng:** chiếu đồ thị thành đồ thị vô hướng có trọng số (bỏ `IN_SECTION`, `NEXT`, `MEMBER_OF`; trọng số 3,0 cho cạnh `llm`), gom bằng `networkx.community.louvain_communities(..., seed=42)` → thu được **18 cộng đồng**, giữ **15 cộng đồng** có ≥ 4 node (`C06` gom đúng `graph-nexus-features-graph-centrality`, `C08` gom đúng `graph-nexus-integrations-webgl`).
- **Chi phí tóm tắt 15 cộng đồng:** **15 lời gọi**, **26.812 token vào / 6.931 token ra**, **31,0s**, **\$0,0055**.
- **Đánh giá trên nhóm `aggregation` (`q07`, `q21`) bằng cùng `benchmark.judge`:**

| Hệ thống | `q07` | `q21` | `aggregation` (n=2) | Recall | Calls / q | Cost / q (USD) |
|---|---:|---:|---:|---:|---:|---:|
| `graph` (local) | 0,0 | 1,0 | 50% | 50% | 1,0 | 0,0003 |
| `hybrid` (local) | 0,0 | 1,0 | 50% | 100% | 1,0 | 0,0003 |
| `flat` | 0,5 | 1,0 | 75% | 100% | 1,0 | 0,0001 |
| `agentic` | 1,0 | 1,0 | 100% | 100% | 2,2 | 0,0003 |
| **`global`** *(chỉ tóm tắt cộng đồng)* | **0,0** | **0,0** | **0%** | **100%** | 5,0 | 0,0012 |
| **`global_drift`** *(tóm tắt cộng đồng + drill-down chunk trong cộng đồng)* | **1,0** | **1,0** | **100%** | **100%** | 5,0 | 0,0010 |

- **Phân tích:** Louvain gom cụm rất chính xác (cả `global` và `global_drift` đều đạt recall **100%**), nhưng **`global` thuần túy bị 0%** vì nén 4–13 trang thành bản tóm tắt ≤ 220 từ làm rơi các mục liệt kê chi tiết (`Betweenness`/`EigenCentrality` ở `q07`, danh sách ngôn ngữ không hỗ trợ WebGL ở `q21`). Khi bổ sung bước **drill-down kiểu DRIFT Search** (`global_drift` — dùng cộng đồng Louvain để khoanh vùng trang rồi kéo top-6 chunk gốc trong cộng đồng đó), accuracy trên `aggregation` nhảy từ **0% lên 100%** (vượt `flat` 75% và local `graph`/`hybrid` 50%, ngang `agentic` 100%), nhưng đổi lại tốn **5 calls/câu (\$0,0010/câu — gấp 10× `flat`)**.