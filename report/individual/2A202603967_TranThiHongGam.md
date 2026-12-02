# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Trần Thị Hồng Gấm
- MSSV: 2A202603967
- Repo cá nhân: [Honggam1109/MemorySystems4Agent](https://github.com/Honggam1109/K5-L3B-Track3-Day18-TranThiHongGam-2A202603967-MemorySystems4Agent)
- Các lệnh dưới đây chạy trên bản làm việc dựa trên commit `fab9df1fdb1654067011e421e7fe56078792d5dc`. Các chỉnh sửa của bài lab chưa được commit nên chưa có mã commit riêng để gắn với log.
- Môi trường chạy thực tế: Windows 11 (build 26200), Python 3.12.10, pytest 8.4.2 có sẵn. Benchmark tạo bảng Markdown bằng thư viện chuẩn và các agent chạy offline. Lệnh cài dependency theo đề là `python -m pip install -r lab/config/requirements.txt`. Lượt kiểm chứng này dùng Python hiện có và không chạy lại bước cài đặt.

```powershell
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q
python lab/tools/test_lab.py lab/tests/student -q
python lab/tools/test_lab.py lab/tests/student/test_bonus.py -q -rA
python lab/tools/test_lab.py -q
python lab/src/benchmark.py
python lab/src/benchmark.py
```

## Thiết kế CP1–CP3

- **Short-term.** Baseline giữ lịch sử theo cặp user và thread trên RAM. Khi người dùng hỏi lại, agent trích fact từ các message của user trong thread đó. Một thread mới bắt đầu với lịch sử rỗng. Advanced cũng giữ recent messages theo cặp user và thread. Các hàm counter của scaffold nhận thread ID nên tổng hợp theo tên thread khi nhiều user trùng ID thread. [BaselineAgent](../../lab/src/agent_baseline.py) · [AdvancedAgent](../../lab/src/agent_advanced.py)
- **Hồ sơ bền vững.** `UserProfileStore.path_for` dùng SHA-256 của ID UTF-8 làm tên thư mục và kiểm tra đường dẫn đã resolve nằm trong root. Hai ID chỉ khác chữ hoa/thường nhận đường dẫn khác nhau trên Windows. `User.md` dùng UTF-8 và mỗi dòng fact có nhãn theo trường. `edit_text` chỉ thay lần xuất hiện đầu. `AdvancedAgent._offline_response` đọc lại file trên mỗi lượt, nhờ đó instance mới truy xuất được fact từ cùng `state_dir`. [UserProfileStore](../../lab/src/memory_store.py)
- **Đính chính và nhiễu.** `extract_profile_updates` tách câu, loại câu hỏi và nhận diện mẫu lời khẳng định. Bộ quy tắc bỏ qua một số mẫu câu đùa, địa điểm đi họp và mệnh đề giả định. Câu đính chính có giá trị thay thế cập nhật cùng trường. Khi trả lời, giá trị trong hồ sơ được ưu tiên sau khi kết hợp summary và recent, vì một thread khác có thể đã cập nhật fact mà lịch sử hiện tại còn giữ bản cũ. [Trích xuất fact](../../lab/src/memory_store.py) · [Luồng Advanced](../../lab/src/agent_advanced.py)
- **Compact.** `estimate_tokens` trả `(len(text.strip()) + 3) // 4`. `CompactMemoryManager.append` tính cả summary và message khi so ngưỡng. Khi còn message cũ để nén, manager giữ nguyên các message gần nhất, hợp nhất fact từ summary trước với fact mới và giữ tối đa sáu trích đoạn ngắn cho nội dung không có fact có cấu trúc. Counter tăng theo thread vừa nén. Advanced giữ ít nhất một message recent để lượt user hiện tại còn nguyên trong prompt ngay cả khi cấu hình yêu cầu giữ ít hơn. [Estimator và manager](../../lab/src/memory_store.py)

## Hai bảng benchmark CP4

**Standard**

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 2463 | 11317 | 0.000 | 0.000 | 0 | 0 |
| Advanced | 2588 | 19076 | 1.000 | 5.000 | 377 | 0 |

**Long-Context Stress**

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 2548 | 21307 | 0.000 | 0.000 | 0 | 0 |
| Advanced | 2591 | 8767 | 1.000 | 5.000 | 454 | 9 |

Hai lần chạy trên state tạm sạch cho output giống nhau từng byte. Standard gồm 10 conversation, 101 lượt training và 14 câu recall. Stress gồm 1 conversation, 16 lượt training và 3 câu recall. Mỗi agent trong mỗi suite có thư mục tạm riêng. Sau mỗi conversation, từng câu recall được hỏi trong một thread riêng. Hồ sơ của cùng user được giữ qua các conversation trong suite. [Log benchmark](../../lab/results/benchmark.txt) · [Runner](../../lab/src/benchmark.py)

- **Token.** Agent tokens only cộng user và assistant một lần cho mỗi lượt. Prompt tokens processed cộng context ở từng lượt, gồm lịch sử Baseline hoặc hồ sơ, summary và recent của Advanced. User hiện tại đã được tính trong lịch sử hoặc recent. Cả hai phép đo tính cả training lẫn recall và dùng chung estimator.
- **Recall và quality.** `recall_points` chuẩn hóa NFC rồi `casefold()`, chấm đủ chuỗi kỳ vọng là 1, khớp một phần là 0,5 và không khớp hoặc expected rỗng là 0. `heuristic_quality` lấy `5 × số chuỗi khớp / số chuỗi kỳ vọng` mỗi câu, expected rỗng nhận 0. Hai cột lấy trung bình trên các câu recall. Điểm quality đo độ phủ chuỗi kỳ vọng, nên có thể đạt tối đa dù câu trả lời chứa thêm fact sai.
- **Dung lượng và compact.** Memory growth là tổng byte các hồ sơ sau suite trừ tổng byte trước suite, tính mỗi user một lần. Compactions là tổng lần nén của tất cả thread training và recall.

## Phân tích và test CP5

Ở Standard, Advanced xử lý thêm 7.759 token prompt ước lượng, khoảng 68,6%, so với Baseline. Các thread ngắn không kích hoạt compact. Chi phí hồ sơ lặp lại ở nhiều lượt đổi lấy recall qua thread mới. Ở Stress, 9 lần compact giúp Advanced giảm 12.540 token prompt ước lượng, khoảng 58,9%. Token hội thoại của Advanced vẫn cao hơn 43 vì các câu trả lời recall dài hơn. Estimator dựa trên độ dài ký tự nên kết quả không quy đổi trực tiếp sang tokenizer hay hóa đơn của nhà cung cấp. Benchmark dùng decay tắt và ngưỡng tin cậy mặc định 0,7.

Hồ sơ tăng 377 byte ở Standard và 454 byte ở Stress. Ghi đè theo trường giới hạn tăng trưởng từ các đính chính lặp lại, nhưng một fact được trích sai có thể tồn tại qua nhiều thread và instance. Summary giữ các fact có cấu trúc và trích đoạn giới hạn, vì thế có thể mất chi tiết nằm giữa một message dài. Quy tắc tiếng Việt chỉ bao phủ một số cách diễn đạt. Câu phủ định không kèm giá trị mới và lời nói mỉa mai là những trường hợp chưa được kiểm chứng đầy đủ.

Bốn test cá nhân dùng `tmp_path` và kiểm tra các hành vi sau.

1. Đọc, ghi, sửa một lần và mở lại hồ sơ. Hai ID `Reader` và `reader` dùng file riêng.
2. Nén nhiều lần, giữ fact từ summary cũ, giữ nguyên bốn message gần nhất và tách một thread mới.
3. Nhớ trong thread, đọc lại qua instance Advanced mới và tách user dù trùng ID thread. Ca ngoài dataset đính chính từ Pleiku sang Sa Đéc và kiểm tra câu trả lời không còn Pleiku.
4. So prompt load trên cùng các lượt hội thoại dài. Advanced nén và xử lý ít token prompt hơn trong khi số token hội thoại bằng nhau.

Một test CP3 ban đầu thất bại khi hỏi tên và “nơi mình đang sống”. Hồ sơ đã có cả hai fact, nhưng bộ nhận diện câu hỏi chỉ chọn trường tên. Sau khi bổ sung nhận diện “đang sống”, cả 6 test CP3 đều pass. Lượt kiểm tra cuối có 27 test autograder, 8 test trong thư mục student gồm 4 test cá nhân cốt lõi và 4 test bonus, và 55 test toàn suite pass. Checker xác nhận 39/39 file khóa khớp. [Test cá nhân](../../lab/tests/student/test_agents.py) · [Log core](../../lab/results/pytest-core.txt) · [Log cá nhân](../../lab/results/pytest-student.txt)

## Bonus và tự đánh giá

**B1. Ngưỡng tin cậy.** Fact từ lời khẳng định có điểm 1,0. Câu có dấu hiệu bất định như “có lẽ” hoặc “hình như” có điểm 0,35. Chỉ fact đạt `PROFILE_CONFIDENCE_THRESHOLD` được ghi vào hồ sơ. Trong cùng một lời nhắn, “Tôi sống ở Pleiku. Có lẽ tôi đang sống ở Cao Bằng”, ngưỡng 0,7 giữ Pleiku còn ngưỡng 0,3 cho phép Cao Bằng thay thế. Cả hai cấu hình chấp nhận một đính chính khẳng định rõ ràng sau đó. Heuristic dựa trên cách diễn đạt nên có thể bỏ sót đính chính đúng khi người dùng nói dè dặt. [Code và ca đối chứng](../../lab/tests/student/test_bonus.py) · [Log bonus](../../lab/results/pytest-bonus.txt)

**B2. Memory decay.** Đặt `LAB_MEMORY_DECAY_TURNS` thành số lượt tối đa một fact có thể vắng lời xác nhận. Mặc định 0 tắt decay. Mỗi user có bộ đếm riêng, lưu cùng mốc xác nhận của từng trường trong comment Markdown của `User.md`. Một fact hết hạn khi số lượt kể từ lần xác nhận cuối lớn hơn ngưỡng. Nhắc lại một lời khẳng định đạt ngưỡng sẽ làm mới mốc. Khi bật decay, truy xuất fact cá nhân offline dựa trên hồ sơ hiện hành để recent và summary cũ không làm sống lại fact đã hết hạn.

Trong test đối chứng, với ngưỡng 2, tên hết hạn ở lượt 4 dù đổi instance. Nơi ở được xác nhận ở lượt 3 vẫn truy xuất được, và các lượt của user khác không làm fact già thêm. Khi tắt decay, cả hai fact còn lại. Decay có thể xóa một fact vẫn đúng nếu người dùng ít nhắc lại. [Ca đối chứng](../../lab/tests/student/test_bonus.py) · [Log bonus](../../lab/results/pytest-bonus.txt)

**B3. Live mode.** Cả hai agent dùng `build_chat_model(config.model)` khi `config.live_mode` bật và không ép offline. Baseline gửi lịch sử đúng thread. Advanced gửi hồ sơ, summary và recent. Test so đường live giả lập với offline, kiểm tra provider nhận đúng model config và nội dung prompt. Test lỗi provider xác nhận agent chỉ ghi hồ sơ và cập nhật counter sau khi gọi thành công. Môi trường chạy chưa có cấu hình provider hoặc Ollama đang phản hồi nên chưa có kết quả từ model thật, số token do provider báo hoặc đối chứng chất lượng offline/live. [Test](../../lab/tests/student/test_bonus.py) · [Log bonus](../../lab/results/pytest-bonus.txt)

Để kiểm chứng với provider thật, cài `lab/config/requirements-live.txt` trong môi trường riêng, đặt `LLM_PROVIDER`, `LLM_MODEL` và thông tin truy cập tương ứng qua biến môi trường, rồi đặt `LAB_FORCE_OFFLINE=0`.

Mỗi lượt live gọi provider một lần. Prompt dài có thể làm tăng độ trễ và phí tính theo token. Hồ sơ và lịch sử được gửi đến provider cấu hình, vì vậy phép thử chỉ dùng dữ liệu giả lập. Ước lượng prompt trong test khác số token tính phí của provider.

| Tiêu chí | Tự đánh giá | Bằng chứng hoặc phần còn thiếu |
| --- | ---: | --- |
| C1 | 5/5 | Estimator chung và test CP1 |
| C2 | 10/10 | CRUD, thay một lần, bảo vệ đường dẫn và tách user |
| C3 | 13/15 | Nén giảm prompt ở Stress. Ca phần lịch sử cũ chỉ có message assistant vẫn cho summary rỗng |
| C4 | 10/10 | Recall trong thread, quên ở thread mới và counter |
| C5 | 15/15 | Instance mới đọc hồ sơ. Prompt có profile, summary và recent |
| C6 | 8/10 | Test chuẩn đạt. Câu “Tôi đang ở Hà Nội để họp hai ngày” vẫn có thể bị lưu thành nơi ở |
| C7 | 10/10 | Đủ sáu chỉ số và công thức recall, quality |
| C8 | 10/10 | Test giao thức và hai lần benchmark khớp nhau |
| C9 | 5/5 | Bốn test cá nhân có assertion |
| C10 | 8/10 | Có báo cáo và log. Chưa có commit của bản bài làm để gắn với log |
| **Core** | **94/100** | Tự đánh giá theo bằng chứng hiện có |

Bonus tự đánh giá **6/10**. B1 đạt 3/3, B2 đạt 3/3 và B3 tạm tính 0/4 vì chưa chạy với model thật. Tên repo từ xa còn dùng `L3B` trong khi mẫu yêu cầu `L34`. Bản bài làm chưa được commit, push hoặc nộp LMS. [Rubric](../../docs/RUBRIC.md) · [Checklist nộp bài](../../docs/SUBMISSION.md)

## AI, tài liệu tham khảo và khó khăn

Codex hỗ trợ đọc yêu cầu, triển khai code, viết test, chạy kiểm chứng và soạn báo cáo từ output thực tế. Nguồn tham khảo là hợp đồng, hướng dẫn, rubric và các helper trong repo. Các quyết định khó nhất là phân biệt lời khẳng định với câu hỏi hoặc thông tin tạm thời, và giữ fact quan trọng qua nhiều lần nén. Bằng chứng kiểm chứng gồm test theo checkpoint, test toàn bộ, checksum và hai lần benchmark trên state tạm sạch. [Hợp đồng](../../docs/contracts.md) · [Hướng dẫn thực hành](../../docs/student_guide.md)

