# Thiết kế mức 3: đội UAV cùng tìm bãi đáp và hạ cánh

Ngày: 2026-12-24. Trạng thái: đã làm phần môi trường (0.6.0); phần huấn luyện thêm ở 0.7.0 (2026-12-25): bắt chước thầy viết tay (DAgger) rồi PPO. Khác cách A đã chốt ở dưới: mạng nhận thêm đề xuất của bộ hoạch định (`plan`), nên việc chia vùng một phần do luật viết tay, không hoàn toàn do học.

## Mục đích

Ba mức của repo:

1. `UAVLand-v0`: một UAV, thấy bãi từ đầu, hạ cánh.
2. `UAVSurveyLand-v0`: một UAV, spawn xa, quét tìm bãi rồi hạ cánh.
3. `UAVTeamSurveyLand-v0` (mới): nhiều UAV spawn ở các chỗ khác nhau, cùng quét, chia sẻ thông tin trong tầm giới hạn, tất cả hạ cánh.

Mức 3 dùng để nghiên cứu học tăng cường nhiều tác tử: mạng có tự học được cách chia vùng quét để không lặp hay không.

## Đã chốt với người dùng

- Liên lạc chỉ trong tầm giới hạn.
- Cách A: mạng tự học cả việc chia vùng lẫn hạ cánh, không viết luật phối hợp.

## Đề xuất của người viết (sửa nếu sai)

- 3 UAV, số cố định (kích thước quan sát phụ thuộc số UAV).
- Tầm liên lạc 60 m theo khoảng cách ngang.
- Thành công của đội: cả 3 hạ cánh mềm trong bãi (bán kính 2 m), không va chạm.
- Một mạng PPO dùng chung. Actor và critic chỉ nhìn quan sát riêng của từng UAV.
- Episode 180 s, spawn ở độ cao 25-30 m, mỗi UAV cách bãi tối thiểu 55 m (khi thế giới có chỗ như vậy).

## Các cách đã cân nhắc

| Cách | Nội dung | Đánh đổi |
|---|---|---|
| **A (đã chọn)** | Mạng tự học từ bản đồ chia sẻ | Đúng hướng nghiên cứu; khó huấn luyện nhất, có thể vẫn quét trùng |
| B | Luật chia ô chưa quét, mạng chỉ học lái | Ít trùng, dễ hơn; phối hợp không phải do học |
| C | Quét luống viết tay, model chỉ hạ cánh | Nhanh nhất; không có đóng góp học phối hợp |

Bản cũ (nhánh `archive-full`, môi trường cũ, chỉ cần tới bãi): trong tầm 60 m, cả đội tới được 22%, vùng quét trùng 36%; quét luống viết tay trùng 23%.

## Thiết kế

### Task

`TeamSurveyLandTask(SurveyLandTask)` trong `uavsim/mission.py`. Lấy phần bản đồ riêng, liên kết và gộp thông tin từ `FindPadTask` của `archive-full`. `LandTask` và `SurveyLandTask` không đổi hành vi, để checkpoint và số liệu cũ còn hiệu lực.

### Chia sẻ thông tin

Hai UAV cách nhau dưới 60 m thì nghe được nhau. Mỗi bước điều khiển thông tin đi thêm một chặng.

| Chia sẻ | Nội dung |
|---|---|
| Bản đồ đã quét | 400 ô (20x20), gộp bằng phép OR |
| Vị trí bãi | Chiếc chưa biết nhận từ chiếc đã biết |
| Đồng đội | Vị trí tương đối 3 chiều trong hệ thân máy, kèm cờ "đang nghe được" |

Không chia sẻ cảm biến thô hay tin nhắn tự học. UAV đã hạ cánh vẫn phát thông tin.

### Quan sát mỗi UAV

Quan sát của `SurveyLandTask` (`visited` là bản đồ riêng của UAV đó) cộng `others` (4 số cho mỗi đồng đội; bằng 0 khi ngoài tầm).

### Thưởng mỗi UAV

Toàn bộ thưởng hạ cánh của `LandTask`, thêm:

- Ô mới **đối với cả đội** (không phải đối với bản đồ riêng), tính cho chiếc nhìn thấy. Bản cũ thưởng cả ô mới đối với riêng mình, tức là trả tiền cho việc quét lại chỗ đồng đội đã quét.
- Thưởng phát hiện bãi lần đầu, một lần cho đội.
- Thưởng lớn cho cả đội khi chiếc cuối cùng hạ cánh.
- Phạt khi bay quá gần đồng đội.

Thưởng được dùng thông tin đặc quyền (bản đồ thật của đội), quan sát thì không.

### Hạ cánh chung một bãi

UAV đã hạ cánh đứng yên trên bãi (env hiện cho tác tử đã xong lơ lửng tại chỗ). Chiếc đến sau đâm vào nó thì tính là va chạm. Không xếp lịch: mạng tự học tránh.

### Nối vào repo

- `experiments/missions.py`: thêm `team_survey_land` với `n_uav=3`, một nhóm chính sách cho cả 3.
- `uavsim/gym_api.py`: môi trường PettingZoo song song cho task này.
- `uavsim/policies.py`: mốc viết tay (mỗi UAV quét một dải, rồi hạ cánh).
- `README.md`: đặc tả mức 3 theo kiểu trang môi trường.

### Huấn luyện

PPO sẵn có (`uavsim/rl/ppo.py`), có giáo trình tăng dần: bãi gần và nhìn thấy, rồi xa dần và phải tìm. Nếu không tiến được thì khởi động bằng cách bắt chước mốc viết tay rồi mới chạy PPO.

### Kiểm chứng

- Test: bản đồ chỉ gộp khi trong tầm; ô đã quét bởi đồng đội không được thưởng lại; thành công đội cần đủ 3 chiếc; `parallel_api_test` qua; test cũ còn qua.
- Đo trên thế giới đánh giá cố định: tỉ lệ cả đội hạ cánh, từng chiếc hạ cánh, va chạm, thời gian, độ phủ, vùng quét trùng.
- So với hai mốc: quét viết tay, và chính model đó khi tắt liên lạc. Model không hơn bản tắt liên lạc thì kết luận là chưa học được cách dùng thông tin.

## Không làm trong mức này

Tin nhắn tự học, số UAV thay đổi, mất gói và trễ truyền, critic tập trung, giám sát cháy rừng, video 3D.

## Rủi ro

- PPO trên `main` chưa từng được huấn luyện cho cả mức 2. Model mức 2 đạt 89% nằm ở nhánh `survey_land`, chưa merge, dùng mạng và cách huấn luyện khác. Mức 3 khó hơn nên có thể cần mượn phần đó.
- Chưa cam kết tỉ lệ thành công nào trước khi huấn luyện thử.
