# Chẩn đoán quan sát: bắt chước đường quét luống (`experiments/bc_diag.py`)

DAgger (4 vòng × 800 bước × 64 env) từ `policies.lawnmower` vào mạng MLP 256×256 của PPO, rồi đánh giá tất định trên thế giới đánh giá cố định
(128 episode, **một hạt giống** nên sai số chọn mẫu khoảng ±8 điểm). Mục đích: tách "quan sát/biểu diễn" khỏi "tối ưu RL".

| quan sát đưa vào mạng | MSE vòng 0 → vòng 3 | thành công | độ phủ cuối |
|---|---|---|---|
| không có yaw (bản 0.2.0) | 0.0038 → **0.0198** | 12.5% | 21% |
| có (cos yaw, sin yaw) | 0.0038 → 0.0067 | 27.3% | 31% |
| *chuyên gia: quét luống* | – | 75.0% | 57% |

Đọc kết quả:
- Không có yaw, sai số bắt chước **tăng gần 5 lần** khi dữ liệu có thêm trạng thái do người học tự đi tới: mạng không suy ra được hành động đúng từ quan sát. Có yaw thì sai số tăng ít hơn nhiều. Phù hợp với giả thuyết "thiếu hướng mũi là một cổ chai".
- **Nhưng có yaw vẫn chỉ đạt 27% so với 75% của chuyên gia**: yaw cần nhưng chưa đủ. Chuyên gia còn dùng trạng thái kế hoạch ẩn (đang ở làn nào, đi chiều nào) không có trong quan sát, và bản đồ 400 số phẳng đưa vào MLP là cách biểu diễn kém. Chưa tách được hai nguyên nhân này với số liệu hiện có.
- Một hạt giống, 4 vòng DAgger: đây là chẩn đoán định hướng, không phải kết quả có sai số.
