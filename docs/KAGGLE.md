# Chạy và huấn luyện trên Kaggle

Hướng dẫn từng bước để huấn luyện UAV hạ cánh xuống bãi đáp bằng PPO trên GPU của Kaggle, đọc kết quả và chạy nhiều hạt giống.
Bài toán (action, observation, thưởng, điều kiện kết thúc) được mô tả ở [README](../README.md). Cách nhanh nhất là mở sẵn notebook [`notebooks/kaggle_land.ipynb`](../notebooks/kaggle_land.ipynb) (mục 2).

## 1. Chuẩn bị

| Việc | Ghi chú |
|---|---|
| Tài khoản Kaggle đã xác minh số điện thoại | Bắt buộc để bật **GPU** và **Internet** |
| Mã nguồn trên GitHub | `https://github.com/TrKimHieu/UAVsim.git` (cách A) hoặc một Dataset riêng tư (cách B, mục 6) |

Giới hạn của Kaggle cần biết trước: tối đa **2 phiên GPU cùng lúc** mỗi tài khoản, có hạn mức GPU theo tuần, và hàng đợi GPU đôi khi chờ hơn 1 giờ. Hãy kiểm tra hạn mức trong trang tài khoản trước khi lên kế hoạch chạy nhiều hạt giống.

## 2. Huấn luyện một lần (≈ 45 phút)

1. Vào **Create → New Notebook**.
2. Mở **Settings** (thanh bên phải): *Accelerator* = **GPU T4 x1** (loại đã dùng để đo), *Internet* = **On**.
3. Dán và chạy lần lượt ba ô:

```python
!git clone --depth 1 https://github.com/TrKimHieu/UAVsim.git
%cd UAVsim
!pip install -q -e ".[gym,viz]"        # torch đã có sẵn trên Kaggle, không bị cài lại
```

```python
# ≈ 40 phút huấn luyện + vài phút đánh giá, dựng GIF, viết báo cáo
!python experiments/run.py --minutes 40 --envs 256 --device cuda --seed 0 --out /kaggle/working/exp/land_s0
```

```python
from IPython.display import Image, Markdown, display
display(Image("/kaggle/working/exp/land_s0/curves.png"))
display(Markdown(open("/kaggle/working/exp/land_s0/report.md", encoding="utf-8").read()))
```

Trong lúc chạy, mỗi 10 lần cập nhật in một dòng: `it … steps … sps … succ … coll … trunc …` (`succ` là tỉ lệ thành công trong lúc huấn luyện, có nhiễu hành động). Đường cong đi lên sau vài triệu bước là bình thường; đừng dừng sớm.

Tham số `run.py` thường chỉnh:

| Cờ | Mặc định | Ý nghĩa |
|---|---|---|
| `--minutes` | 30 | Ngân sách huấn luyện theo thời gian (đừng đặt lớn hơn thời lượng phiên) |
| `--iters` | không | Huấn luyện theo số lần cập nhật thay cho `--minutes` |
| `--envs` | 128 (GPU) / 32 (CPU) | Số môi trường song song; 256 là giá trị đã dùng trên T4 |
| `--seed` | 0 | Hạt giống huấn luyện |
| `--eval-envs`, `--eval-batches` | 64, 2 | Đánh giá = `eval-envs × eval-batches` episode (mặc định 128) |
| `--out` | `outputs/exp/land` | Thư mục kết quả; trên Kaggle hãy đặt dưới `/kaggle/working/` |
| `--device` | `cuda` nếu có | `cpu` để thử luồng chạy |

### Tác vụ nâng cao: bay xa, khảo sát rồi hạ cánh

Cùng các ô trên, đổi lệnh huấn luyện (tác vụ dài hơn: episode 180 s, nên cho nhiều thời gian hơn):

```python
!python experiments/run.py --task survey_land --minutes 120 --envs 256 --device cuda --seed 0 --out /kaggle/working/exp/survey_s0
```

Chưa có số liệu huấn luyện cho tác vụ này (chưa chạy trên Kaggle): đối chiếu với mốc viết tay `scripted_survey_lander` trong `report.md`. Không dùng `models/land_stage100.pt` cho nó (số chiều quan sát khác).

### Mức 3: đội 3 UAV

```python
!python experiments/run.py --task team_survey_land --minutes 180 --envs 128 --device cuda --seed 0 --out /kaggle/working/exp/team_s0
```

Chưa có chính sách huấn luyện và chưa đo tốc độ trên T4. Đặc tả môi trường và cách nối thuật toán riêng: README, mục "Mức 3".

## 3. Lấy kết quả

Mọi thứ nằm trong `--out`:

| File | Nội dung |
|---|---|
| `report.md` | Báo cáo tự sinh: thiết lập, đường cong, bảng đánh giá, bốn GIF, hạn chế |
| `curves.png`, `train_log.csv` | Đường cong và nhật ký huấn luyện |
| `eval.json` | Thành công, va chạm, hết giờ của chính sách đã huấn luyện, `random` và `scripted_lander` |
| `checkpoints/stage_{000,025,050,100}.pt` | Trọng số ở các mốc 0%, 25%, 50%, 100%; **`stage_100.pt` là kết quả cuối** |
| `gifs/` | Một episode ở mỗi mốc |

Kaggle chỉ giữ `/kaggle/working/` sau khi **Save Version → Save & Run All (Commit)**, rồi tải ở tab **Output** của phiên bản đó. Nếu chỉ chạy tương tác rồi đóng, kết quả mất.

Xem một episode thành công của checkpoint của bạn:

```python
!python experiments/showcase.py --ckpt /kaggle/working/exp/land_s0/checkpoints/stage_100.pt --out /kaggle/working/showcase --n 2
```

(`showcase.py` chạy từng hạt giống tới khi chính sách thành công rồi vẽ lại, nên GIF **được chọn vì thành công**, không đại diện cho tỉ lệ.)

## 4. Nhiều hạt giống (để có sai số)

Một lần huấn luyện chỉ là một mẫu. Chạy lại với `--seed 1`, `--seed 2` ở các phiên khác (hoặc lần lượt trong cùng phiên nếu còn thời gian), đặt `--out` khác nhau (`land_s1`, `land_s2`), rồi so `eval.json` của từng lần. Thế giới đánh giá **cố định** (`EVAL_WORLD_SEED`) và giống nhau giữa các hạt giống, nên các con số so sánh được với nhau.

## 5. Ngân sách tham khảo (đã đo trên T4, 256 env)

| | Giá trị |
|---|---|
| Thu mẫu | ≈ 4,7 triệu agent-bước trong 40 phút |
| Cả quy trình (huấn luyện + đánh giá + GIF) | ≈ 45 phút |
| Kết quả đã đạt (1 hạt giống, 128 episode đánh giá) | thành công **89,1%**, va chạm 7,0% (script viết tay 77,3%, ngẫu nhiên 0%) |

Một hạt giống: chênh dưới ~7 điểm phần trăm giữa hai lần chạy là nhiễu, không phải khác biệt thật.

## 6. Cách B: mã nguồn qua Dataset (không cần Internet)

Dùng khi muốn tắt Internet hoặc chạy đúng một bản mã cố định.

1. Nén các thư mục `uavsim/`, `experiments/`, `pyproject.toml` rồi **Create → New Dataset** (đặt riêng tư), ví dụ tên `uavsim-src`.
2. Trong notebook: **Add Input** → chọn dataset đó.
3. Ô đầu thay bằng:

```python
import sys; sys.path[:0] = ["/kaggle/input/uavsim-src", "/kaggle/input/uavsim-src/experiments"]
!pip install -q -e /kaggle/input/uavsim-src      # nếu Kaggle báo thư mục chỉ đọc: cp -r sang /kaggle/working trước
```

Ô huấn luyện giữ nguyên, chỉ đổi `experiments/run.py` thành `/kaggle/input/uavsim-src/experiments/run.py`.

## 7. Chạy thử trên máy (CPU, vài phút)

```powershell
pip install -e ".[gym,viz,dev]"
python -m pytest tests -q
python experiments/run.py --minutes 5 --envs 32 --device cpu --out outputs/try
```

CPU chậm hơn GPU nhiều: đủ để kiểm tra luồng chạy, **không đủ** để huấn luyện ổn định (cần cỡ 30–40 phút trên GPU).

## 8. Xử lý sự cố

| Triệu chứng | Cách xử lý |
|---|---|
| `Kaggle không cho bật GPU / Internet` | Xác minh số điện thoại ở phần Settings của tài khoản |
| `git clone` lỗi mạng | *Internet* chưa bật; hoặc dùng cách B |
| `RuntimeError: no flat clearing found...` | Thế giới sinh ra quá dốc/dày: đổi `--seed` |
| Hết giờ phiên giữa chừng | Giảm `--minutes`; checkpoint các mốc 25%, 50% đã lưu trong `checkpoints/` nhưng chỉ tải được nếu phiên đã **commit** |
| Chạy xong nhưng không thấy file | Chưa Save Version (mục 3) hoặc `--out` không nằm dưới `/kaggle/working/` |
| `UnicodeEncodeError` khi in tiếng Việt | Đặt `PYTHONIOENCODING=utf-8` trước lệnh `python` |

## Mức 3 trên Colab T4: 3 UAV (`team_survey_land`)

1. Trên máy: `python scripts/pack_colab.py`. Lệnh này tạo ở thư mục gốc `team_survey_src.zip` (mã nguồn sạch) và `team_survey_colab.ipynb` (notebook đã nhúng sẵn mã nguồn).
2. Mở <https://colab.research.google.com/>, **Upload notebook**, chọn `team_survey_colab.ipynb` (T4 đã đặt sẵn), rồi **Runtime → Run all**. Nếu dùng thẳng `notebooks/colab_team_survey.ipynb` thì ô 1 sẽ hỏi file `team_survey_src.zip`.
3. Khoảng 3-4 giờ: DAgger 45 phút, PPO 90 phút, còn lại là chấm điểm. Ô 4 hiện báo cáo và tải `team_survey_ket_qua.zip`.

Bị ngắt mà phiên còn sống: chạy lại ô 3, script học tiếp từ checkpoint gần nhất. Phiên đã bị xoá thì mất hết `/content`.
