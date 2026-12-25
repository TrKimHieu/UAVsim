# MULTI-UAV x WILDFIRE

Repo chỉ có **một mục đích**: sim UAV spawn ngẫu nhiên trong rừng/đồi núi và phải hạ cánh thành công xuống bãi đáp (`LandTask`, `uavsim/mission.py`), kèm PPO để huấn luyện trên Kaggle. Đọc `README.md` (đặc tả bài toán theo kiểu trang môi trường Gymnasium: phải sửa cùng lúc khi đổi `LandTask`) và `docs/KAGGLE.md`.
Mọi thứ khác (tìm bãi đáp, đội UAV, đuổi bắt, USD/Blender/Isaac, tài nguyên 3D, báo cáo cũ) đã chuyển ra `D:\IsaacProjects\UAVxFP_archive\` (ngoài repo, 2026-12-09), kèm bản nén `D:\IsaacProjects\UAVxFP_backup.zip` (trừ `assets/`, `outputs/`). Không đưa chúng quay lại repo nếu không được yêu cầu.

* Chạy: `python -m pytest tests -q` (Python 3.12 hệ thống: torch, scipy, pytest, gymnasium, pettingzoo). Huấn luyện: `python experiments/run.py --minutes 40 --envs 256 --device cuda`.
* API chuẩn nằm ở `uavsim/gym_api.py` (adapter mỏng trên `UAVEnv`). Mọi thay đổi env phải còn qua `check_env` và `parallel_api_test` (`tests/test_gym_api.py`).
* Mọi thay đổi dynamics phải kèm test với nghiệm giải tích trong `tests/test_physics.py`.
* Cảm biến và render không được đổi quỹ đạo (chúng dùng luồng ngẫu nhiên riêng); có test.
* Hai tác vụ: `LandTask` (`UAVLand-v0`, spawn gần, thấy bãi) và `SurveyLandTask` (`UAVSurveyLand-v0`, spawn xa ≥ 55 m, quét rồi hạ cánh; kế thừa `LandTask`, chưa huấn luyện PPO). Cấu hình dùng chung ở `LAND_*`/`SURVEY_*` trong `uavsim/mission.py`.
* Mức 3 `TeamSurveyLandTask` (`team_survey_land`, 3 UAV): huấn luyện bằng `experiments/train_team_survey.py` (DAgger rồi PPO), bộ nhớ và thầy ở `uavsim/guidance.py`. `Guidance` chỉ được đọc thông tin của chính UAV đó và đồng đội trong tầm (có test). Đổi `Guidance` làm checkpoint mức 3 hết hiệu lực. Đóng gói cho Colab: `python scripts/pack_colab.py`.
* Đổi `LandTask` (quan sát, thưởng, điều kiện thành công) làm checkpoint `models/land_stage100.pt` và số liệu trong README/`reports/task2_land` hết hiệu lực: phải huấn luyện lại và cập nhật các con số đó.
* Git local (`main`, remote `origin` = github.com/TrKimHieu/UAVsim; bản cũ đầy đủ ở nhánh `archive-full`). `outputs/` là sản phẩm sinh ra, xoá được, không vào git.
* Sửa file tiếng Việt bằng công cụ Edit/Write (UTF-8), không đọc-ghi lại bằng `Get-Content | Set-Content` của PowerShell 5.1 (làm hỏng dấu).
