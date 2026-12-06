# Giao việc render sang project khác

Project này (`C:\IsaacProjects\UAVxFP`) là **nguồn thế giới**. Project render chỉ đọc, không sửa.
Đọc từ vị trí gốc, **không copy**: `scene.usda` tham chiếu `../assets/usd/*.usd`, và các file đó
tham chiếu texture ở `../raw/polyhaven/<id>/textures/`. Dời hay copy riêng một file sẽ vỡ đường dẫn.

## Đầu ra có sẵn

| File | Nội dung |
|---|---|
| `outputs/scene.usda` | Thế giới hoàn chỉnh: địa hình, ~1776 cây (trụ+tán), ~7800 decor, 4 UAV có animation. Z-up, mét |
| `outputs/scene.npz` | Hình học thô (heightmap `H`, `tree_xy/r/h`) |
| `outputs/traj.npz` | Quỹ đạo: `pos, yaw, pitch, roll, hit_*`, `fps` (mỗi UAV một cột) |
| `assets/usd/*.usd` | Asset thực vật đã convert (có `customData height, zmin` trên `/Asset`) |

Tạo lại (không cần sửa code): `python scripts/demo.py <seed>` rồi
`python isaac/gltf_to_usd.py` nếu thêm asset mới trong `assets/raw/polyhaven/`.

## Quy ước

* Hệ toạ độ: Z-up, mét, gốc ở tâm địa hình. Thân UAV theo FLU (x tiến, y trái, z lên); góc ZYX nội tại (yaw, pitch, roll).
* `UAV_0..3` ở `/World/UAV_<i>`, animation theo time code = frame, `timeCodesPerSecond = fps` của traj (~25).
* Cây `/World/Forest` là trụ+cầu (khớp va chạm sim). `/World/Decor` chỉ để nhìn.
* Không đổi `uavsim/` vật lý từ project render. Cần quỹ đạo khác thì chạy lại `scripts/demo.py`
  (hoặc viết policy mới) ở project này.

## Dùng từ project render (USD)

```python
stage.GetRootLayer().subLayerPaths.append(r"C:/IsaacProjects/UAVxFP/outputs/scene.usda")   # hoặc AddReference
```

Camera, ánh sáng, độ phân giải, mã hoá video: định nghĩa ở project render (lớp override phía trên).
