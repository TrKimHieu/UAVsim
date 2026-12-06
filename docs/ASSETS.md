# Nguồn asset 3D cho môi trường rừng đồi núi

Tra cứu ngày 2026-12-02. Giấy phép có thể đổi và đặt theo từng file: **kiểm lại trang tải trước khi dùng/công bố**.
Mục "chưa xác nhận" là thứ tìm kiếm không kiểm được.

## 1. Cây, bụi, cỏ, đá (mô hình 3D)

| Nguồn | Giấy phép | Nội dung | Ghi chú |
|---|---|---|---|
| [Poly Haven](https://polyhaven.com) (có [API](https://api.polyhaven.com/api-docs/swagger.json)) | CC0 | Mô hình quét thật: Pine Tree 01, Fir Tree 01, Fir/Pine Sapling, Fern 02, Grass Medium 01, Shrub 01/03, Tree Stump, Dead Tree Trunk, Rock Moss Set, Boulder, Dry Branches | Chất lượng cao, poly nặng. Tải tự động được qua API. Danh sách đầy đủ ở polyhaven.com/models (chưa xác nhận hết) |
| [Quaternius Stylized Nature MegaKit](https://quaternius.com/packs/stylizednaturemegakit.html), [Textured Lowpoly Trees](https://quaternius.itch.io/textured-lowpoly-trees) | CC0 (bản free) | Cây, bụi, cỏ, đá low-poly; FBX/OBJ/glTF | Nhẹ, hợp instancing hàng nghìn cây. Phong cách stylized |
| [KayKit Forest Nature Pack](https://kaylousberg.itch.io/kaykit-forest) | CC0 | 200+ model: cây, bụi, đá, cỏ; FBX/glTF/OBJ | Stylized |
| [Kenney Nature Kit](https://kenney.nl/assets/nature-kit) | CC0 | ~330 asset | Định dạng glTF chưa xác nhận |
| [NVIDIA SimReady Vegetation sample](https://developer.nvidia.com/omniverse/simready-assets) | điều khoản NVIDIA (chưa đọc) | USD: cây, cây bụi, cỏ, mảnh vụn | Sẵn USD, hợp Isaac Sim. **Đọc license trước khi dùng** |
| Isaac Sim Content Browser | NVIDIA | Có người dùng báo thư viện có cây; docs 6.x chỉ liệt kê warehouse/office/hospital | Mở `Window > Browsers > Content` để xem thật |
| [Isaac Sim Third-Party USD Assets](https://docs.isaacsim.omniverse.nvidia.com/latest/assets/usd_assets_third_party.html) | tuỳ nguồn | Danh sách asset USD cộng đồng | Chưa thấy mục thực vật trong kết quả |

Cẩn thận: Sketchfab, Fab, CGTrader, Blendswap cho giấy phép theo từng model (nhiều cái CC-BY-NC hoặc CC-BY). OpenGameArt cũng theo từng upload.

## 2. Texture PBR (mặt đất, vỏ cây, lá rụng, đá)

* [ambientCG](https://ambientcg.com): CC0, chỉ texture/HDRI, không có model.
* [Poly Haven textures](https://polyhaven.com): CC0, có Forest Ground 04, Pine Bark, Rocks Ground 02, Rock Pitted Mossy.
* Quixel Megascans qua Fab: chính sách miễn phí hiện tại **chưa xác nhận**; các listing Forest Floor trên Fab thấy được là hàng trả phí.

## 3. Địa hình thật (heightmap/DEM)

* [Copernicus DEM GLO-30](https://registry.opendata.aws/copernicus-dem/): toàn cầu 30 m, miễn phí, S3 không cần tài khoản AWS (`copernicus-dem-30m`). **Bắt buộc ghi nguồn** khi công bố. Một số quốc gia bị loại. 30 m là thô; đồi núi vài trăm mét thì ổn, chi tiết nhỏ phải thêm fBm như `uavsim/world.py` đang làm.
* [OpenTopography](https://opentopography.org) phát lại GLO-30 theo điều khoản Copernicus.
* USGS 3DEP 1 m (Mỹ, độ phân giải cao): **chưa xác nhận** giấy phép/độ phủ trong lần tra này.

## 4. Sinh cây theo thủ tục (nếu cần biến thể vô hạn)

* [friggog/tree-gen](https://github.com/friggog/tree-gen) (GPL-3.0; model sinh ra dùng tự do, trừ bán lại làm asset).
* [Sapling Tree Gen](https://extensions.blender.org/add-ons/sapling-tree-gen/) (GPL, đi kèm Blender; có báo lỗi trên Blender 4.4/5.x).
* [Modular Tree](https://extensions.blender.org/add-ons/modular-tree/) (addon GPLv3, lõi MIT).

## Đề xuất cho dự án này

1. **Địa hình**: giữ fBm hiện có; thêm nạp DEM Copernicus 30 m làm lớp nền (cộng fBm chi tiết nhỏ) khi muốn địa hình thật.
2. **Cây/cỏ/đá**: Poly Haven (thật, CC0, tải bằng API) cho hero asset + Quaternius hoặc KayKit (low-poly CC0) cho instancing số lượng lớn. Cả hai đều CC0 nên không vướng ghi nguồn.
3. **Texture đất, vỏ cây**: ambientCG + Poly Haven.
4. Chuyển glTF -> USD bằng converter của Isaac Sim hoặc `usd-core`, rồi thay hình trụ/cầu trong `isaac/build_usd.py` bằng prototype thật trong `PointInstancer`. Va chạm 2D vẫn dùng thân trụ (bán kính từ `trunk_r`), nên asset chỉ là hình ảnh.
