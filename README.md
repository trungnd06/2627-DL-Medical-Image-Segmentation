# Medical Image Segmentation

Phân vùng polyp trong ảnh nội soi bằng học sâu. Dữ liệu gồm Kvasir-SEG và CVC-ClinicDB; kế hoạch thực hiện nằm trong `pipeline.md`.

Dự án dùng **một bộ split cố định tại `splits/`**: 700 ảnh Kvasir train, 150 validation, 150 test và 612 ảnh ClinicDB external. Các nhóm confirmed/unsure được giữ cùng tập theo quy trình rà ảnh. Không tự chia lại trước mỗi lượt train.

Đã có kết quả huấn luyện M1/M2/M3/A1 và ba thí nghiệm loss L1/L2/L3 trên cùng split hiện tại. Các điểm đang báo cáo là validation, seed 42. M3 đạt Dice 0.9017 và IoU 0.8440; bảng kiến trúc nằm trong notebook 06. Notebook 07 đối chiếu BCE+Dice, Dice, Focal và Tversky: M2 có Dice/IoU cao nhất, Focal có Precision cao nhất, Tversky có Recall cao nhất trong các lượt đã thử. SAM vẫn là phần dự kiến hoặc khung.

## 1. Cấu trúc dự án

```text
Medical-Image-Segmentation/
├── README.md                         # Cài đặt và cách chạy
├── pipeline.md                       # Yêu cầu, kế hoạch và thí nghiệm
├── requirements.txt                  # Chuẩn bị dữ liệu và notebook
├── requirements-training.txt         # Thêm thư viện huấn luyện
├── notebooks/                        # Gọi module, bảng và hình minh họa
│   ├── 01_download_data.ipynb        # Tải/xác minh nguồn và xem ảnh–mask
│   ├── 02_prepare_data.ipynb         # Thống kê, rà gần trùng và kiểm tra split
│   ├── 03_data_pipeline.ipynb        # Dataset, augmentation, batch và metric
│   ├── 04_train_unet.ipynb           # Train M1, learning curves và dự đoán
│   ├── 05_train_pretrained_unet.ipynb # Train M2/A1 và so sánh validation
│   ├── 06_train_segformer.ipynb      # Train M3, so sánh CNN/SegFormer và phân tích ảnh
│   └── 07_loss_ablation.ipynb        # Train L1/L2/L3, so sánh loss với M2
├── configs/                          # Một cấu hình cho mỗi thí nghiệm
│   ├── unet.yaml                    # M1: U-Net khởi tạo ngẫu nhiên
│   ├── pretrained_unet.yaml         # M2: encoder ResNet34 ImageNet
│   ├── pretrained_unet_random.yaml  # A1: cùng kiến trúc, encoder ngẫu nhiên
│   ├── loss_dice.yaml               # L1: U-Net–ResNet34 ImageNet + Dice
│   ├── loss_focal.yaml              # L2: cùng mô hình + Binary Focal
│   ├── loss_tversky.yaml            # L3: cùng mô hình + Tversky
│   ├── segformer.yaml               # M3: encoder MiT-B0 ImageNet, decoder nhị phân
│   └── sam.yaml                     # [khung] SAM và prompt
├── src/                              # Logic dùng chung
│   ├── datasets/
│   │   ├── download.py              # Nguồn dữ liệu, checksum và tải
│   │   ├── statistics.py            # Ghép cặp, diện tích và thống kê
│   │   ├── duplicates.py            # SHA-256, dHash/pHash và quyết định rà
│   │   ├── splitting.py             # Quy tắc chia theo nhóm và chống ghi đè
│   │   ├── audit.py                 # ID, checksum, độ bao phủ và nhóm bảo vệ
│   │   ├── preparation.py           # Điều phối chuẩn bị/kiểm tra dữ liệu
│   │   ├── reporting.py             # Bảng báo cáo dữ liệu
│   │   ├── dataset.py               # Dataset và DataLoader
│   │   ├── transforms.py            # Letterbox và augmentation đồng bộ
│   │   ├── preview.py               # Hình kiểm tra preprocessing
│   │   └── common.py                # Hằng số và tiện ích dữ liệu
│   ├── models/
│   │   ├── __init__.py              # Khởi tạo mô hình và nhận diện mã thí nghiệm
│   │   ├── unet.py                  # U-Net tự cài M1
│   │   ├── pretrained_unet.py       # U-Net–ResNet34 M2/A1
│   │   ├── segformer.py             # SegFormer-B0, nạp encoder theo revision/checksum
│   │   └── sam.py                   # [khung] SAM
│   ├── training.py                  # Lượt train, scheduler và checkpoint
│   ├── engine.py                    # Train/validation theo epoch
│   ├── losses.py                    # BCE+Dice, Dice, Focal, Tversky; bỏ padding
│   ├── metrics.py                   # Dice/IoU và khôi phục kích thước gốc
│   ├── visualization.py             # Kiến trúc, learning curves và overlay
│   ├── comparison.py                # Chọn run theo checksum và bảng so sánh
│   ├── model_analysis.py            # So sánh từng ảnh/nhóm kích thước và nạp checkpoint
│   ├── loss_comparison.py           # Đối chứng loss, bốn metric và overlay cùng ảnh
│   ├── notebook_support.py          # Hiển thị kết quả, hình và bảng dùng chung
│   ├── experiment_logging.py        # Xuất CSV đã lưu thành TensorBoard
│   └── utils.py                     # Cấu hình và seed
├── scripts/
│   ├── prepare_data.py              # Chuẩn bị/kiểm tra dữ liệu từ terminal
│   ├── preview_data.py              # Kiểm tra pipeline đầu vào
│   ├── train.py                     # Train M1/M2/M3/A1
│   ├── export_tensorboard.py        # Tạo log TensorBoard, không train lại
│   ├── evaluate.py                  # [khung] Đánh giá checkpoint
│   ├── evaluate_sam.py              # [khung] Đánh giá SAM
│   └── predict.py                   # [khung] Dự đoán ảnh mới
├── splits/                           # Đầu vào nhỏ cần theo dõi bằng Git
│   ├── kvasir_train.txt             # 700 ID train
│   ├── kvasir_val.txt               # 150 ID validation
│   ├── kvasir_test.txt              # 150 ID test
│   ├── clinicdb_external.txt        # 612 ID external
│   ├── duplicate_review.csv         # Quyết định rà ảnh hiện hành
│   ├── data_audit.json              # Hồ sơ kiểm tra gắn với checksum
│   └── review_history/              # Bằng chứng và snapshot quyết định rà
├── tests/                            # Kiểm thử code, không phải tập test
├── data/                             # Dữ liệu tải cục bộ, không đưa lên Git
│   ├── Kvasir-SEG/{images,masks}/
│   ├── CVC-ClinicDB/{images,masks}/
│   └── dataset_manifest.json        # Nguồn và checksum ảnh/mask
├── results/                          # Run, checkpoint, CSV và hình tự sinh
├── logs/                             # Kiểm tra, cache và sản phẩm cục bộ
├── checkpoints/                      # Thư mục dự phòng cho trọng số cục bộ
└── report/                           # Tài liệu báo cáo của nhóm
```

Dữ liệu, môi trường Python, log và trọng số lớn không được đưa lên Git. Notebook có thể giữ output minh họa. Tên nguồn, revision và checksum được quản lý trong module tải và manifest; không cần tạo thư mục ảnh processed vì transforms chạy khi Dataset đọc mẫu.

## 2. Cài môi trường

Khuyến nghị Python **3.10 hoặc 3.12**. Tạo và kích hoạt môi trường riêng cho dự án:

```powershell
conda create -n medical-seg python=3.12 -y
conda activate medical-seg
```

### Vì sao có hai file requirements?

| File | Dùng khi nào? |
| --- | --- |
| `requirements.txt` | Chỉ tải/chuẩn bị dữ liệu, chạy notebook 01–02; không cần PyTorch |
| `requirements-training.txt` | Chạy notebook 03–07; tự bao gồm file trên và thêm PyTorch, SMP, Transformers, TensorBoard |

**Không cần cài lần lượt cả hai.** Để chạy toàn bộ dự án hiện tại, chọn bản PyTorch phù hợp rồi cài `requirements-training.txt`.

Máy có NVIDIA và driver tương thích CUDA 12.6:

```powershell
python -m pip install torch==2.9.1+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-training.txt
```

Máy không có GPU NVIDIA có thể dùng CPU để chạy notebook và kiểm tra dữ liệu:

```powershell
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-training.txt
```

Chọn **một** bản CPU hoặc CUDA phù hợp với phần cứng và driver. Xem [các bản cài PyTorch chính thức](https://pytorch.org/get-started/previous-versions/#v291). Các transforms hiện tại chưa cần torchvision.

Nếu chỉ chạy notebook 01–02: `python -m pip install -r requirements.txt` là đủ.

M3 dùng `transformers==5.0.0`, `tokenizers==0.22.2` và `huggingface_hub==1.3.0`. Khi bổ sung M3 vào môi trường đang dùng, cài lại `requirements-training.txt` rồi restart kernel; không cần tạo lại môi trường hoặc chạy lại M1/M2/A1.

## 3. Chạy bằng notebook

Mở repo, chọn kernel đã cài thư viện rồi chạy theo thứ tự:

| Notebook | Công việc |
| --- | --- |
| 01 | Tải/xác minh nguồn; ảnh và mask gốc được giữ nguyên |
| 02 | Kiểm tra cặp ảnh–mask, gần trùng, checksum và các danh sách đã chốt |
| 03 | Kiểm tra DataLoader, letterbox, augmentation và metric |
| 04 | Huấn luyện U-Net M1 hoặc đọc kết quả đã lưu |
| 05 | Huấn luyện M2/A1 và đối chiếu với M1 trên cùng split |
| 06 | Huấn luyện SegFormer-B0 M3 và so sánh M1/M2/M3 trên validation |
| 07 | Huấn luyện Dice L1, Focal L2, Tversky L3 và so sánh với M2 |

Notebook 01 có thể truy cập Internet để xác minh nguồn ngay cả khi dữ liệu đã có. Notebook 02–03 chỉ dùng dữ liệu cục bộ; 02 kiểm tra và giữ nguyên các danh sách trong `splits/`. Clone repo phải lấy đủ bốn file TXT và các quyết định rà; không tạo lại danh sách chỉ từ seed.

Các cell train độc lập, mặc định `RUN_M1 = False`, `RUN_M2 = False`, `RUN_A1 = False`, `RUN_M3 = False`. Muốn train mô hình nào, bật cờ của cell đó thành `True` rồi chạy riêng; đưa về `False` khi hoàn tất để xem lại. Mỗi lần gọi train tạo một thư mục mới. Chạy riêng các cell kết quả để đọc CSV/PNG sau khi restart kernel, không cần train hoặc nạp checkpoint.

Cell kết quả chỉ chọn lượt full đã hoàn tất có checksum của cả bốn danh sách split khớp hiện tại. Có thể đặt `M1_RUN_DIR`, `M2_RUN_DIR`, `A1_RUN_DIR` thành đường dẫn tương đối để chọn run cụ thể. Đổi vị trí thư mục split không yêu cầu train lại nếu các ID/checksum được giữ nguyên. Metadata/checkpoint đã lưu được giữ nguyên thông tin nguồn gốc của lượt chạy.

Trong notebook 05, M2 và A1 có cell train, bảng kết quả, learning curves và overlay riêng. Phần đối chứng vẽ chung validation loss/Dice/IoU/learning rate A1–M2 và kiểm tra cấu hình cùng hash khởi tạo decoder/head. Bảng chung M1–M2–A1 nằm tại `results/tables/M1_M2_A1_validation.md`. Mô hình chưa có kết quả tương thích sẽ được ghi là thiếu.

Trong notebook 06, kiểm tra cấu hình rồi bật `RUN_M3` để chạy full. Smoke là kiểm tra tùy chọn qua CLI; lượt M3 hiện tại đã hoàn tất và nhóm bỏ qua smoke. Bảng chung `results/tables/M1_M2_M3_validation.md`, biểu đồ gộp và phân tích nhóm kích thước chỉ dùng các lượt hoàn tất trên cùng split. Có thể chọn run bằng `M3_RUN_DIR` và `RUN_DIRS`. Bật `PLOT_COMPARISON_PREDICTIONS` để nạp lần lượt ba checkpoint và tạo overlay trên cùng ảnh; thao tác này không tải pretrained weights hoặc train lại.

Notebook 07 dùng cùng môi trường, không cần thư viện mới. Kiểm tra cấu hình rồi bật riêng `RUN_L1`, `RUN_L2`, `RUN_L3` khi muốn train từng lượt full; mặc định đều `False`. Mỗi lượt bắt đầu lại từ ImageNet và decoder/head theo cùng seed, không tiếp tục checkpoint M2. Kết quả lưu riêng `results/L1/`, `results/L2/`, `results/L3/`. Dùng `L1_RUN_DIR`/`L2_RUN_DIR`/`L3_RUN_DIR` để đọc từng lượt; `RUN_DIRS` chọn các lượt cho bảng chung. Module kiểm tra cả cấu hình ngoài loss và hash khởi tạo encoder/decoder/head trước khi so sánh. Bật `PLOT_LOSS_PREDICTIONS` để tạo overlay bốn cấu hình trên cùng ảnh. Bảng/CSV/JSON lưu dưới `results/tables/M2_L1_L2_L3_*`, hình dưới `results/figures/M2_L1_L2_L3_*`; biểu đồ chung so Dice/IoU/Precision/Recall, không so độ lớn loss khác loại.

Sau khi restart kernel notebook 07, chạy cell môi trường để thiết lập thư mục gốc trước các cell đọc kết quả; có thể bỏ qua toàn bộ cell train. Ba lượt L1/L2/L3 đã hoàn tất ở seed 42 và có output cùng nhận xét trong notebook.

## 4. Chạy bằng terminal

Đứng tại gốc repo, kích hoạt môi trường phù hợp. Đây là lựa chọn thay cho các notebook tương ứng.

```powershell
# Chưa có dữ liệu: tải, xác minh và chuẩn bị
python -m scripts.prepare_data --project-root . --download

# Đã có dữ liệu: kiểm tra lại, giữ split và tái tạo bảng thống kê
python -m scripts.prepare_data --project-root .

# Dataset, transforms và metric
python -m scripts.preview_data --project-root .

# Train các mô hình độc lập
python -m scripts.train --config configs/unet.yaml --mode full --quiet
python -m scripts.train --config configs/pretrained_unet.yaml --mode full --quiet
python -m scripts.train --config configs/pretrained_unet_random.yaml --mode full --quiet
python -m scripts.train --config configs/segformer.yaml --mode full --quiet

# Ba lượt đối chứng loss, độc lập với M2
python -m scripts.train --config configs/loss_dice.yaml --mode full --quiet
python -m scripts.train --config configs/loss_focal.yaml --mode full --quiet
python -m scripts.train --config configs/loss_tversky.yaml --mode full --quiet
```

Chỉ chạy một trong hai lệnh prepare theo tình trạng dữ liệu. Kiểm tra một epoch với 8 mẫu bằng `--mode smoke --samples 8 --epochs 1`; đây không phải kết quả baseline. Kiểm tra khả năng học khớp vài ảnh bằng `--mode overfit --samples 8 --epochs 200`. Các lệnh train chỉ chạy khi được gọi, import module không tự train hoặc tải trọng số.

Có thể thêm `--device cuda`, `--device cpu`, `--batch-size 4` hoặc `--epochs 20`; thay đổi điều kiện so sánh cần được ghi rõ. Hiện chưa có CLI resume; checkpoint được lưu để truy vết và đánh giá sau này.

## 5. Dữ liệu, huấn luyện và đánh giá

Ảnh RGB và mask được ghép theo tên; mask nhị phân hóa tại pixel >127. Letterbox giữ tỷ lệ trong khung 256 × 256, padding ở giữa, dư một pixel ở phải/dưới. Image dùng bilinear, mask dùng nearest-neighbor. `geometry` hỗ trợ bỏ padding và khôi phục logits về kích thước gốc; `valid_mask` loại padding khỏi loss và metric đầu vào.

Augmentation chỉ cho train: lật ngang/dọc với xác suất 0.5 và xoay ngẫu nhiên bội 90°. Ảnh–mask biến đổi đồng bộ; chưa thêm brightness/contrast. Chuẩn hóa dùng mean/std ImageNet, không tính từ validation hoặc external. Mốc diện tích polyp nhỏ/vừa/lớn lấy từ các phân vị của train.

Cấu hình chung: batch size 8, Adam LR 1e-4, BCE + soft Dice trọng số 1:1, tối đa 200 epoch. ReduceLROnPlateau theo validation Dice với factor 0.5, patience 5, min LR 1e-6. Early stopping sau 20 epoch không vượt validation Dice tốt nhất. `best.pt` chọn theo Dice; báo cáo cả Dice và IoU tại cùng checkpoint. Train metric ở vùng hợp lệ đầu vào, validation ở độ phân giải gốc sau khi bỏ padding và áp ngưỡng 0.5.

M2 dùng ResNet34 ImageNet1K V1 rồi fine-tune toàn bộ mạng. A1 cùng kiến trúc nhưng encoder random; decoder/head ban đầu được đối chiếu bằng hash. Lần tạo M2 đầu tiên có thể tải trọng số torchvision vào cache. ImageNet1K V1 là tên bộ trọng số pretrained.

M3 dùng [MiT-B0 ImageNet của NVIDIA](https://huggingface.co/nvidia/mit-b0/tree/80983a413c30d36a39c20203974ae7807835e2b4), revision `80983a413c30d36a39c20203974ae7807835e2b4`; SHA-256 của `pytorch_model.bin` là `4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc`. Lần khởi tạo pretrained đầu tiên tải config và weights vào Hugging Face cache. Chỉ nạp encoder; decode head 256 kênh được khởi tạo mới, xuất một kênh logits và fine-tune cùng encoder. Không dùng checkpoint segmentation ADE20K hoặc image processor riêng. Đặt `model.local_files_only: true` nếu muốn chỉ dùng cache đã tải.

| Tệp trong mỗi run | Nội dung |
| --- | --- |
| `best.pt`, `last.pt` | Mô hình, optimizer, scheduler, scaler và trạng thái ngẫu nhiên |
| `history.csv` | Loss, Dice, IoU, learning rate và thời gian theo epoch |
| `best_val_metrics.csv` | Metric từng ảnh tại checkpoint được chọn |
| `learning_curves.png` | Loss/Dice/IoU train–validation và learning rate |
| `predictions_before.png`, `predictions_best.png` | Minh họa trước train và tại checkpoint được chọn |
| `config.yaml`, `metadata.json` | Cấu hình, thiết bị, phiên bản thư viện và checksum |
| `architecture.png` hoặc `architecture.txt` | Sơ đồ M1/M3 hoặc biểu diễn chính xác kiến trúc thư viện |

Sàng lọc SHA-256, RGB64, dHash/pHash chỉ hỗ trợ kiểm tra ảnh. Quyết định confirmed/unsure được bảo vệ theo nhóm; các cặp ClinicDB-only chưa rà hết vẫn được công bố vì toàn bộ nằm ở external. Kiểm tra mức ảnh không chứng minh độc lập theo bệnh nhân. Test và ClinicDB không dùng chọn checkpoint, loss, ngưỡng hoặc siêu tham số. Một lượt seed chưa đủ để ước lượng độ ổn định qua nhiều lần chạy.

## 6. Kiểm thử và làm việc nhóm

```powershell
python -m unittest discover -s tests -v
```

Mọi thành viên dùng đường dẫn tương đối, cùng requirements, danh sách split và quyết định rà được theo dõi bằng Git. Không phụ thuộc tên môi trường hoặc ổ đĩa của tác giả. Import module không thực hiện tải, train hoặc ghi kết quả. Khi chia sẻ kết quả đầy đủ, cung cấp thư mục run qua nơi lưu trữ phù hợp; không đưa trọng số lớn vào Git.

## 7. Log và sản phẩm cần nộp

Theo PDF đề bài, log huấn luyện cần được chia sẻ với giảng viên bằng TensorBoard hoặc W&B. Có thể xuất các lượt đã hoàn tất từ CSV, không cần train lại:

```powershell
python -m pip install -r requirements-training.txt
python -m scripts.export_tensorboard --project-root .
python -m tensorboard.main --logdir logs/tensorboard
```

Event lưu dưới `logs/tensorboard/<model>/<run_id>/`. Đây là phát lại số liệu từ `history.csv`, timestamp phản ánh lúc xuất; không phải bằng chứng đã log trực tuyến trước đó. Xuất lại cùng đầu vào được bỏ qua; khi nguồn thay đổi, cần chọn thư mục xuất mới bằng `--output-dir`. Chia sẻ thư mục event hoặc quyền truy cập phù hợp cho giảng viên; chỉ mở viewer local chưa đáp ứng yêu cầu chia sẻ.

Phần kỹ thuật bước 1–7 đã có kết quả validation M1/M2/M3/A1/L1/L2/L3 trên cùng split, seed 42. Cả bảy lượt đã có event TensorBoard cục bộ; việc chia sẻ log với giảng viên vẫn cần xác nhận. Nhóm xác nhận chưa nộp proposal/milestone; các mục này không được coi là hoàn tất chỉ vì notebook đã chạy. Cần hoàn thiện các mốc theo template ACL và yêu cầu của giảng viên. SAM, lặp seed theo ngân sách, test/external, báo cáo cuối, slide và công bố công cụ hỗ trợ thuộc công việc tiếp theo.
