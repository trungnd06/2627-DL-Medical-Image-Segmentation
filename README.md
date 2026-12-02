# Medical Image Segmentation

Phân vùng polyp trong ảnh nội soi bằng học sâu. Dữ liệu gồm Kvasir-SEG và CVC-ClinicDB; kế hoạch thực hiện nằm trong `pipeline.md`.

Dự án dùng **một bộ split cố định tại `splits/`**: 700 ảnh Kvasir train, 150 validation, 150 test và 612 ảnh ClinicDB external. Các nhóm confirmed/unsure được giữ cùng tập theo quy trình rà ảnh. Không tự chia lại trước mỗi lượt train.

Notebook 04–08 trình bày kết quả validation của M1/M2/M3/A1, các loss L1/L2/L3 và SAM. Notebook 09 đã hoàn tất đánh giá cuối trên 150 ảnh Kvasir test và 612 ảnh ClinicDB: M1/M2/M3 dùng seed 42/43/44, A1/L1/L2/L3 dùng seed 42. M3 đạt Dice trung bình **0.8923 ± 0.0041** trên test và **0.8432 ± 0.0052** trên ClinicDB. SAM được trình bày riêng do dùng oracle prompt từ nhãn thật; S2 đạt Dice **0.8475 / 0.8968** trên test/ClinicDB. Các bảng đối chứng dùng cùng danh sách seed, không chọn seed tốt nhất.

## 1. Cấu trúc dự án

```text
Medical-Image-Segmentation/
├── .gitattributes                    # Quy tắc xuống dòng để giữ checksum khi checkout
├── README.md                         # Cài đặt và cách chạy
├── pipeline.md                       # Yêu cầu, kế hoạch và thí nghiệm
├── requirements.txt                  # Chuẩn bị dữ liệu và notebook
├── requirements-training.txt         # Thêm thư viện huấn luyện
├── requirements-sam.txt              # Thêm SAM gốc, SciPy và OpenCV
├── notebooks/                        # Gọi module, bảng và hình minh họa
│   ├── 01_download_data.ipynb        # Tải/xác minh nguồn và xem ảnh–mask
│   ├── 02_prepare_data.ipynb         # Thống kê, rà gần trùng và kiểm tra split
│   ├── 03_data_pipeline.ipynb        # Dataset, augmentation, batch và metric
│   ├── 04_train_unet.ipynb           # Train M1, learning curves và dự đoán
│   ├── 05_train_pretrained_unet.ipynb # Train M2/A1 và so sánh validation
│   ├── 06_train_segformer.ipynb      # Train M3, so sánh CNN/SegFormer và phân tích ảnh
│   ├── 07_loss_ablation.ipynb        # Train L1/L2/L3, so sánh loss với M2
│   ├── 08_sam_zero_shot.ipynb        # SAM đóng băng, điểm/box oracle và phân tích
│   └── 09_final_evaluation.ipynb     # Khóa cấu hình, lặp seed, test/ClinicDB và phân tích
├── configs/                          # Một cấu hình cho mỗi thí nghiệm
│   ├── unet.yaml                    # M1: U-Net khởi tạo ngẫu nhiên
│   ├── pretrained_unet.yaml         # M2: encoder ResNet34 ImageNet
│   ├── pretrained_unet_random.yaml  # A1: cùng kiến trúc, encoder ngẫu nhiên
│   ├── loss_dice.yaml               # L1: U-Net–ResNet34 ImageNet + Dice
│   ├── loss_focal.yaml              # L2: cùng mô hình + Binary Focal
│   ├── loss_tversky.yaml            # L3: cùng mô hình + Tversky
│   ├── segformer.yaml               # M3: encoder MiT-B0 ImageNet, decoder nhị phân
│   ├── sam.yaml                     # SAM ViT-B, nguồn/checksum và protocol S1/S2
│   ├── final_evaluation.yaml        # Kế hoạch model/seed và thiết lập đánh giá cuối
│   └── evaluation_lock.json         # Tạo ở bước 9: cấu hình/nguồn/checkpoint đã khóa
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
│   │   └── sam.py                   # Nạp/đóng băng SAM, preprocessing chính thức
│   ├── training.py                  # Lượt train, scheduler và checkpoint
│   ├── engine.py                    # Train/validation theo epoch
│   ├── losses.py                    # BCE+Dice, Dice, Focal, Tversky; bỏ padding
│   ├── metrics.py                   # Dice/IoU và khôi phục kích thước gốc
│   ├── visualization.py             # Kiến trúc, learning curves và overlay
│   ├── comparison.py                # Chọn run theo checksum và bảng so sánh
│   ├── model_analysis.py            # So sánh từng ảnh/nhóm kích thước và nạp checkpoint
│   ├── loss_comparison.py           # Đối chứng loss, bốn metric và overlay cùng ảnh
│   ├── sam_prompts.py               # Điểm EDT, box sát nhãn và chọn ứng viên
│   ├── sam_evaluation.py            # Suy luận S1/S2, checksum, CSV và mask gốc
│   ├── sam_reporting.py             # Bảng SAM riêng, phân tích theo ảnh và overlay
│   ├── evaluation_protocol.py       # Khóa protocol, chọn run và train seed còn thiếu
│   ├── final_evaluation.py          # Suy luận test/external, lưu mask và dùng lại kết quả
│   ├── final_reporting.py           # Bảng nhiều seed, nhóm kích thước và hình phân tích
│   ├── inference.py                 # Ảnh mới → mask/overlay gốc, không cần nhãn
│   ├── notebook_support.py          # Hiển thị kết quả, hình và bảng dùng chung
│   ├── experiment_logging.py        # Xuất CSV đã lưu thành TensorBoard
│   └── utils.py                     # Cấu hình và seed
├── scripts/
│   ├── prepare_data.py              # Chuẩn bị/kiểm tra dữ liệu từ terminal
│   ├── preview_data.py              # Kiểm tra pipeline đầu vào
│   ├── train.py                     # Train M1/M2/M3/A1
│   ├── export_tensorboard.py        # Tạo log TensorBoard, không train lại
│   ├── package_artifacts.py         # Đóng gói và kiểm tra bộ kết quả chia sẻ
│   ├── build_report_assets.py       # Tạo bảng/hình báo cáo từ kết quả đã khóa
│   ├── build_report.py              # Biên dịch PDF ACL, kiểm tra giới hạn 8 trang
│   ├── evaluate.py                  # Bước 9: lock, lặp seed, đánh giá và tái tạo báo cáo
│   ├── evaluate_sam.py              # Đánh giá SAM hoặc đọc run đã lưu từ terminal
│   └── predict.py                   # Demo ảnh mới bằng checkpoint đã train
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
├── checkpoints/                      # Trọng số SAM tải sẵn; trọng số train nằm trong run
└── report/                           # Báo cáo nhóm 12, học phần AIT3001 4
    ├── main.tex                     # Nội dung báo cáo tiếng Việt theo ACL
    ├── references.bib               # Tài liệu tham khảo BibTeX
    ├── acl.sty, acl_natbib.bst       # Style và trích dẫn ACL chính thức
    ├── template-source.json         # Revision và checksum template gốc
    ├── template-README.md           # Hướng dẫn gốc từ kho ACL
    ├── assets/                      # Bảng/hình nhỏ dùng để biên dịch độc lập
    └── Nhom12_DeTai02.pdf            # Bản PDF báo cáo cuối
```

Dữ liệu, môi trường Python, log và trọng số lớn không được đưa lên Git. Notebook có thể giữ output minh họa. Tên nguồn, revision và checksum được quản lý trong module tải và manifest; không cần tạo thư mục ảnh processed vì transforms chạy khi Dataset đọc mẫu.

## 2. Cài môi trường

Khuyến nghị Python **3.10 hoặc 3.12**. Tạo và kích hoạt môi trường riêng cho dự án:

```powershell
conda create -n medical-seg python=3.12 -y
conda activate medical-seg
```

### Các nhóm thư viện

| File | Dùng khi nào? |
| --- | --- |
| `requirements.txt` | Chỉ tải/chuẩn bị dữ liệu, chạy notebook 01–02; không cần PyTorch |
| `requirements-training.txt` | Chạy notebook 03–07; tự bao gồm file trên và thêm PyTorch, SMP, Transformers, TensorBoard |
| `requirements-sam.txt` | Chạy notebook 08–09; bao gồm môi trường train và thêm SDK SAM chính thức, SciPy, OpenCV |

Không cần cài lần lượt từng file. Chọn bản PyTorch phù hợp rồi cài `requirements-training.txt` cho các mô hình train, hoặc `requirements-sam.txt` nếu làm cả bước SAM.

Pillow được cố định ở **12.0.0**, khớp phiên bản tạo hash ảnh và hồ sơ `splits/data_audit.json`. Cả môi trường dữ liệu, train và SAM đều kế thừa phiên bản này từ `requirements.txt`. Nếu đã có môi trường, cài lại file requirements tương ứng rồi restart kernel; không cần train lại hoặc tạo lại split. Kiểm tra phiên bản bằng `python -c "from PIL import __version__; print(__version__)"`. Không tự cập nhật Pillow khi đang tái tạo thí nghiệm đã khóa.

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

SAM dùng mã nguồn gốc từ [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything), khóa tại commit `dca509fe793f601edb92606367a655c15ac00fdf`. Máy cần có Git trong PATH để pip cài dependency này:

```powershell
python -m pip install -r requirements-sam.txt
```

Sau khi cài, restart kernel notebook 08. Không cần chạy lại notebook 04–07. Checkpoint SAM được tải riêng khi gọi lệnh tải hoặc cell tải trọng số.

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
| 08 | Suy luận SAM ViT-B với oracle điểm/box, bảng riêng và hình dự đoán |
| 09 | Đánh giá cuối test/ClinicDB, nhiều seed, nhóm kích thước và phân tích lỗi |

Notebook 01 có thể truy cập Internet để xác minh nguồn ngay cả khi dữ liệu đã có. Notebook 02–03 chỉ dùng dữ liệu cục bộ; 02 kiểm tra và giữ nguyên các danh sách trong `splits/`. Clone repo phải lấy đủ bốn file TXT và các quyết định rà; không tạo lại danh sách chỉ từ seed.

Các cell train độc lập, mặc định `RUN_M1 = False`, `RUN_M2 = False`, `RUN_A1 = False`, `RUN_M3 = False`. Muốn train mô hình nào, bật cờ của cell đó thành `True` rồi chạy riêng; đưa về `False` khi hoàn tất để xem lại. Mỗi lần gọi train tạo một thư mục mới. Chạy riêng các cell kết quả để đọc CSV/PNG sau khi restart kernel, không cần train hoặc nạp checkpoint.

Cell kết quả chỉ chọn lượt full đã hoàn tất có checksum của cả bốn danh sách split khớp hiện tại. Có thể đặt `M1_RUN_DIR`, `M2_RUN_DIR`, `A1_RUN_DIR` thành đường dẫn tương đối để chọn run cụ thể. Đổi vị trí thư mục split không yêu cầu train lại nếu các ID/checksum được giữ nguyên. Metadata/checkpoint đã lưu được giữ nguyên thông tin nguồn gốc của lượt chạy.

Trong notebook 05, M2 và A1 có cell train, bảng kết quả, learning curves và overlay riêng. Phần đối chứng vẽ chung validation loss/Dice/IoU/learning rate A1–M2 và kiểm tra cấu hình cùng hash khởi tạo decoder/head. Bảng chung M1–M2–A1 nằm tại `results/tables/M1_M2_A1_validation.md`. Mô hình chưa có kết quả tương thích sẽ được ghi là thiếu.

Trong notebook 06, kiểm tra cấu hình rồi bật `RUN_M3` để chạy full. Smoke là kiểm tra tùy chọn qua CLI; lượt M3 hiện tại đã hoàn tất và nhóm bỏ qua smoke. Bảng chung `results/tables/M1_M2_M3_validation.md`, biểu đồ gộp và phân tích nhóm kích thước chỉ dùng các lượt hoàn tất trên cùng split. Có thể chọn run bằng `M3_RUN_DIR` và `RUN_DIRS`. Bật `PLOT_COMPARISON_PREDICTIONS` để nạp lần lượt ba checkpoint và tạo overlay trên cùng ảnh; thao tác này không tải pretrained weights hoặc train lại.

Notebook 07 dùng cùng môi trường, không cần thư viện mới. Kiểm tra cấu hình rồi bật riêng `RUN_L1`, `RUN_L2`, `RUN_L3` khi muốn train từng lượt full; mặc định đều `False`. Mỗi lượt bắt đầu lại từ ImageNet và decoder/head theo cùng seed, không tiếp tục checkpoint M2. Kết quả lưu riêng `results/L1/`, `results/L2/`, `results/L3/`. Dùng `L1_RUN_DIR`/`L2_RUN_DIR`/`L3_RUN_DIR` để đọc từng lượt; `RUN_DIRS` chọn các lượt cho bảng chung. Module kiểm tra cả cấu hình ngoài loss và hash khởi tạo encoder/decoder/head trước khi so sánh. Bật `PLOT_LOSS_PREDICTIONS` để tạo overlay bốn cấu hình trên cùng ảnh. Bảng/CSV/JSON lưu dưới `results/tables/M2_L1_L2_L3_*`, hình dưới `results/figures/M2_L1_L2_L3_*`; biểu đồ chung so Dice/IoU/Precision/Recall, không so độ lớn loss khác loại.

Sau khi restart kernel notebook 07, chạy cell môi trường để thiết lập thư mục gốc trước các cell đọc kết quả; có thể bỏ qua toàn bộ cell train. Ba lượt L1/L2/L3 đã hoàn tất ở seed 42 và có output cùng nhận xét trong notebook.

Notebook 08 kiểm tra nguồn dữ liệu và prompt, tải/xác minh checkpoint khi được gọi, rồi chạy S1/S2 trên **150 ảnh validation**. Cài thư viện, tải trọng số và suy luận có cell riêng, mặc định tắt các thao tác này. `RUN_SAM` chạy đồng thời hai chiến lược trên cùng ảnh, mỗi ảnh chỉ tính embedding một lần. `SAM_RUN_DIR` chọn lượt đã lưu; cell kết quả chỉ cần CSV và mask dự đoán, không nạp SAM. Run diagnostic hoặc chưa hoàn tất không được dùng cho bảng chính.

Notebook giữ output của lượt `20261201T042846Z_eef5a8`, gồm bảng, biểu đồ và phân tích các ca tốt/xấu. Thành viên clone repo có thể xem output đã lưu; muốn tạo lại bảng/hình cần chạy SAM để có run cục bộ hoặc nhận thư mục run đầy đủ. Không cần chạy lại suy luận chỉ để cập nhật cách trình bày nhận xét.

Notebook 09 dùng cùng môi trường SAM. Trước khi đánh giá, cell khóa cấu hình tạo/xác minh `configs/evaluation_lock.json`: lưu cấu hình, hash bốn split, nguồn dữ liệu, quy tắc prompt, ngưỡng diện tích lấy từ train và checksum checkpoint đã chọn. Đưa lock này lên Git cùng code; không ghi đè sau khi xem test. Thành viên khác cần tải các thư mục run được ghi trong lock, gồm checkpoint và CSV/metadata, hoặc nhận toàn bộ kết quả cuối để tái tạo bảng/hình. Trọng số lớn vẫn chia sẻ ngoài Git.

Kế hoạch bước 9 theo ngân sách nhóm: M1/M2/M3 dùng seed 42/43/44; A1/L1/L2/L3 giữ seed 42. Có **13 cặp model/seed**, gồm 7 lượt cũ và **6 lượt train mới**. Các cell train độc lập cho M1/M2/M3 chỉ chạy seed còn thiếu. Cell đánh giá có thể chạy với các checkpoint hiện có, sau đó bổ sung khi seed mới hoàn tất; lượt suy luận đã hoàn tất được dùng lại. Train, suy luận mô hình và SAM mặc định tắt; chỉ các cell hiển thị đọc lại kết quả. Bảng đối chứng dùng seed chung, không so trung bình ba seed M2 với một seed A1/loss trong cùng bảng.

Hiện đã đủ 13/13 lượt đánh giá và SAM ở cả hai tập. Notebook 09 giữ log train/suy luận, bảng tổng hợp, nhận xét định lượng và hình phân tích. Chỉ cần chạy các cell đọc kết quả để tạo lại bảng/hình; không bật các cell train hoặc suy luận khi chỉ muốn xem lại. L1 nhỉnh hơn M2 rất ít về Dice test nhưng thấp hơn về IoU; các thứ hạng validation ở notebook 07 không được dùng thay cho kết quả cuối.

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

# Bước 8: tải/xác minh trọng số SAM gốc, không train
python -m scripts.evaluate_sam --download-only

# Đánh giá cả S1 và S2 trên toàn bộ validation
python -m scripts.evaluate_sam --splits val --device auto

# Tạo lại bảng/hình từ run đã lưu, không nạp checkpoint
python -m scripts.evaluate_sam --report-only "results/SAM/<run_id>" --splits val
```

Chỉ chạy một trong hai lệnh prepare theo tình trạng dữ liệu. Kiểm tra một epoch với 8 mẫu bằng `--mode smoke --samples 8 --epochs 1`; đây không phải kết quả baseline. Kiểm tra khả năng học khớp vài ảnh bằng `--mode overfit --samples 8 --epochs 200`. Các lệnh train chỉ chạy khi được gọi, import module không tự train hoặc tải trọng số.

Có thể thêm `--device cuda`, `--device cpu`, `--batch-size 4` hoặc `--epochs 20`; thay đổi điều kiện so sánh cần được ghi rõ. Hiện chưa có CLI resume; checkpoint được lưu để truy vết và đánh giá sau này.

CLI SAM có `--limit N` để chẩn đoán ít ảnh; lượt này được đánh dấu diagnostic. Mặc định không tải trọng số nếu thiếu; `--download` cho phép tải trước suy luận, `--download-only` chỉ tải/xác minh. Test và external chỉ mở khi có `--final-evaluation`, dành cho bước 9 sau khi khóa protocol, ví dụ `python -m scripts.evaluate_sam --splits test external --final-evaluation`.

Bước 9 có CLI thay cho notebook. Thứ tự đầy đủ:

```powershell
python -m scripts.evaluate lock
python -m scripts.evaluate plan

# Train seed 43/44 còn thiếu; có thể gọi riêng từng mô hình
python -m scripts.evaluate train-missing --models M1
python -m scripts.evaluate train-missing --models M2
python -m scripts.evaluate train-missing --models M3

# Chỉ nạp best.pt đã train, không tải encoder pretrained
python -m scripts.evaluate evaluate
python -m scripts.evaluate sam

# Tạo lại bảng, biểu đồ, overlay từ CSV/mask đã lưu
python -m scripts.evaluate report
```

Có thể chạy `evaluate` trước các lượt train bổ sung để có kết quả seed 42, rồi gọi lại sau; báo cáo luôn ghi rõ các seed còn thiếu. `--models M1` cũng dùng được với action `evaluate`. Khi chạy lại, kết quả hoàn tất phải qua kiểm tra hash trước khi dùng lại; lượt lỗi được lưu riêng trước khi thử lại. Không thay threshold hoặc chọn lại checkpoint từ kết quả test.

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

SAM là **zero-shot với oracle prompt** từ mask gốc: S1 chọn điểm có khoảng cách Euclid đến nền lớn nhất (ngoài ảnh là nền, hòa chọn hàng/cột đầu tiên); S2 dùng box sát toàn bộ foreground. Tọa độ theo tâm pixel ảnh gốc, bắt đầu từ 0; XYXY inclusive, không nới box. Chọn mask có điểm chất lượng SAM dự đoán cao nhất, hòa chọn ứng viên đầu tiên; không dùng IoU thật để chọn mask hoặc chỉnh prompt.

`SamPredictor` nhận RGB uint8 gốc, resize cạnh dài về 1024 và padding phải/dưới theo SAM chính thức, sau đó trả logits ở kích thước gốc. Không dùng preprocessing 256 × 256 của CNN. Trọng số và precision float32 cố định; mask nhị phân tại logit > 0 theo SAM gốc. GT rỗng được ghi không áp dụng, không gán điểm hoàn hảo hoặc âm thầm loại khỏi mẫu số. Bảng S1/S2 tách khỏi bảng xếp hạng mô hình học có giám sát.

Trọng số SAM lưu ở `checkpoints/sam/sam_vit_b_01ec64.pth`, tải từ URL Meta trong `configs/sam.yaml`, kiểm tra SHA-256 `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`. Không cần sao chép các checkpoint M1/M2/M3 để chạy bước 8.

| Tệp trong `results/SAM/<run_id>/` | Nội dung |
| --- | --- |
| `config.json`, `metadata.json` | Protocol, nguồn/revision/checksum, môi trường, split, trạng thái, thời gian và bộ nhớ |
| `prompts.csv` | Tọa độ điểm/box và trạng thái áp dụng cho từng ảnh |
| `per_image_metrics.csv`, `summary.json` | Metric từng ảnh, ứng viên đã chọn, điểm chất lượng và số ca đánh giá/bỏ qua |
| `masks/S1/`, `masks/S2/` | PNG nhị phân ở độ phân giải gốc, dùng để xem lại kết quả |
| `<split>_summary.csv`, `<split>_report.md` | Bảng và nhận xét tính trực tiếp từ số liệu đã lưu |
| `<split>_paired_differences.csv` | Chênh lệch Dice S2 − S1 trên cùng ảnh |
| `<split>_metrics.png`, `<split>_predictions.png` | Phân phối metric, đối chiếu điểm chất lượng/IoU và overlay ca tốt/xấu/bất đồng |

Checkpoint train vẫn nằm trong `results/<mã thí nghiệm>/<run_id>/best.pt` và `last.pt`; thư mục `checkpoints/` trống trước bước SAM không có nghĩa là các lượt train không lưu trọng số. Khi chia sẻ một run SAM, giữ cả CSV, metadata và các mask dự đoán để thành viên khác tái tạo bảng/hình mà không suy luận lại.

Kết quả mô hình train ở bước 9 lưu dưới `results/final/<lock_id>/<model>/seed<seed>/`: PNG mask gốc, metric từng ảnh, metadata checkpoint, phần cứng và thời gian. Suy luận cuối dùng float32 cho mọi kiến trúc, threshold 0.5, không augmentation; validation trong lượt train trước dùng AMP nên có thể sai khác số học nhỏ. SAM lưu theo cơ chế riêng tại `results/SAM/`, liên kết bằng `sam_selection.json` trong thư mục đánh giá cuối.

Bảng tái tạo nằm tại `results/tables/final_<lock_id rút gọn>/`: kiến trúc, pretraining, loss, metric từng run, mean/std giữa seed, nhóm kích thước, nguồn tài nguyên và báo cáo Markdown. Hình nằm ở `results/figures/final_<lock_id rút gọn>/`. Bảng SAM tách riêng, công bố số oracle prompt hợp lệ. Các nhóm nhỏ/vừa/lớn dùng ngưỡng train **7.66% / 16.42%**, không tính lại từ tập đánh giá. Std mẫu chỉ có khi ít nhất hai seed; một seed được ghi rõ, không gán std=0.

Overlay chọn cố định ca tốt/xấu/bất đồng trên cùng ảnh ở seed 42 cho từng bảng đối chứng. Sáu CSV `*_error_review.csv` đã được đối chiếu hình và ghi nhận dạng lỗi như bỏ sót, dự đoán ngoài nhãn, chỉ phủ một phần vùng lớn hoặc bỏ nhiều vùng nhãn. Vẽ lại không ghi đè ghi chú đã nhập. Đây là mô tả đầu ra, không xác nhận nguyên nhân lâm sàng; không tự suy ra lỗi phản sáng/biên mờ từ Dice. `coverage.json` ghi đủ 13/13 lượt và SAM; `findings.md` tổng hợp nhận xét từ số liệu hiện có. Kiểm tra lại 11.430 mask dự đoán và 762 bộ prompt khớp metric/CSV, sai số làm tròn float32 dưới 1e-7.

## 6. Kiểm thử và làm việc nhóm

```powershell
python -m unittest discover -s tests -v
```

Mọi thành viên dùng đường dẫn tương đối, cùng requirements, danh sách split và quyết định rà được theo dõi bằng Git. Không phụ thuộc tên môi trường hoặc ổ đĩa của tác giả. Import module không thực hiện tải, train hoặc ghi kết quả. Khi chia sẻ kết quả đầy đủ, cung cấp thư mục run qua nơi lưu trữ phù hợp; không đưa trọng số lớn vào Git.

`.gitattributes` cố định định dạng checkout trên Windows/Linux, không phụ thuộc `core.autocrlf` của từng máy. Mã nguồn và split TXT dùng LF; CSV, `src/training.py` và một số hồ sơ JSON giữ CRLF theo byte đã được ghi nhận trong checksum. Đây là các ngoại lệ để bảo toàn thí nghiệm hiện có, không thay đổi logic hoặc nhãn. Không dùng lệnh chuyển xuống dòng hàng loạt hay tạo lại `evaluation_lock.json` để bỏ qua lỗi checksum.

Kiểm tra riêng hai điều kiện tái tạo này bằng:

```powershell
python -m unittest discover -s tests -p test_repository_portability.py -v
```

Kiểm thử tạo Git index và checkout trong thư mục tạm cục bộ, thử cả `core.autocrlf=true/false`, rồi đối chiếu mã nguồn, split và hồ sơ với checksum gốc. Nếu dữ liệu đã tải, kiểm thử còn mở protocol trong một tiến trình Python mới từ thư mục checkout. Không truy cập mạng, tải trọng số hoặc chạy train. Thành viên nhận repo vẫn cần dữ liệu và các run chia sẻ như hướng dẫn ở trên để tái tạo đầy đủ kết quả.

Kiểm thử SAM không tải checkpoint: dùng dữ liệu tổng hợp để kiểm tra prompt, lựa chọn ứng viên, metric, mask gốc và đọc lại kết quả. Kiểm tra tích hợp SDK chính thức dùng mạng nhỏ với trọng số ngẫu nhiên; được bỏ qua nếu chưa cài SDK. Cài `requirements-sam.txt` để chạy đầy đủ các kiểm tra SAM.

## 7. Checkpoint, kết quả và log chia sẻ

Bộ thực nghiệm được chia sẻ tại [GitHub Release: Step 9 artifacts](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/tag/step09-artifacts-20261201), theo protocol `42d4e631582c`. Repo và Release công khai; người nhận có thể tải mà không cần tài khoản GitHub. Trọng số và kết quả nằm trong **Assets**, không nằm trong lịch sử Git.

| Gói tải | Nội dung |
| --- | --- |
| [weights-M1.zip](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/weights-M1.zip) | U-Net M1, seed 42/43/44 |
| [weights-M2.zip](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/weights-M2.zip) | U-Net–ResNet34 ImageNet M2, seed 42/43/44 |
| [weights-M3.zip](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/weights-M3.zip) | SegFormer-B0 M3, seed 42/43/44 |
| [weights-ablations.zip](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/weights-ablations.zip) | A1 và L1/L2/L3, seed 42 |
| [results.zip](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/results.zip) | Cấu hình, metadata, history và metric validation của 13 run; CSV, mask, bảng/hình test–ClinicDB; hai lượt SAM validation/final và thống kê dữ liệu |
| [tensorboard.zip](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/tensorboard.zip) | Event và hồ sơ checksum cho đủ 13 lượt train |
| [source-snapshot.zip](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/source-snapshot.zip) | Bản mã nguồn, notebook, requirements, cấu hình và split tại thời điểm đóng gói |
| [artifact_manifest.json](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/artifact_manifest.json), [SHA256SUMS.txt](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/SHA256SUMS.txt) | Danh sách model/seed/run, checksum từng tệp và từng gói ZIP |

Các gói giữ đường dẫn tương đối từ gốc repo, ví dụ `results/M1/<run_id>/best.pt`; giải nén trực tiếp vào repo, không thêm thư mục bao ngoài. `best.pt` giữ nguyên byte của checkpoint đã dùng đánh giá cuối. Không kèm `last.pt`, dữ liệu ảnh/mask gốc, run smoke hoặc kết quả thuộc protocol cũ. Trọng số SAM gốc tải bằng `python -m scripts.evaluate_sam --download-only`, có URL/checksum trong cấu hình.

Để xem log và các bảng/hình đã xuất, chỉ cần `results.zip` và `tensorboard.zip`. Muốn chạy lại toàn bộ lệnh tạo báo cáo bên dưới hoặc suy luận, tải thêm bốn gói weights cùng mã nguồn và dữ liệu gốc: bước vẽ learning curves có kiểm tra checksum checkpoint, dù không nạp mô hình. `source-snapshot.zip` ghi lại các file làm việc tại thời điểm đóng gói, bao gồm thay đổi chưa commit; checksum từng file nằm trong manifest. Hai mục **Source code** do GitHub tự tạo chỉ phản ánh commit gắn tag, không thay cho gói snapshot này.

Tải các Assets vào `logs/releases/42d4e631582c/`. Khi nhận đủ bộ, kiểm tra và khôi phục từ gốc repo:

```powershell
$releaseDir = "logs/releases/42d4e631582c"
python -m scripts.package_artifacts --verify $releaseDir
Get-ChildItem "$releaseDir/*.zip" | Where-Object { $_.Name -ne 'source-snapshot.zip' } | ForEach-Object {
    Expand-Archive -LiteralPath $_.FullName -DestinationPath . -Force
}

# Tải/xác minh dữ liệu gốc nếu máy chưa có; giữ nguyên split đã chốt
python -m scripts.prepare_data --project-root . --download

# Đọc CSV/mask đã lưu để tạo lại bảng/hình, không chạy suy luận
python -m scripts.evaluate report
python -m tensorboard.main --logdir logs/tensorboard
```

Lệnh trên khôi phục weights/kết quả/log vào bản clone hiện tại và giữ nguyên mã nguồn, báo cáo mới. `source-snapshot.zip` là mã nguồn tại thời điểm phát hành kết quả bước 9, trước khi viết báo cáo bước 10; chỉ giải nén vào một thư mục làm việc riêng khi cần tái tạo đúng phiên bản đó. Nếu bản clone cũ chưa có `scripts/package_artifacts.py`, có thể dùng script từ snapshot trong thư mục riêng để kiểm tra. Lệnh kiểm tra đối chiếu SHA-256 cả gói và từng tệp bên trong, đồng thời kiểm tra đường dẫn ZIP.

Theo PDF đề bài, log huấn luyện cần được chia sẻ với giảng viên bằng TensorBoard hoặc W&B. Có thể xuất các lượt đã hoàn tất từ CSV, không cần train lại:

```powershell
python -m pip install -r requirements-training.txt
python -m scripts.export_tensorboard --project-root . --final-plan
python -m tensorboard.main --logdir logs/tensorboard
```

Event lưu dưới `logs/tensorboard/<model>/<run_id>/`. `--final-plan` lấy đủ 13 lượt theo lock, gồm M1/M2/M3 seed 42/43/44 và A1/L1/L2/L3 seed 42; báo lỗi nếu thiếu run. Bỏ cờ này chỉ xuất lượt hoàn tất mới nhất của mỗi mô hình. Đây là phát lại số liệu từ `history.csv`, timestamp phản ánh lúc xuất; không phải log trực tuyến trong lúc train. Xuất lại cùng đầu vào được bỏ qua; khi nguồn thay đổi, cần chọn thư mục xuất mới bằng `--output-dir`.

Tạo bộ chia sẻ mới từ các kết quả cục bộ bằng `python -m scripts.package_artifacts`. Lệnh xác minh protocol, checkpoint, kết quả và event trước khi đóng gói vào `logs/releases/<lock_id ngắn>/`; không train hoặc tải lên mạng. Không ghi đè gói đã tồn tại; dùng `--output-dir logs/releases-new` cho lần đóng gói tiếp theo.

Phần thực nghiệm bước 1–9 đã có kết quả validation, đánh giá cuối test/ClinicDB và lặp seed theo ngân sách đã khóa. Đủ 13 lượt có event TensorBoard được chia sẻ cùng checkpoint và kết quả qua Release ở trên. Link công khai cung cấp quyền tải; việc giảng viên đã nhận hoặc mở link vẫn cần nhóm xác nhận. Proposal và milestone không cần nộp theo cập nhật của nhóm. Báo cáo ACL nằm ở mục 8; slide, demo và chuẩn bị vấn đáp là các sản phẩm tiếp theo.

## 8. Báo cáo nhóm 12

Đọc [Nhom12_DeTai02.pdf](report/Nhom12_DeTai02.pdf). Báo cáo tiếng Việt theo template ACL chính thức ở chế độ final, A4, hai cột; phần nội dung chính 7 trang, abstract 206 từ tính theo khoảng trắng. Limitations, đóng góp, công cụ hỗ trợ, tài liệu tham khảo và phụ lục nằm ngoài phần chính. Thông tin học phần **AIT3001 4**, giảng viên và MSSV được ghi trên trang đầu.

Mã nguồn là `report/main.tex`, thư mục `report/assets/` và `report/references.bib`. Các bảng, sơ đồ và ví dụ đầu ra nhỏ được giữ cùng báo cáo để người nhận có thể biên dịch khi chưa tải dữ liệu/checkpoint. Không sửa `acl.sty` hoặc `acl_natbib.bst`; nguồn, revision và checksum nằm trong `report/template-source.json`.

Cách biên dịch:

- **Overleaf:** tải thư mục `report/` lên một project, chọn `main.tex` làm tài liệu chính và compiler **XeLaTeX**.
- **Máy có Tectonic trong PATH:** chạy `python -m scripts.build_report` từ gốc repo.
- **Máy có TeX Live/MiKTeX và latexmk:** chạy `python -m scripts.build_report --engine latexmk`. Lệnh dùng XeLaTeX và BibTeX.
- **Compiler portable:** truyền đường dẫn bằng `--compiler <đường_dẫn_tectonic>`. Compiler không nằm trong Git; tải từ [Tectonic chính thức](https://github.com/tectonic-typesetting/tectonic/releases). Lần đầu có thể cần Internet để tải gói TeX.

Script kiểm tra checksum template, ranh giới 8 trang, trích dẫn, lỗi font và chữ tràn cột trước khi xuất `report/Nhom12_DeTai02.pdf`. File trung gian ở `logs/report-build/`. Chỉ biên dịch PDF không cần PyTorch hay mô hình được nạp; nếu chạy qua script cần môi trường Python của repo, hoặc dùng trực tiếp Overleaf/LaTeX.

Khi cần tạo lại bảng/hình từ bộ kết quả đã khóa, cài môi trường SAM, tải/khôi phục các gói Release và dữ liệu gốc, rồi chạy:

```powershell
python -m scripts.build_report_assets
python -m scripts.build_report
```

Lệnh đầu đọc CSV, lịch sử và mask đã lưu, xác minh nguồn ảnh cho các ví dụ, rồi ghi `report/assets/`; không train hoặc suy luận lại. `provenance.json` lưu protocol, checksum bảng đầu vào và ID ảnh minh họa. Bảng pretraining/loss dùng seed 42, bảng kiến trúc dùng seed 42/43/44; SAM có bảng riêng với oracle prompt.

### Demo ảnh mới

Sau khi tải và giải nén gói weights tương ứng, chạy ví dụ M1 dưới đây. Có thể thay `--image` bằng ảnh RGB bất kỳ và `--checkpoint` bằng `best.pt` của M1/M2/M3/A1/L1/L2/L3:

```powershell
python -m scripts.predict --image data/Kvasir-SEG/images/cju5i5oh2efg60987ez6cpf72.jpg --checkpoint results/M1/20261127T132547Z_full_seed42_b22d2d/best.pt --device auto
```

CLI chỉ đọc ảnh và checkpoint, không cần mask thật, không tải pretrained encoder. Kết quả ở một thư mục mới trong `results/predictions/`: `mask.png` nhị phân 0/255 và `overlay.png` cùng kích thước ảnh gốc, cùng `metadata.json` chứa hash ảnh/checkpoint, epoch, geometry và ngưỡng. Dùng `--device cpu` nếu không có CUDA; có thể thêm `--checkpoint-sha256 <checksum_trong_manifest>` để xác minh trước khi nạp. Đây là demo suy luận, không thay thế đánh giá trên toàn tập test hoặc xác nhận giá trị lâm sàng.
