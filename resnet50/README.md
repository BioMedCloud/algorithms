# resnet50 — 眼底图像 ResNet-50（糖网分级 / 糖尿病眼病分类）

打包方式与 `two_d_gaussian`、`inspr_biplane` 相同：`FROM cuda:latest`，代码放在 `/app/algorithm/`，
由基础镜像的 CMD 调用 `run.py --config <JSON> --input-dir-path /input --output-dir-path /output`。
**仅供研究使用，不用于临床诊断。**
ImageNet 预训练权重在 build 时已下载进镜像，运行时不需要联网。

## 输入数据格式（/input）
任选一种：
1. **labels.csv**（推荐）
   - 图像列：`image` / `id_code` / `filename` …（可写相对路径，也可只写文件名或不带扩展名，会在 /input 下递归查找）
   - 单标签：`label` / `level` / `diagnosis` / `grade` 列（糖网为 0–4，或按严重程度命名的类别；疾病分类可写类别名）
   - 多标签：除 image/split/patient_id 外，每种疾病一列 0/1，并设 `multi_label: true`
   - 可选 `split` 列（train/val/test）；可选 `patient_id` 列，用于保证同一患者的双眼只进入同一个划分，防止数据泄漏
2. `train/ val/ test/` 文件夹，每个下面再按类别分子文件夹
3. `/input/<类别>/*.jpg`（自动按类别分层划分为 70/15/15）

## 糖网分级的类别
`dr_grading` 接受数字等级 0–4，也接受按严重程度命名的文件夹或标签，例如
`No_Diabetic_Retinopathy / Mild_… / Moderate_to_Severe_… / Proliferative_…`（四分类）。
类别按严重程度自动排序，QWK 才有意义。需转诊糖网 = 中度及以上；如果中度与重度被合并成一类，
就不输出威胁视力糖网（≥重度）这个终点，因为无法区分。

## 输出（/output）
`model_best.pth`、`metrics.json`（含 bootstrap 95% CI、各类别敏感度/特异度/AUC；糖网另输出 QWK、
需转诊糖网 ≥2 级与威胁视力糖网 ≥3 级两个二分类终点）、`predictions.csv`、`confusion_matrix.png`、
`roc_curves.png`、`training_curves.png`、`history.csv`、`gradcam.png`、`data_split.csv`、`run_config.json`、`preview_image.tiff`

## 预测 / 外部验证
模型按以下顺序选择：参数 `model_path`；镜像里的 `model/model_best.pth`；/input 里唯一的 `.pth` 文件。
如果同时提供 labels.csv 或类别文件夹，会一并计算各项指标。预测固定用全精度，方便比较不同电脑的结果。
预测模式输出 `predictions.csv`（图像为相对路径）、`preview_image.tiff`、`model_info.json`（含模型的 SHA-256）、`gradcam.png`；
有标签时另有 `metrics.json` 等；读不出的图像列在 `unreadable_images.csv`，不参与预测和指标。

## 两份参数文件
- `config.json`：平台表单用的参数。平台目前只支持 int 和 float，所以只有 2 个。
- `config_all_options.json`：run.py 支持的全部参数，只在本地或直接提交 Batch 任务时使用。

镜像默认是预测模式（`RESNET50_DEFAULT_MODE=predict`）；直接运行 run.py 时默认仍是训练。

## 构建平台镜像
1. 把训练好的 `model_best.pth` 放进 `model/`（Git 会忽略它）。没有它镜像也能构建，但平台任务会报错退出。
2. 把整个文件夹复制到 batch 仓库的 `algorithms/resnet50/`，在仓库根目录运行 `./scripts/build_image.sh resnet50 <镜像名>`。

## 工具（不进镜像）
- `tools/prepare_aptos.py`：给 APTOS 2019 去重并生成 labels.csv
- `tools/make_idrid_input.py`：生成 IDRiD 外部测试或计时用的 zip
- `tools/compare_predictions.py`：比较本地和平台的 predictions.csv

## 预训练权重
torchvision `ResNet50_Weights.IMAGENET1K_V2`（https://download.pytorch.org/models/resnet50-11ad3fa6.pth ），在 ImageNet-1K 上训练。
torchvision 代码为 BSD-3-Clause；官方文档说明预训练模型可能另有来自训练数据集的条款，由使用者自行确认。

运行命令见 `local_run_cmd.txt`。
