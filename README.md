# DMATrack

RGBT（可见光 + 红外）多模态目标跟踪的论文代码实现。整体沿用一个 one-stream 视觉 Transformer 跟踪框架，并在此基础上引入双模态联合建模模块，用于同时完成特征学习与模板-搜索区域的关系建模。

> 论文信息（标题 / 作者 / 发表信息）待正式发布后补充。

## 主要改动

- 主干网络：ViT-Base + one-stream 结构，模板与搜索区域在同一序列中联合编码。
- 双模态建模：`lib/models/layers/dma_blocks.py` 中的 `DMABlock` 负责 RGB 与 TIR 两路 token 的交互与融合，替换原有的普通自注意力 block。
- 候选消除（OCE）：沿用 early candidate elimination 策略，在指定层裁剪搜索区域 token，降低计算量。
- 训练集 LasHeR，评测集 LasHeR testing set / RGBT234 / GTOT。

## 目录结构

```
DMATrack/
├── experiments/dmatrack/        # 训练 / 测试 yaml 配置
├── lib/
│   ├── models/
│   │   ├── dmatrack/            # DMATrack 模型定义（dmatrack.py / vit_ce.py 等）
│   │   └── layers/                 # DMABlock、CEBlock、head 等基础模块
│   ├── config/dmatrack/         # 默认配置（由 yaml 覆盖）
│   ├── train/                      # 训练流程、数据集、actor
│   ├── test/                       # 数据集接口、tracker、评测与画图
│   ├── utils/  vis/                # 通用工具与可视化
├── tracking/
│   ├── train.py                    # 训练入口
│   ├── test.py                     # 测试入口
│   ├── analysis_results.py         # 计算 success / precision 并画图
│   └── profile_model.py            # FLOPs、参数量与速度测试
├── pretrained_models/              # 预训练权重目录（权重不入库）
├── install.sh                      # 环境安装脚本
└── docker/Dockerfile
```

## 环境安装

```
conda create -n dmatrack python=3.8
conda activate dmatrack
bash install.sh
```

## 路径配置

需要修改两个文件中的路径（**代码里默认是占位路径 `/path/to/RGBTDatasets/`，不改无法运行**）：

- [`lib/train/admin/local.py`](lib/train/admin/local.py)：训练数据与 tensorboard 输出路径
- [`lib/test/evaluation/local.py`](lib/test/evaluation/local.py)：测试数据、结果与权重路径

## 数据准备

RGBT 数据按序列组织，每个序列目录下包含 `visible/`（可见光帧）、`infrared/`（红外帧）和 `init.txt`（首帧标注）：

```
${PROJECT_ROOT}
 -- LasHeR
     |-- trainingset/<sequence>/{visible, infrared, init.txt}
     |-- testingset/<sequence>/{visible, infrared, init.txt}
 -- RGBT234
     |-- <sequence>/{visible, infrared, init.txt}
 -- GTOT
     |-- <sequence>/{visible, infrared, init.txt}
```

## 训练

预训练权重（DMATrack 在 RGBT 数据上微调前的 ViT 权重）放到 `pretrained_models/`，并在
`experiments/dmatrack/vitb_256_mae_ce_32x4_ep300.yaml` 的 `MODEL.PRETRAIN_FILE` 中指向它。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python tracking/train.py \
  --script dmatrack \
  --config vitb_256_mae_ce_32x4_ep300 \
  --save_dir ./output \
  --mode multiple \
  --nproc_per_node 4 \
  --use_wandb 0
```

- 单卡训练把 `--mode` 改成 `single` 并去掉 `--nproc_per_node`。
- 默认不使用 wandb；需要记录曲线时加 `--use_wandb 1`。
- 关键超参（batch size、学习率、CE 起始 epoch、OCE 保留比例等）都在 yaml 里。

## 测试与评测

权重默认从 `output/checkpoints/train/dmatrack/<config>/DMATrack_ep%04d.pth.tar` 读取
（可通过 `lib/test/parameter/dmatrack.py` 的 `params.checkpoint` 改成任意路径）。

```bash
# 测试（数据集可换 lashertestingset / rgbt234 / gtot）
python tracking/test.py dmatrack vitb_256_mae_ce_32x4_ep300 \
  --dataset lashertestingset --threads 4 --num_gpus 1

# 统计 success / precision 并画曲线
python tracking/analysis_results.py
```

跟踪结果保存在 `tracking_results/dmatrack/<config>/<dataset>/`。

## FLOPs 与速度

```bash
python tracking/profile_model.py --config vitb_256_mae_ce_32x4_ep300
```

## 致谢

- 训练/测试流程参考了 [STARK](https://github.com/researchmm/Stark) 与
  [PyTracking](https://github.com/visionml/pytracking) 的开源实现。
- ViT 实现来自 [Timm](https://github.com/rwightman/pytorch-image-models)。

## Citation

论文正式发表后补充。
