# DMATrack

Official code for our paper on RGBT (visible + thermal infrared) visual object tracking. The tracker follows a one-stream vision Transformer architecture and introduces a dual-modality modeling module, so that feature learning and template-search relation modeling are performed jointly across the two modalities.

> Paper title, authors and publication information will be added once available.

## Highlights

- **Backbone**: ViT-Base with a one-stream design, where the template and the search region are encoded jointly in a single token sequence.
- **Dual-modality modeling**: `DMABlock` in `lib/models/layers/dma_blocks.py` fuses and exchanges RGB / TIR tokens, replacing the plain self-attention block.
- **Candidate elimination (OCE)**: the early candidate elimination strategy is kept to prune search-region tokens at selected layers and reduce computation.
- **Protocol**: trained on LasHeR, evaluated on LasHeR testing set / RGBT234 / GTOT.

## Repository structure

```
DMATrack/
├── experiments/dmatrack/     # yaml configs for training and testing
├── lib/
│   ├── models/
│   │   ├── dmatrack/         # DMATrack definition (dmatrack.py, vit_ce.py, ...)
│   │   └── layers/           # DMABlock, CEBlock, head, patch embed, ...
│   ├── config/dmatrack/      # default config, overridden by yaml files
│   ├── train/                # training pipeline, datasets, actor
│   ├── test/                 # dataset interfaces, tracker, evaluation
│   ├── utils/  vis/          # utilities and visualization
├── tracking/
│   ├── train.py              # training entry
│   ├── test.py               # testing entry
│   ├── analysis_results.py   # success / precision computation and plots
│   └── profile_model.py      # FLOPs, parameters and speed
├── pretrained_models/        # pre-trained weights (not tracked by git)
├── install.sh                # environment setup
└── docker/Dockerfile
```

## Installation

```bash
conda create -n dmatrack python=3.8
conda activate dmatrack
bash install.sh
```

## Path configuration

Two files must be edited before running anything. The default value is a placeholder
(`/path/to/RGBTDatasets/`), and the code will not run until it is replaced.

- [`lib/train/admin/local.py`](lib/train/admin/local.py): training datasets and tensorboard output
- [`lib/test/evaluation/local.py`](lib/test/evaluation/local.py): test datasets, result and checkpoint paths

## Data preparation

RGBT data is organized per sequence. Each sequence directory contains `visible/` (visible frames),
`infrared/` (thermal frames) and `init.txt` (first-frame annotation):

```
${PROJECT_ROOT}
 -- LasHeR
     |-- trainingset/<sequence>/{visible, infrared, init.txt}
     |-- testingset/<sequence>/{visible, infrared, init.txt}
 -- RGBT234
     |-- <sequence>/{visible, infrared, init.txt}
 -- RGBT210
     |-- <sequence>/{visible, infrared, init.txt}
```

## Training

Put the pre-trained ViT weights under `pretrained_models/` and point
`MODEL.PRETRAIN_FILE` in `experiments/dmatrack/vitb_256_mae_ce_32x4_ep300.yaml` to them.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python tracking/train.py \
  --script dmatrack \
  --config vitb_256_mae_ce_32x4_ep300 \
  --save_dir ./output \
  --mode multiple \
  --nproc_per_node 4 \
  --use_wandb 0
```

- For single-GPU training, use `--mode single` and drop `--nproc_per_node`.
- wandb is disabled by default; pass `--use_wandb 1` to log curves.
- Main hyper-parameters (batch size, learning rate, CE start epoch, OCE keep ratios, ...) live in the yaml file.

## Testing and evaluation

Checkpoints are loaded from `output/checkpoints/train/dmatrack/<config>/DMATrack_ep%04d.pth.tar`
by default. To use any other path, set `params.checkpoint` in `lib/test/parameter/dmatrack.py`.

```bash
# dataset can be lashertestingset / rgbt234 / gtot
python tracking/test.py dmatrack vitb_256_mae_ce_32x4_ep300 \
  --dataset lashertestingset --threads 4 --num_gpus 1

# success / precision scores and plots
python tracking/analysis_results.py
```

Tracking results are saved to `tracking_results/dmatrack/<config>/<dataset>/`.

## FLOPs and speed

```bash
python tracking/profile_model.py --config vitb_256_mae_ce_32x4_ep300
```

## Acknowledgements

- The training / testing pipeline is inspired by the open-source implementations of
  [STARK](https://github.com/researchmm/Stark) and [PyTracking](https://github.com/visionml/pytracking).
- The ViT implementation is based on [Timm](https://github.com/rwightman/pytorch-image-models).

## Citation

Will be updated once the paper is published.
