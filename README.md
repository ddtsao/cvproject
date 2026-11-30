# Low-Light Image Enhancement with Noise Suppression and Detail Preservation

Computer Vision Course Project — Group 2

**Members**
- Shih-En Tsao (B133040008)
- Rui-En Ke (B133040010)

This project extends **SNR-Aware Low-Light Image Enhancement** with edge-guided feature fusion. We reproduce the official pretrained-model results, evaluate fixed edge-fusion coefficients, and investigate short-term fine-tuning with a learnable coefficient.

## 1. Original Work

Our implementation is based on:

> Xiaogang Xu, Ruixing Wang, Chi-Wing Fu, and Jiaya Jia.  
> **SNR-Aware Low-Light Image Enhancement.** CVPR, 2022.

- [Paper](https://openaccess.thecvf.com/content/CVPR2022/html/Xu_SNR-Aware_Low-Light_Image_Enhancement_CVPR_2022_paper.html)
- [Official source code and pretrained models](https://github.com/JIA-Lab-research/SNR-Aware-Low-Light-Enhance)
- [LOL and LOL-v2 dataset resources](https://github.com/flyywh/CVPR-2020-Semi-Low-Light)

The baseline architecture and official pretrained weights come from the original authors. Our contributions focus on edge-guided fusion, learnable fusion coefficients, experiment configurations, and comparative evaluation.

## 2. Method

The original model combines local convolutional features and long-range Transformer features using an SNR weight map.

We compute Sobel edge magnitudes from the smoothed low-light input and normalize them into an edge map $E$. The modified fusion weight is:

$$
W = S' + \alpha(1-S')E
$$

where:

- $S'$ is the original SNR weight map.
- $E$ is the normalized edge map.
- $\alpha$ controls the contribution of edge information.

Setting $\alpha=0$ recovers the original fusion rule.

The modification applies to feature fusion. Transformer attention retains the original SNR mask.

Three fusion modes are supported:

| Mode | Behavior |
|---|---|
| `original` | Original SNR-based fusion |
| `edge_fixed` | Edge-guided fusion with a fixed coefficient |
| `edge_learnable` | Edge-guided fusion with a trainable coefficient |

For the learnable mode, we apply the sigmoid function:

$$
\alpha = \frac{1}{1 + e^{-\theta}}
$$

The parameter $\theta$ is stored as `alpha_logit`, and the initial value of $\alpha$ is 0.1.

## 3. Experimental Design

We conduct five experiments on each dataset.

| ID | Configuration | Purpose |
|---|---|---|
| A | Official weights with original fusion | Reproduce the baseline |
| B | Official weights with fixed edge fusion, α = 0.1 | Evaluate directly adding edge information |
| C | Full-network fine-tuning with original fusion | Control for additional training |
| D | Joint fine-tuning of the network and α with edge fusion | Compare the new mechanism against C |
| E | Freeze the original network and train only α | Compare coefficient learning against B |

C, D, and E start independently from the corresponding official pretrained weights.

| Setting | C | D | E |
|---|---:|---:|---:|
| Learning rate | 1e-5 | 1e-5 | 1e-3 |
| Training iterations | 1000 | 1000 | 500 |
| Batch size | 2 | 2 | 2 |
| Random seed | 42 | 42 | 42 |
| Network parameters updated | Yes | Yes | No |
| α updated | No | Yes | Yes |

Current experiments use the complete official training sets without a separate development split. Evaluation uses the official test sets.

The main results use fixed training lengths: 1000 iterations for C and D, and 500 for E.

## 4. Datasets

Download the datasets from the resources linked by the [official implementation](https://github.com/JIA-Lab-research/SNR-Aware-Low-Light-Enhance).

| Dataset | Training pairs | Test pairs |
|---|---:|---:|
| LOL-v1 | 485 | 15 |
| LOL-v2 Real | 689 | 100 |
| LOL-v2 Synthetic | 900 | 100 |

Arrange the files as follows:

```text
datasets/
├── LOLv1/
│   ├── our485/
│   │   ├── low/
│   │   └── high/
│   └── eval15/
│       ├── low/
│       └── high/
└── LOL-v2/
    ├── Real_captured/
    │   ├── Train/
    │   │   ├── Low/
    │   │   └── Normal/
    │   └── Test/
    │       ├── Low/
    │       └── Normal/
    └── Synthetic/
        ├── Train/
        │   ├── Low/
        │   └── Normal/
        └── Test/
            ├── Low/
            └── Normal/
```

The YAML files determine the actual paths. Preserve the spelling and capitalization used in those files, particularly when running on Linux.

### Training preprocessing and losses

| Dataset | Training image processing | Loss |
|---|---|---|
| LOL-v1 | Random 128×128 paired crops | Charbonnier pixel loss |
| LOL-v2 Real | Full-image resize to width 608, height 400 | Charbonnier + 0.1 × VGG perceptual loss |
| LOL-v2 Synthetic | Random 128×128 paired crops | Charbonnier + 0.02 × VGG perceptual loss |

These preprocessing and loss choices follow the dataset-specific official implementation. Learning rates, batch size, and iteration counts are configured for our short-term fine-tuning experiments.

## 5. Environment

**TODO: Fill in the versions from the environment actually used for the experiments.**

| Component | Version / model |
|---|---|
| Operating system | TODO |
| Python | TODO |
| PyTorch | TODO |
| torchvision | TODO |
| CUDA build used by PyTorch | TODO |
| GPU | TODO |

The original `requirements.txt` contains legacy dependencies from the upstream project. It should not be treated as a verified specification of our current experiment environment.

Before publishing, export the working environment:

```bash
python --version
python -m pip show torch torchvision numpy opencv-python
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available())"
python -m pip freeze > requirements-used.txt
```

Review `requirements-used.txt` for machine-specific paths before uploading it.

Once the verified dependency file is provided, install it in a compatible Python environment:

```bash
python -m pip install -r requirements-used.txt
```

Run all commands below from the repository root.

## 6. Pretrained and Fine-Tuned Weights

### Official weights

Download the official weights using the links in the original repository and arrange them as follows:

```text
checkpoints/
├── LOLv1.pth
├── LOLv2_real.pth
└── LOLv2_synthetic.pth
```

A and B use these official weights. C, D, and E also use them for initialization.

### Our fine-tuned weights

**Download: TODO — add the group’s checkpoint download link.**

To reproduce the reported C–E scores directly, download the corresponding checkpoints and place them at:

```text
experiments/
├── LOLv1_full_C_ft/models/1000_G.pth
├── LOLv1_full_D_ft/models/1000_G.pth
├── LOLv1_full_E_ft/models/500_G.pth
├── LOLv2_real_C_ft/models/1000_G.pth
├── LOLv2_real_D_ft/models/1000_G.pth
├── LOLv2_real_E_ft/models/500_G.pth
├── LOLv2_synthetic_C_ft/models/1000_G.pth
├── LOLv2_synthetic_D_ft/models/1000_G.pth
└── LOLv2_synthetic_E_ft/models/500_G.pth
```

Each test YAML specifies its checkpoint through `path.pretrain_model_G`. Check that the file exists before testing.

The model weights and datasets are distributed separately from the source code.

## 7. Training

Training is required only if you want to rerun C, D, or E. A and B require inference only.

### LOL-v1 using the full training set

```bash
python train.py -opt options/train/LOLv1_full_C_ft.yml
python train.py -opt options/train/LOLv1_full_D_ft.yml
python train.py -opt options/train/LOLv1_full_E_ft.yml
```

### LOL-v2 Real

```bash
python train.py -opt options/train/LOLv2_real_C_ft.yml
python train.py -opt options/train/LOLv2_real_D_ft.yml
python train.py -opt options/train/LOLv2_real_E_ft.yml
```

### LOL-v2 Synthetic

```bash
python train.py -opt options/train/LOLv2_synthetic_C_ft.yml
python train.py -opt options/train/LOLv2_synthetic_D_ft.yml
python train.py -opt options/train/LOLv2_synthetic_E_ft.yml
```

Run the experiments sequentially if GPU memory is limited.

### Expected missing parameter during initialization

When initializing the extended model from an official checkpoint, the following message may appear:

```text
Missing keys: ['alpha_logit']
Unexpected keys: []
```

The official checkpoint does not contain our added coefficient. With `strict_load: false`, the original network weights are loaded and the new coefficient retains its configured initialization.

A checkpoint produced by our extended model should contain `alpha_logit`. The C–E test configurations use strict loading to check compatibility.

## 8. Evaluation

### LOL-v1

```bash
python test_LOLv1_v2_real.py -opt options/test/LOLv1_full_A.yml
python test_LOLv1_v2_real.py -opt options/test/LOLv1_full_B.yml
python test_LOLv1_v2_real.py -opt options/test/LOLv1_full_C.yml
python test_LOLv1_v2_real.py -opt options/test/LOLv1_full_D.yml
python test_LOLv1_v2_real.py -opt options/test/LOLv1_full_E.yml
```

Here, `full` indicates that C–E use all 485 training pairs. Testing still uses `eval15`.

### LOL-v2 Real

```bash
python test_LOLv1_v2_real.py -opt options/test/LOLv2_real_A.yml
python test_LOLv1_v2_real.py -opt options/test/LOLv2_real_B.yml
python test_LOLv1_v2_real.py -opt options/test/LOLv2_real_C.yml
python test_LOLv1_v2_real.py -opt options/test/LOLv2_real_D.yml
python test_LOLv1_v2_real.py -opt options/test/LOLv2_real_E.yml
```

### LOL-v2 Synthetic

```bash
python test_LOLv2_synthetic.py -opt options/test/LOLv2_synthetic_A.yml
python test_LOLv2_synthetic.py -opt options/test/LOLv2_synthetic_B.yml
python test_LOLv2_synthetic.py -opt options/test/LOLv2_synthetic_C.yml
python test_LOLv2_synthetic.py -opt options/test/LOLv2_synthetic_D.yml
python test_LOLv2_synthetic.py -opt options/test/LOLv2_synthetic_E.yml
```

Evaluation logs and output images are written under the directory associated with the experiment name in `results/`.

Use distinct experiment names when testing new settings to keep their outputs separate.

## 9. Results

### Official baseline reproduction

| Dataset | Reproduced PSNR (dB) | Reproduced SSIM | Paper PSNR / SSIM |
|---|---:|---:|---:|
| LOL-v1 | 24.608504 | 0.841890 | 24.61 / 0.842 |
| LOL-v2 Real | 21.478833 | 0.848880 | 21.48 / 0.849 |
| LOL-v2 Synthetic | 24.137861 | 0.927882 | 24.14 / 0.928 |

Our results match the paper when rounded to its reporting precision. This reproduces evaluation of the official pretrained models; we do not retrain the original models from scratch.

### Experiments A–E

Higher PSNR and SSIM values are better.

| Method | LOL-v1 PSNR | LOL-v1 SSIM | Real PSNR | Real SSIM | Synthetic PSNR | Synthetic SSIM |
|---|---:|---:|---:|---:|---:|---:|
| A | **24.6085** | **0.841890** | **21.4788** | **0.848880** | 24.1379 | 0.927882 |
| B | 24.5896 | 0.841839 | 21.4264 | 0.848493 | 24.0808 | 0.927723 |
| C | 24.3924 | 0.841144 | 19.581 | 0.83948 | 24.1528 | 0.927775 |
| D | 24.4261 | 0.841322 | 19.575 | 0.83946 | **24.1787** | **0.927992** |
| E | 24.5895 | 0.841839 | 21.4402 | 0.848633 | 24.0854 | 0.927747 |

Notes:

- LOL-v1 C–E are the updated full-training-set results.
- C and D use 1000-iteration checkpoints; E uses 500-iteration checkpoints.
- Real C and D retain the precision recorded in their evaluation logs.
- These are single-seed experiments.

### Fixed-coefficient experiments on LOL-v1

The group also evaluated fixed coefficients using the official pretrained model without fine-tuning.

| Fixed α | Average PSNR (dB) | Average SSIM |
|---|---:|---:|
| 0.25 | 24.5553 | 0.841677 |
| 0.50 | 24.4964 | 0.841292 |
| 0.75 | 24.4340 | 0.840628 |
| 1.00 | 24.3605 | 0.839749 |

These values are averages of the recorded per-image scores in `PSNR_SSIM.xlsx`.

At both α = 0.25 and α = 0.5, eight of the 15 images have higher PSNR than the baseline, but larger declines in other images lower the overall average.

**Spreadsheet correction:** In the supplied workbook, the PSNR sheet’s α = 0.5 difference column (`F2:F16`) is inconsistent with the score columns. Recalculate it as column E minus column B. The correct average PSNR difference is approximately −0.112067 dB. The average PSNR value of 24.4964 in the table above is unaffected.

### Running another fixed α

Create a copy of a LOL-v1 B test configuration and change these fields while retaining the other settings:

```yaml
name: LOLv1_fixed_alpha05

network_G:
  # Keep all other network settings.
  fusion_mode: edge_fixed
  alpha_init: 0.5

path:
  root: ./
  pretrain_model_G: checkpoints/LOLv1.pth
  strict_load: false
```

This is a configuration excerpt, not a complete YAML file.

For example, after saving a complete configuration as
`options/test/LOLv1_fixed_alpha05.yml`, run:

```bash
python test_LOLv1_v2_real.py -opt options/test/LOLv1_fixed_alpha05.yml
```

Use separate configuration files and experiment names for each coefficient.

## 10. Main Findings

- Fixed edge fusion with α = 0.1 slightly reduces the average scores on all three datasets.
- Joint fine-tuning with edge fusion (D) slightly outperforms original-fusion fine-tuning (C) on LOL-v1 and Synthetic.
- Synthetic D also slightly outperforms the official baseline.
- Real C and D both decline substantially, motivating further analysis of their shared fine-tuning procedure.
- Training only α produces results close to the fixed-coefficient baseline.
- Larger fixed coefficients reduce average scores on LOL-v1, although some images improve.

Next steps include per-image comparisons, aligned image crops, visualization of fusion maps, and analysis of the brightness and loss behavior of the Real models.

## 11. Code Guide

| File / directory | Role |
|---|---|
| `models/archs/low_light_transformer.py` | Original, fixed-edge, and learnable-edge fusion |
| `models/Video_base_model4_m.py` | Training and evaluation wrapper, coefficient-only training, and loss handling |
| `models/networks.py` | Generator construction and configuration |
| `models/base_model.py` | Model loading and saving |
| `data/` | Dataset loading and preprocessing |
| `utils/` | Image-processing and evaluation utilities |
| `train.py` | Training entry point |
| `test_LOLv1_v2_real.py` | LOL-v1 and Real evaluation |
| `test_LOLv2_synthetic.py` | Synthetic evaluation |
| `options/train/` | Training configurations |
| `options/test/` | Evaluation configurations |
| `prepare_lol_split.py` | Earlier training/development split preparation |
| `evaluate_dev_checkpoints.py` | Earlier development-set checkpoint evaluation |

Earlier development-split and smoke-test configurations are retained for reference. The current LOL-v1 main results use the `LOLv1_full_*` configurations.

## 12. Experiment Records

The following summary files are used locally:

```text
results/LOL_A_to_E_summary.csv
results/LOL_A_to_E_summary_verified.csv
PSNR_SSIM.xlsx
```

**TODO before publication:** Add repository-relative links to the uploaded result tables, selected training/evaluation logs, and progress-report PDF. If records are moved to an `experiment_records/` directory, update the paths here.

For each reported experiment, the selected configuration, checkpoint, log, and output images should refer to the same run. Historical logs may contain results from earlier checkpoints.

## 13. Group Repository and Checkpoint Downloads

- Group repository: **TODO — insert the group GitHub URL**
- Fine-tuned checkpoint download: **TODO — insert the download URL**
- Progress report: **TODO — insert the repository-relative PDF link**

## 14. Citation and Acknowledgments

We thank the original authors for releasing their implementation and pretrained models.

```bibtex
@inproceedings{xu2022snr,
  title     = {SNR-Aware Low-Light Image Enhancement},
  author    = {Xu, Xiaogang and Wang, Ruixing and
               Fu, Chi-Wing and Jia, Jiaya},
  booktitle = {Proceedings of the IEEE/CVF Conference on
               Computer Vision and Pattern Recognition},
  year      = {2022},
  pages     = {17714--17724}
}
```

Dataset resources and attribution are available from the linked LOL dataset project.
