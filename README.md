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

| Component | Version / model |
|---|---|
| Operating system | Microsoft Windows 11 |
| Python | 3.11.9 |
| PyTorch | 2.5.1+cu124 |
| torchvision | 0.20.1+cu124 |
| CUDA build used by PyTorch | 12.4 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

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

## 9. Main Findings

- Fixed edge fusion with α = 0.1 slightly reduces the average scores on all three datasets.
- Joint fine-tuning with edge fusion (D) slightly outperforms original-fusion fine-tuning (C) on LOL-v1 and Synthetic.
- Synthetic D also slightly outperforms the official baseline.
- Real C and D both decline substantially, motivating further analysis of their shared fine-tuning procedure.
- Training only α produces results close to the fixed-coefficient baseline.
- Larger fixed coefficients reduce average scores on LOL-v1, although some images improve.

Next steps include per-image comparisons, aligned image crops, visualization of fusion maps, and analysis of the brightness and loss behavior of the Real models.

## 10. Per-Image and Visual Analysis

We extended our evaluation beyond dataset-level
averages to examine how edge guidance affects
individual images and local image regions.

The analysis covers 215 test images and
645 paired comparisons across three datasets.

### Paired comparisons

| Comparison | Purpose |
|---|---|
| B − A | Effect of direct edge guidance |
| D − C | Effect of edge fusion under matched fine-tuning conditions |
| E − B | Effect of learning the fusion coefficient |

### Main findings

- Joint fine-tuning achieved positive median
  per-image PSNR and SSIM changes over the
  original-fusion fine-tuning control on all
  three datasets.
- On LOL-v2 Synthetic, Experiment D exceeded
  the official baseline by 0.0408 dB in PSNR
  and 0.000110 in SSIM.
- A single Synthetic image experienced a
  5.3302 dB decline under fixed edge guidance.
- Both full-network fine-tuning experiments
  showed increased brightness bias on LOL-v2 Real.

### Analysis resources

| File | Description |
|---|---|
| [Summary](final_analysis/summary.csv) | Paired comparison statistics |
| [Per-image results](final_analysis/paired.csv) | All 645 paired comparisons |
| [Regional analysis](final_analysis/regions.csv) | Local PSNR and fusion weights |
| [Learned coefficients](final_analysis/alpha.csv) | Final alpha values |
| [Verified results](final_analysis/audit.csv) | Recomputed evaluation scores |
| [Analysis scripts](final_analysis/scripts/) | Analysis and visualization code |

### Qualitative examples

#### Successful example

![Successful example](final_analysis/LOLv2_synthetic_r08996953t.png)

#### Failure example

![Failure example](final_analysis/LOLv2_synthetic_r13928401t.png)

Each visualization includes the reference image,
SNR map, Sobel edge map, modified fusion weights,
additional weights, and aligned output crops.

To view the complete analysis report, download
the final_analysis directory and open index.html
in a web browser.

## 11. Code Guide
### Main Changes from the official implementation

Our changes cover feature fusion, fine-tuning support, evaluation corrections, and experiment configuration. The convolutional and Transformer feature-extraction architecture is retained; edge information changes the final fusion weights, while Transformer attention still constructs its mask from the original SNR map.

| Modified files | Type and scope of change |
|---|---|
| `models/archs/low_light_transformer.py` | Method extension: add Sobel-based edge fusion, `original` / `edge_fixed` / `edge_learnable` modes, and the sigmoid-parameterized `alpha_logit`. |
| `models/networks.py` | Configuration support: pass `fusion_mode` and `alpha_init` from YAML to the generator. |
| `models/Video_base_model4_m.py` | Fine-tuning support: pass the smoothed input to edge fusion during training and inference, implement `alpha_only` freezing, add configurable VGG loss to match the official dataset-specific coefficients, check gradients before updates, and log the coefficient and losses. |
| `utils/util.py` | Metric correction: compute RGB SSIM separately for each channel and average the three scores. |
| `options/train/`, `options/test/` | Experiment setup: add A–E and fixed-coefficient configurations specifying data paths, fusion modes, fine-tuning settings, and checkpoints. |

### File overview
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


## 12. Experiment Records

See the following summary files:

```text
LOL_A_to_E_summary.csv
LOLv1_PSNR_SSIM_per_image.xlsx
```

## 13. Citation and Acknowledgments

This project builds on the following paper:

> Xiaogang Xu, Ruixing Wang, Chi-Wing Fu, and Jiaya Jia.
> **SNR-Aware Low-Light Image Enhancement.**
> Proceedings of the IEEE/CVF Conference on Computer Vision and
> Pattern Recognition (CVPR), 2022, pp. 17714–17724.

- [Paper](https://openaccess.thecvf.com/content/CVPR2022/html/Xu_SNR-Aware_Low-Light_Image_Enhancement_CVPR_2022_paper.html)
- [Official source code and pretrained models](https://github.com/JIA-Lab-research/SNR-Aware-Low-Light-Enhance)
- [LOL and LOL-v2 dataset resources](https://github.com/flyywh/CVPR-2020-Semi-Low-Light)

We thank the original authors for releasing their implementation
and pretrained models, and the dataset authors for providing
the resources used in our experiments.
