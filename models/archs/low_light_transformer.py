import functools
import torch
import torch.nn as nn
import torch.nn.functional as F
import models.archs.arch_util as arch_util
import numpy as np
import cv2



from models.archs.transformer.Models import Encoder_patch66

###############################
class low_light_transformer(nn.Module):
    def __init__(self, nf=64, nframes=5, groups=8,
                 front_RBs=5, back_RBs=10, center=None,
                 predeblur=False, HR_in=False, w_TSA=True,
                 fusion_mode='original', alpha_init=0.1):
        super(low_light_transformer, self).__init__()
        self.nf = nf
        self.center = nframes // 2 if center is None else center
        self.is_predeblur = True if predeblur else False
        self.HR_in = True if HR_in else False
        self.w_TSA = w_TSA
        ResidualBlock_noBN_f = functools.partial(arch_util.ResidualBlock_noBN, nf=nf)

        if self.HR_in:
            self.conv_first_1 = nn.Conv2d(3, nf, 3, 1, 1, bias=True)
            self.conv_first_2 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
            self.conv_first_3 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)
        else:
            self.conv_first = nn.Conv2d(3, nf, 3, 1, 1, bias=True)

        self.feature_extraction = arch_util.make_layer(ResidualBlock_noBN_f, front_RBs)
        self.recon_trunk = arch_util.make_layer(ResidualBlock_noBN_f, back_RBs)
        valid_modes = ('original', 'edge_fixed', 'edge_learnable')
        if fusion_mode not in valid_modes:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

        alpha_init = float(alpha_init)
        if not 0.0 <= alpha_init <= 1.0:
            raise ValueError("alpha_init must be between 0 and 1.")

        if fusion_mode == 'edge_learnable' and not 0.0 < alpha_init < 1.0:
            raise ValueError(
                "Learnable alpha_init must be strictly between 0 and 1."
            )

        self.fusion_mode = fusion_mode
        self.alpha_fixed = alpha_init

        # 所有模式都保留同名參數，方便載入既有 checkpoint。
        # 只有 edge_learnable 模式會訓練此參數。
        initial = torch.tensor(alpha_init).clamp(1e-6, 1 - 1e-6)
        self.alpha_logit = nn.Parameter(
            torch.logit(initial),
            requires_grad=(fusion_mode == 'edge_learnable'),
        )

        print(
            f"Fusion mode: {self.fusion_mode}, "
            f"alpha_init: {alpha_init}"
        )

        self.upconv1 = nn.Conv2d(nf*2, nf * 4, 3, 1, 1, bias=True)
        self.upconv2 = nn.Conv2d(nf*2, 64 * 4, 3, 1, 1, bias=True)
        self.pixel_shuffle = nn.PixelShuffle(2)
        self.HRconv = nn.Conv2d(64*2, 64, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1, bias=True)

        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.transformer = Encoder_patch66(d_model=1024, d_inner=2048, n_layers=6)
        self.recon_trunk_light = arch_util.make_layer(ResidualBlock_noBN_f, 6)

    def forward(self, x, mask=None, denoised=None):
        x_center = x

        L1_fea_1 = self.lrelu(self.conv_first_1(x_center))
        L1_fea_2 = self.lrelu(self.conv_first_2(L1_fea_1))
        L1_fea_3 = self.lrelu(self.conv_first_3(L1_fea_2))

        fea = self.feature_extraction(L1_fea_3)
        fea_light = self.recon_trunk_light(fea)

        h_feature = fea.shape[2]
        w_feature = fea.shape[3]
        mask = F.interpolate(
            mask,
            size=[h_feature, w_feature],
            mode='nearest',
        )

        xs = np.linspace(-1, 1, fea.size(3) // 4)
        ys = np.linspace(-1, 1, fea.size(2) // 4)
        xs = np.meshgrid(xs, ys)
        xs = np.stack(xs, 2)
        xs = (
            torch.Tensor(xs)
            .unsqueeze(0)
            .repeat(fea.size(0), 1, 1, 1)
            .cuda()
        )
        xs = xs.view(fea.size(0), -1, 2)

        height = fea.shape[2]
        width = fea.shape[3]

        fea_unfold = F.unfold(
            fea,
            kernel_size=4,
            dilation=1,
            stride=4,
            padding=0,
        )
        fea_unfold = fea_unfold.permute(0, 2, 1)

        # Transformer attention 繼續使用原始 SNR mask
        mask_unfold = F.unfold(
            mask,
            kernel_size=4,
            dilation=1,
            stride=4,
            padding=0,
        )
        mask_unfold = mask_unfold.permute(0, 2, 1)
        mask_unfold = torch.mean(mask_unfold, dim=2).unsqueeze(dim=-2)
        mask_unfold[mask_unfold <= 0.5] = 0.0

        fea_unfold = self.transformer(
            fea_unfold,
            xs,
            src_mask=mask_unfold,
        )
        fea_unfold = fea_unfold.permute(0, 2, 1)
        fea_unfold = nn.Fold(
            output_size=(height, width),
            kernel_size=(4, 4),
            stride=4,
            padding=0,
            dilation=1,
        )(fea_unfold)

        if self.fusion_mode == 'original':
            # 原始融合不需要 denoised，也不計算 edge
            weight = mask

        else:
            if denoised is None:
                raise ValueError(
                    "Edge-guided fusion requires the denoised input."
                )

            if self.fusion_mode == 'edge_fixed':
                alpha = self.alpha_fixed
            else:
                # 合法模式已由 __init__ 檢查；
                # 此分支對應 edge_learnable。
                alpha = torch.sigmoid(self.alpha_logit)

            # 將既有的平滑 RGB 影像轉成灰階
            gray = (
                0.299 * denoised[:, 0:1]
                + 0.587 * denoised[:, 1:2]
                + 0.114 * denoised[:, 2:3]
            )

            # 固定 Sobel kernels，不參與訓練
            kx = gray.new_tensor([
                [-1, 0, 1],
                [-2, 0, 2],
                [-1, 0, 1],
            ]).view(1, 1, 3, 3)

            ky = gray.new_tensor([
                [-1, -2, -1],
                [0, 0, 0],
                [1, 2, 1],
            ]).view(1, 1, 3, 3)

            gray_pad = F.pad(
                gray,
                (1, 1, 1, 1),
                mode='reflect',
            )
            gx = F.conv2d(gray_pad, kx)
            gy = F.conv2d(gray_pad, ky)
            edge = torch.sqrt(gx.square() + gy.square())

            # 對齊特徵尺寸
            edge = F.interpolate(
                edge,
                size=fea.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )

            # 每張影像各自正規化
            edge_min = edge.amin(dim=(2, 3), keepdim=True)
            edge_max = edge.amax(dim=(2, 3), keepdim=True)
            edge = (
                (edge - edge_min)
                / (edge_max - edge_min + 1e-8)
            )

            weight = mask + alpha * (1 - mask) * edge

        # 三種模式共用同一個融合與重建流程
        fea = fea_unfold * (1 - weight) + fea_light * weight

        out_noise = self.recon_trunk(fea)
        out_noise = torch.cat([out_noise, L1_fea_3], dim=1)
        out_noise = self.lrelu(
            self.pixel_shuffle(self.upconv1(out_noise))
        )
        out_noise = torch.cat([out_noise, L1_fea_2], dim=1)
        out_noise = self.lrelu(
            self.pixel_shuffle(self.upconv2(out_noise))
        )
        out_noise = torch.cat([out_noise, L1_fea_1], dim=1)
        out_noise = self.lrelu(self.HRconv(out_noise))
        out_noise = self.conv_last(out_noise)
        out_noise = out_noise + x_center

        return out_noise
