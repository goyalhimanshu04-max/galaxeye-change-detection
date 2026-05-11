"""
Siamese Attention U-Net with EfficientNet-B0 Encoder
=====================================================
Architecture overview:
  - Two weight-shared EfficientNet-B0 encoders (one for EO, one for SAR)
  - Feature difference + concatenation fusion at each scale
  - Attention gates in decoder to focus on change regions
  - Binary segmentation head

References:
  - Attention U-Net: Oktay et al. 2018 (https://arxiv.org/abs/1804.03999)
  - Siamese networks for change detection: Daudt et al. 2018
  - EfficientNet: Tan & Le 2019
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Utility Blocks ────────────────────────────────────────────────────────────

class ConvBnRelu(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel=3, pad=1, dilation=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            ConvBnRelu(in_ch, out_ch),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            ConvBnRelu(out_ch, out_ch),
        )
    def forward(self, x): return self.block(x)


# ── Attention Gate ─────────────────────────────────────────────────────────────
class AttentionGate(nn.Module):
    """
    Soft attention gate that suppresses irrelevant activations.
    g: gating signal from decoder (coarser)
    x: skip connection from encoder (finer)
    """
    def __init__(self, gate_ch: int, skip_ch: int, inter_ch: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(gate_ch, inter_ch, 1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(skip_ch, inter_ch, 1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_ch, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # Upsample g to match x spatial size if needed
        if g.shape[-2:] != x.shape[-2:]:
            g = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False)
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


# ── ASPP (Atrous Spatial Pyramid Pooling) — optional bottleneck enrichment ─────
class ASPP(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, rates=(6, 12, 18)):
        super().__init__()
        self.branches = nn.ModuleList()
        # 1×1
        self.branches.append(ConvBnRelu(in_ch, out_ch, kernel=1, pad=0))
        # dilated 3×3
        for r in rates:
            self.branches.append(ConvBnRelu(in_ch, out_ch, kernel=3, pad=r, dilation=r))
        # global pooling
        self.gap = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        n_branches = len(rates) + 2  # dilated + 1x1 + gap
        self.proj = ConvBnRelu(n_branches * out_ch, out_ch, kernel=1, pad=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        feats = [b(x) for b in self.branches]
        gap = F.interpolate(self.gap(x), size=size, mode="bilinear", align_corners=False)
        feats.append(gap)
        return self.proj(torch.cat(feats, dim=1))


# ── Siamese EfficientNet-B0 Encoder ──────────────────────────────────────────
class EfficientNetB0Encoder(nn.Module):
    """
    Wraps timm EfficientNet-B0 to extract multi-scale features.
    Returns 5 feature maps at strides [2, 4, 8, 16, 32].
    Supports 1-channel or 3-channel input via input stem adaptation.
    """
    def __init__(self, in_channels: int = 3, pretrained: bool = True):
        super().__init__()
        try:
            import timm
            self.encoder = timm.create_model(
                "efficientnet_b0",
                pretrained=pretrained,
                features_only=True,
                out_indices=(0, 1, 2, 3, 4),
                in_chans=in_channels,
            )
            self.out_channels = self.encoder.feature_info.channels()  # [16,24,40,112,320]
        except ImportError:
            raise ImportError("Install timm: pip install timm")

    def forward(self, x: torch.Tensor):
        return self.encoder(x)   # list of 5 tensors


# ── Channel Fusion Module ──────────────────────────────────────────────────────
class ModalityFusion(nn.Module):
    """
    Fuses EO and SAR features at a given scale.
    Strategy: concat(eo, sar, |eo - sar|) → 1×1 conv → out_ch
    This preserves both absolute appearance and difference signal.
    """
    def __init__(self, eo_ch: int, sar_ch: int, out_ch: int):
        super().__init__()
        # If channels differ, project SAR to match EO
        self.sar_proj = nn.Conv2d(sar_ch, eo_ch, 1, bias=False) if sar_ch != eo_ch else nn.Identity()
        in_ch = eo_ch * 3  # eo + sar_proj + |diff|
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, eo: torch.Tensor, sar: torch.Tensor) -> torch.Tensor:
        sar = self.sar_proj(sar)
        diff = torch.abs(eo - sar)
        return self.fuse(torch.cat([eo, sar, diff], dim=1))


# ── Decoder Block ─────────────────────────────────────────────────────────────
class DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int,
                 use_attention: bool = True, dropout: float = 0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.attention = AttentionGate(in_ch // 2, skip_ch, skip_ch // 2) if use_attention else None
        self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        if self.attention is not None:
            skip = self.attention(g=x, x=skip)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ── Main Model ────────────────────────────────────────────────────────────────
class SiameseAttentionUNet(nn.Module):
    """
    Siamese Attention U-Net for EO-SAR binary change detection.

    Input:
        eo  : (B, 3, H, W)  — normalized EO pre-event image
        sar : (B, 1, H, W)  — normalized SAR post-event image

    Output:
        logits : (B, 1, H, W) — raw logits (apply sigmoid for probabilities)
    """

    def __init__(
        self,
        encoder_weights: str = "imagenet",
        decoder_channels: list = None,
        use_attention: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()
        if decoder_channels is None:
            decoder_channels = [256, 128, 64, 32, 16]

        pretrained = (encoder_weights == "imagenet")

        # Weight-shared encoders (same weights applied to EO and SAR)
        # EO: 3-channel, SAR: 1-channel (separate first-layer, shared rest)
        self.eo_encoder  = EfficientNetB0Encoder(in_channels=3, pretrained=pretrained)
        self.sar_encoder = EfficientNetB0Encoder(in_channels=1, pretrained=False)

        # Share weights from stage 1 onward (keep stage 0 separate for modality-specific stems)
        self._share_encoder_weights()

        # EfficientNet-B0 feature channels at each scale
        enc_chs = self.eo_encoder.out_channels  # [16, 24, 40, 112, 320]

        # Fusion modules for each encoder scale
        fuse_out = [c * 2 for c in enc_chs]  # doubled for fusion output
        self.fusions = nn.ModuleList([
            ModalityFusion(enc_chs[i], enc_chs[i], fuse_out[i])
            for i in range(5)
        ])

        # Bottleneck ASPP on deepest fused features
        self.bottleneck = ASPP(fuse_out[4], decoder_channels[0])

        # Decoder: 4 upsampling blocks (skip connections from fuse levels 3,2,1,0)
        self.decoder = nn.ModuleList([
            DecoderBlock(decoder_channels[0], fuse_out[3], decoder_channels[1],
                         use_attention, dropout),
            DecoderBlock(decoder_channels[1], fuse_out[2], decoder_channels[2],
                         use_attention, dropout),
            DecoderBlock(decoder_channels[2], fuse_out[1], decoder_channels[3],
                         use_attention, dropout),
            DecoderBlock(decoder_channels[3], fuse_out[0], decoder_channels[4],
                         use_attention, dropout),
        ])

        # Final segmentation head
        self.head = nn.Sequential(
            nn.Conv2d(decoder_channels[4], decoder_channels[4] // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels[4] // 2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout / 2),
            nn.Conv2d(decoder_channels[4] // 2, 1, 1),
        )

    def _share_encoder_weights(self):
        """Share EfficientNet weights from block 1 onward between EO and SAR encoders."""
        # timm features_only exposes encoder.blocks — share all except stem conv
        eo_blocks  = list(self.eo_encoder.encoder.blocks)
        sar_blocks = list(self.sar_encoder.encoder.blocks)
        for eo_blk, sar_blk in zip(eo_blocks, sar_blocks):
            sar_blk.load_state_dict(eo_blk.state_dict())
        # Tie parameters so they stay shared during training
        for eo_p, sar_p in zip(self.eo_encoder.encoder.blocks.parameters(),
                                self.sar_encoder.encoder.blocks.parameters()):
            sar_p.data = eo_p.data

    def forward(self, eo: torch.Tensor, sar: torch.Tensor) -> torch.Tensor:
        # Extract multi-scale features
        eo_feats  = self.eo_encoder(eo)    # list of 5 tensors
        sar_feats = self.sar_encoder(sar)  # list of 5 tensors

        # Fuse at each scale
        fused = [self.fusions[i](eo_feats[i], sar_feats[i]) for i in range(5)]

        # Bottleneck on deepest scale
        x = self.bottleneck(fused[4])

        # Decode with skip connections (from deepest to shallowest)
        x = self.decoder[0](x, fused[3])
        x = self.decoder[1](x, fused[2])
        x = self.decoder[2](x, fused[1])
        x = self.decoder[3](x, fused[0])

        # Upsample to original resolution
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        return self.head(x)   # (B, 1, H, W) logits


def build_model(cfg: dict) -> SiameseAttentionUNet:
    model_cfg = cfg["model"]
    model = SiameseAttentionUNet(
        encoder_weights=model_cfg.get("encoder_weights", "imagenet"),
        decoder_channels=model_cfg.get("decoder_channels", [256, 128, 64, 32, 16]),
        use_attention=model_cfg.get("use_attention", True),
        dropout=model_cfg.get("dropout", 0.2),
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] SiameseAttentionUNet | Trainable params: {n_params/1e6:.2f}M")
    return model


if __name__ == "__main__":
    # Quick smoke test
    model = SiameseAttentionUNet()
    eo  = torch.randn(2, 3, 512, 512)
    sar = torch.randn(2, 1, 512, 512)
    out = model(eo, sar)
    print(f"Output shape: {out.shape}")   # Expected: (2, 1, 512, 512)