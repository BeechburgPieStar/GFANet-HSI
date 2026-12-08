from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn


def _pixelwise_spectral_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    norm = torch.sqrt(torch.sum(x * x, dim=1, keepdim=True)).clamp_min(eps)
    return x / norm


def decompose_amplitude_phase(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    spectrum = torch.fft.fftshift(torch.fft.fft2(x, dim=(-2, -1)), dim=(-2, -1))
    return torch.abs(spectrum), torch.angle(spectrum)


def reconstruct_patch(amplitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    spectrum = torch.polar(amplitude, phase)
    spectrum = torch.fft.ifftshift(spectrum, dim=(-2, -1))
    x = torch.fft.ifft2(spectrum, dim=(-2, -1)).abs()
    batch_size = x.shape[0]
    scale = x.flatten(1).amax(dim=1).view(batch_size, 1, 1, 1).clamp_min(1e-6)
    return _pixelwise_spectral_normalize(x / scale)


@torch.no_grad()
def sample_region_masks(height, width, device, r_min=0.05, r_max=0.5):
    r = torch.empty((), device=device).uniform_(r_min, r_max).item()
    center_h, center_w = height // 2, width // 2
    radius_h = max(1, int(r * center_h))
    radius_w = max(1, int(r * center_w))
    m_l = torch.zeros(1, 1, height, width, device=device)
    m_l[:, :, center_h - radius_h:center_h + radius_h,
        center_w - radius_w:center_w + radius_w] = 1.0
    m_h = 1.0 - m_l
    return m_l, m_h


def region_minmax_normalize(gradient, region_mask):
    large = 1e10
    batch_size, channels, _, _ = gradient.shape
    shape = (batch_size, channels, 1, 1)
    region_max = (gradient + (1 - region_mask) * -large).flatten(2).amax(2).view(*shape)
    region_min = (gradient + (1 - region_mask) * large).flatten(2).amin(2).view(*shape)
    return ((gradient - region_min) / (region_max - region_min + 1e-8)) * region_mask


def amplitude_gradient(backbone, criterion, amplitude, phase, labels):
    logits = backbone(reconstruct_patch(amplitude, phase))
    probe_loss = criterion(logits, labels)
    return torch.autograd.grad(
        probe_loss, amplitude, retain_graph=False, create_graph=False
    )[0]


@dataclass(frozen=True)
class GFAConfig:
    tau_l: float
    tau_h: float = 1.0
    r_min: float = 0.05
    r_max: float = 0.5


class GFA(nn.Module):
    def __init__(self, backbone: nn.Module, config: GFAConfig):
        super().__init__()
        self.backbone = backbone
        self.config = config
        self.classification_loss = nn.CrossEntropyLoss()

    def forward(self, x, labels):
        amplitude, phase = decompose_amplitude_phase(x)
        amplitude = amplitude.detach().requires_grad_(True)
        phase = phase.detach()
        gradient = amplitude_gradient(
            self.backbone, self.classification_loss, amplitude, phase, labels
        )
        _, _, height, width = gradient.shape
        m_l, m_h = sample_region_masks(
            height, width, amplitude.device, self.config.r_min, self.config.r_max
        )
        s_l = region_minmax_normalize(gradient, m_l)
        s_h = region_minmax_normalize(gradient, m_h)
        u_l = torch.rand_like(s_l)
        u_h = torch.rand_like(s_h)
        q_l = (s_l <= self.config.tau_l * u_l).to(amplitude.dtype)
        q_h = (s_h <= self.config.tau_h * u_h).to(amplitude.dtype)
        q = q_l * m_l + q_h * m_h
        amplitude_a = amplitude.detach() * q
        return reconstruct_patch(amplitude_a, phase).detach()
