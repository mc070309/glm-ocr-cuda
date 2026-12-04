"""Verify exact numerical parity between glm-ocr-cuda VisionEncoder and pure PyTorch official GlmOcrVisionModel equations."""

import math
import os
import subprocess
import tempfile
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors.torch import load_file


MODEL_PATH = r"D:\00000HPY\models\GLM-OCR\model.safetensors"
TEST_BIN   = r"D:\00000HPY\glm-ocr-cuda\build\test_vision.exe"


def make_doc_image(h: int = 448, w: int = 448) -> np.ndarray:
    img = Image.new("RGB", (w, h), (250, 250, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, w - 20, h - 20], outline=(40, 40, 40), width=2)
    draw.line([20, 90, w - 20, 90], fill=(60, 60, 60), width=2)
    lines = [
        "GLM-OCR Vision Encoder Parity Test",
        "Resolution: 448x448 -> 1024 patches -> 256 tokens",
        "1. Precision: BF16 vs Blackwell MXFP8 (sm_120)",
        "2. Table: | Col A | Col B | Col C |",
        "3. Formula: E = mc^2, sum_{i=1}^n x_i^2",
    ]
    y = 40
    for line in lines:
        draw.text((36, y), line, fill=(15, 15, 15))
        y += 60
    return np.asarray(img, dtype=np.uint8)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps)).to(dt) * w


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


@torch.no_grad()
def pytorch_vision_forward(rgb_u8: np.ndarray, weights: dict[str, torch.Tensor]) -> np.ndarray:
    device = torch.device("cuda")
    dtype = torch.bfloat16
    H, W, _ = rgb_u8.shape
    P, MS = 14, 2
    gh, gw = H // P, W // P

    # 1. Glm46V normalization + 2x2 merge-block patch layout (matches Glm46VImageProcessor)
    x = torch.from_numpy(rgb_u8).to(device=device, dtype=torch.float32) / 255.0
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device)
    std  = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device)
    x = (x - mean) / std  # [H, W, 3]
    x = x.permute(2, 0, 1).unsqueeze(0).repeat(2, 1, 1, 1)  # [T=2, 3, H, W]

    # Reshape into [gh//2, 2, 14, gw//2, 2, 14] -> [N_patch, 3, 2, 14, 14]
    x = x.reshape(2, 3, gh // MS, MS, P, gw // MS, MS, P)
    x = x.permute(2, 5, 3, 6, 1, 0, 4, 7).reshape(-1, 3, 2, P, P).to(dtype)

    # 2. PatchEmbed (Conv3d)
    w_pe = weights["model.visual.patch_embed.proj.weight"].to(device=device, dtype=dtype)
    b_pe = weights["model.visual.patch_embed.proj.bias"].to(device=device, dtype=dtype)
    hidden = F.conv3d(x, w_pe, b_pe, stride=(2, P, P)).view(-1, 1024)

    # 3. 2D Axial RoPE (exact modeling_glm_ocr.py lines 582-627)
    hpos = torch.arange(gh, device=device).unsqueeze(1).expand(-1, gw)
    hpos = hpos.reshape(gh // MS, MS, gw // MS, MS).permute(0, 2, 1, 3).flatten()
    wpos = torch.arange(gw, device=device).unsqueeze(0).expand(gh, -1)
    wpos = wpos.reshape(gh // MS, MS, gw // MS, MS).permute(0, 2, 1, 3).flatten()
    pos_ids = torch.stack([hpos, wpos], dim=-1)  # [N, 2]

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, device=device, dtype=torch.float32) / 32.0))
    freqs_full = torch.outer(torch.arange(max(gh, gw), device=device, dtype=torch.float32), inv_freq)
    rot_emb = freqs_full[pos_ids].flatten(1)  # [N, 32]
    emb = torch.cat([rot_emb, rot_emb], dim=-1)  # [N, 64]
    cos = emb.cos().unsqueeze(-2)  # [N, 1, 64]
    sin = emb.sin().unsqueeze(-2)

    # 4. 24 CogViT Blocks
    N = hidden.shape[0]
    for i in range(24):
        pfx = f"model.visual.blocks.{i}."
        g = lambda k: weights[pfx + k].to(device=device, dtype=dtype)

        h_norm = rms_norm(hidden, g("norm1.weight"))
        qkv = F.linear(h_norm, g("attn.qkv.weight"), g("attn.qkv.bias"))
        q, k, v = qkv.reshape(N, 3, 16, 64).permute(1, 0, 2, 3).unbind(0)
        q = rms_norm(q, g("attn.q_norm.weight"))
        k = rms_norm(k, g("attn.k_norm.weight"))

        qf = q.float() * cos + rotate_half(q.float()) * sin
        kf = k.float() * cos + rotate_half(k.float()) * sin
        q = qf.to(dtype).transpose(0, 1).unsqueeze(0)  # [1, 16, N, 64]
        k = kf.to(dtype).transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(N, 1024)
        hidden = hidden + F.linear(attn_out, g("attn.proj.weight"), g("attn.proj.bias"))

        h_norm2 = rms_norm(hidden, g("norm2.weight"))
        gate = F.linear(h_norm2, g("mlp.gate_proj.weight"), g("mlp.gate_proj.bias"))
        up   = F.linear(h_norm2, g("mlp.up_proj.weight"), g("mlp.up_proj.bias"))
        mlp_out = F.linear(F.silu(gate) * up, g("mlp.down_proj.weight"), g("mlp.down_proj.bias"))
        hidden = hidden + mlp_out

    # 5. Post-RMSNorm + Downsample + PatchMerger
    hidden = rms_norm(hidden, weights["model.visual.post_layernorm.weight"].to(device=device, dtype=dtype))
    hidden = hidden.view(-1, MS, MS, 1024).permute(0, 3, 1, 2)
    hidden = F.conv2d(
        hidden,
        weights["model.visual.downsample.weight"].to(device=device, dtype=dtype),
        weights["model.visual.downsample.bias"].to(device=device, dtype=dtype),
        stride=MS,
    ).view(-1, 1536)

    hidden = F.linear(hidden, weights["model.visual.merger.proj.weight"].to(device=device, dtype=dtype))
    hidden = F.layer_norm(
        hidden,
        (1536,),
        weights["model.visual.merger.post_projection_norm.weight"].to(device=device, dtype=dtype),
        weights["model.visual.merger.post_projection_norm.bias"].to(device=device, dtype=dtype),
        eps=1e-5,
    )
    hidden = F.gelu(hidden)
    mg = F.linear(hidden, weights["model.visual.merger.gate_proj.weight"].to(device=device, dtype=dtype))
    mu = F.linear(hidden, weights["model.visual.merger.up_proj.weight"].to(device=device, dtype=dtype))
    out = F.linear(F.silu(mg) * mu, weights["model.visual.merger.down_proj.weight"].to(device=device, dtype=dtype))
    return out.float().cpu().numpy()


def metrics(ref: np.ndarray, test: np.ndarray, name: str) -> None:
    r = ref.reshape(-1).astype(np.float64)
    t = test.reshape(-1).astype(np.float64)
    cos = float(np.dot(r, t) / (np.linalg.norm(r) * np.linalg.norm(t)))
    diff = np.abs(r - t)
    rel_l2 = float(np.linalg.norm(r - t) / np.linalg.norm(r))
    print(f"  [{name:22s}] CosSim = {cos:.6f} | RelL2 = {rel_l2:.5f} | MaxAbs = {diff.max():.4f} | MeanAbs = {diff.mean():.5f}")


def main() -> None:
    H, W = 448, 448
    rgb = make_doc_image(H, W)

    print("Loading official safetensors for PyTorch reference...")
    weights = load_file(MODEL_PATH, device="cpu")
    print("Running PyTorch BF16 reference GlmOcrVisionModel...")
    ref_out = pytorch_vision_forward(rgb, weights)
    print(f"PyTorch output shape: {ref_out.shape}, mean={ref_out.mean():.5f}, std={ref_out.std():.5f}")

    with tempfile.TemporaryDirectory() as td:
        rgb_path   = os.path.join(td, "doc.rgb")
        bf16_path  = os.path.join(td, "cuda_bf16.f32")
        mxfp8_path = os.path.join(td, "cuda_mxfp8.f32")
        rgb.tofile(rgb_path)

        cmd = [
            TEST_BIN,
            "--model", MODEL_PATH,
            "--rgb", rgb_path,
            "--h", str(H),
            "--w", str(W),
            "--dump-bf16", bf16_path,
            "--dump-mxfp8", mxfp8_path,
            "--iters", "10",
        ]
        print("\nRunning glm-ocr-cuda VisionEncoder...")
        subprocess.run(cmd, check=True)

        cuda_bf16  = np.fromfile(bf16_path, dtype=np.float32).reshape(ref_out.shape)
        cuda_mxfp8 = np.fromfile(mxfp8_path, dtype=np.float32).reshape(ref_out.shape)

        print("\n=== Exact Parity vs Official PyTorch GlmOcrVisionModel (448x448 Real Doc Image) ===")
        metrics(ref_out, cuda_bf16,  "CUDA BF16  vs PyTorch")
        metrics(ref_out, cuda_mxfp8, "CUDA MXFP8 vs PyTorch")
        metrics(cuda_bf16, cuda_mxfp8, "CUDA MXFP8 vs BF16")


if __name__ == "__main__":
    main()
