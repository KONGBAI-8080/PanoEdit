from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


def load_blackhole_weights(npz_path: str | Path, device=None, dtype=torch.float32):
    """Returns source, anchor, generation maps as [1,1,H,W] tensors."""
    with np.load(str(npz_path)) as npz:
        w = [np.asarray(npz[k], dtype=np.float32) for k in ('source', 'anchor', 'generate')]
    if any(x.ndim != 2 for x in w) or any(x.shape != w[0].shape for x in w):
        raise ValueError('source/anchor/generate must be same-sized 2D maps')
    x = torch.from_numpy(np.stack(w, axis=0)).to(device=device, dtype=dtype)
    if not torch.isfinite(x).all():
        raise ValueError('weights contain NaN or Inf')
    x = x.clamp(0, 1)
    x = x / x.sum(0, keepdim=True).clamp_min(1e-8)
    return tuple(x[i:i+1, None] for i in range(3))


def resize_weights_for_latent(ws, wa, wg, latent):
    """ERP map -> unpacked VAE latent [B,C,H,W]. Area resize and renormalize."""
    if latent.ndim != 4:
        raise ValueError('Expect UNPACKED [B,C,H,W] ERP latent, not packed tokens')
    hw = latent.shape[-2:]
    maps = [F.interpolate(x.to(device=latent.device, dtype=torch.float32), size=hw,
                          mode='area').clamp(0, 1) for x in (ws, wa, wg)]
    total = sum(maps).clamp_min(1e-8)
    return tuple(m / total for m in maps)


def resize_mask_for_latent(mask, latent):
    """ERP map -> unpacked VAE latent [B,C,H,W]. Area resize and renormalize."""
    if latent.ndim != 4:
        raise ValueError('Expect UNPACKED [B,C,H,W] ERP latent, not packed tokens')
    hw = latent.shape[-2:]
    mask = F.interpolate(mask.to(device=latent.device, dtype=torch.float32), size=hw,
                          mode='area').clamp(0, 1)
    return mask


def make_confidence(ws, wa, wg):
    """REFERENCE confidence = 1 - generation risk; maps sum to 1."""
    return (ws + wa).clamp(0, 1)


def _check_mask(name, x, ref):
    if x is None or x.ndim != 4 or x.shape[1] != 1 or x.shape[-2:] != ref.shape[-2:]:
        raise ValueError(f'{name} must have shape [B or 1,1,H,W] matching latent')
    if x.shape[0] not in (1, ref.shape[0]):
        raise ValueError(f'{name} batch dimension does not match latent')


import torch

# 自适应a_p, 解决generate和anchor区域的连接处不适配的问题
@torch.no_grad()
def hli_forward_blackhole_persp(
    lat: torch.Tensor,
    z_src: torch.Tensor,
    z_rep: torch.Tensor,
    noise: torch.Tensor,
    src_w: torch.Tensor,
    tgt_w: torch.Tensor,
    generate_w: torch.Tensor,
    sigma: float,
    alpha_p: float = 1.0,
    alpha_map: torch.Tensor | None = None,
    sigma_start: float = 1.0,
    sigma_end: float = 0.0,
    debug: bool = False,
):
    dtype = lat.dtype
    dev = lat.device

    z = lat.to(device=dev, dtype=torch.float32)
    zs = z_src.to(device=dev, dtype=torch.float32)
    za = z_rep.to(device=dev, dtype=torch.float32)
    eps = noise.to(device=dev, dtype=torch.float32)

    ws = src_w.to(device=dev, dtype=torch.float32).clamp(0, 1)
    wa = tgt_w.to(device=dev, dtype=torch.float32).clamp(0, 1)
    wg = generate_w.to(device=dev, dtype=torch.float32).clamp(0, 1)

    if not (z.shape == zs.shape == za.shape == eps.shape):
        raise ValueError("Latent shapes must match")

    for name, w in [("source", ws), ("anchor", wa), ("generate", wg)]:
        try:
            torch.broadcast_shapes(z.shape, w.shape)
        except RuntimeError as exc:
            raise ValueError(f"{name} mask shape mismatch") from exc

    total = (ws + wa + wg).clamp_min(1e-8)
    ws = ws / total
    wa = wa / total
    wg = wg / total

    denom = sigma_start - sigma_end
    if abs(denom) < 1e-8:
        raise ValueError("Invalid sigma range")

    t = (float(sigma) - sigma_end) / denom
    t = max(0.0, min(1.0, t))

    H = z.shape[-2]

    if alpha_map is None:
        alpha_scale = torch.full(
            (1, 1, z.shape[-2], z.shape[-1]),
            float(alpha_p),
            device=dev,
            dtype=torch.float32,
        )
    else:
        alpha_scale = alpha_map.to(
            device=dev,
            dtype=torch.float32,
        ).clamp(0.0, 1.0)

        # 保证可广播
        try:
            torch.broadcast_shapes(z.shape, alpha_scale.shape)
        except RuntimeError as exc:
            raise ValueError("alpha_map shape mismatch") from exc

    alpha_base = (
        alpha_scale * (t ** 1.0)
    ).clamp(0.0, 1.0)

    s = float(sigma)

    z_src_sigma = s * eps + (1.0 - s) * zs
    z_rep_sigma = s * eps + (1.0 - s) * za 

    out = (
        z
        + alpha_base * ws * (z_src_sigma - z)
        + alpha_base * wa * (z_rep_sigma - z)
    )

    alpha_effective = alpha_base * (ws + wa)

    a_mean = alpha_effective.mean().item()
    a_max = alpha_effective.max().item()

    if debug:
        delta = out - z
        intervention = (
            torch.linalg.vector_norm(delta)
            / torch.linalg.vector_norm(z).clamp_min(1e-8)
        ).item()

        print(
            f"[HLI] sigma={s:.4f} "
            f"alpha_mean={a_mean:.4f} "
            f"alpha_max={a_max:.4f} "
            f"src={ws.mean().item():.3f} "
            f"anchor={wa.mean().item():.3f} "
            f"generate={wg.mean().item():.3f} "
            f"intervention={intervention:.6f}"
        )

    return out.to(dtype), a_mean, a_max

# 自适应a_p, 解决generate和anchor区域的连接处不适配的问题
@torch.no_grad()
def hli_forward_blackhole(
    lat: torch.Tensor,
    z_src: torch.Tensor,
    z_rep: torch.Tensor,
    noise: torch.Tensor,
    src_w: torch.Tensor,
    tgt_w: torch.Tensor,
    generate_w: torch.Tensor,
    sigma: float,
    alpha_p: float = 1.0,
    alpha_map: torch.Tensor | None = None,
    sigma_start: float = 1.0,
    sigma_end: float = 0.0,
    p_eq: float = 1.0,
    p_pole: float = 0.7,
    debug: bool = False,
):
    dtype = lat.dtype
    dev = lat.device

    z = lat.to(device=dev, dtype=torch.float32)
    zs = z_src.to(device=dev, dtype=torch.float32)
    za = z_rep.to(device=dev, dtype=torch.float32)
    eps = noise.to(device=dev, dtype=torch.float32)

    ws = src_w.to(device=dev, dtype=torch.float32).clamp(0, 1)
    wa = tgt_w.to(device=dev, dtype=torch.float32).clamp(0, 1)
    wg = generate_w.to(device=dev, dtype=torch.float32).clamp(0, 1)

    if not (z.shape == zs.shape == za.shape == eps.shape):
        raise ValueError("Latent shapes must match")

    for name, w in [("source", ws), ("anchor", wa), ("generate", wg)]:
        try:
            torch.broadcast_shapes(z.shape, w.shape)
        except RuntimeError as exc:
            raise ValueError(f"{name} mask shape mismatch") from exc

    total = (ws + wa + wg).clamp_min(1e-8)
    ws = ws / total
    wa = wa / total
    wg = wg / total

    denom = sigma_start - sigma_end
    if abs(denom) < 1e-8:
        raise ValueError("Invalid sigma range")

    t = (float(sigma) - sigma_end) / denom
    t = max(0.0, min(1.0, t))

    H = z.shape[-2]

    latitude_deg = torch.linspace(
        90.0, -90.0, H,
        device=dev,
        dtype=torch.float32,
    ).abs().view(1, 1, H, 1)

    latitude_rad = torch.deg2rad(latitude_deg)

    p_map = p_eq - (p_eq - p_pole) * torch.sin(latitude_rad)

    # -------------------------
    # 这里是关键修改
    # -------------------------
    if alpha_map is None:
        alpha_scale = torch.full(
            (1, 1, z.shape[-2], z.shape[-1]),
            float(alpha_p),
            device=dev,
            dtype=torch.float32,
        )
    else:
        alpha_scale = alpha_map.to(
            device=dev,
            dtype=torch.float32,
        ).clamp(0.0, 1.0)

        # 保证可广播
        try:
            torch.broadcast_shapes(z.shape, alpha_scale.shape)
        except RuntimeError as exc:
            raise ValueError("alpha_map shape mismatch") from exc

    alpha_base = (
        alpha_scale * (t ** p_map)
    ).clamp(0.0, 1.0)

    s = float(sigma)

    z_src_sigma = s * eps + (1.0 - s) * zs
    z_rep_sigma = s * eps + (1.0 - s) * za

    out = (
        z
        + alpha_base * ws * (z_src_sigma - z)
        + alpha_base * wa * (z_rep_sigma - z)
    )

    alpha_effective = alpha_base * (ws + wa)

    a_mean = alpha_effective.mean().item()
    a_max = alpha_effective.max().item()

    if debug:
        delta = out - z
        intervention = (
            torch.linalg.vector_norm(delta)
            / torch.linalg.vector_norm(z).clamp_min(1e-8)
        ).item()

        print(
            f"[HLI] sigma={s:.4f} "
            f"alpha_mean={a_mean:.4f} "
            f"alpha_max={a_max:.4f} "
            f"src={ws.mean().item():.3f} "
            f"anchor={wa.mean().item():.3f} "
            f"generate={wg.mean().item():.3f} "
            f"intervention={intervention:.6f}"
        )

    return out.to(dtype), a_mean, a_max
    # =========================================================
    
    
    # # Source / Anchor contribution decomposition
    # # =========================================================

    # src_diff = z_src_sigma - z
    # anchor_diff = z_rep_sigma - z

    # src_term = alpha_base * ws * src_diff
    # anchor_term = alpha_base * wa * anchor_diff

    # # 分别计算两种参考的贡献
    # out = z + src_term + anchor_term

    # if debug:

    #     print("\n========== HLI CONTRIBUTION DEBUG ==========")

    #     print(
    #         "ws sum:",
    #         ws.sum().item(),
    #         "wa sum:",
    #         wa.sum().item(),
    #         "wg sum:",
    #         wg.sum().item(),
    #     )

    #     print(
    #         "Source contribution:",
    #         src_term.norm().item(),
    #         src_term.abs().max().item(),
    #     )

    #     print(
    #         "Anchor contribution:",
    #         anchor_term.norm().item(),
    #         anchor_term.abs().max().item(),
    #     )

    #     print(
    #         "Source + Anchor:",
    #         (src_term + anchor_term).norm().item(),
    #     )

    #     print(
    #         "Output delta:",
    #         (out - z).norm().item(),
    #     )

    #     print(
    #         "Source reference diff:",
    #         src_diff.norm().item(),
    #     )

    #     print(
    #         "Anchor reference diff:",
    #         anchor_diff.norm().item(),
    #     )

    #     print("============================================\n")

    # if debug:
    #     print("Branch contribution ratio:")

    #     total_contribution = (
    #         src_term.norm() + anchor_term.norm()
    #     ).clamp_min(1e-8)

    #     print(
    #         "Source ratio:",
    #         (src_term.norm() / total_contribution).item()
    #     )

    #     print(
    #         "Anchor ratio:",
    #         (anchor_term.norm() / total_contribution).item()
    #     )
    # return out.to(dtype), a_mean, a_max

def preserve_source_step(z_next, z_src, noise, sigma_next, preserve_mask):
    """Optional HARD latent preservation after solver update, at sigma_next.

    preserve_mask: [B,1,H,W], 1 means use source; 0 means keep solver.
    Use a binary/strict mask for hard constraints, not necessarily ws if soft.
    Does NOT guarantee exact RGB outside mask after VAE decoding.
    """
    _check_mask('preserve_mask', preserve_mask, z_next)
    if z_next.shape != z_src.shape or z_next.shape != noise.shape:
        raise ValueError('shapes must match')
    m = preserve_mask.to(device=z_next.device, dtype=torch.float32).clamp(0,1)
    source_at_next = float(sigma_next) * noise.float() + (1.-float(sigma_next)) * z_src.float()
    return ((1.-m)*z_next.float() + m*source_at_next).to(z_next.dtype)


def self_test():
    torch.manual_seed(7)
    shape=(1,4,8,16)
    src=torch.randn(shape)
    rep=torch.randn(shape)
    noise=torch.randn(shape)
    lat=torch.randn(shape)
    ws=torch.zeros(1,1,8,16)
    wa=torch.zeros_like(ws)
    ws[:,:,:,0:5]=1  # outside intent
    wa[:,:,:,5:10]=1 # trusted edit
    conf=ws+wa # remaining pixels generation
    out,_,_=hli_forward_blackhole(lat,src,rep,noise,ws,wa,conf,0.5)
    assert torch.allclose(out[:,:,:,10:],lat[:,:,:,10:])
    # All-noise end reference (sigma=1) is shared noise for trusted zones.
    out2,_,_=hli_forward_blackhole(lat,src,rep,noise,ws,wa,conf,1.0)
    assert torch.allclose(out2[:,:,:,0:5],noise[:,:,:,0:5])
    assert torch.allclose(out2[:,:,:,5:10],noise[:,:,:,5:10])
    nxt=preserve_source_step(lat,src,noise,0.25,ws)
    expected=.25*noise+.75*src
    assert torch.allclose(nxt[:,:,:,0:5],expected[:,:,:,0:5])
    print('SELF TEST PASS: generation leaves lat unchanged; trusted reference and hard source preservation correct')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--npz',type=Path,help='erp_srf_weights.npz from blackhole_srf.py')
    ap.add_argument('--out',type=Path,help='Output confidence PNG and NPZ')
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.self_test:
        self_test()
    if args.npz:
        ws,wa,wg=load_blackhole_weights(args.npz)
        conf=make_confidence(ws,wa,wg)
        out=args.out or args.npz.parent
        out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/'erp_hli_confidence.npz',
                            confidence=conf[0,0].numpy(),source=ws[0,0].numpy(),
                            anchor=wa[0,0].numpy(),generate=wg[0,0].numpy())
        try:
            import cv2
            cv2.imwrite(str(out/'erp_hli_confidence.png'),
                        np.uint8(np.round(conf[0,0].numpy()*255)))
        except ImportError:
            pass
        print(f'Wrote {out / "erp_hli_confidence.npz"}; C=1 trusted reference, C=0 free edit')
    elif not args.self_test:
        ap.error('provide --npz or --self-test')


if __name__ == '__main__':
    main()


# python hli_blackhole.py \
#   --npz /home/wyh/code/PanoEdit/panodata/srf_results/000356/erp_srf_weights.npz \
#   --out /home/wyh/code/PanoEdit/panodata/srf_results/case2