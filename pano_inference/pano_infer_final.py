from typing import Optional, Tuple
import yaml
import cv2
import torch
from diffusers import Flux2KleinPipeline
from diffusers.models.transformers.transformer_flux2 import _get_qkv_projections
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.attention_dispatch import dispatch_attention_fn
from PIL import Image
import math
import torch.nn.functional as F
import matplotlib.pyplot as plt
import os
import numpy as np
from pano_utils import Perspec2Equirec
import math
import torch

def _unpack_latents(latents:torch.Tensor, height, width):
    batch_size, H_W , nums_channels = latents.shape
    latents = latents.permute(0, 2, 1).reshape(batch_size, nums_channels, height, width)
    return latents

def create_spherical_attention_bias(H: int, W: int, device: torch.device, res_type="bias"):
    """
    🔥 全局球面距离注意力偏置
    1. 所有像素 → 映射到单位球面
    2. 两两计算真实球面距离
    3. 按球面距离重分配注意力权重
    返回：[seq_len, seq_len] 标准加性偏置
    """
    seq_len = H * W

    # 1. 生成【连续浮点坐标】（0 → H-1，0 → W-1，线性连续）
    y_coords = torch.linspace(0, H-1, steps=H, device=device)  # 极角方向：连续浮点
    x_coords = torch.linspace(0, W-1, steps=W, device=device)  # 方位角方向：连续浮点
    y_grid, x_grid = torch.meshgrid(y_coords, x_coords, indexing='ij')

    # 2. 【严格边界映射】：左边=-π，右边=π；顶部=0，底部=π
    theta = (y_grid / (H - 1)) * math.pi                  # 极角 θ：顶部(y=0)→0，底部(y=H-1)→π
    phi = ((x_grid / (W - 1)) - 0.5) * 2 * math.pi        # 方位角 φ：左侧(x=0)→-π，右侧(x=W-1)→π
    # ====================================================

    # 展平为序列 [seq_len]
    theta = theta.flatten()
    phi = phi.flatten()

    # 3. 🔥 全局两两计算球面距离（Haversine公式）
    # 维度扩展：[seq, 1] - [1, seq] → [seq, seq]
    delta_theta = theta.unsqueeze(1) - theta.unsqueeze(0)
    delta_phi = phi.unsqueeze(1) - phi.unsqueeze(0)
    # 🔥 方位角周期性折叠，取最短角差
    delta_phi = (delta_phi + math.pi) % (2 * math.pi) - math.pi

    # ==============================================
    # 🔥 球坐标极角 → 地理纬度 转换！
    # 用 cos(π/2 - theta)
    # ==============================================
    cos_theta = torch.cos(math.pi/2 - theta)
    
    # 球面距离公式（单位球）
    a = torch.sin(delta_theta / 2) ** 2 + cos_theta.unsqueeze(1) * cos_theta.unsqueeze(0) * torch.sin(delta_phi / 2) ** 2
    # ==============================================
    # 🔥 钳位a到[0,1]，彻底杜绝NaN！
    # ==============================================
    a = torch.clamp(a, 0.0, 1.0)
    spherical_dist = 2 * torch.asin(torch.sqrt(a))  # 最终球面距离 [0, π]

    if res_type == "distance":
        return spherical_dist

    if res_type == "bias":
        # 4. 生成加性偏置：距离越近，偏置越大
        spherical_norm = spherical_dist / torch.pi  # 现在范围：0~1
        lambda_inner = 2.0
        base = - spherical_norm
        spherical_bias = lambda_inner * base
        # ========================================
        return spherical_bias

    if res_type == "weight":
        # ===================== 🔥 核心：球面距离 → 注意力权重 =====================
        # 距离越近 → 数值越大（指数相似度）
        temperature=0.7
        similarity = torch.exp(-spherical_dist / temperature)
        # 逐行Softmax归一化 → 合法权重（每行和为1，标准重采样权重）
        spherical_weights = similarity / similarity.sum(dim=-1, keepdim=True)
        
        # # ===================== 🔥 高斯权重映射 =====================
        # # 超参数：控制衰减速度（调这个即可）
        # sigma = 0.3  # 越小 → 衰减越快，π时越接近0
        # # 高斯公式：距离0→1，距离π→≈0
        # similarity = torch.exp( - (spherical_dist ** 2) / (2 * sigma ** 2) )
        # # 归一化（每行和为1，合法加权权重）
        # spherical_weights = similarity / (similarity.sum(dim=-1, keepdim=True) + 1e-8)
        return spherical_weights

   
    

       

class LatitudeAwareAttnProcessor:
    
    def __init__(self, original_processor, layer_id, latent_h: int, latent_w: int, pano_pos_info=None):
        super().__init__()
        self.original_processor = original_processor
        self.layer_id = layer_id
        self.img_len = latent_h * latent_w  # 图像序列总长度
        self.latent_h = latent_h
        self.latent_w = latent_w
        self.pano_pos_info = pano_pos_info # 球面距离信息注入
            
    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:       
        # 原始QKV计算（完全不动，复用官方逻辑）
        query, key, value, encoder_query, encoder_key, encoder_value = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states
        )

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if attn.added_kv_proj_dim is not None:
            encoder_query = encoder_query.unflatten(-1, (attn.heads, -1))
            encoder_key = encoder_key.unflatten(-1, (attn.heads, -1))
            encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))

            encoder_query = attn.norm_added_q(encoder_query)
            encoder_key = attn.norm_added_k(encoder_key)

            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)

        
        if image_rotary_emb is not None:
            
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)


        # ====================== 核心：自适应注意力形变 ======================
        # 1. 原始注意力权重
        # ===================== 1. 维度置换（和你完全一样） =====================
        query, key, value = (x.permute(0, 2, 1, 3) for x in (query, key, value))
        
        B, heads, S, _ = key.shape
        text_len = S - self.img_len * 2
        
        # ===================== 2. ✅ 手动计算注意力分数（核心！和SDPA完全一致） =====================
        # 步骤1：缩放点积 (SDPA内部的原始计算)
        attn_scores = torch.matmul(query, key.transpose(-2, -1))
        # 步骤2：应用缩放因子（没有就用默认 1/√dim）
        scale = query.size(-1) ** -0.5
        attn_scores = attn_scores * scale
        
                
        # # 🔥 核心替换：用【全局球面距离偏置】
        if self.pano_pos_info is not None:
            self.pano_pos_info = self.pano_pos_info.to(attn_scores.device, attn_scores.dtype)
            # 只加在图像区域，文本不动
            full_bias = torch.zeros(S, S, device=attn_scores.device, dtype=attn_scores.dtype)
            full_bias[text_len:text_len+self.img_len, text_len:text_len+self.img_len] = self.pano_pos_info
            attn_scores = attn_scores + full_bias[None, None]
        
        
        
        # 步骤3：应用注意力掩码（有mask就加）
        if attention_mask is not None:
            attn_scores = attn_scores + attention_mask
        # 步骤4：softmax得到最终注意力权重（你要的就是这个！）
        attn_weights = F.softmax(attn_scores, dim=-1).to(query.dtype)
        
        
        
        hidden_states = torch.matmul(attn_weights, value)
        hidden_states = hidden_states.permute(0, 2, 1, 3)
        
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)

        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
                [encoder_hidden_states.shape[1], hidden_states.shape[1] - encoder_hidden_states.shape[1]], dim=1
            )
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        return (hidden_states, encoder_hidden_states) if encoder_hidden_states is not None else hidden_states

class LatitudeAwareSelfAttnProcessor:

    def __init__(self, original_processor, layer_id, latent_h: int, latent_w: int, pano_pos_info=None):
        super().__init__()
        self.original_processor = original_processor
        self.layer_id = layer_id
        self.img_len = latent_h * latent_w  # 图像序列总长度
        self.pano_pos_info = pano_pos_info # 球面距离信息注入
        
    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Parallel in (QKV + MLP in) projection
        hidden_states = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp_hidden_states = torch.split(
            hidden_states, [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor], dim=-1
        )

        # Handle the attention logic
        query, key, value = qkv.chunk(3, dim=-1)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
            
        # ====================== 核心：自适应注意力形变 ======================
        # 1. 原始注意力权重
        # ===================== 1. 维度置换（和你完全一样） =====================
        query, key, value = (x.permute(0, 2, 1, 3) for x in (query, key, value))
        
        B, heads, S, _ = key.shape
        text_len = S - self.img_len * 2
        
        # ===================== 2. ✅ 手动计算注意力分数（核心！和SDPA完全一致） =====================
        # 步骤1：缩放点积 (SDPA内部的原始计算)
        attn_scores = torch.matmul(query, key.transpose(-2, -1))
        # 步骤2：应用缩放因子（没有就用默认 1/√dim）
        scale = query.size(-1) ** -0.5
        attn_scores = attn_scores * scale
        
        
        ########################引入球面距离，来感知球面形变##########################
        if self.pano_pos_info is not None:
            self.pano_pos_info = self.pano_pos_info.to(attn_scores.device)
            # 只加在图像区域，文本不动
            full_bias = torch.zeros(S, S, device=attn_scores.device, dtype=attn_scores.dtype)
            full_bias[text_len:text_len+self.img_len, text_len:text_len+self.img_len] = 1.0 / 5.0 * self.pano_pos_info
            attn_scores = attn_scores + full_bias[None, None]
        
        # 步骤3：应用注意力掩码（有mask就加）
        if attention_mask is not None:
            attn_scores = attn_scores + attention_mask
        # 步骤4：softmax得到最终注意力权重
        attn_weights = F.softmax(attn_scores, dim=-1).to(query.dtype)
        
        hidden_states = torch.matmul(attn_weights, value)
        hidden_states = hidden_states.permute(0, 2, 1, 3)
        
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)

        # Handle the feedforward (FF) logic
        mlp_hidden_states = attn.mlp_act_fn(mlp_hidden_states)

        # Concatenate and parallel output projection
        hidden_states = torch.cat([hidden_states, mlp_hidden_states], dim=-1)
        hidden_states = attn.to_out(hidden_states)

        return hidden_states


# 【新增】全局保存原始Attention Processor，用于循环后还原（核心修复！）
ORIGINAL_ATTN_PROCESSORS = {
    "double_blocks": [],
    "single_blocks": []
}

    
def inject_attention(pipe:Flux2KleinPipeline, pano_pos_info=None, latent_h=32, latent_w=64):
    # 清空原始处理器缓存
    ORIGINAL_ATTN_PROCESSORS["double_blocks"].clear()
    ORIGINAL_ATTN_PROCESSORS["single_blocks"].clear()

    # 给所有double transformer blocks打补丁
    for index_block, block in enumerate(pipe.transformer.transformer_blocks):
        original_processor = block.attn.processor
        ORIGINAL_ATTN_PROCESSORS["double_blocks"].append(original_processor)
        # ✅ 关键：直接替换processor，100%生效
        block.attn.processor = LatitudeAwareAttnProcessor(original_processor, index_block, latent_h, latent_w, pano_pos_info=pano_pos_info)
    print("✅ double_transformer 纬度感知RoPE注入成功！")
    for index_block, block in enumerate(pipe.transformer.single_transformer_blocks):
        original_processor = block.attn.processor
        ORIGINAL_ATTN_PROCESSORS["single_blocks"].append(original_processor)
        # ✅ 关键：直接替换processor，100%生效
        block.attn.processor = LatitudeAwareSelfAttnProcessor(original_processor, index_block, latent_h, latent_w, pano_pos_info=pano_pos_info)
    print("✅ single_transformer 纬度感知RoPE注入成功！")

# 【新增】核心函数：循环后还原原始Attention Processor（彻底解决显存叠加）
def restore_original_attention(pipe):
    # 还原double blocks
    for i, block in enumerate(pipe.transformer.transformer_blocks):
        block.attn.processor = ORIGINAL_ATTN_PROCESSORS["double_blocks"][i]
    # 还原single blocks
    for i, block in enumerate(pipe.transformer.single_transformer_blocks):
        block.attn.processor = ORIGINAL_ATTN_PROCESSORS["single_blocks"][i]
    # 清空缓存
    ORIGINAL_ATTN_PROCESSORS["double_blocks"].clear()
    ORIGINAL_ATTN_PROCESSORS["single_blocks"].clear()
    gc.collect()
    torch.cuda.empty_cache()
    print("✅ 原始注意力处理器已还原")

# 【修复4】全局列表强制清空（转移CPU→删除→清空）
def clear_attn_stores():
    # 转移到CPU释放GPU显存
    global CROSS_ATTN_WEIGHTS_STORE, SELF_ATTN_WEIGHTS_STORE
    for t in CROSS_ATTN_WEIGHTS_STORE:
        if isinstance(t, torch.Tensor):
            t.detach().cpu()
            del t
    for t in SELF_ATTN_WEIGHTS_STORE:
        if isinstance(t, torch.Tensor):
            t.detach().cpu()
            del t
    CROSS_ATTN_WEIGHTS_STORE.clear()
    SELF_ATTN_WEIGHTS_STORE.clear()
    gc.collect()
    torch.cuda.empty_cache()

import torch.nn.functional as F
from typing import List, Optional, Tuple

SELF_ATTN_WEIGHTS_STORE = []
CROSS_ATTN_WEIGHTS_STORE = []

ORIGINAL_METHODS = {}
def save_original_methods(pipe: Flux2KleinPipeline):
    """保存模型原生方法，防止被覆盖"""
    global ORIGINAL_METHODS
    ORIGINAL_METHODS = {
        "_prepare_image_ids": pipe._prepare_image_ids,
    }
    

def restore_original_methods(pipe: Flux2KleinPipeline):
    """推理结束后，还原原生方法（必调！解决内存泄漏）"""
    global ORIGINAL_METHODS
    # 还原原生方法
    pipe._prepare_image_ids = ORIGINAL_METHODS["_prepare_image_ids"]
    print("✅ 原生方法已还原，内存/显存安全释放")    



import numpy as np


def build_soft_rect_mask(
    height: int,
    width: int,
    feather_y: int = 64,
    feather_x: int = 64,
    gamma: float = 1.0,
) -> np.ndarray:
    """
    Generate a soft rectangular mask:
        - image boundaries are 0;
        - central region is 1;
        - boundary bands smoothly transition from 0 to 1.

    Args:
        height:
            Height of the perspective image.
        width:
            Width of the perspective image.
        feather_y:
            Vertical feathering width in pixels.
        feather_x:
            Horizontal feathering width in pixels.
        gamma:
            Controls the transition curve.
            gamma > 1: suppresses boundary regions more strongly.
            gamma < 1: preserves more weight near boundaries.

    Returns:
        mask:
            Float32 array with shape [height, width], values in [0, 1].
    """
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive.")

    if feather_y < 0 or feather_x < 0:
        raise ValueError("feather sizes must be non-negative.")

    # Prevent the two transition bands from exceeding the image extent.
    feather_y = min(feather_y, max((height - 1) // 2, 0))
    feather_x = min(feather_x, max((width - 1) // 2, 0))

    def build_axis_weight(length: int, feather: int) -> np.ndarray:
        if feather == 0:
            return np.ones(length, dtype=np.float32)

        positions = np.arange(length, dtype=np.float32)

        # Distance to the nearest boundary.
        distance = np.minimum(positions, length - 1 - positions)

        # Normalize the boundary band to [0, 1].
        t = np.clip(distance / float(feather), 0.0, 1.0)

        # Cosine transition: 0 at boundary and 1 at inner plateau.
        weight = 0.5 - 0.5 * np.cos(np.pi * t)

        return weight.astype(np.float32)

    weight_y = build_axis_weight(height, feather_y)
    weight_x = build_axis_weight(width, feather_x)

    # Separable 2D soft rectangular mask.
    mask = weight_y[:, None] * weight_x[None, :]

    if gamma != 1.0:
        if gamma <= 0:
            raise ValueError("gamma must be positive.")
        mask = np.power(mask, gamma)

    return np.clip(mask, 0.0, 1.0).astype(np.float32)

def normalize_sigma(sigma, sigma_start, sigma_end):
    t = (float(sigma) - float(sigma_end)) / (float(sigma_start) - float(sigma_end) + 1e-8)
    t = max(0.0, min(t, 1.0))
    return t

def hli_forward(
    lat: torch.Tensor,
    z_src: torch.Tensor,
    z_rep: torch.Tensor,
    noise: torch.Tensor,
    w: torch.Tensor | None,
    alpha_min_map: torch.Tensor,
    sigma: float,
    debug: bool = False,
    sigma_start=1.0, sigma_end=0.0
):
    dtype = lat.dtype
    dev = lat.device

    # 当前去噪 latent，不能覆盖
    lat32 = lat.float()

    zs32 = z_src.float().to(dev)
    zr32 = z_rep.float().to(dev)
    noise32 = noise.float().to(dev)
    amap = alpha_min_map.float().to(dev)

    # 构建目标 latent
    if w is not None:
        w32 = w.float().to(dev)
        z_tgt = (1.0 - w32) * zs32 + w32 * zr32
    else:
        z_tgt = zr32

    # ========== 纬度自适应时间衰减 ==========

    t = normalize_sigma(sigma, sigma_start, sigma_end)

    H = amap.shape[-2]

    # 绝对纬度：顶部/底部高纬度，中间低纬度
    latitude_map = torch.linspace(
        90.0, -90.0, H,
        device=dev,
        dtype=torch.float32,
    ).abs().view(1, 1, H, 1)

    # 时间调度指数
    p_eq = 1.0
    p_pole = 0.7
    q = 1.0
    
    p_map = p_eq - (p_eq - p_pole) * (
        torch.sin(latitude_map) ** q
    )
    
    alpha_t = amap * (t ** p_map)
    
    # ======================================

    # 构建当前 sigma 对应的噪声锚点
    z_tgt_s = sigma * noise32 + (1.0 - sigma) * z_tgt

    # 正确：与原始的当前去噪 latent 进行融合
    out = (
        (1.0 - alpha_t) * lat32
        + alpha_t * z_tgt_s
    )

    a_mean = alpha_t.mean().item()
    a_max = alpha_t.max().item()

    if debug:
        print(
            f"  | t={t:.4f}, "
            f"alpha_mean={a_mean:.4f}, "
            f"alpha_max={a_max:.4f}, "
            f"p_min={p_map.min().item():.3f}, "
            f"p_max={p_map.max().item():.3f}"
        )

    return out.to(dtype), a_mean, a_max



def hli_callback_factory(z_src: torch.Tensor,
                         z_rep: torch.Tensor,
                         noise: torch.Tensor,
                         edit_mask: torch.Tensor,
                         alpha_min_base: float,
                         latent_h = 32, latent_w=64,
                         debug: bool = False):
    state = {"built": False, "w": None, "alpha_min_map": None, "total_sigmas": 0}

    def _cb(pipe, step, _, callkwargs):
        lat = _unpack_latents(callkwargs["latents"], latent_h, latent_w)
        dev = lat.device
        H, W = lat.shape[-2], lat.shape[-1]

        if not state["built"]:
            w = edit_mask 
            amap = torch.full((1,1,H,W), alpha_min_base, device=device) 
            # edit_m = (edit_mask > 0.0).float()
            # amap =  edit_mask * amap  + (1.0 - edit_m) * 1.0
            total_sigmas = len(pipe.scheduler.sigmas)
            state.update(built=True, w=w, alpha_min_map=amap, total_sigmas=total_sigmas)

            if debug:
                print("="*60)
                print(f"[INIT] H={H}, W={W}, dev={dev}")
                print(f"[INIT] w range: {w.min().item():.4f} ~ {w.max().item():.4f}")
                print(f"[INIT] alpha_min_base={alpha_min_base}")
                print(f"[INIT] total diffusion steps: {total_sigmas}")
                print("="*60)

        w = state["w"]
        amap = state["alpha_min_map"]
        total_sigmas = state["total_sigmas"]

        sigmas = pipe.scheduler.sigmas
        sigma = float(sigmas[min(step+1, len(sigmas)-1)])

        if debug:
            print(f"[step {step:03d}/{total_sigmas-1}] sigma={sigma:.6f}", end="")

        sigma_start = float(sigmas[0])
        sigma_end = float(sigmas[-1])
        if sigma > 0.0:
            lat, a_mean, a_max = hli_forward(
                lat, z_src, z_rep, noise, w, amap, sigma,
                debug=False, sigma_start=sigma_start, sigma_end=sigma_end
            )
        
            if debug:
                print(f" alpha_mean={a_mean:.4f}, alpha_max={a_max:.4f}")

        callkwargs["latents"] = pipe._pack_latents(lat)
        return callkwargs
    return _cb



def hli_noise_and_blend(ori_latents, clean_latents, tau, generator=None):
    noise = torch.randn(
        # clean_latents.shape,
        ori_latents.shape,
        generator=generator,
        device=clean_latents.device,
        dtype=clean_latents.dtype,
    )
    tau = tau.to(dtype=clean_latents.dtype, device=clean_latents.device)   # 防 dtype 提升
    blend_latents = (1.0 - tau) * ori_latents + tau * clean_latents
    return noise, blend_latents.to(clean_latents.dtype)


def prepare_hli_latents(
    pipe,
    z_blend,
    noise,
    image_seq_len,
    num_steps,
    target_sigma,
    device,
    tau,
    z_rep,
    z_src,
    alpha=0.8,
    lam_a=0.5,
    poisson_iters=50,
    apply_poisson=True,
):
    """
    与原函数完全一致, 仅多返回 dict(state) 供去噪循环每步使用。
    compute_empirical_mu / scheduler 逻辑一律不动。
    """
    mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=num_steps)
    if pipe.scheduler.config.time_shift_type == "exponential":
        shift_value = math.exp(mu)
    elif pipe.scheduler.config.time_shift_type == "linear":
        shift_value = mu
    else:
        raise ValueError(f"Unsupported shift type: {pipe.scheduler.config.time_shift_type}")

    raw_alpha = target_sigma / (target_sigma + shift_value * (1.0 - target_sigma))
    raw_sigmas = np.linspace(raw_alpha, 1.0 / num_steps, num_steps, dtype=np.float32)

    pipe.scheduler.set_timesteps(sigmas=raw_sigmas, device=device, mu=mu)
    actual_sigma = float(pipe.scheduler.sigmas[0].item())
    print("actual_sigma",actual_sigma)
    latents_unpacked = actual_sigma * noise + (1.0 - actual_sigma) * z_blend

    hli_state = dict(
        tau=tau, z_rep=z_rep, z_src=z_src,
        alpha=alpha, lam_a=lam_a, poisson_iters=poisson_iters,
        apply_poisson=apply_poisson,
    )
    return latents_unpacked, raw_sigmas, hli_state

import json
import random
import gc

device = "cuda"
dtype = torch.bfloat16
FLUX2_KLEIN_BASE_9B_MODEL_PATH = "/data/wyh/models/FLUX.2-klein-base-9B"
# 默认为1K的全景图
PANORAMA_H = 512
PANORAMA_W = 1024

pipe = Flux2KleinPipeline.from_pretrained(FLUX2_KLEIN_BASE_9B_MODEL_PATH, torch_dtype=dtype, device_map=device)
pipe.to(device)
pipe._callback_tensor_inputs = ["latents", "image_latents", "prompt_embeds", "noise_pred","neg_noise_pred","guidance_scale","height","width", "latent_ids"]

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

data_json_file = f"/home/wyh/code/PanoEdit/panodata/samples_new.jsonl" # 优化好的数据集
data_dir = "/home/wyh/code/PanoEdit/panodata"
init_dir = f"/home/wyh/code/PanoEdit_github/pano_inference/coarse_edits_res"


# ----------------------
# 逐行读取两个文件（核心修复）
# ----------------------
def read_jsonl(file_path):
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:  # 跳过空行
                data.append(json.loads(line))
    return data

# 读取数据（一一对应）
data_list = read_jsonl(data_json_file)    # 任务、指令、图片路径
res_dir = f"/home/wyh/code/PanoEdit_github/pano_inference/refined_edits_res"
os.makedirs(res_dir, exist_ok=True)
cfg = 4.0
num_steps = 25
generator = torch.Generator(device=device).manual_seed(0)
img_h = 512
img_w = 1024
# 计算latent高宽，注入深度信息
vae_scale = pipe.vae_scale_factor * 2
latent_h = img_h // vae_scale
latent_w = img_w // vae_scale
# 获取全面距离信息并注入
pano_pos_info = create_spherical_attention_bias(latent_h, latent_w, device=device)


for i, sample in enumerate(data_list):
    prompt = sample["erp_instruction"]
    task = sample["task_base"]
    image_path = sample["source_erp_path"]
    mask_path = os.path.join(data_dir, sample["box_mask"]["path"])
    id_n = sample["sample_id"]
    fov = sample["fov"]
    theta = np.deg2rad(sample["erp"]["phi"])
    phi = np.deg2rad(sample["erp"]["theta"])
    
    
    if os.path.exists(f"{res_dir}/{id_n}.png"):
        continue
    
    with torch.no_grad():
        # 获取编辑区域的注意力
        inject_attention(pipe, latent_h=latent_h, latent_w=latent_w, pano_pos_info=pano_pos_info)    

        init_image = os.path.join(init_dir, id_n, f'erp_edited.png')
        img = pipe.image_processor.preprocess(Image.open(init_image), height=512, width=1024, resize_mode="crop")
        img = img.to(device=device, dtype=pipe.vae.dtype)
        image_latent = pipe._encode_vae_image(image=img, generator=generator)
        
        ori_img = pipe.image_processor.preprocess(Image.open(image_path), height=512, width=1024, resize_mode="crop")
        ori_img = ori_img.to(device=device, dtype=pipe.vae.dtype)
        ori_image_latent = pipe._encode_vae_image(image=ori_img, generator=generator)

        persp_mask = build_soft_rect_mask(
            height=512,
            width=512,
            feather_y=96,
            feather_x=96,
            gamma=1,
        )
        # cv2.imwrite("persp_mask.png", (persp_mask * 255).astype(np.uint8))
        
        PANO_H = 512
        PANO_W = 1024
        print(persp_mask.shape)
        print(persp_mask.min(), persp_mask.max())
        import cv2
        pano_mask_full = Perspec2Equirec(np.round(persp_mask * 255).astype(np.uint8), np.deg2rad(fov), theta, phi, PANO_H, PANO_W, is_rad=True)
        
        PANO_H = 512
        PANO_W = 1024
        latent_h = 32
        latent_w = 64
        
        pano_mask_full = pano_mask_full.astype(np.float32) / 255.0 

        pano_mask_latent = cv2.resize(
            pano_mask_full,
            (latent_w, latent_h),
            interpolation=cv2.INTER_LINEAR,
        )

        pano_mask_latent = pano_mask_latent.astype(np.float32)
        mask = torch.from_numpy(pano_mask_latent).float().cuda()
        
        def _time_shift_exponential(self, mu: float, sigma: float, t: torch.Tensor) -> torch.Tensor:
            return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma) # 这里的t才是实际的sigma，sigma这里设置为了1，具体见FlowMatchEulerDiscreteScheduler.set_timesteps
        
        # Copied from diffusers.pipelines.flux2.pipeline_flux2.compute_empirical_mu
        def compute_empirical_mu(image_seq_len: int, num_steps: int) -> float:
            a1, b1 = 8.73809524e-05, 1.89833333
            a2, b2 = 0.00016927, 0.45666666

            if image_seq_len > 4300:
                mu = a2 * image_seq_len + b2
                return float(mu)

            m_200 = a2 * image_seq_len + b2
            m_10 = a1 * image_seq_len + b1

            a = (m_200 - m_10) / 190.0
            b = m_200 - 200.0 * a
            mu = a * num_steps + b

            return float(mu)
        
        
        def prepare_refinement_latents(
            pipe,
            z_blend,
            noise,
            image_seq_len,
            num_steps,
            target_sigma,
            device,
        ):
            """
            target_sigma:
                dynamic shifting 之后，模型实际看到的起始噪声比例。
            """

            mu = compute_empirical_mu(
                image_seq_len=image_seq_len,
                num_steps=num_steps,
            )

            if pipe.scheduler.config.time_shift_type == "exponential":
                shift_value = math.exp(mu)
            elif pipe.scheduler.config.time_shift_type == "linear":
                shift_value = mu
            else:
                raise ValueError(
                    f"Unsupported shift type: "
                    f"{pipe.scheduler.config.time_shift_type}"
                )

            # 从期望的实际 sigma 反求传给 scheduler 的 raw alpha
            raw_alpha = target_sigma / (
                target_sigma
                + shift_value * (1.0 - target_sigma)
            )

            raw_sigmas = np.linspace(
                raw_alpha,
                1.0 / num_steps, # 这里要确保是递减的sigmas
                num_steps,
                dtype=np.float32,
            )

            # 在外部复现 pipeline 内部的 set_timesteps
            # 让 scheduler 根据你提供的 raw_sigmas 和 μ，提前计算出真正用于去噪的 shifted sigmas 与 timesteps。
            pipe.scheduler.set_timesteps(
                sigmas=raw_sigmas,
                device=device,
                mu=mu,
            )

            actual_sigma = float(
                pipe.scheduler.sigmas[0].item()
            )

            # 用真正 shifted 后的 sigma 构造初始 latent
            latents_unpacked = (
                actual_sigma * noise
                + (1.0 - actual_sigma) * z_blend
            )

            print({
                "image_seq_len": image_seq_len,
                "num_steps": num_steps,
                "mu": mu,
                "target_sigma": target_sigma,
                "raw_alpha": raw_alpha,
                "actual_sigma": actual_sigma,
            })

            return latents_unpacked, raw_sigmas
        
        tau = mask 
        
        noise_latent, blend_latents = hli_noise_and_blend(
            ori_latents=ori_image_latent, clean_latents=image_latent, tau=tau, generator=generator)
        alpha = 1.0 # 初始alpha
        latents_unpacked, raw_sigmas, hli_state = prepare_hli_latents(
            pipe=pipe, z_blend=blend_latents, noise=noise_latent,
            image_seq_len=2048, num_steps=num_steps, target_sigma=alpha, device=device,
            tau=tau, z_rep=image_latent, z_src=ori_image_latent,
            alpha=0.8, lam_a=0.5)
        
        
        
        cb = hli_callback_factory(
            edit_mask=tau,
            z_src=ori_image_latent,         
            z_rep=image_latent,              
            noise=noise_latent,
            alpha_min_base=2.0,                 
            latent_h=32, latent_w=64,
            debug=True,
        )        
        
        
        image = pipe(
            image=Image.open(image_path),
            prompt=prompt,
            height=img_h,
            width=img_w,
            guidance_scale=cfg,
            sigmas=raw_sigmas,
            num_inference_steps=num_steps,
            generator=generator,
            latents=latents_unpacked,
            callback_on_step_end=cb,
            callback_on_step_end_tensor_inputs=["latents", "image_latents", "prompt_embeds", "noise_pred","latent_ids"],
            output_type="latent"
        ).images 
        

        with torch.no_grad():
            latent_padding_size = 8 # circular padding
            if latent_padding_size > 0:
                left_pad = image[..., -latent_padding_size:]
                right_pad = image[...,:latent_padding_size]
                image = torch.cat([left_pad, image, right_pad], dim=-1)
            image = pipe.vae.decode(image, return_dict=False)[0]
            # Remove latent padding
            if latent_padding_size > 0:
                image_padding_size = latent_padding_size * (2 ** pipe.vae.config.out_channels)
                image = image[...,image_padding_size:-image_padding_size]
            image = pipe.image_processor.postprocess(image, output_type="pil")[0]
      
    image.save(f"{res_dir}/{id_n}.png")
    
    restore_original_attention(pipe)
    clear_attn_stores()
    for var in ['pred_tensor', 'depth_map', 'sim', 'depth_info', 'image', 'img', 'image_latent', 'latents']:
        if var in locals():
            del locals()[var]
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
