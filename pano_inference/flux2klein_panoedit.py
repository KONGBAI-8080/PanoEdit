import torch
from diffusers import Flux2KleinPipeline
from PIL import Image
import os
import numpy as np
import json
from typing import Optional, Tuple

from diffusers.models.transformers.transformer_flux2 import _get_qkv_projections
from diffusers.models.embeddings import apply_rotary_emb
import random
import gc
import cv2
from pathlib import Path
from tools import build_edit_pano_img, blend_paste_alpha_with_mask
from pano_utils import Perspec2Equirec
from hli_blackhole import (
    hli_forward_blackhole_persp,
)
import torch.nn.functional as F

# ===================== Config =====================
device = "cuda"
dtype = torch.bfloat16
FLUX2_KLEIN_BASE_9B_MODEL_PATH = "/data/wyh/models/FLUX.2-klein-base-9B"
JSONL_PATH = "/home/wyh/code/PanoEdit/panodata/samples_new.jsonl" # 检查好的数据集
DATA_ROOT = "/home/wyh/code/PanoEdit/panodata"
OUTPUT_ROOT = "/home/wyh/code/PanoEdit_github/pano_inference/coarse_edits_res/"
PANORAMA_H = 512
PANORAMA_W = 1024
SCALE = 1
cfg = 4.0
num_steps = 25
img_h = 512
img_w = 512
seed = 0
# ==================================================

pipe = Flux2KleinPipeline.from_pretrained(
    FLUX2_KLEIN_BASE_9B_MODEL_PATH,
    torch_dtype=dtype,
    device_map=device
)
pipe.to(device)
pipe._callback_tensor_inputs = ["latents", "image_latents", "prompt_embeds", "noise_pred","neg_noise_pred","guidance_scale","height","width", "latent_ids"]

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)
generator = torch.Generator(device=device).manual_seed(seed)


def build_soft_mask_auto_fade_to_image_edge(
    bin_img: np.ndarray,
    gamma: float = 1.0
) -> np.ndarray:

    if bin_img.ndim != 2:
        raise ValueError("bin_img must be a 2D array.")

    if gamma <= 0:
        raise ValueError("gamma must be positive.")

    H, W = bin_img.shape

    if H <= 0 or W <= 0:
        raise ValueError("Image dimensions must be positive.")

    _, bin_th = cv2.threshold(
        bin_img, 127, 255, cv2.THRESH_BINARY
    )

    cnts, _ = cv2.findContours(
        bin_th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if len(cnts) == 0:
        return np.zeros((H, W), dtype=np.float32)

    # 保留原来的最大轮廓检测方式
    cnt = max(cnts, key=cv2.contourArea)
    xmin, ymin, w, h = cv2.boundingRect(cnt)

    # boundingRect 的右下边界为 exclusive
    xmax = xmin + w - 1
    ymax = ymin + h - 1

    xx, yy = np.meshgrid(
        np.arange(W), np.arange(H)
    )

    # X方向权重
    wx = np.ones((H, W), dtype=np.float32)

    # 左侧
    if xmin > 0:
        mask_left = xx < xmin
        d_left = (xmin - xx[mask_left]) / float(xmin)
        wx[mask_left] = 0.5 + 0.5 * np.cos(np.pi * d_left)

    # 右侧
    right_margin = (W - 1) - xmax
    if right_margin > 0:
        mask_right = xx > xmax
        d_right = (xx[mask_right] - xmax) / float(right_margin)
        wx[mask_right] = 0.5 + 0.5 * np.cos(np.pi * d_right)

    # Y方向权重
    wy = np.ones((H, W), dtype=np.float32)

    # 上侧
    if ymin > 0:
        mask_top = yy < ymin
        d_top = (ymin - yy[mask_top]) / float(ymin)
        wy[mask_top] = 0.5 + 0.5 * np.cos(np.pi * d_top)

    # 下侧
    bottom_margin = (H - 1) - ymax
    if bottom_margin > 0:
        mask_bottom = yy > ymax
        d_bottom = (yy[mask_bottom] - ymax) / float(bottom_margin)
        wy[mask_bottom] = 0.5 + 0.5 * np.cos(np.pi * d_bottom)

    # 保留原来的二维融合方式
    soft = wx * wy

    if gamma != 1.0:
        soft = np.power(soft, gamma)

    return np.clip(soft, 0.0, 1.0).astype(np.float32)



import re

def remove_status_words(text: str, status_words = ["mounted", "hanging", "suspended", "pendant", "overhead", "flush", "recessed", "dangling"]) -> str:
    pattern = re.compile(r"\b(" + "|".join(status_words) + r")\b", re.IGNORECASE)
    # 删掉目标单词
    res = pattern.sub("", text)
    # 清理多余空格（连续多个空格、句首句尾空格）
    res = re.sub(r"\s+", " ", res).strip()
    return res

# # 测试
# prompt = "Add a ceiling fan mounted on the flat white area"
# out = remove_status_words(prompt)
# print(out)
# # 输出：Add a ceiling fan on the flat white area

def hli_noise_and_blend(ori_latents, clean_latents=None, generator=None):
    """
    τ 锥化 blend (HLI-2):  z_blend = (1-τ)·z_src + τ·z_rep
    原代码是 (1-mask)*ori + mask*clean, 这里把 mask 换成 τ 即可。
    """
    noise = torch.randn(
        ori_latents.shape,
        generator=generator,
        device=ori_latents.device,
        dtype=ori_latents.dtype,
    )
    return noise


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
        

import math
def prepare_hli_latents(
    pipe,
    noise,
    image_seq_len,
    num_steps,
    target_sigma,
    device,
    z_src,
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
    latents_unpacked = actual_sigma * noise

    hli_state = dict(
        z_src=z_src,
        lam_a=lam_a, poisson_iters=poisson_iters,
        apply_poisson=apply_poisson,
    )
    return latents_unpacked, raw_sigmas, hli_state


def _unpack_latents(latents:torch.Tensor, height, width):
    batch_size, H_W , nums_channels = latents.shape
    latents = latents.permute(0, 2, 1).reshape(batch_size, nums_channels, height, width)
    return latents

def hli_callback_factory(
    z_src,
    z_rep,
    noise,
    ws,
    wa,
    wg,
    alpha_min_base,
    alpha_map: torch.Tensor | None = None,
    latent_h=32,
    latent_w=32,
    debug=False,
):
    state = {"built": False}

    def _cb(pipe, step, timestep, callkwargs):
        lat = _unpack_latents(
            callkwargs["latents"],
            latent_h,
            latent_w,
        )

        sigmas = pipe.scheduler.sigmas
        sigma = float(
            sigmas[min(step + 1, len(sigmas) - 1)]
        )

        if not state["built"]:
            state["built"] = True

            if debug:
                print("[Black-Hole HLI INIT]")
                print("lat shape:", lat.shape)
                print("source range:", ws.min().item(), ws.max().item())
                print("anchor range:", wa.min().item(), wa.max().item())
                print("risk range:", wg.min().item(), wg.max().item())

        if sigma > 0.0:
            lat, a_mean, a_max = hli_forward_blackhole_persp(
                lat=lat,
                z_src=z_src,
                z_rep=z_rep,
                noise=noise,
                src_w=ws,
                tgt_w=sigma * wa,
                generate_w=1.0 - sigma * wa - ws,
                sigma=sigma,
                alpha_p=alpha_min_base,   # 保留也行，但 alpha_map 优先
                alpha_map=alpha_map,
                sigma_start=1.0,
                sigma_end=0.0,
                debug=debug,
            )

            # 注意：这里必须用硬的非编辑区 mask，
            # 不要用软权重 ws 直接当硬约束。
            preserve_mask = (ws >= 0.999).to(
                device=lat.device,
                dtype=torch.float32,
            )

            z_src_sigma = (
                sigma * noise.float().to(lat.device)
                + (1.0 - sigma) * z_src.float().to(lat.device)
            )

            lat = (
                preserve_mask * z_src_sigma
                + (1.0 - preserve_mask) * lat.float()
            ).to(lat.dtype)

            if debug:
                print(
                    f"[STEP {step}] sigma={sigma:.4f}, "
                    f"alpha={a_mean:.4f}"
                )

        callkwargs["latents"] = pipe._pack_latents(lat)

        return callkwargs

    return _cb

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
        
        # # ########################引入球面距离，来感知球面形变##########################
        # # 🔥 核心替换：用【全局球面距离偏置】
        if self.pano_pos_info is not None:
            self.pano_pos_info = self.pano_pos_info.to(attn_scores.device, attn_scores.dtype)
            # 只加在图像区域，文本不动
            mask_neg = torch.where(self.pano_pos_info >= 0.5, 0.0, -torch.finfo(attn_scores.dtype).max)
            full_bias = torch.zeros(S, S, device=attn_scores.device, dtype=attn_scores.dtype)
            full_bias[:text_len, text_len:text_len+self.img_len] = mask_neg[None, :]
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
        
        # # ########################引入球面距离，来感知球面形变##########################
        # # 🔥 核心替换：用【全局球面距离偏置】
        if self.pano_pos_info is not None:
            self.pano_pos_info = self.pano_pos_info.to(attn_scores.device, attn_scores.dtype)
            # 只加在图像区域，文本不动
            mask_neg = torch.where(self.pano_pos_info >= 0.5, 0.0, -torch.finfo(attn_scores.dtype).max)
            full_bias = torch.zeros(S, S, device=attn_scores.device, dtype=attn_scores.dtype)
            full_bias[:text_len, text_len:text_len+self.img_len] = mask_neg[None, :]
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
        block.attn.processor = LatitudeAwareSelfAttnProcessor(original_processor, index_block, latent_h, latent_w,pano_pos_info=pano_pos_info)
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

CROSS_ATTN_WEIGHTS_STORE = []
SELF_ATTN_WEIGHTS_STORE = []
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


def process_one_sample(sample): # 1024*2048的图
    
    sample_id = sample["sample_id"]
    
    # # if sample_id != "000009_material_0_7_85_1_150_0001":
    # # if sample_id != "000004_add_157_9_70_0_122_0001":
    # if sample_id != "000012_add_6_0__57_7_90_0001":
    # # if sample_id != "000356_remove_116_4__39_4_100_0001":
    #     return
    
    view_id = sample["view_id"]
    source_erp_path = sample["source_erp_path"]
    persp_rel_path = sample["perspective"]["path"]
    persp_input_path = os.path.join(DATA_ROOT, persp_rel_path) 
    
    # 位置掩码
    box_persp_rel_path = sample["box_mask"]["path"] 
    box_persp_input_path = os.path.join(DATA_ROOT, box_persp_rel_path)
    
    edit_instruction = sample["instruction"]
    fov = sample["fov"]
    theta = sample["erp"]["phi"]
    phi = sample["erp"]["theta"]
    
    task = sample["task"]
    
    pos_words_list = ["mounted", "hanging", "suspended", "pendant", "overhead", "flush", "recessed", "dangling"]
    if theta >= 80.0:
        # 把指令进行过滤一下，把位置信息全部滤掉，只保留平面位置信息
        print("原指令:",edit_instruction)
        edit_instruction = remove_status_words(edit_instruction, pos_words_list)
        print("过滤后的指令:",edit_instruction)
        if task not in ["material"]:
            edit_instruction = edit_instruction.rstrip(".")
            edit_instruction += ", viewed directly from below." 
    
    print("最后的指令:",edit_instruction)
    out_dir = os.path.join(OUTPUT_ROOT, sample_id)
    os.makedirs(out_dir, exist_ok=True)
    persp_final_save = os.path.join(out_dir, "persp_edit.png")
    pano_final_save = os.path.join(out_dir, "erp_edited.png")

    # skip if already done
    if os.path.exists(pano_final_save):
        print(f"[skip] {sample_id} already processed")
        return True

    if not os.path.exists(persp_input_path):
        print(f"[warn] perspective input not found: {persp_input_path}")
        return False
    if not os.path.exists(source_erp_path):
        print(f"[warn] source erp not found: {source_erp_path}")
        return False
    

    input_image = Image.open(persp_input_path).convert("RGB")
    ori_img = pipe.image_processor.preprocess(input_image, height=SCALE*img_h, width=SCALE*img_w, resize_mode="crop")
    ori_img = ori_img.to(device=device, dtype=pipe.vae.dtype)
    ori_image_latent = pipe._encode_vae_image(image=ori_img, generator=generator)
    
    # =========================================================
    # Mask expansion using OpenCV
    # =========================================================

    mask_path = (box_persp_input_path)

    mask_np = cv2.imread(
        mask_path,
        cv2.IMREAD_GRAYSCALE
    )
    
    persp_mask = build_soft_mask_auto_fade_to_image_edge(mask_np, gamma=1) # 只用于add任务 float(0~1)

    if mask_np is None:
        raise FileNotFoundError(mask_path)

    # Match the actual perspective editing resolution.
    target_h = img_h * SCALE
    target_w = img_w * SCALE

    # 浮点数mask，不要先二值！
    mask_np = cv2.resize(
        mask_np.astype(np.float32) / 255.0,  # [0,1]
        (target_w, target_h),
        interpolation=cv2.INTER_LINEAR,  # 线性插值，保留软过渡
    )

    # 保存一份原始content mask（用于引导/注意力约束，二值）
    content_mask_bin = (mask_np > 0.5).astype(np.float32)

    mask_bin = (mask_np > 0.5).astype(np.uint8) * 255
    blend_mask = cv2.GaussianBlur(
            mask_bin.astype(np.float32) / 255.0,
            ksize=(21,21),   # 高斯核，必须是奇数：(3,3),(5,5),(7,7),(11,11)
            sigmaX=0.0        # x方向高斯标准差，sigmaY不传默认等于sigmaX
        )# 除add使用

    # cv2.imwrite(os.path.join(out_dir, "content_mask.png"), (content_mask_bin*255).astype(np.uint8))
    # cv2.imwrite(os.path.join(out_dir, "blend_mask.png"), (blend_mask*255).astype(np.uint8))
    # cv2.imwrite(os.path.join(out_dir, "add_mask.png"), (persp_mask*255).astype(np.uint8))

    print("[OK] Mask done: content_mask", content_mask_bin.shape, "blend_mask", blend_mask.shape)

    # =========================================================
    # Resize mask to latent resolution
    # =========================================================

    latent_h = target_h // 16
    latent_w = target_w // 16
    
    latent_persp_mask = np.where(persp_mask > 0.5, persp_mask, 0.0)
    pano_mask_latent = cv2.resize(
        latent_persp_mask if task.lower() == "add" else blend_mask,
        (latent_w, latent_h),
        interpolation=cv2.INTER_LINEAR,
    )
    
    mask = torch.from_numpy(
        pano_mask_latent
    )[None, None].to(
        device=device,
        dtype=torch.float32,
    )

    content_mask_latent = cv2.resize(
            # content_mask_bin,
            latent_persp_mask if task.lower() == "add" else content_mask_bin,
            (latent_w, latent_h),
            interpolation=cv2.INTER_LINEAR,
        )
    # 获取编辑区域的注意力
    cross_attn_mask_img = torch.from_numpy(content_mask_latent.reshape(-1)).to(device, dtype=torch.float32)
    
    inject_attention(pipe, latent_h=latent_h, latent_w=latent_w, pano_pos_info=cross_attn_mask_img)  

    intent_mask = (mask > 0.3).float()
    source_mask = 1.0 - intent_mask

    ws = 1.0 - mask
    wa = mask * 0.05
    wg = mask * 0.95
    # wa = mask * 0.00
    # wg = mask * 1.00

    print("[OK] Mask latent:", mask.shape)

    # =========================================================
    # 2. 再构建初始噪声和初始 latent
    # =========================================================
    noise_latent = hli_noise_and_blend(
        ori_latents=ori_image_latent, generator=generator)
            
    latents_unpacked, raw_sigmas, hli_state = prepare_hli_latents(
        pipe=pipe, noise=noise_latent,
        image_seq_len=SCALE*SCALE*img_h*img_w // 256, num_steps=num_steps, target_sigma=1.0, device=device,
        z_src=ori_image_latent,
        lam_a=0.5)
    
    
    cb = hli_callback_factory(
                ws=ws, wa=wa, wg=wg,
                z_src=ori_image_latent,         
                z_rep=ori_image_latent,          
                noise=noise_latent,
                alpha_min_base=1.0,                  
                # alpha_min_base=0.6 if task == "remove" else 0.4,  # 
                # alpha_map=alpha_map,              
                latent_h=SCALE*img_h // 16, latent_w=SCALE*img_w // 16,
                debug=True,
            )      
        
    with torch.no_grad():
        image = pipe(
                image=Image.open(persp_input_path), # 占位用的
                prompt=edit_instruction,
                height=img_h*SCALE,
                width=img_w*SCALE,
                guidance_scale=cfg,
                sigmas=raw_sigmas,
                num_inference_steps=num_steps, 
                generator=generator,
                latents=latents_unpacked,
                callback_on_step_end=cb,
                callback_on_step_end_tensor_inputs=["latents", "image_latents", "prompt_embeds", "noise_pred","latent_ids"],
                output_type="latent",
            ).images
        
    with torch.no_grad():
        image = pipe.vae.decode(image, return_dict=False)[0]
        target_img_pil = pipe.image_processor.postprocess(image, output_type="pil")[0]
    target_img_pil.save(persp_final_save)
    
    # -------- Step3: paste edited perspective back to ERP --------
    target_img = cv2.imread(persp_final_save)
    erp_img = cv2.imread(source_erp_path)
    pano_h, pano_w = erp_img.shape[:2]

    h, w = target_img.shape[:2]
    perspective_mask = np.ones((h, w), dtype=np.uint8) * 255

    mask_pano_img = build_edit_pano_img(
        target_img, source_erp_path,
        fov, np.deg2rad(theta), np.deg2rad(phi),
    )
    mask_pano = Perspec2Equirec(
        perspective_mask, np.deg2rad(fov), np.deg2rad(theta), np.deg2rad(phi),
        pano_h, pano_w, is_rad=True
    )
    edited_pano_img = blend_paste_alpha_with_mask(
        erp_img, mask_pano_img, mask_pano, feather_radius=0
    )
    cv2.imwrite(pano_final_save, edited_pano_img)

    print(f"[ok] {sample_id} finished, saved to {out_dir}")
    
    restore_original_attention(pipe)
    clear_attn_stores()
    gc.collect()
    torch.cuda.empty_cache()
    return True


def main():
    with open(JSONL_PATH, "r", encoding="utf-8") as f:
        lines = f.readlines()
    print(f"Total samples: {len(lines)}")
    for line in lines:
        line = line.strip()
        if not line:
            continue
        sample = json.loads(line)
        process_one_sample(sample)
        

if __name__ == "__main__":
    main()
