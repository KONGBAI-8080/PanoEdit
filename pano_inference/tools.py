import re
import numpy as np
import json
import cv2
import os
from PIL import Image
import random
from pano_utils import Perspec2Equirec

import cv2
import numpy as np


def blend_paste_alpha_with_mask(
    target_base,
    source_proj,
    valid_mask,
    feather_radius=10,
    blend_alpha=1.0,
    erode_pixels=0,
):
    """
    使用独立几何有效掩码进行全尺寸 Alpha 融合。

    Args:
        target_base:
            原始 ERP 图像，形状为 (H, W, 3)，uint8。
        source_proj:
            回投后的编辑图像，形状为 (H, W, 3)，有效区域外可以为黑色。
        valid_mask:
            与 source_proj 同步回投得到的有效区域掩码。
            可以是 (H, W) 或 (H, W, 3)，取值可以为 [0, 255] 或 [0, 1]。
            该掩码必须独立于 source_proj 的像素颜色。
        feather_radius:
            向有效区域内部羽化的距离，单位为像素。
        blend_alpha:
            整体融合强度，范围为 [0, 1]。
        erode_pixels:
            可选的向内收缩像素数。通常建议设置为 0～2。

    Returns:
        融合后的 uint8 ERP 图像。
    """
    if target_base.shape != source_proj.shape:
        raise ValueError(
            f"target_base 和 source_proj 尺寸不一致："
            f"{target_base.shape} vs {source_proj.shape}"
        )

    if valid_mask.ndim == 3:
        valid_mask = valid_mask[..., 0]

    if valid_mask.shape != target_base.shape[:2]:
        raise ValueError(
            f"valid_mask 尺寸不匹配："
            f"{valid_mask.shape} vs {target_base.shape[:2]}"
        )

    # 统一到 [0, 1]
    mask_float = valid_mask.astype(np.float32)

    if mask_float.max() > 1.0:
        mask_float /= 255.0

    mask_float = np.clip(mask_float, 0.0, 1.0)

    # 几何支持区域。不能从 source_proj 的颜色推导。
    hard_mask = (mask_float > 1e-6).astype(np.uint8)

    if cv2.countNonZero(hard_mask) == 0:
        print("警告：有效投影掩码为空")
        return target_base.copy()

    # 可选：轻微向内收缩，去除回投边缘不可靠像素
    if erode_pixels > 0:
        kernel_size = 2 * erode_pixels + 1
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        hard_mask = cv2.erode(hard_mask, kernel, iterations=1)

    # 使用内部距离变换完成羽化。
    # 与 GaussianBlur 不同，它不会把 alpha 扩散到无效区域外，
    # 因而不会把 source_proj 外部的黑色背景混进结果。
    if feather_radius > 0:
        distance = cv2.distanceTransform(
            hard_mask,
            distanceType=cv2.DIST_L2,
            maskSize=5,
        )

        feather_alpha = np.clip(
            distance / float(feather_radius),
            0.0,
            1.0,
        )
    else:
        feather_alpha = hard_mask.astype(np.float32)

    # 如果 valid_mask 本身是软掩码，则保留其空间权重。
    # 对于纯二值几何掩码，这一步没有额外影响。
    alpha = np.minimum(feather_alpha, mask_float)

    alpha *= float(np.clip(blend_alpha, 0.0, 1.0))
    alpha = alpha[..., None]

    target_float = target_base.astype(np.float32)
    source_float = source_proj.astype(np.float32)

    result = (
        target_float * (1.0 - alpha)
        + source_float * alpha
    )

    return np.clip(result, 0, 255).astype(np.uint8)


def build_edit_pano_img(persp, pano_img_path, fov, theta, phi):
    pano_img = cv2.imread(pano_img_path)
    pano_h, pano_w = pano_img.shape[:2]
    mask_pano_img = Perspec2Equirec(persp, np.deg2rad(fov), float(theta), float(phi), pano_h, pano_w, is_rad=True)
    return mask_pano_img

def get_persp_data(persp_r):
    data_file = os.listdir(persp_r)
    persp_data = {}
    for data_name in data_file:
        if data_name.endswith(".png"):
            persp_data["img_path"] = os.path.join(persp_r, data_name)
        if data_name.endswith(".json"):
            with open(os.path.join(persp_r, data_name), "r", encoding="utf-8") as f:
                json_data = json.load(f)
            if "ins" in data_name:
                persp_data["ins"] = json_data
            if "img" in data_name:
                persp_data["img_info"] = json_data
    return persp_data
         
def get_edit_dataset(root_dir):
    edit_dataset = []
    pano_img_roots = os.listdir(root_dir)
    for pano_name in pano_img_roots:
        pano_r = os.path.join(root_dir, pano_name)
        type_roots = os.listdir(pano_r)
        for type_name in type_roots:
            type_r = os.path.join(pano_r, type_name)
            persp_roots = os.listdir(type_r)
            for persp_name in persp_roots:
                persp_r = os.path.join(type_r, persp_name)
                persp_data = get_persp_data(persp_r)
                persp_data["type"] = type_name
                edit_dataset.append(persp_data)
    return edit_dataset


# ✅ PIL 转 CV2 (彩色图，最常用)
def pil_to_cv(pil_image):
    if pil_image.mode in ("RGBA", "P"):
        pil_image = pil_image.convert("RGB")
    # 1. PIL → numpy数组 (RGB格式)
    rgb_array = np.array(pil_image)
    # 2. RGB → BGR (CV2标准格式)
    cv_image = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    return cv_image

# ✅ PIL 转 CV2 (灰度图)
def pil_to_cv_gray(pil_image):
    gray_pil = pil_image.convert("L")  # 转灰度
    cv_image = np.array(gray_pil)      # 直接转数组即可
    return cv_image


# ✅ CV2 转 PIL (彩色图，最常用)
def cv_to_pil(cv_image):
    # 2. numpy数组 → PIL对象
    pil_image = Image.fromarray(cv_image)
    return pil_image

