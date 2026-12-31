<h1 align="center"> PanoEdit: Taming Rectified Flow Model for Training-Free Panorama Editing </h1>
<div align="center">
  <a href='###'><img src='https://img.shields.io/badge/ArXiv-red?logo=arxiv'></a>  &nbsp;
  <a href="https://github.com/KONGBAI-8080/PanoEdit"><img src="https://img.shields.io/badge/Code-9E95B7?logo=github"></a> &nbsp; 
  <a href='https://cloud.189.cn/t/zuIfai2MJNbq（访问码：2saw）'><img src='https://img.shields.io/badge/Model-yellow?logo=iCloud'></a> &nbsp; 
</div>

> Official PyTorch implementation of **PanoEdit**

## 📢 Updates
- **[2026.12.30]** Official code release: inference code and PanoEditData dataset are available.

## Todo
- ✅ Dataset pipeline
- ✅ Inference scripts

## Overview

 **PanoEdit** is a training-free framework that couples region-focused viewport editing with reference-conditioned ERP refinement, using spherical-distance attention modulation and timestep/latitude-adaptive reference strength to improve panoramic editing with consistent spherical structure and global coherence.

<p align="center">
  <img src="./assets/qualitative_res.png" alt="Result" style="width:90%;">
</p>
<p align="center">
  <img src="./assets/quantitative_res.png" alt="Result" style="width:90%;">
</p>


The PanoEdit pipeline consists of:
1.  **Region-Focused Perspective Editing** restricts text--visual attention to the intended region while keeping the viewport surroundings as unchanged context, producing a coarse edit that is reprojected back to the ERP domain as a reference.
2.  **Reference-conditioned ERP refinement**  uses this coarse edit as a reference with dual-adaptive scheduling to obtain a refined edited panorama with correct spherical structure and global consistency.

<p align="center">
  <img src="./assets/method.png" alt="RELO-IRR Method" style="width:80%;">
</p>


## 🚀 Quick Started
### 1. Environment Setup
Clone the repository and install dependencies:
```bash
git clone https://github.com/KONGBAI-8080/PanoEdit.git
cd PanoEdit/pano_inference

# Create conda environment
conda create -n panoedit python=3.12
conda activate panoedit
```

We test our model using torch==2.6.0 with cuda-12.6.
Install requirements:
  
``` bash
pip install -r requirements.txt
```

Install [`flash-attn`](https://github.com/Dao-AILab/flash-attention), here we provide a script to help find the pre-built wheel suitable for your system. 
    
```bash
python scripts/get_flash_attn.py
```

The script will generate a wheel name like `flash_attn-2.7.2.post1+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl`, which could be found in [the release page of flash-attn](https://github.com/Dao-AILab/flash-attention/releases).

Then you can download the corresponding pre-built wheel and install it following the instructions in [`flash-attn`](https://github.com/Dao-AILab/flash-attention).


### 2. Pretrained Models and Dataset Preparation
 **Base Diffusion Model**: `black-forest-labs/FLUX.2-klein-9B`, `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`, `Qwen/Qwen3-8B`
| Dataset |
|:--------|
| <a href='https://cloud.189.cn/t/zuIfai2MJNbq（访问码：2saw）'>PanoEditData</a> | 
| <a href='https://github.com/zhonghaoyi/SE360'>PanoEval</a> (from AAAI 2026 paper *SE360: Semantic Edit in 360° Panoramas via Hierarchical Data Construction*)  | 


### 3. Inference

Inference is performed in two sequential stages:

```bash
conda activate panoedit

# Stage 1: region-focused perspective editing -> coarse edit + ERP reference
python flux2klein_panoedit.py

# Stage 2: reference-conditioned ERP refinement -> final panorama
python pano_infer_final.py
```

## 🤗 Acknowledgement
This repo is based on [diffusers](https://github.com/huggingface/diffusers). We thank the authors for their valuable contributions to the AIGC community.


## 📄 License
This project is released under the [MIT License](LICENSE).
