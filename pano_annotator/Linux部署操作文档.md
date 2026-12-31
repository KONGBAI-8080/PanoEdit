# ERP 编辑任务样本集构建工具 · Linux 部署操作文档

本文档面向运维 / 标注负责人，说明如何在一台 Linux 服务器上部署并运行本工具（Gradio Web 应用），供多人通过浏览器标注 ERP（等距柱状投影）全景图的编辑任务样本。

---

## 1. 环境要求

| 项目 | 建议 |
|---|---|
| 操作系统 | Ubuntu 20.04 / 22.04 LTS（其他发行版类似） |
| Python | 3.10 ~ 3.12（3.13 也可，建议 3.10/3.11 兼容性最佳） |
| 内存 | ≥ 4 GB（标注数据量很大时酌情增加） |
| 磁盘 | 预留样本图片与 JSONL 空间（视项目规模） |
| 网络 | 若远程访问需开放 7860 端口，或用反向代理 / SSH 隧道 |

> 工具纯 Python，无 GPU 依赖；全景投影为 CPU 计算，无需显卡。

---

## 2. 获取代码

将整个 `pano_annotator/` 目录拷贝到服务器（例如 `/opt/pano_annotator`）。目录结构应类似：

```
pano_annotator/
├── app.py                 # 启动入口
├── ui.py                  # 界面与事件
├── config.py              # 参数配置（FOV、纬度阈值、FOV 分档等）
├── geometry.py            # ERP<->透视 投影
├── session.py             # 会话与落盘
├── data_model.py          # JSONL 读写
├── instruction.py         # 指令生成
├── grammar.py             # 指令语法
├── pano_utils.py          # 投影后端（用户提供）
├── vlm_instruction.py     # VLM 多轮编辑指令生成（可选）
├── polish.py              # 本地大模型批量润色（可选）
├── requirements.txt       # 依赖
```

---

## 3. 创建虚拟环境并安装依赖

```bash
cd /opt/pano_annotator
python3 --version          # 确认 Python 版本

# 创建并激活虚拟环境
# if you want to use Qwen3-VL-30B model within 48GB, you need to check the file "vlm_local.py" and install vLLM to use "Qwen3-VL-30B-A3B-Instruct-FP8" version.
conda create -n panoAnnotator python=3.12 -y
conda activate panoAnnotator
pip install --upgrade uv
uv pip install vllm==0.11.2 --torch-backend=auto
# more details see document card "https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct-FP8"

# 升级 pip 并安装依赖
pip install --upgrade pip
pip install -r requirements.txt
```

依赖说明（`requirements.txt`）：
- `gradio`：Web 界面框架（建议 ≥ 4.40，实测 6.x 可运行）
- `numpy`、`opencv-python`：图像处理
- `py360convert`：可选的投影后端；**若不使用可跳过**，程序会回退到内置 numpy 实现
- `requests`：本地大模型批量润色功能需要

> 若 `pip install opencv-python` 报缺少系统库，可先执行：
> `sudo apt-get update && sudo apt-get install -y python3-opencv libgl1 libglib2.0-0`
> 或改用 `pip install opencv-python-headless`。

---

## 4. 准备数据目录

程序运行时需要两个目录：

- **ERP 输入目录**：存放等距柱状投影全景图（`.jpg/.jpeg/.png/.bmp/.tif`）。
- **数据集输出目录**：程序会在这里生成 `samples.jsonl`、`subset.jsonl`、`task_classes.json`、`feasibility.jsonl` 以及 `images/` 下的大量裁剪图。

```bash
mkdir -p /data/erp_images      # 放入你的 ERP 全景图
mkdir -p /data/dataset_out     # 程序输出目录（需可写）
```

> 首次运行时输出目录会被自动创建部分子目录；建议提前建好并确认有写权限。

---

## 5. 启动服务

在已激活的虚拟环境中：

```bash
cd /opt/pano_annotator
conda activate panoAnnotator
python app.py
```

启动成功后控制台会显示：

```
* Running on local URL:  http://0.0.0.0:7860
```

在浏览器打开 `http://<服务器IP>:7860` 即可使用。

### 5.1 后台常驻运行（推荐）

避免终端关闭后服务退出，用 `nohup` 或 `screen`：

```bash
nohup python app.py > server.log 2>&1 &
# 查看日志
tail -f server.log
# 停止：找到 PID 后 kill
#   lsof -ti:7860 | xargs kill   （或 fuser -k 7860/tcp）
```

### 5.2 用 systemd 托管（生产推荐）

新建 `/etc/systemd/system/pano-annotator.service`：

```ini
[Unit]
Description=ERP Panorama Annotation Tool
After=network.target

[Service]
WorkingDirectory=/opt/pano_annotator
ExecStart=/opt/pano_annotator/venv/bin/python app.py
User=www-data
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now pano-annotator
sudo systemctl status pano-annotator
```

### 5.3 反向代理（可选，便于用域名访问 / HTTPS）

示例 Nginx 片段（将 80/443 反代到 7860），注意 Gradio 需要 `proxy_set_header` 携带正确头：

```nginx
location / {
    proxy_pass http://127.0.0.1:7860;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    # Gradio 使用 WebSocket，需开启长连接
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
}
```

> Gradio 默认 `share=False`（不生成公网隧道）。如需公网临时演示可改 `app.py` 中 `share=True`，但生产环境建议用自有域名 + 反向代理 + HTTPS。

---

## 6. 使用流程（标注人员）

1. 在「ERP 图像目录」「数据集输出目录」填入第 4 步准备好的路径，点击 **加载目录**。
2. 在左侧 ERP 全景图上**点击**设定编辑中心（自动生成透视裁剪图）。
3. 调整 **FOV**，在右侧透视图上**拖拽画矩形框**标注目标物体。
4. 填写任务基类 / 区域 / 物体 / 修饰词等，`透视指令 instruction` 与 `ERP 全局指令 erp_instruction` 会自动生成；**可直接在文本框手动修改**，确认保存时会以你改后的文本为准。
5. 点击 **✅ 确认保存样本**。保存后：
   - 「📊 全量样本统计」实时刷新（总样本数 / 高·中·低纬度 / 跨 ERP 边界 / FOV 范围正常·大·超大），用于配平数据集；
   - 「任务可行性」模块显示当前图各任务判定；
   - 「当前 ERP 的样本」列出本图已存样本（JSON）。
6. 用 **◀ 上一张 / 下一张 ▶** 切换 ERP 图。
7. 在「过滤导出子集」区按 任务 / 纬度 / 经度边界 / **FOV 范围** / 可行性 组合筛选，点击 **导出子集** 下载 `subset.jsonl`（及其关联图片）。

---

## 7. 数据产物说明

输出目录 `dataset_out/` 下：
- `samples.jsonl`：全部样本，每行一个 JSON。关键字段含 `sample_id`、`task`、`erp{theta,phi}`、`fov`、`latitude_band`、`longitude_boundary`、`fov_range`、`at_boundary`、`bbox_persp`、`bbox_erp`、`instruction`、`erp_instruction`、以及各图像 `path`。
- `subset.jsonl`：最近一次筛选导出的子集。
- `images/<源图ID>/`：透视裁剪图、FOV 掩码、ERP 子图、框掩码、以及新增的「画了 box 笔触的透视图」(`persp_boxed_*.png`) 与「框边框叠加结果图」(`persp_result_*.png`)。
- `task_classes.json` / `feasibility.jsonl`：基类任务与可行性判定。

> 样本 `samples.jsonl` 中每条记录新增 `perspective_boxed`、`perspective_result` 两个字段（路径同 `images/` 下），与 `perspective`(透视裁剪)、`box_mask`(框掩码) 并列，便于后续训练/筛选子集时区分"原始透视"、"带框透视"、"框边结果"三种图。

---

## 8. 运维注意事项（重要）

1. **改代码后必须重启进程**：Python 进程启动后会把代码载入内存，**修改 `.py` 文件不会自动生效**。部署更新时务必先停止旧进程再重新 `python app.py`（见下条）。
2. **避免端口 / 旧进程冲突**：启动前确认 7860 未被占用，且**同一台机器只跑一个实例**：
   ```bash
   # 查看并结束占用 7860 的进程
   lsof -ti:7860 | xargs -r kill
   # 或
   fuser -k 7860/tcp
   ```
   若发现界面"改了没反应 / 不更新"，多半是有**旧的 app.py 进程仍在运行并占用端口**，杀掉重启即可。
3. **权限**：输出目录需对运行用户可写；用 systemd 时 `User=` 要匹配。
4. **防火墙**：远程访问需在云厂商/系统防火墙放行 7860，或仅用 SSH 隧道：
   ```bash
   ssh -L 7860:127.0.0.1:7860 user@server-ip
   # 然后本地浏览器打开 http://127.0.0.1:7860
   ```
5. **更换端口**：编辑 `app.py` 末尾 `demo.launch(server_name="0.0.0.0", server_port=7860, ...)` 改端口后重启。
6. **本地大模型润色（可选功能）**：`polish.py` 需本机已启动 OpenAI 兼容接口（如 Ollama / vLLM），在界面「本地大模型批量润色」区填写 `base_url`、`model` 后使用，与标注流程解耦。

---

## 9. 常见问题排查

| 现象 | 可能原因 / 处理 |
|---|---|
| 启动报 `ModuleNotFoundError` | 依赖未装或装错环境；确认已 `source venv/bin/activate` 并 `pip install -r requirements.txt` |
| 浏览器打不开页面 | 检查服务是否运行、`server.log` 有无报错；确认端口/防火墙/SSH 隧道 |
| 提示端口被占用 | 按第 8.2 节清理旧进程 |
| 改了代码界面没变化 | 旧进程未重启（第 8.1、8.2 节），杀掉旧进程再启动 |
| `opencv` 导入报错 `libGL.so.1 not found` | 安装系统库：`sudo apt-get install -y libgl1 libglib2.0-0`，或改用 `opencv-python-headless` |
| 上传/保存图片失败 | 输出目录无写权限，或磁盘已满 |
| 点击/翻页"没反应" | 多为旧进程占用 + 路径被拦截导致整批渲染失败；清理旧进程并重启后通常恢复 |

---

## 10. VLM 编辑指令生成（可选功能）

本工具在「本地大模型批量润色（层 C）」之外，新增了一键 **VLM 多轮对话生成编辑指令**（层 D），用于借助视觉语言模型，根据透视图（已画框）+ 任务 + 位置参数 `(theta, phi)` 自动产出与画面强相关的编辑指令。该能力**完全可选**，不会改动既有手动编辑 / 规则自动生成 / 批量润色逻辑。

### 10.1 原理

1. 三阶段多轮对话（避免 VLM 输出单一化，例如 add 任务老是生成"添加花盆"）：
   - **识别**：让 VLM 识别标注框内物体/区域及其上下文（相邻家具、空间关系、材质、光照、风格）。
   - **追问**：按任务类型再问 2~3 个合理候选（replace→可替换成什么；add→可添加什么；remove→能否删除……）。
   - **终指令**：综合前述信息，输出最终编辑指令，且必须绑定画面其他信息（如"两张桌子之间"），与图片强相关。
2. `system_prompt` 由 `vlm_instruction.build_system_prompt(task, region, obj, target, theta, phi, has_text_prompt)` 自适应生成（内置各任务模板）。
3. 可选 `text_prompt`（界面"透视指令 instruction"文本框里已填内容）作为风格/意图参考传入，但不强制照抄。

### 10.2 前置依赖

- 任意 **OpenAI 兼容的视觉对话端点**：如本地部署的 Qwen-VL / GLM-4V（经 vLLM 或 Ollama 暴露 `/v1`）、或云端 GPT-4o 等。
- Python 依赖：`Pillow`（已加入 `requirements.txt`）、`requests`、`numpy`、`opencv-python`。
- 联网可达该端点（远程模型需配置 API Key；本地模型 Key 可填 `not-needed`）。

### 10.3 界面操作

界面底部「🪄 VLM 编辑指令生成」区：
1. 填 `VLM 端点`（如 `http://localhost:11434/v1`）、`API Key`、`模型名`（如 `qwen2.5-vl:7b`）。
2. 先在 ERP 上点击取景、设 FOV、在右侧透视图画框（与正常标注一致）。
3. 点「🪄 用 VLM 生成编辑指令」——多轮对话完成后，结果会**回填**到上方"透视指令 instruction / ERP 全局指令 erp_instruction"两个文本框。
4. 生成结果仍可手动修改；点「✅ 确认保存样本」时优先采用文本框里的值（与既有逻辑一致，不破坏手动编辑）。

### 10.4 自定义 / 二次开发

- 任务模板在 `vlm_instruction.TASK_TEMPLATES` 中集中维护，新增任务类型只需加一条 `intent/followup/final` 三件套。
   - 若你已有自研 VLM 客户端，只要其对象实现 `model.run(messages)`（messages 遵循 `{"role","content":[{"type":"image"/"text",...}]}` 结构），即可直接传给 `instruction_generation()` / `generate_instruction_pipeline()`，无需改动 UI。

### 10.5 接入本地部署的 vLLM 模型（如 Qwen3-VL）

除 OpenAI 兼容端点外，本工具原生兼容**任意实现了 `run(messages)` 的本地模型对象**，无需走网络端点。典型场景：你在本地用 vLLM 部署了 Qwen3-VL（30B/8B 等），模型对象 `run(messages)` 直接消费本工具产出的 messages schema。

- 本工具产出的 `messages` 结构（与你的 `Qwen3VL.run` 输入一致）：
  ```python
  [{"role":"system","content":[{"type":"text","text":system_prompt}]},
   {"role":"user","content":[{"type":"image","image":<PIL.Image>},
                             {"type":"text","text":<提示词>}]}]
  ```
- 接入步骤：
  1. 复制 `vlm_local.py.example` 为 `vlm_local.py`，按需修改 `get_model()` 里的 **模型路径 / 加载参数**（已内置一份 Qwen3VL 模板，含 `init_process / init_sampling_params / init_llm / run` 及 `prepare_inputs_for_vllm` 把 messages 转成 vLLM 多模态输入）。
  2. 在界面「VLM 编辑指令生成」区，把 **VLM 后端** 选为 `local`（端点/Key/模型名留空即可）。
  3. 点「🪄 用 VLM 生成编辑指令」——首次会加载模型（单例，之后复用），多轮对话结果照常回填到指令框。
- 注意：本地模型在 **Gradio 同一进程内**加载，会占用显存；模型路径可用环境变量 `VLM_LOCAL_MODEL` 覆盖。若你已有自己的 `prepare_inputs_for_vllm` / 模型类，直接替换 `vlm_local.py` 中对应实现即可，只要 `get_model()` 返回的对象有 `run(messages)`。

---

> 文档适用版本：本仓库 `pano_annotator` 当前主干。如 `app.py` 启动参数或目录约定有调整，以代码为准。
