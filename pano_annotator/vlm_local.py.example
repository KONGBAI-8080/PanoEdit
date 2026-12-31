# vlm_local.py.example —— 本地 VLM 模型接入模板（复制本文件为 vlm_local.py 并填好模型路径即可）
#
# 设计：vlm_instruction.py 里的 generate_instruction_pipeline / instruction_generation 只依赖
#       model.run(messages) 这一个接口，与具体后端无关。本文件演示如何把你在本地用 vLLM 部署的
#       模型（如 Qwen3-VL）接进来——只要你的模型对象实现了 run(messages)，UI 选 "local" 后端即可直接用，
#       无需走 OpenAI 兼容端点。
#
# 下面直接采用你给的 Qwen3VL 类（已把 @staticmethod 伪标记还原成正常 Python 写法）。
# 若你已有自己的 prepare_inputs_for_vllm / 模型类，把本文件相应部分替换成你的实现即可，
# 只要保留 get_model() 返回「实现了 run(messages) 的模型对象」即可。
import os
import numpy as np
from PIL import Image


def _to_pil(img):
    """把 message 里的 image 字段统一成 PIL.Image（vLLM/Qwen 处理器需要）。"""
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, np.ndarray):
        return Image.fromarray(img.astype("uint8")).convert("RGB")
    # 路径或 URL 字符串：交给处理器自行读取
    return img


def prepare_inputs_for_vllm(messages, processor):
    """把 vlm_instruction 的 message schema 转成 vLLM 多模态输入。

    message schema（本模块产出）：
        [{"role": "system", "content": [{"type": "text", "text": ...}]},
         {"role": "user",   "content": [{"type": "image", "image": <PIL/numpy/路径>},
                                        {"type": "text", "text": ...}]}]
    返回的 dict 可直接交给 vLLM 的 llm.generate([...], ...)：
        {"prompt": <chat template 后的文本>, "multi_modal_data": {"image": [<PIL>, ...]}}
    """
    chat = []
    for m in messages:
        role = m.get("role")
        parts = []
        for c in m.get("content", []):
            if c.get("type") == "text":
                parts.append({"type": "text", "text": c.get("text", "")})
            elif c.get("type") == "image":
                parts.append({"type": "image", "image": _to_pil(c.get("image"))})
        chat.append({"role": role, "content": parts})

    prompt = processor.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True
    )
    images = [p["image"] for turn in chat for p in turn["content"]
              if p.get("type") == "image"]
    if images:
        return {"prompt": prompt, "multi_modal_data": {"image": images}}
    return {"prompt": prompt}


class Qwen3VL:
    def __init__(self, processor, llm, sampling_params):
        self.processor = processor
        self.llm = llm
        self.sampling_params = sampling_params

    @staticmethod
    def init_process(model_path):
        from transformers import AutoProcessor
        return AutoProcessor.from_pretrained(model_path)

    @staticmethod
    def init_sampling_params(temperature=0, max_tokens=1024, top_k=-1, stop_token_ids=None):
        from vllm import SamplingParams
        return SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            top_k=top_k,
            stop_token_ids=stop_token_ids or [],
        )

    @staticmethod
    def init_asyncllm(model_path, trust_remote_code=True, gpu_memory_utilization=0.95,
                      enforce_eager=True, tensor_parallel_size=None, max_model_len=8192, seed=0):
        import torch
        from vllm import AsyncLLM, AsyncEngineArgs
        if tensor_parallel_size is None:
            tensor_parallel_size = torch.cuda.device_count()
        engine_args = AsyncEngineArgs(
            model=model_path,
            trust_remote_code=trust_remote_code,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=enforce_eager,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            seed=seed,
        )
        return AsyncLLM.from_engine_args(engine_args)

    @staticmethod
    def init_llm(model_path, trust_remote_code=True, gpu_memory_utilization=0.95,
                 enforce_eager=False, tensor_parallel_size=None, max_model_len=8192, seed=0):
        import torch
        from vllm import LLM
        if tensor_parallel_size is None:
            tensor_parallel_size = torch.cuda.device_count()
        return LLM(
            model=model_path,
            trust_remote_code=trust_remote_code,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=enforce_eager,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            seed=seed,
        )

    def run(self, messages):
        # messages: 单条对话（list of {role, content:[{type, ...}]}）
        inputs = [prepare_inputs_for_vllm(messages, self.processor)]
        outputs = self.llm.generate(inputs, sampling_params=self.sampling_params, use_tqdm=False)
        return outputs[0].outputs[0].text


# ---------------- 单例工厂（UI 选 local 后端时调用）----------------
_MODEL = None


def get_model():
    """返回本地 VLM 单例（首次调用时加载模型，之后复用，避免重复占显存）。"""
    global _MODEL
    if _MODEL is None:
        # ↓↓↓ 按需修改成你的本地模型路径 / 加载参数 ↓↓↓
        MODEL_NAME = os.environ.get("VLM_LOCAL_MODEL", "/data/wyh/Qwen3-VL-30B-A3B-Instruct-FP8")
        print(f"[vlm_local] 正在加载本地 VLM：{MODEL_NAME}")
        processor = Qwen3VL.init_process(MODEL_NAME)
        llm = Qwen3VL.init_llm(MODEL_NAME)
        sampling_params = Qwen3VL.init_sampling_params()
        _MODEL = Qwen3VL(processor, llm, sampling_params)
        print("[vlm_local] 本地 VLM 加载完成")
    return _MODEL
