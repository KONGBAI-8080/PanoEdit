# vlm_instruction.py —— 用 VLM（视觉语言模型）生成编辑指令（Request C / 续：英文标准化 + 位置感知 + 结构化输出）
#
# 设计目标：
#   1. 全英文、规范化：system_prompt、任务定义、指令格式、VLM 输出均为英文，且与用户给定的
#      task_define / ins_form / ins_res_form 模板对齐。
#   2. 位置感知（修复"墙上图画被换成另一幅画 / 换成地上花瓶"这类错误）：多轮追问时强制要求
#      候选物体必须与该标注的"空间位置 + 挂载方式"物理一致（墙挂 -> 只能墙挂物；
#      地面 -> 只能落地物；台面 -> 只能摆件），且替换/改纹/改形的目标必须与源不同类。
#   3. 结构化输出：终指令让 VLM 输出 ins_res_form 形状的 JSON（含 task / instruction /
#      target_object 等），便于直接沉淀进数据集。
#   4. 后端无关：generate_instruction_pipeline / instruction_generation 只调用 model.run(messages)，
#      任何实现了 run(messages) 的模型（OpenAI 兼容端点 / 本地 vLLM 的 Qwen3VL 等）都能直接喂入。
#
# 与用户给定接口的对应关系：
#   instruction_generation(model, system_prompt, text_prompt, pers_img)
#       message = [
#           {"role":"system", "content":[{"type":"text","text":system_prompt}]},
#           {"role":"user",   "content":[{"type":"image","image":pers_img},
#                                        {"type":"text","text":text_prompt}]},
#       ]
#       return model.run(message)
import base64
import io
import json
import re

import numpy as np
import cv2


# ---------------- 任务定义 / 指令格式 / 结果格式（用户给定，英文标准化）----------------
# 任务显示名（用于 prompt 与结果 JSON 的 task 字段）
TASK_DEFINE = {
    "Add": "Add a new, plausible object to a specific location. The object must match scene context, scale, perspective, and lighting.",
    "Remove": "Remove one non-essential, clearly visible object from the scene. The removal should not break scene logic.",
    "Replace": "Replace one source object with a different kind of object.",
    "Pattern Replacement": "Replace the pattern or texture of one object with a distinct different pattern. The object must have a visible pattern (e.g., striped, floral, plaid, solid, etc.).",
    "Shape Adjustment": "Change the shape of one object to another plausible, clearly different shape.",
}
INS_FORM = {
    "Add": "add [target object] [location]",
    "Remove": "remove [source object] [location]",
    "Replace": "replace [source object] [location] with [target object]",
    "Pattern Replacement": "change the pattern of [current pattern] [specific object] [location] to [target pattern]",
    "Shape Adjustment": "change the shape of [current shape] [specific object] [location] to [target shape]",
}
INS_RES_FORM = {
    "Add": '[{"task": "Add", "instruction":"...", "target_object": "..."}]',
    "Remove": '[{"task": "Remove", "instruction":"...", "target_object": "..."}]',
    "Replace": '[{"task": "Replace", "instruction":"...", "source_object":"...","target_object": "..."}]',
    "Pattern Replacement": '[{"task": "Pattern Replacement", "instruction":"...", "target_object": "..."}]',
    "Shape Adjustment": '[{"task": "Shape Adjustment", "instruction":"...", "target_object": "..."}]',
}
# 内部任务 key -> 标准化英文任务名
TASK_KEY_TO_NAME = {
    "add": "Add", "remove": "Remove", "replace": "Replace",
    "material": "Pattern Replacement", "shape": "Shape Adjustment",
    "style": "Pattern Replacement",
}
# 自定义任务名 / 未匹配时的兜底
DEFAULT_DEFINE = "Edit the annotated region in a plausible way that matches the scene context, scale, perspective, and lighting."
DEFAULT_FORM = "edit [source object] [location] to [target object]"
DEFAULT_RES = '[{"task": "Edit", "instruction":"...", "target_object": "..."}]'


def task_display_name(task_key):
    if not task_key:
        return "Edit"
    return TASK_KEY_TO_NAME.get(str(task_key).strip().lower(), str(task_key).strip())


# ---------------- 工具 ----------------
def pil_from(img):
    """把 PIL.Image / numpy 数组统一转成 RGB PIL.Image（VLM 输入用）。"""
    from PIL import Image
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, np.ndarray):
        arr = img.astype("uint8")
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(arr)
    raise ValueError("pers_img 需为 PIL.Image 或 numpy 数组")


def _pil_to_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _as_text(out):
    """兼容 model.run 返回 str 或 dict 两种情况。"""
    if isinstance(out, str):
        return out
    if isinstance(out, dict):
        if "content" in out:
            return str(out["content"])
        if "choices" in out and out["choices"]:
            return str(out["choices"][0].get("message", {}).get("content", ""))
    return str(out)


def _parse_json_block(text):
    """从 VLM 文本中抽取 JSON（兼容 ```json 围栏 / 裸 JSON / 数组），返回 dict。"""
    if not text:
        return {}
    s = text.strip()
    if "```" in s:
        m = re.search(r"```(?:json)?\s*(.*?)```", s, re.DOTALL)
        if m:
            s = m.group(1).strip()
    try:
        obj = json.loads(s)
    except Exception:
        m = re.search(r"(\{.*\}|\[.*\])", s, re.DOTALL)
        if not m:
            return {}
        try:
            obj = json.loads(m.group(1))
        except Exception:
            return {}
    if isinstance(obj, list):
        obj = obj[0] if obj else {}
    return obj if isinstance(obj, dict) else {}


# ---------------- 自适应 system_prompt（英文）----------------
def build_system_prompt(task, region="", obj="", target="",
                        theta=0.0, phi=0.0, has_text_prompt=False):
    """给定任务参数，自适应生成英文 system_prompt（含任务定义 / 位置 / 指令格式 / 结果 JSON 格式）。"""
    name = task_display_name(task)
    define = TASK_DEFINE.get(name, DEFAULT_DEFINE)
    ins_form = INS_FORM.get(name, DEFAULT_FORM)
    res_form = INS_RES_FORM.get(name, DEFAULT_RES)
    ctx = []
    if region and str(region).strip():
        ctx.append(f"region_name={region}")
    if obj and str(obj).strip():
        ctx.append(f"source_object={obj}")
    if target and str(target).strip():
        ctx.append(f"target_object={target}")
    ctx_note = ("Known structured info: " + "; ".join(ctx) + ".") if ctx else "No extra structured info."
    ref_note = (
        "A reference editing hint (text_prompt) is provided as style/intent reference; do NOT copy it verbatim."
        if has_text_prompt else
        "No reference hint; generate directly from the image.")
    return (
        "You are a professional annotation assistant for an image-editing dataset of equirectangular (360°) panoramas. "
        "You write precise, standardized editing instructions.\n"
        f"Current editing task: {name}.\n"
        f"Task definition: {define}\n"
        f"The annotated region is in the panorama at longitude theta={float(theta):.1f}°, latitude phi={float(phi):.1f}°.\n"
        f"{ctx_note}\n{ref_note}\n"
        "MANDATORY RULES for every instruction you produce:\n"
        "1. Anchor the instruction to the EXACT spatial location and physical context visible in the image "
        "(on the wall / on the floor / on a tabletop / in a corner / on the ceiling; wall-mounted vs freestanding vs surface-resting). "
        "The location determines what is plausible.\n"
        "2. The edit target MUST be physically appropriate for that exact location and mounting. "
        "Examples: wall-mounted region -> only wall items (wall clock, TV, air conditioner, mirror, wall shelf); "
        "floor region -> only floor-standing items (floor lamp, plant pot, rug); "
        "tabletop -> only surface items (desk lamp, book, cup). Never propose an object that cannot exist at that location.\n"
        "3. For Replace / Pattern Replacement / Shape Adjustment, the new object/category MUST differ from the source "
        "(do NOT replace a picture with another picture; do NOT keep the same pattern/shape).\n"
        "4. Match the scene's scale, perspective, and lighting.\n"
        f"5. Follow the required instruction format exactly: {ins_form}.\n"
    )


# ---------------- 单轮接口（用户给定签名）----------------
def instruction_generation(model, system_prompt, text_prompt, pers_img):
    """与用户给定接口完全一致：system + (image, text) -> model.run(messages)。"""
    pers_img = pil_from(pers_img)
    content = [{"type": "image", "image": pers_img}]
    if text_prompt and str(text_prompt).strip():
        content.append({"type": "text", "text": str(text_prompt)})
    else:
        content.append({"type": "text", "text": "Please generate the editing instruction per the system settings."})
    message = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": content},
    ]
    return model.run(message)


# ---------------- 多轮流水：识别 -> 位置感知追问 -> 结构化终指令 ----------------
def _followup_prompt(name, ident):
    loc_hint = f"(Source identification: {ident})" if ident else ""
    if name == "Replace":
        return (
            "Step 2 (Replace task): Propose 2-3 candidate REPLACEMENT objects.\n"
            "STRICT RULES:\n"
            "- Each candidate MUST be a DIFFERENT category from the source "
            "(do NOT replace a picture with another picture, a chair with another chair).\n"
            "- Each candidate MUST be physically appropriate for the SAME location and mounting as the source. "
            "If wall-mounted -> only wall items (wall clock, TV, air conditioner, mirror, wall shelf); "
            "if floor -> only floor-standing items (floor lamp, plant pot, rug); "
            "if tabletop -> only surface items (lamp, book, cup). "
            "Do NOT propose items that belong to a different location (no floor vases for a wall, no wall items for the floor).\n"
            "- Match scale, perspective, lighting.\n" + loc_hint)
    if name == "Add":
        return (
            "Step 2 (Add task): Propose 2-3 candidate objects to ADD at that location.\n"
            "STRICT RULES:\n"
            "- Each candidate MUST be physically appropriate for that exact location and mounting "
            "(wall region -> wall-mounted only; floor -> floor-standing only; tabletop -> surface-resting only).\n"
            "- Diversify: do NOT always suggest the same generic object (avoid overusing 'potted plant').\n"
            "- Match scale, perspective, lighting.\n" + loc_hint)
    if name == "Remove":
        return (
            "Step 2 (Remove task): Decide whether this object can be removed without breaking scene logic. "
            "State what the location should revert to (e.g., bare wall, empty floor, cleared tabletop). Keep it plausible.\n"
            + loc_hint)
    if name == "Pattern Replacement":
        return (
            "Step 2 (Pattern Replacement): The object must have a visible pattern. "
            "Propose 2-3 DISTINCT target patterns (e.g., change floral to plaid, striped to solid, dotted to geometric). "
            "The target pattern must be plausible for that object and location.\n" + loc_hint)
    if name == "Shape Adjustment":
        return (
            "Step 2 (Shape Adjustment): Propose 2-3 distinctly different but plausible shapes for that object, "
            "appropriate to its location and function.\n" + loc_hint)
    return ("Step 2: Propose 2-3 plausible edit candidates appropriate for the identified location and context.\n"
            + loc_hint)


def generate_instruction_pipeline(model, *, task, region="", obj="", target="",
                                  theta=0.0, phi=0.0, pers_img, text_prompt=None):
    """多轮对话生成最终编辑指令，返回 (final_instruction:str, transcript:list, vlm_result:dict)。

    transcript: [("identify", text), ("followup", text), ("final", raw_text)]，便于 UI 展示中间过程。
    vlm_result: 解析后的 ins_res_form 字典（含 instruction / target_object / source_object 等），供持久化。
    """
    persp = pil_from(pers_img)
    name = task_display_name(task)
    ins_form = INS_FORM.get(name, DEFAULT_FORM)
    res_form = INS_RES_FORM.get(name, DEFAULT_RES)
    sys0 = build_system_prompt(task, region, obj, target, theta, phi, bool(text_prompt))
    ref_text = (f"\nReference editing hint (style/intent reference, do not copy verbatim): {text_prompt}"
                if text_prompt and str(text_prompt).strip() else "")

    # 第 1 轮：识别标注物体/区域 + 位置/挂载方式
    identify_text = (
        "Step 1: Identify the object/region inside the bounding box. Report concisely:\n"
        "- source object (what it is and its category)\n"
        "- exact spatial location and how it is mounted/supported "
        "(e.g., wall-mounted at eye level, freestanding on the floor, resting on a tabletop, in a corner, on the ceiling)\n"
        "- any visible pattern/shape if relevant\n"
        "Only output this identification. Do not write an instruction yet.\n"
        "Respond in plain natural-language sentences. Do NOT output JSON."
    )
    identify_msg = [
        {"role": "system", "content": [{"type": "text", "text": sys0}]},
        {"role": "user", "content": [{"type": "image", "image": persp},
                                     {"type": "text", "text": identify_text}]},
    ]
    ident = _as_text(model.run(identify_msg)).strip()

    # 第 2 轮：位置感知的任务专项追问
    followup_text = _followup_prompt(name, ident) + ref_text + (
        "\nRespond in plain natural-language sentences describing your candidates. Do NOT output JSON.")
    followup_msg = [
        {"role": "system", "content": [{"type": "text", "text": sys0}]},
        {"role": "user", "content": [{"type": "image", "image": persp},
                                     {"type": "text", "text": followup_text}]},
    ]
    follow = _as_text(model.run(followup_msg)).strip()

    # 第 3 轮：结构化终指令（ins_res_form 形状 JSON）
    final_text = (
        f"Step 3: Produce the FINAL editing instruction.\n"
        f"- Output ONLY a JSON object with this exact schema: {res_form}\n"
        f"- The 'instruction' field MUST follow the format: {ins_form} "
        f"(fill placeholders with the real location from Step 1 and the best candidate from Step 2; "
        f"the target must differ from the source category and be location-appropriate).\n"
        f"- No extra text outside the JSON.\n"
        f"Step 1 identification: {ident}\nStep 2 candidates: {follow}"
    )
    final_msg = [
        {"role": "system", "content": [{"type": "text", "text": sys0}]},
        {"role": "user", "content": [{"type": "image", "image": persp},
                                     {"type": "text", "text": final_text}]},
    ]
    final_raw = _as_text(model.run(final_msg)).strip()
    res = _parse_json_block(final_raw)
    final_instr = (res.get("instruction") or "").strip() or final_raw  # 解析失败则回退为原始文本
    transcript = [("identify", ident), ("followup", follow), ("final", final_raw)]
    return final_instr, transcript, res


# ---------------- VLM 模型封装（OpenAI 兼容 /v1/chat/completions）----------------
class OpenAICompatVLM:
    """把用户给定的 messages schema（含 {"type":"image"/"text", ...}）转换成
    OpenAI 视觉接口所需的 wire 格式，并调用 /chat/completions。

    支持：Qwen-VL / GLM-4V / GPT-4V / 本地 vLLM / Ollama 暴露的 OpenAI 兼容端点。
    """

    def __init__(self, base_url, api_key="not-needed", model_name="", timeout=120):
        self.url = str(base_url).rstrip("/") + "/chat/completions"
        self.api_key = api_key or "not-needed"
        self.model_name = model_name
        self.timeout = timeout

    def run(self, messages):
        import requests  # 延迟导入，避免无网络环境也能启动
        wire = self._to_wire(messages)
        payload = {
            "model": self.model_name,
            "messages": wire,
            "temperature": 0.4,
        }
        r = requests.post(self.url, json=payload,
                         headers={"Authorization": f"Bearer {self.api_key}"},
                         timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"]

    @staticmethod
    def _to_wire(messages):
        out = []
        for m in messages:
            role = m.get("role")
            content = m.get("content", [])
            parts = []
            for c in content:
                if c.get("type") == "text":
                    parts.append({"type": "text", "text": c.get("text", "")})
                elif c.get("type") == "image":
                    img = pil_from(c.get("image"))
                    b64 = _pil_to_b64(img)
                    parts.append({"type": "image_url",
                                  "image_url": {"url": f"data:image/png;base64,{b64}"}})
            out.append({"role": role, "content": parts})
        return out
