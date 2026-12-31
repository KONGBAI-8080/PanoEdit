# config.py —— 集中配置（可调参数）
import os


class Cfg:
    # 透视裁剪默认边长（正方形）
    PERSP_SIZE = 512

    # FOV
    FOV_DEFAULT = 90
    FOV_MIN, FOV_MAX = 30, 150

    # FOV 范围分档阈值（度），用于均衡采样统计与子集筛选
    #   正常 normal:      fov <= FOV_NORMAL_MAX
    #   大   large:       FOV_NORMAL_MAX < fov <= FOV_LARGE_MAX
    #   超大 extra_large: fov >  FOV_LARGE_MAX
    FOV_NORMAL_MAX = 90
    FOV_LARGE_MAX = 120

    # 纬度对称分带阈值（按 |phi|，单位度）
    LAT_HIGH_TH = 45   # |phi| > 45 -> high
    LAT_MID_TH = 15    # 15 < |phi| <= 45 -> mid ; <=15 -> low

    # 视锥绘制
    CONE_COLOR = (255, 255, 0)   # RGB 黄色
    POINT_COLOR = (255, 0, 0)    # RGB 红色
    POINT_R = 8

    # 初始基类任务（与 task_classes.json 初始化一致）
    TASKS_DEFAULT = [
        ("remove", "移除"),
        ("add", "添加"),
        ("replace", "替换"),
        ("material", "材质替换"),
        ("shape", "形状改变"),
        ("style", "风格变化"),
    ]

    # 指令语言（目前统一英文）
    INSTR_LANG = "en"

    # ---------- 本地大模型批量润色（层 C）----------
    # 对接本地已下载模型，支持 OpenAI 兼容接口（Ollama/vLLM/llama.cpp-server 均提供）
    # 或通过 Ollama 原生接口。无需任何云 API。
    LOCAL_LLM_BASE_URL = "http://localhost:11434/v1"   # 本地 OpenAI 兼容端点
    LOCAL_LLM_MODEL = "qwen2.5:7b"                    # 你本地下载的模型名
    LOCAL_LLM_BACKEND = "openai"                       # "openai" | "ollama"
    LOCAL_LLM_WORKERS = 8                             # 并发批处理线程数
    LOCAL_LLM_TEMPERATURE = 0.3

    # ---------- VLM 编辑指令生成（Request C 需求二）----------
    # 任意 OpenAI 兼容的视觉对话端点（Qwen-VL / GLM-4V / GPT-4V / 本地 vLLM /
    # Ollama 暴露的 /v1 端点均可）。无需云 API 也能用本地 VL 模型。
    VLM_BASE_URL = "http://localhost:11434/v1"
    VLM_MODEL = "qwen2.5-vl:7b"


# 投影后端选择：优先 py360convert，否则使用内置 numpy 实现
def get_projection_backend():
    try:
        import py360convert  # noqa: F401
        return "py360convert"
    except Exception:
        return "numpy"
