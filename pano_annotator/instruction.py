# instruction.py —— 英文指令模板（透视级 + ERP 全局级），基于 grammar.py 语法引擎
from grammar import build_noun_phrase, region_phrase

# 任务基类 -> 是否针对"已存在物体"（决定用 the 还是 a/an）
_DEFINITE_TASKS = {"remove", "replace", "material", "shape", "style"}


def gen_persp_instruction(task, region="", object="", target="", modifiers="",
                          count=1, article_override=None, prep_override=None):
    """透视级英文指令（基于结构化槽位组装，可手改）。"""
    obj = (object or "").strip()
    rp = region_phrase(region, prep_override)
    definite = task in _DEFINITE_TASKS
    count = int(count or 1)
    obj_phrase = build_noun_phrase(obj, modifiers, definite, count, article_override)

    if task == "remove":
        s = f"Remove {obj_phrase}{rp}."
    elif task == "add":
        s = f"Add {obj_phrase}{rp}."
    elif task == "replace":
        tgt = build_noun_phrase((target or "").strip(), "", False, 1, None)
        s = f"Replace {obj_phrase}{rp} with {tgt}." if target else f"Replace {obj_phrase}{rp}."
    elif task == "material":
        s = f"Change the material of {obj_phrase}{rp} to {target}." if target \
            else f"Change the material of {obj_phrase}{rp}."
    elif task == "shape":
        s = f"Change the shape of {obj_phrase}{rp} to {target}." if target \
            else f"Change the shape of {obj_phrase}{rp}."
    elif task == "style":
        s = f"Change the style of {obj_phrase}{rp} to {target}." if target \
            else f"Change the style of {obj_phrase}{rp}."
    else:
        # 自定义任务：通用模板
        s = f"Perform {task} on {obj_phrase}{rp}." if obj_phrase else f"Perform {task}."
        if target:
            s = s.rstrip(".") + f" to {target}."
    return s


def gen_erp_instruction(persp_instruction, region=""):
    """ERP 全局级指令：继承透视指令语义，置于整图语境（可手改）。"""
    base = (persp_instruction or "").strip()
    if not base:
        return ""
    return f"In the panorama, {base[0].lower() + base[1:]}"
