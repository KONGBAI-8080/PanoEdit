# grammar.py —— 英文指令语法辅助（冠词 / 单复数 / 介词 / 修饰词）
# 目标：把结构化槽位拼成通顺英文，避免裸拼接出现 "add painting on the wall" 这类缺冠词病句。
import re

# 不规则复数（数据集常见名词足够；其余走规则）
_IRREGULAR_PLURAL = {
    "child": "children", "person": "people", "man": "men", "woman": "women",
    "mouse": "mice", "foot": "feet", "tooth": "teeth", "leaf": "leaves",
    "shelf": "shelves", "knife": "knives", "life": "lives", "wife": "wives",
}

# 以元音开头但发辅音（用 a）：university/useful/user/union/unit/european...
_A_EXCEPTIONS = {"university", "useful", "user", "union", "unit", "european", "unicorn"}
# 以辅音开头但发元音（用 an）：hour/honest/honor...
_AN_EXCEPTIONS = {"hour", "honest", "honor", "honour"}

# 位置 -> 介词
_PREP_MAP = {
    "wall": "on", "desk": "on", "floor": "on", "ceiling": "on", "shelf": "on",
    "table": "on", "counter": "on", "sofa": "on", "bed": "on", "rug": "on",
    "corner": "in", "room": "in", "cabinet": "in", "box": "in", "drawer": "in",
    "basket": "in", "fridge": "in", "refrigerator": "in",
}


def _starts_with_vowel_sound(word):
    w = (word or "").strip().lower()
    if not w:
        return False
    if w in _AN_EXCEPTIONS:
        return True
    if w in _A_EXCEPTIONS:
        return False
    return w[0] in "aeiou"


def article(noun, definite=False, count=1):
    """返回冠词：特指/已存在物体用 the；新增用 a/an；复数省冠词。"""
    if count and int(count) > 1:
        return ""  # 复数通常无冠词（definite 时由调用方决定加 the）
    if definite:
        return "the"
    return "an" if _starts_with_vowel_sound(noun) else "a"


def pluralize(noun):
    w = (noun or "").strip()
    if not w:
        return w
    low = w.lower()
    if low in _IRREGULAR_PLURAL:
        return _IRREGULAR_PLURAL[low]
    if low.endswith("y") and len(low) > 1 and low[-2] not in "aeiou":
        return w[:-1] + "ies"
    if low.endswith(("s", "x", "z", "ch", "sh")):
        return w + "es"
    if low.endswith("f"):
        return w[:-1] + "ves"
    if low.endswith("fe"):
        return w[:-2] + "ves"
    return w + "s"


def join_modifiers(mods):
    """'red, wooden' / 'broken' -> 'red wooden'（按 opinion-material 等自然语言顺序交给标注员给定顺序）。"""
    if not mods:
        return ""
    parts = [m.strip() for m in re.split(r"[,;/]", mods) if m.strip()]
    return " ".join(parts)


def region_phrase(region, prep_override=None):
    """位置短语：'wall' -> ' on the wall'；可手动覆盖介词。空则返回 ''。"""
    if not region:
        return ""
    if prep_override:
        p = prep_override.strip().lower()
        if p in ("on", "in", "above", "below", "under", "over", "near", "beside",
                 "behind", "against", "at", "by"):
            return f" {p} the {region}"
        # 若给定的是完整短语（含 the），原样返回
        return f" {prep_override.strip()} {region}" if "the" in prep_override.lower() \
            else f" {prep_override.strip()} the {region}"
    prep = _PREP_MAP.get(region.lower(), "on")
    return f" {prep} the {region}"


def build_noun_phrase(noun, modifiers="", definite=False, count=1, article_override=None):
    """组装 'a red wooden painting' / 'the paintings' / 'red paintings'。"""
    mods = join_modifiers(modifiers)
    if not noun and not mods:
        return ""
    count = int(count or 1)
    if count > 1:
        head = f"{mods + ' ' if mods else ''}{pluralize(noun) if noun else ''}".strip()
        return ("the " + head) if definite else head
    # 冠词由名词短语首个词的发音决定（修饰词在前时取首个修饰词，而非核心名词）
    first_word = (mods.split()[0] if mods else noun) or "x"
    art = article_override.strip() if article_override else article(first_word, definite, count)
    return " ".join(p for p in (art, mods, noun) if p)
