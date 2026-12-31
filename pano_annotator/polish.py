# polish.py —— 层 C：本地大模型批量润色指令（标注后离线批量，不依赖云接口）
#
# 设计：标注时只产出"规则英文指令 + 结构化字段"；本模块在收完一批后，
# 调用本地已下载的模型（OpenAI 兼容端点 / Ollama 原生端点）把指令润色成地道英文，
# 写回 samples.jsonl 的 instruction_llm / erp_instruction_llm。
# 并发批量调用，标注过程零延迟。
import json
import os
import argparse
import concurrent.futures as cf
import requests


def build_prompt(sample):
    """从结构化字段拼装给本地模型的 prompt。"""
    task = sample.get("task") or sample.get("task_base") or ""
    obj = sample.get("object_name", "") or ""
    mods = sample.get("modifiers", "") or ""
    region = sample.get("region_name", "") or ""
    target = sample.get("target", "") or ""
    draft = sample.get("instruction", "") or ""
    fields = (f"Task: {task}. Object: {obj}. Modifiers: {mods}. "
              f"Region: {region}. Target: {target}.")
    sys_msg = ("You are a meticulous copy editor for an image-editing dataset. "
               "Given structured fields describing an edit on an equirectangular panorama, "
               "produce ONE natural, grammatically correct English editing instruction and the "
               "corresponding full-image instruction. Respond with JSON only: "
               '{"persp": str, "erp": str}.')
    user_msg = f"{fields}"
    if draft:
        user_msg += f' Existing draft (may be ungrammatical, improve it): "{draft}".'
    user_msg += " Return JSON only."
    return sys_msg, user_msg


def _call_openai(base_url, model, sys_msg, user_msg, temperature, api_key="not-needed", timeout=90):
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": sys_msg},
                     {"role": "user", "content": user_msg}],
        "temperature": temperature,
        "response_format": {"type": "json_object"},
    }
    r = requests.post(url, json=payload,
                     headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout)
    r.raise_for_status()
    content = r.json()["choices"][0]["message"]["content"]
    return json.loads(content)


def _call_ollama(base_url, model, sys_msg, user_msg, temperature, timeout=90):
    # base_url 形如 http://localhost:11434 或 .../v1 -> 取根
    root = base_url.replace("/v1", "").rstrip("/")
    url = root + "/api/chat"
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": sys_msg},
                     {"role": "user", "content": user_msg}],
        "temperature": temperature,
        "format": "json",
        "stream": False,
    }
    r = requests.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    content = r.json()["message"]["content"]
    return json.loads(content)


def call_llm(base_url, model, backend, sys_msg, user_msg, temperature=0.3):
    if backend == "ollama":
        return _call_ollama(base_url, model, sys_msg, user_msg, temperature)
    return _call_openai(base_url, model, sys_msg, user_msg, temperature)


def _ok(sample, filt):
    if not filt:
        return True
    if filt.get("task") not in (None, "ALL") and \
       sample.get("task_base") != filt["task"] and sample.get("task") != filt["task"]:
        return False
    if filt.get("latitude_band") not in (None, "ALL") and \
       sample.get("latitude_band") != filt["latitude_band"]:
        return False
    if filt.get("longitude_boundary") not in (None, "ALL") and \
       sample.get("longitude_boundary") != filt["longitude_boundary"]:
        return False
    if filt.get("feasibility") not in (None, "ALL") and \
       sample.get("feasibility") != filt["feasibility"]:
        return False
    return True


def polish_samples(path, base_url, model, backend="openai", workers=8,
                   temperature=0.3, filters=None, apply=False):
    """读取 samples.jsonl，批量润色并写回。返回 (ok, total)。"""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    todo = [r for r in rows if _ok(r, filters)]
    total = len(todo)

    def work(r):
        try:
            sys_msg, user_msg = build_prompt(r)
            out = call_llm(base_url, model, backend, sys_msg, user_msg, temperature)
            r["instruction_llm"] = (out.get("persp") or "").strip()
            r["erp_instruction_llm"] = (out.get("erp") or "").strip()
            if apply:
                r["instruction"] = r["instruction_llm"]
                r["erp_instruction"] = r["erp_instruction_llm"]
            r["polish_status"] = "ok"
        except Exception as e:  # 单条失败不影响整体
            r["polish_status"] = f"error: {e}"
        return r

    if total == 0:
        return 0, 0

    with cf.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        polished = list(ex.map(work, todo))

    # 写回：用 polished 替换原 rows 中同 sample_id 的记录
    by_id = {r.get("sample_id"): r for r in polished}
    new_rows = []
    for r in rows:
        sid = r.get("sample_id")
        new_rows.append(by_id.get(sid, r))
    with open(path, "w", encoding="utf-8") as f:
        for r in new_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_ok = sum(1 for r in polished if r.get("polish_status") == "ok")
    return n_ok, total


def main():
    ap = argparse.ArgumentParser(description="批量用本地模型润色 ERP 编辑指令")
    ap.add_argument("--input", default="samples.jsonl")
    ap.add_argument("--base-url", default=None, help="本地 OpenAI 兼容端点，如 http://localhost:11434/v1")
    ap.add_argument("--model", default=None)
    ap.add_argument("--backend", default=None, choices=["openai", "ollama"])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--task", default="ALL")
    ap.add_argument("--lat", default="ALL")
    ap.add_argument("--lon", default="ALL")
    ap.add_argument("--feas", default="ALL")
    ap.add_argument("--apply", action="store_true", help="直接覆盖 instruction 字段")
    args = ap.parse_args()

    from config import Cfg
    base_url = args.base_url or Cfg.LOCAL_LLM_BASE_URL
    model = args.model or Cfg.LOCAL_LLM_MODEL
    backend = args.backend or Cfg.LOCAL_LLM_BACKEND
    workers = args.workers or Cfg.LOCAL_LLM_WORKERS
    temperature = args.temperature if args.temperature is not None else Cfg.LOCAL_LLM_TEMPERATURE
    filters = {"task": args.task, "latitude_band": args.lat,
               "longitude_boundary": args.lon, "feasibility": args.feas}

    ok, total = polish_samples(args.input, base_url, model, backend,
                               workers, temperature, filters, args.apply)
    print(f"polished {ok}/{total} samples -> {args.input}")


if __name__ == "__main__":
    main()
