# data_model.py —— JSONL 读写、id 生成、task_classes 读写
import json
import os


def load_task_classes(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f).get("base_classes", [])
    return []


def save_task_classes(path, classes):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"base_classes": classes}, f, ensure_ascii=False, indent=2)


def load_samples(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def append_sample(path, sample):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(sample, ensure_ascii=False) + "\n")


def load_feasibility(path):
    d = {}
    if not os.path.exists(path):
        return d
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            d[(rec["source_image_id"], rec["task"])] = rec.get("feasibility", "unjudged")
    return d


def upsert_feasibility(path, img_id, task, status):
    recs = []
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
    found = False
    for r in recs:
        if r.get("source_image_id") == img_id and r.get("task") == task:
            r["feasibility"] = status
            found = True
    if not found:
        recs.append({"source_image_id": img_id, "task": task, "feasibility": status})
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
