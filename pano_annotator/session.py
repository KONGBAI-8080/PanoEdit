# session.py —— 会话状态与自动落盘
import os
import cv2
import numpy as np
from data_model import (
    load_task_classes, save_task_classes, load_samples,
    load_feasibility, upsert_feasibility, append_sample,
)
from config import Cfg

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def load_rgb(path):
    img = cv2.imread(path)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class Session:
    def __init__(self, erp_dir, out_dir):
        self.erp_dir = erp_dir
        self.out_dir = out_dir
        self.images = sorted(
            [os.path.join(erp_dir, f) for f in os.listdir(erp_dir)
             if f.lower().endswith(IMG_EXT)]
        )
        self.idx = 0
        self.task_classes = load_task_classes(os.path.join(out_dir, "task_classes.json")) \
            or [{"key": k, "name": n} for k, n in Cfg.TASKS_DEFAULT]
        self.feasibility = load_feasibility(os.path.join(out_dir, "feasibility.jsonl"))
        self.samples = load_samples(os.path.join(out_dir, "samples.jsonl"))

    # ---------- 路径/标识 ----------
    def current_path(self):
        return self.images[self.idx] if 0 <= self.idx < len(self.images) else None

    def img_id(self, path=None):
        p = path or self.current_path()
        return os.path.splitext(os.path.basename(p))[0] if p else None

    def images_dir(self):
        return os.path.join(self.out_dir, "images", self.img_id())

    def base_keys(self):
        return [c["key"] for c in self.task_classes]

    # ---------- 可行性 ----------
    def feasibility_of(self, task):
        return self.feasibility.get((self.img_id(), task), "unjudged")

    def set_feasibility(self, task, status):
        iid = self.img_id()
        upsert_feasibility(os.path.join(self.out_dir, "feasibility.jsonl"),
                           iid, task, status)
        self.feasibility[(iid, task)] = status

    # ---------- 基类扩展 ----------
    def add_base_class(self, key, name):
        if any(c["key"] == key for c in self.task_classes):
            return False
        self.task_classes.append({"key": key, "name": name})
        save_task_classes(os.path.join(self.out_dir, "task_classes.json"), self.task_classes)
        return True

    # ---------- 样本 ----------
    def samples_of_current(self):
        iid = self.img_id()
        return [s for s in self.samples if s.get("source_image_id") == iid]

    def save_sample(self, sample):
        append_sample(os.path.join(self.out_dir, "samples.jsonl"), sample)
        self.samples.append(sample)
        return sample

    def save_image(self, rel_path, rgb):
        full = os.path.join(self.out_dir, rel_path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        if rgb.ndim == 2:
            cv2.imwrite(full, rgb)  # 单通道灰度掩码
        else:
            cv2.imwrite(full, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
