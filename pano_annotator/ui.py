# ui.py -- Gradio UI and event bindings (all stages)
import os
import re
import json
import tempfile
import shutil
import datetime

import numpy as np
import gradio as gr
import cv2

from config import Cfg
from geometry import (
    click_to_sphere, sphere_to_erp_pixel, equirect_to_persp,
    persp_to_erp_mask, draw_cones, bbox_persp_to_erp,
    crop_erp_region, latitude_band, longitude_boundary,
)
from instruction import gen_persp_instruction, gen_erp_instruction
from session import Session, load_rgb


# ---------------- Utilities ----------------
def editor_val(arr):
    """Build an ImageEditor value (background + empty layers)."""
    if arr is None:
        return None
    return {"background": arr, "layers": [], "composite": arr}


def parse_boxes(editor_value, proj_w, proj_h):
    """Parse rectangle boxes (pixel xywh) from an ImageEditor return value."""
    if editor_value is None:
        return []
    layers = []
    if isinstance(editor_value, dict):
        layers = editor_value.get("layers") or []
    elif isinstance(editor_value, list):
        layers = editor_value
    boxes = []
    arr_ref = None
    for layer in layers:
        arr = None
        if isinstance(layer, np.ndarray):
            arr = layer
        elif isinstance(layer, dict):
            arr = layer.get("image", layer.get("composite"))
        if arr is None:
            continue
        arr = np.array(arr)
        arr_ref = arr
        if arr.ndim == 3 and arr.shape[2] == 4:
            mask = arr[:, :, 3] > 20
        elif arr.ndim == 3 and arr.shape[2] == 3:
            mask = np.any(arr > 20, axis=2)
        else:
            continue
        if mask.sum() < 10:
            continue
        mask_u8 = (mask * 255).astype(np.uint8)
        num, labels = cv2.connectedComponents(mask_u8, connectivity=8)
        for lab in range(1, num):
            ys, xs = np.where(labels == lab)
            if len(xs) < 10:
                continue
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
            boxes.append((int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1)))
    if boxes and arr_ref is not None:
        ah, aw = arr_ref.shape[:2]
        sx, sy = proj_w / aw, proj_h / ah
        boxes = [(int(b[0] * sx), int(b[1] * sy), int(b[2] * sx), int(b[3] * sy)) for b in boxes]
    return boxes


def composite_annotation(persp_img, editor_value, proj_w, proj_h):
    """Composite the user's ACTUAL drawn annotation (boxes or freehand strokes) onto the
    perspective, preserving what they drew -- before it is reduced to a bounding box.
    Returns a BGR uint8 image the same size as persp_img."""
    ann = persp_img.copy()
    layers = []
    if isinstance(editor_value, dict):
        layers = editor_value.get("layers") or []
    elif isinstance(editor_value, list):
        layers = editor_value
    for layer in layers:
        arr = None
        if isinstance(layer, np.ndarray):
            arr = layer
        elif isinstance(layer, dict):
            arr = layer.get("image", layer.get("composite"))
        if arr is None:
            continue
        arr = np.array(arr)
        if arr.ndim != 3 or arr.shape[2] != 4:
            continue  # only RGBA annotation layers
        ah, aw = arr.shape[:2]
        if ah != proj_h or aw != proj_w:
            arr = cv2.resize(arr, (proj_w, proj_h), interpolation=cv2.INTER_NEAREST)
        overlay = arr[..., :3].astype(np.float32)
        alpha = arr[..., 3:4].astype(np.float32) / 255.0
        ann = (ann.astype(np.float32) * (1.0 - alpha) + overlay * alpha).astype(np.uint8)
    return ann


def feas_summary_md(session):
    if session is None:
        return "(not loaded)"
    iid = session.img_id()
    lines = [f"**{iid} task feasibility:**"]
    for c in session.task_classes:
        st = session.feasibility.get((iid, c["key"]), "unjudged")
        lines.append(f"- `{c['key']}` ({c['name']}): {st}")
    return "\n".join(lines)


def saved_views_of(session):
    """View-cone params of already-saved samples (deduped by view_id) for ERP overlay."""
    if session is None:
        return []
    views = []
    for s in session.samples_of_current():
        e = s.get("erp") or {}
        if "theta" in e and "phi" in e and s.get("fov") is not None:
            views.append({
                "view_id": s.get("view_id"),
                "theta": e["theta"], "phi": e["phi"], "fov": s["fov"],
            })
    return views


def fov_range_of(fov):
    """Bucket FOV (degrees): normal/large/extra_large (thresholds in Cfg)."""
    try:
        f = float(fov)
    except (TypeError, ValueError):
        return "unknown"
    if f <= Cfg.FOV_NORMAL_MAX:
        return "normal"
    elif f <= Cfg.FOV_LARGE_MAX:
        return "large"
    return "extra_large"


def stats_md(session):
    """Live statistics over all samples (for building a balanced dataset): total count,
    latitude bands, ERP boundary crossing, FOV range."""
    if session is None:
        return "(not loaded)"
    samples = session.samples
    total = len(samples)
    lat = {"high": 0, "mid": 0, "low": 0}
    lon = {"none": 0, "left": 0, "right": 0, "both": 0}
    fov = {"normal": 0, "large": 0, "extra_large": 0}
    unknown_lat = unknown_fov = 0
    for s in samples:
        lb = s.get("latitude_band")
        if lb in lat:
            lat[lb] += 1
        else:
            unknown_lat += 1
        sb = s.get("longitude_boundary", "none")
        lon[sb] = lon.get(sb, 0) + 1
        fr = s.get("fov_range")
        if fr in fov:
            fov[fr] += 1
        else:
            unknown_fov += 1
    at_boundary = lon["left"] + lon["right"] + lon["both"]
    rows = [
        f"| Total samples | **{total}** |",
        f"| Latitude | High {lat['high']} / Mid {lat['mid']} / Low {lat['low']}"
        + (f" ({unknown_lat} missing latitude_band)" if unknown_lat else "") + " |",
        f"| Editing region crosses ERP boundary | **{at_boundary}** "
        f"(left {lon['left']} / right {lon['right']} / both {lon['both']} / none {lon['none']}) |",
        f"| FOV range | Normal {fov['normal']} / Large {fov['large']} / ExtraLarge {fov['extra_large']}"
        + (f" ({unknown_fov} missing fov_range)" if unknown_fov else "") + " |",
    ]
    return (
        "### 📊 Sample Statistics (live, " + str(total) + " samples)\n"
        "| Dimension | Distribution |\n|---|---|\n" + "\n".join(rows)
    )


def render_erp(erp, session, current_view=None):
    """Overlay saved view-cones (faint) + current view-cone (bold) on the ERP."""
    if erp is None:
        return None
    return draw_cones(erp, saved_views_of(session), current_view=current_view)


# ---------------- Event handlers ----------------
def do_load(erp_dir, out_dir):
    empty = [gr.update(), gr.update(), gr.update(), gr.update(),
             gr.update(), gr.update(), gr.update(), gr.update(),
             gr.update(), "Please provide the ERP directory and output directory",
             gr.update(), gr.update(value=""), gr.update(value="")]
    if not erp_dir or not out_dir:
        return empty
    if not os.path.isdir(erp_dir):
        return [gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), f"ERP directory does not exist: {erp_dir}",
                gr.update(), gr.update(value=""), gr.update(value="")]
    session = Session(erp_dir, out_dir)
    if not session.images:
        return [gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), f"ERP directory has no images: {erp_dir}",
                gr.update(), gr.update(value=""), gr.update(value="")]
    session.idx = 0
    erp = load_rgb(session.current_path())
    choices = session.base_keys()
    iid = session.img_id()
    n = len(session.images)
    erp_with = render_erp(erp, session)  # overlay saved sample cones (faint)
    return (
        erp,                                  # state_erp (raw image for later overlay)
        erp_with,                             # img_erp (with faint saved cones)
        None,                                 # img_persp
        None,                                 # state_view
        gr.update(choices=choices, value=choices[0] if choices else None),  # task
        gr.update(value="unjudged"),          # feas_status
        "Not framed / no box drawn",           # box_status
        json.dumps(session.samples_of_current(), ensure_ascii=False, indent=2),  # sample_list
        session,                              # session_state
        f"Loaded {n} ERP images, current: {iid} (1/{n})",  # status
        stats_md(session),                    # stats (live)
        gr.update(value=""),                  # instruction (reset; regenerated from meta)
        gr.update(value=""),                  # erp_instruction (reset)
    )


def on_click(erp, fov, session, evt: gr.SelectData):
    if erp is None or session is None:
        return gr.update(), gr.update(), None, "Load a directory first"
    x, y = evt.index
    H, W = erp.shape[:2]
    theta, phi = click_to_sphere(x, y, W, H)
    persp = equirect_to_persp(erp, fov, theta, phi, Cfg.PERSP_SIZE, Cfg.PERSP_SIZE)
    view = {"theta": theta, "phi": phi, "fov": fov}
    cone = render_erp(erp, session, current_view=view)  # faint saved + bold current
    # Echo the framed center (degrees) so it matches the stored sample erp.theta/phi.
    status = (f"Framed at longitude theta={theta:.2f}°, latitude phi={phi:.2f}°, FOV={fov:.0f}° "
              f"(these are the exact values stored in the sample's erp field, in degrees)")
    return cone, editor_val(persp), view, status


def on_fov_change(erp, view, fov, session):
    if erp is None or view is None:
        return gr.update(), gr.update(), view
    theta, phi = view["theta"], view["phi"]
    H, W = erp.shape[:2]
    persp = equirect_to_persp(erp, fov, theta, phi, Cfg.PERSP_SIZE, Cfg.PERSP_SIZE)
    view = {"theta": theta, "phi": phi, "fov": fov}
    cone = render_erp(erp, session, current_view=view)  # faint saved + bold current
    return cone, editor_val(persp), view


def on_editor_change(editor_value, view, erp):
    boxes = parse_boxes(editor_value, Cfg.PERSP_SIZE, Cfg.PERSP_SIZE)
    return f"Drew {len(boxes)} box(es)" if boxes else "Please draw a box on the perspective view"


def on_task_change(task, session):
    if session is None or task is None:
        return gr.update(), gr.update()
    return gr.update(value=session.feasibility_of(task)), feas_summary_md(session)


def on_feas_change(feas, task, session):
    if session is None or task is None:
        return gr.update()
    session.set_feasibility(task, feas)
    return feas_summary_md(session)


def on_meta_change(task, custom, region, obj, target, modifiers, count, prep):
    task_eff = (custom.strip() if custom and custom.strip() else (task or ""))
    instr = gen_persp_instruction(task_eff, region, obj, target,
                                  modifiers=modifiers, count=count, prep_override=prep)
    erp_instr = gen_erp_instruction(instr, region)
    return instr, erp_instr


def on_add_base(key, name, session):
    if session is None:
        return gr.update(), "Load a directory first"
    key = (key or "").strip()
    name = (name or "").strip()
    if not key or not name:
        return gr.update(), "Provide a base-class key and name"
    if session.add_base_class(key, name):
        return gr.update(choices=session.base_keys()), f"Added base class: {key}/{name}"
    return gr.update(), f"Base-class key already exists: {key}"


def on_confirm(view, erp, editor_value, task, custom, region, obj, target,
               modifiers, count, prep, session, annotator, instruction, erp_instruction):
    if erp is None or view is None:
        return "Frame a view first (click the ERP)", gr.update()
    if session is None or task is None:
        return "Load a directory and select a task first", gr.update()
    if session.feasibility_of(task) != "feasible":
        return "Current task is not feasible; cannot save (mark it feasible first)", gr.update()
    boxes = parse_boxes(editor_value, Cfg.PERSP_SIZE, Cfg.PERSP_SIZE)
    if not boxes:
        return "Draw at least one box on the perspective view first", gr.update()

    theta, phi, fov = view["theta"], view["phi"], view["fov"]
    H, W = erp.shape[:2]
    task_eff = (custom.strip() if custom and custom.strip() else task)
    task_base = task
    region = (region or "").strip()
    obj = (obj or "").strip()
    target = (target or "").strip()
    modifiers = (modifiers or "").strip()
    try:
        count = int(count or 1)
    except Exception:
        count = 1
    prep = (prep or "").strip()
    # Perspective instruction: prefer the user-edited textbox value; fall back to auto-gen if empty.
    gen_instr = gen_persp_instruction(task_eff, region, obj, target,
                                      modifiers=modifiers, count=count, prep_override=prep)
    instr = (instruction or "").strip() or gen_instr
    gen_erp_instr = gen_erp_instruction(gen_instr, region)
    erp_instr = (erp_instruction or "").strip() or gen_erp_instr

    raw_vid = f"{session.img_id()}_{task}_{theta:.1f}_{phi:.1f}_{int(fov)}"
    view_id = re.sub(r'[^A-Za-z0-9_]', '_', raw_vid)
    lat = latitude_band(phi)
    lon = longitude_boundary(theta, fov)
    fov_range = fov_range_of(fov)
    at_boundary = (lon != "none")

    persp_img = equirect_to_persp(erp, fov, theta, phi, Cfg.PERSP_SIZE, Cfg.PERSP_SIZE)
    persp_path = f"images/{session.img_id()}/persp_{view_id}.png"
    session.save_image(persp_path, persp_img)
    # As-drawn annotation (what the user actually drew, before it is reduced to a box) -- preserved as-is
    persp_annotated = composite_annotation(persp_img, editor_value, Cfg.PERSP_SIZE, Cfg.PERSP_SIZE)
    persp_annotated_path = f"images/{session.img_id()}/persp_annotated_{view_id}.png"
    session.save_image(persp_annotated_path, persp_annotated)

    # View-cone binary mask on the full ERP (one per view)
    fov_mask = persp_to_erp_mask(fov, theta, phi, H, W)
    fov_mask_img = (np.clip(fov_mask, 0, 1) * 255).astype(np.uint8)
    fov_mask_path = f"images/{session.img_id()}/fovmask_{view_id}.png"
    session.save_image(fov_mask_path, fov_mask_img)

    saved = 0
    for n, box in enumerate(boxes, start=1):
        sample_id = f"{view_id}_{n:04d}"
        bx, by, bw, bh = box
        bbox_persp = {
            "x": int(bx), "y": int(by), "w": int(bw), "h": int(bh),
            "format": "xywh_px",
            "x_norm": round(bx / Cfg.PERSP_SIZE, 4),
            "y_norm": round(by / Cfg.PERSP_SIZE, 4),
            "w_norm": round(bw / Cfg.PERSP_SIZE, 4),
            "h_norm": round(bh / Cfg.PERSP_SIZE, 4),
        }
        bbox_erp = bbox_persp_to_erp(box, fov, theta, phi,
                                     Cfg.PERSP_SIZE, Cfg.PERSP_SIZE, W, H)
        erp_sub, ew, eh = crop_erp_region(erp, bbox_erp)
        erp_path = f"images/{session.img_id()}/erp_{sample_id}.png"
        session.save_image(erp_path, erp_sub)
        # Box binary mask on the perspective (one per box, matches bbox_persp rectangle)
        box_mask = np.zeros((Cfg.PERSP_SIZE, Cfg.PERSP_SIZE), dtype=np.uint8)
        cv2.rectangle(box_mask, (int(bx), int(by)), (int(bx + bw), int(by + bh)), 255, -1)
        box_mask_path = f"images/{session.img_id()}/boxmask_{sample_id}.png"
        session.save_image(box_mask_path, box_mask)
        # 1) Save the perspective with the box stroke drawn (yellow) -- for human check / VLM input
        persp_boxed = persp_img.copy()
        cv2.rectangle(persp_boxed, (int(bx), int(by)),
                      (int(bx + bw), int(by + bh)), (255, 230, 0), 2)
        persp_boxed_path = f"images/{session.img_id()}/persp_boxed_{sample_id}.png"
        session.save_image(persp_boxed_path, persp_boxed)
        # 2) Derive the box border from box_mask (morphological gradient) and overlay on perspective
        border = cv2.morphologyEx(box_mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        persp_result = persp_img.copy()
        persp_result[border > 0] = (255, 80, 80)  # red border
        persp_result_path = f"images/{session.img_id()}/persp_result_{sample_id}.png"
        session.save_image(persp_result_path, persp_result)
        sample = {
            "sample_id": sample_id,
            "view_id": view_id,
            "source_image_id": session.img_id(),
            "source_erp_path": session.current_path(),
            "task": task_eff,
            "task_base": task_base,
            "region_name": region,
            "object_name": obj,
            "target": target,
            "modifiers": modifiers,
            "count": count,
            "prep_override": prep,
            "feasibility": "feasible",
            "erp": {"theta": round(theta, 4), "phi": round(phi, 4)},
            "fov": int(fov),
            "latitude_band": lat,
            "longitude_boundary": lon,
            "fov_range": fov_range,
            "at_boundary": bool(at_boundary),
            "perspective": {"path": persp_path, "width": Cfg.PERSP_SIZE, "height": Cfg.PERSP_SIZE},
            "fov_mask": {"path": fov_mask_path, "width": W, "height": H, "format": "binary_png"},
            "bbox_persp": bbox_persp,
            "bbox_erp": bbox_erp,
            "erp_region": {"path": erp_path, "width": ew, "height": eh, "erp_wrap": bbox_erp["erp_wrap"]},
            "box_mask": {"path": box_mask_path, "width": Cfg.PERSP_SIZE, "height": Cfg.PERSP_SIZE, "format": "binary_png"},
            "perspective_boxed": {"path": persp_boxed_path, "width": Cfg.PERSP_SIZE, "height": Cfg.PERSP_SIZE},
            "perspective_result": {"path": persp_result_path, "width": Cfg.PERSP_SIZE, "height": Cfg.PERSP_SIZE},
            "perspective_annotated": {"path": persp_annotated_path, "width": Cfg.PERSP_SIZE, "height": Cfg.PERSP_SIZE},
            "instruction": instr,
            "erp_instruction": erp_instr,
            "annotator": (annotator or "").strip(),
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        session.save_sample(sample)
        saved += 1
    erp_with = render_erp(erp, session)  # refresh after save: new cone joins the faint overlay
    return (f"Saved {saved} sample(s) (view_id={view_id})",
            json.dumps(session.samples_of_current(), ensure_ascii=False, indent=2),
            erp_with, stats_md(session),
            gr.update(value=""), gr.update(value=""),
            gr.update(value=""), gr.update(value=""))


def _nav_empty():
    """13-element no-op return matching LOAD_OUT, used when no session/images are loaded."""
    return (gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), gr.update(), gr.update(), None, "Not loaded",
            gr.update(), gr.update(value=""), gr.update(value=""))


def _render_current(session, task):
    """Render the current ERP image page (erp + overlay + samples list + status)."""
    erp = load_rgb(session.current_path())
    iid = session.img_id()
    n = len(session.images)
    status = f"Switched to: {iid} ({session.idx + 1}/{n})"
    erp_with = render_erp(erp, session)  # overlay saved sample cones (faint)
    return (
        erp,
        erp_with,
        None,
        None,
        gr.update(value=task),
        gr.update(value=session.feasibility_of(task)),
        "Not framed / no box drawn",
        json.dumps(session.samples_of_current(), ensure_ascii=False, indent=2),
        session,
        status,
        stats_md(session),
        gr.update(value=""),
        gr.update(value=""),
    )


def nav(session, delta, task):
    if session is None or not session.images:
        return _nav_empty()
    session.idx = (session.idx + delta) % len(session.images)
    return _render_current(session, task)


def nav_jump(session, target, task):
    """Jump directly to a specific ERP image page by 1-based page number (1..N).

    Accepts: 1-based page number (1..N), 0-based index (0..N-1), or negative
    (count from the end, e.g. -1 = last). Out-of-range values wrap around.
    Invalid (non-numeric) input leaves the current page and warns in status.
    """
    if session is None or not session.images:
        return _nav_empty()
    n = len(session.images)
    try:
        idx = int(float(str(target).strip()))
    except Exception:
        erp = load_rgb(session.current_path())
        iid = session.img_id()
        status = (f"⚠️ 跳转页码无效（请输入 1..{n} 的整数）；当前仍在: "
                  f"{iid} ({session.idx + 1}/{n})")
        erp_with = render_erp(erp, session)
        return (
            erp, erp_with, None, None,
            gr.update(value=task),
            gr.update(value=session.feasibility_of(task)),
            "Not framed / no box drawn",
            json.dumps(session.samples_of_current(), ensure_ascii=False, indent=2),
            session, status, stats_md(session),
            gr.update(value=""), gr.update(value=""),
        )
    raw = idx
    if raw < 0:
        idx = n + raw          # negative: count from the end (0-based result)
    elif 1 <= raw <= n:
        idx = raw - 1          # 1-based page number (matches the "(idx+1/N)" display)
    # else: idx already 0-based (raw in 0..n-1) or out of range -> wrap below
    if not (0 <= idx < n):
        idx = idx % n
    session.idx = idx
    return _render_current(session, task)


def nav_prev(session, task):
    """Previous page: wrap nav(delta=-1) (avoid functools.partial binding issues)."""
    return nav(session, -1, task)


def nav_next(session, task):
    """Next page: wrap nav(delta=1) for the same reason."""
    return nav(session, 1, task)


def on_export(session, f_task, f_lat, f_lon, f_feas, f_fov):
    if session is None:
        return "Load first", None
    samples = session.samples

    def ok(s):
        if f_task not in (None, "ALL") and s.get("task_base") != f_task and s.get("task") != f_task:
            return False
        if f_lat not in (None, "ALL") and s.get("latitude_band") != f_lat:
            return False
        if f_lon not in (None, "ALL") and s.get("longitude_boundary") != f_lon:
            return False
        if f_feas not in (None, "ALL") and s.get("feasibility") != f_feas:
            return False
        if f_fov not in (None, "ALL") and s.get("fov_range") != f_fov:
            return False
        return True

    sub = [s for s in samples if ok(s)]
    out_dir = session.out_dir
    exp_dir = os.path.join(out_dir, "export_images")
    os.makedirs(exp_dir, exist_ok=True)
    subset_path = os.path.join(out_dir, "subset.jsonl")
    with open(subset_path, "w", encoding="utf-8") as f:
        for s in sub:
            for key in ("perspective", "fov_mask", "erp_region", "box_mask"):
                p = s.get(key, {}).get("path")
                if p and os.path.exists(os.path.join(out_dir, p)):
                    shutil.copy(os.path.join(out_dir, p),
                                os.path.join(exp_dir, os.path.basename(p)))
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    # Copy to a Gradio-servable temp path (avoids file-endpoint 403 on absolute/relative paths)
    try:
        tmp_dir = tempfile.mkdtemp(prefix="subset_export_")
        tmp_path = os.path.join(tmp_dir, "subset.jsonl")
        shutil.copy(subset_path, tmp_path)
        return f"Exported {len(sub)} samples to {subset_path} (download subset.jsonl)", tmp_path
    except Exception:
        return f"Exported {len(sub)} samples to {subset_path}", subset_path


# ---------------- Local LLM batch polish (layer C) ----------------
def on_polish(session, base_url, model, backend, workers, f_task, f_lat, f_lon, f_feas, apply):
    if session is None:
        return "Load a directory first"
    from polish import polish_samples  # lazy import; avoids startup failure without requests
    path = os.path.join(session.out_dir, "samples.jsonl")
    if not os.path.exists(path):
        return "No samples.jsonl (save samples first)"
    filters = {"task": f_task, "latitude_band": f_lat,
               "longitude_boundary": f_lon, "feasibility": f_feas}
    try:
        ok, total = polish_samples(path, base_url, model, backend,
                                  int(workers or Cfg.LOCAL_LLM_WORKERS),
                                  Cfg.LOCAL_LLM_TEMPERATURE, filters, bool(apply))
    except Exception as e:
        return (f"Batch polish error: {e}\n"
                f"(make sure the local model is running at {base_url}; or run: "
                f"python polish.py --input {path} --base-url {base_url} --model {model})")
    return (f"Requested local model to polish {ok}/{total} samples; results written to "
            f"instruction_llm / erp_instruction_llm"
            + (" (instruction overwritten)" if apply else " (not overwritten; stored as instruction_llm only)"))


# Latitude (phi) threshold in degrees. When |phi| exceeds this, the perspective view is
# looking almost straight up/down (near the ceiling or floor); we append the orientation
# hint "Facing straight ahead." to the final editing instruction so the editing model
# generates correct content for the heavily distorted view. Tune as needed.
VLM_LAT_HINT_THRESHOLD_DEG = 80

# ---------------- VLM instruction generation (layer D: optional, multi-turn) ----------------
def on_vlm_generate(session, view, erp, editor_value, task, custom,
                    region, obj, target, instruction,
                    vlm_backend, vlm_endpoint, vlm_key, vlm_model):
    """Generate an editing instruction via VLM (multi-turn) and fill the instruction /
    erp_instruction (and source/target object) textboxes. The user can still edit manually;
    on_confirm prefers the textbox values, so existing behavior is preserved.

    Supports two backends:
      - "openai": OpenAI-compatible /v1/chat/completions endpoint (default).
      - "local": a locally deployed custom model. Any object implementing model.run(messages)
                works -- e.g. a locally deployed vLLM Qwen3VL whose run() consumes the exact
                message schema produced here. Loaded via vlm_local.get_model(); requires
                vlm_local.py (copy from vlm_local.py.example).
    """
    if erp is None or view is None:
        return ("Frame a view first (click the ERP).", gr.update(), gr.update(), gr.update(), gr.update())
    boxes = parse_boxes(editor_value, Cfg.PERSP_SIZE, Cfg.PERSP_SIZE)
    if not boxes:
        return ("Draw at least one box on the perspective view first.", gr.update(), gr.update(), gr.update(), gr.update())
    theta, phi, fov = view["theta"], view["phi"], view["fov"]
    persp_img = equirect_to_persp(erp, fov, theta, phi, Cfg.PERSP_SIZE, Cfg.PERSP_SIZE)
    # Draw the box strokes (yellow) on the perspective -> VLM input ("perspective with box strokes")
    persp_boxed = persp_img.copy()
    for (bx, by, bw, bh) in boxes:
        cv2.rectangle(persp_boxed, (int(bx), int(by)),
                      (int(bx + bw), int(by + bh)), (255, 230, 0), 2)
    task_eff = (custom.strip() if custom and custom.strip() else (task or ""))
    text_prompt = (instruction or "").strip()  # existing instruction used as optional reference
    try:
        from vlm_instruction import generate_instruction_pipeline
        backend = (vlm_backend or "openai")
        if backend == "local":
            try:
                import vlm_local
            except Exception as e:
                return (f"Local backend requires vlm_local.py (copy vlm_local.py.example and rename): {e}",), \
                       gr.update(), gr.update(), gr.update(), gr.update()
            model = vlm_local.get_model()
            backend_name = "local"
        else:
            from vlm_instruction import OpenAICompatVLM
            if not (vlm_endpoint and vlm_model):
                return ("OpenAI mode: provide the VLM endpoint and model name.", gr.update(), gr.update(), gr.update(), gr.update())
            model = OpenAICompatVLM(vlm_endpoint, vlm_key, vlm_model)
            backend_name = f"openai:{vlm_model}"
        final_instr, transcript, structured = generate_instruction_pipeline(
            model, task=task_eff, region=region, obj=obj, target=target,
            theta=theta, phi=phi, pers_img=persp_boxed, text_prompt=text_prompt or None)
    except Exception as e:
        return (f"VLM call failed: {e}\n"
                f"(OpenAI mode: check endpoint {vlm_endpoint}; "
                f"local mode: ensure vlm_local.py is configured and get_model() returns a model)"), \
               gr.update(), gr.update(), gr.update(), gr.update()
    if not final_instr:
        return "VLM returned empty; check endpoint/model or retry.", gr.update(), gr.update(), gr.update(), gr.update()
    # Near-ceiling / near-floor views (large |latitude|) look almost straight up/down;
    # append an orientation hint so the editing model knows and edits correct content.
    lat_hint = "Facing straight ahead."
    base = final_instr.rstrip()
    if base.endswith(lat_hint):
        base = base[: -len(lat_hint)].rstrip()  # normalize: avoid duplicate hint
    if abs(phi) > VLM_LAT_HINT_THRESHOLD_DEG:
        base = base + " " + lat_hint
    final_instr = base
    erp_instr = gen_erp_instruction(final_instr, region)
    src = (structured or {}).get("source_object")
    tgt = (structured or {}).get("target_object")
    obj_update = gr.update(value=src) if src else gr.update()
    tgt_update = gr.update(value=tgt) if tgt else gr.update()
    json_preview = json.dumps(structured, ensure_ascii=False) if structured else final_instr
    status = (f"✅ VLM generated instruction ({backend_name}, multi-turn: identify→follow-up→final).\n"
              f"Results filled into the fields below; you can still edit them manually.\n"
              f"- identify: {transcript[0][1]}\n"
              f"- follow-up: {transcript[1][1]}\n"
              f"- structured result: {json_preview}\n"
              f"- final instruction: {final_instr}")
    return status, gr.update(value=final_instr), gr.update(value=erp_instr), obj_update, tgt_update


# ---------------- UI construction ----------------
def build_ui():
    with gr.Blocks(title="ERP Editing-Task Sample Builder") as demo:
        gr.Markdown("# 🌐 ERP Editing-Task Sample Builder\n"
                    "Load ERP directory → click to frame → set FOV → draw boxes on the perspective → confirm (JSONL + images).")

        with gr.Row():
            erp_dir = gr.Textbox(label="ERP 图像目录", value="/home/wyh/code/PanoramaData/SS360/test/images", scale=2)
            out_dir = gr.Textbox(label="数据集输出目录", value="/home/wyh/code/PanoEdit/panodata", scale=2)
            load_btn = gr.Button("Load directory", variant="primary", scale=1)

        status = gr.Markdown("Not loaded.")

        with gr.Row(equal_height=True):
            with gr.Column(scale=1):
                gr.Markdown("### 📷 ERP panorama (click to frame)")
                img_erp = gr.Image(type="numpy", interactive=True, height=460,
                                   label="ERP (click to set the editing center)")
                gr.Markdown("🟥 <b>Current editing view-cone</b> (bold)　｜　🟦 <b>Saved sample view-cones</b>"
                            " (faint overlay, to see coverage and avoid duplicate annotation)")
            with gr.Column(scale=1):
                gr.Markdown("### 🔍 Perspective view (drag to draw a rectangle)")
                img_persp = gr.ImageEditor(type="numpy", interactive=True, height=460,
                                           label="Perspective crop + box annotation")

        with gr.Row():
            fov = gr.Slider(Cfg.FOV_MIN, Cfg.FOV_MAX, value=Cfg.FOV_DEFAULT, step=1, label="FOV")
            task = gr.Dropdown(choices=[k for k, _ in Cfg.TASKS_DEFAULT], label="Task base class", scale=1)
            feas_status = gr.Radio(["feasible", "infeasible", "unjudged"], value="unjudged", label="Task feasibility")
            box_status = gr.Markdown("Not framed / no box drawn")

        with gr.Row():
            custom_task = gr.Textbox(label="Custom task name (overrides the above; pick a base class)")
            region_name = gr.Textbox(label="Region name / region_name")
            object_name = gr.Textbox(label="Object name / object_name")
            target = gr.Textbox(label="Target (replace / material / shape / style)")

        with gr.Row():
            modifiers = gr.Textbox(label="Modifiers / state words (e.g. red, wooden; comma-separated)")
            count = gr.Dropdown(["1", "2"], value="1", label="Count (1=singular / 2=plural)", scale=1)
            prep_override = gr.Textbox(label="Preposition override (advanced, e.g. above/under; blank=auto)")

        with gr.Row():
            instruction = gr.Textbox(label="Perspective instruction (editable)", lines=1)
            erp_instruction = gr.Textbox(label="ERP global instruction (editable)", lines=1)

        with gr.Row():
            prev_btn = gr.Button("◀ Prev")
            next_btn = gr.Button("Next ▶")
            confirm_btn = gr.Button("✅ Confirm & Save Samples", variant="primary")
            annotator = gr.Textbox(label="Annotator", scale=1)

        with gr.Row():
            jump_idx = gr.Number(label="跳转页码 (1-based, 1..N；也支持 0-based 或负数)", value=1, precision=0, scale=2)
            jump_btn = gr.Button("⏩ 跳转到该页", variant="secondary")

        confirm_status = gr.Markdown("")

        stats = gr.Markdown("(not loaded)")

        with gr.Row():
            feas_summary = gr.Markdown("(not loaded)")

        with gr.Row():
            gr.Markdown("### 🪄 VLM instruction generation (optional · multi-turn: identify→follow-up→final)")
        with gr.Row():
            vlm_backend = gr.Dropdown(["openai", "local"], value="openai", label="VLM backend", scale=1)
            vlm_endpoint = gr.Textbox(label="VLM endpoint (OpenAI-compatible /v1/chat/completions)", value=Cfg.VLM_BASE_URL, scale=2)
            vlm_key = gr.Textbox(label="API Key (blank for local)", value="not-needed", scale=1)
            vlm_model = gr.Textbox(label="Model name (e.g. qwen2.5-vl:7b / gpt-4o / Qwen3-VL)", value=Cfg.VLM_MODEL, scale=1)
        with gr.Row():
            vlm_gen_btn = gr.Button("🪄 Generate instruction with VLM", variant="secondary")
            vlm_status = gr.Markdown("Frame a view and draw a box first; pick 'openai' and fill the endpoint, or 'local' with vlm_local.py configured. Results fill the fields above and remain editable.")

        sample_list = gr.Code(label="Samples of current ERP image", language="json", interactive=False)

        with gr.Row():
            add_key = gr.Textbox(label="New base-class key (lowercase English)", scale=1)
            add_name = gr.Textbox(label="New base-class name", scale=1)
            add_base_btn = gr.Button("➕ Add base class")
            add_status = gr.Markdown("")

        with gr.Row():
            gr.Markdown("### 📤 Filter & export subset")
        with gr.Row():
            export_task = gr.Dropdown(["ALL"] + [k for k, _ in Cfg.TASKS_DEFAULT], value="ALL", label="Task")
            export_lat = gr.Dropdown(["ALL", "high", "mid", "low"], value="ALL", label="Latitude")
            export_lon = gr.Dropdown(["ALL", "none", "left", "right", "both"], value="ALL", label="ERP boundary")
            export_fov = gr.Dropdown(["ALL", "normal", "large", "extra_large"], value="ALL", label="FOV range (normal/large/extra_large)")
            export_feas = gr.Dropdown(["ALL", "feasible", "infeasible", "unjudged"], value="ALL", label="Feasibility")
        with gr.Row():
            export_btn = gr.Button("Export subset", variant="secondary")
            export_status = gr.Markdown("")
            export_file = gr.File(label="Download subset.jsonl", interactive=False)

        with gr.Row():
            gr.Markdown("### 🤖 Local LLM batch instruction polish (layer C: offline batch after annotation)")
        with gr.Row():
            polish_base = gr.Textbox(label="Local model endpoint base_url", value=Cfg.LOCAL_LLM_BASE_URL, scale=2)
            polish_model = gr.Textbox(label="Model name", value=Cfg.LOCAL_LLM_MODEL, scale=1)
            polish_backend = gr.Dropdown(["openai", "ollama"], value=Cfg.LOCAL_LLM_BACKEND, label="Backend", scale=1)
            polish_workers = gr.Number(value=Cfg.LOCAL_LLM_WORKERS, label="Workers", scale=1)
        with gr.Row():
            polish_apply = gr.Checkbox(label="Overwrite instruction with polished result (else store as instruction_llm only)")
            polish_btn = gr.Button("🚀 Batch polish", variant="secondary")
            polish_status = gr.Markdown("")

        # (VLM instruction generation UI moved up, immediately before "Samples of current ERP image")

        # State
        state_erp = gr.State(None)
        state_view = gr.State(None)
        session_state = gr.State(None)

        polish_btn.click(
            fn=on_polish,
            inputs=[session_state, polish_base, polish_model, polish_backend, polish_workers,
                    export_task, export_lat, export_lon, export_feas, polish_apply],
            outputs=[polish_status],
        )

        vlm_gen_btn.click(
            fn=on_vlm_generate,
            inputs=[session_state, state_view, state_erp, img_persp, task, custom_task,
                    region_name, object_name, target, instruction,
                    vlm_backend, vlm_endpoint, vlm_key, vlm_model],
            outputs=[vlm_status, instruction, erp_instruction, object_name, target],
        )

        # Unified output order: state_erp, img_erp, img_persp, state_view, task, feas_status, box_status,
        #              sample_list, session_state, status, stats, instruction, erp_instruction
        LOAD_OUT = [state_erp, img_erp, img_persp, state_view, task, feas_status, box_status,
                    sample_list, session_state, status, stats, instruction, erp_instruction]

        load_btn.click(fn=do_load, inputs=[erp_dir, out_dir], outputs=LOAD_OUT)

        img_erp.select(fn=on_click, inputs=[state_erp, fov, session_state],
                      outputs=[img_erp, img_persp, state_view, box_status])

        fov.change(fn=on_fov_change, inputs=[state_erp, state_view, fov, session_state],
                  outputs=[img_erp, img_persp, state_view])

        img_persp.change(fn=on_editor_change, inputs=[img_persp, state_view, state_erp],
                        outputs=[box_status])

        task.change(fn=on_task_change, inputs=[task, session_state],
                   outputs=[feas_status, feas_summary])
        feas_status.change(fn=on_feas_change, inputs=[feas_status, task, session_state],
                          outputs=[feas_summary])

        for cmp in (custom_task, region_name, object_name, target, modifiers, count, prep_override):
            cmp.change(fn=on_meta_change,
                      inputs=[task, custom_task, region_name, object_name, target,
                              modifiers, count, prep_override],
                      outputs=[instruction, erp_instruction])

        add_base_btn.click(fn=on_add_base, inputs=[add_key, add_name, session_state],
                          outputs=[task, add_status])

        confirm_btn.click(
            fn=on_confirm,
            inputs=[state_view, state_erp, img_persp, task, custom_task,
                    region_name, object_name, target, modifiers, count, prep_override,
                    session_state, annotator, instruction, erp_instruction],
            outputs=[confirm_status, sample_list, img_erp, stats,
                     object_name, target, region_name, modifiers],
        )

        prev_btn.click(fn=nav_prev, inputs=[session_state, task], outputs=LOAD_OUT)
        next_btn.click(fn=nav_next, inputs=[session_state, task], outputs=LOAD_OUT)
        jump_btn.click(fn=nav_jump, inputs=[session_state, jump_idx, task], outputs=LOAD_OUT)

        export_btn.click(fn=on_export,
                        inputs=[session_state, export_task, export_lat, export_lon, export_feas, export_fov],
                        outputs=[export_status, export_file])

    return demo
