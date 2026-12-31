# geometry.py —— ERP<->透视投影、逆投影、bbox_erp、ERP 子图裁剪、经纬度划分
#
# 核心投影统一委托给 pano_utils.py（用户提供并验证过的 OpenCV 针孔相机模型实现），
# 保证「点击取景 / 前向透视 / bbox 反投影」三者使用完全一致的数学约定：
#   相机内参 K = [[f,0,cx],[0,f,cy],[0,0,1]],  f = 0.5*w / tan(FOV/2)
#   相机外参 R = Ry(PHI) @ Rx(THETA)   （THETA=俯仰/垂直, PHI=方位/水平）
#   射线方向先归一化(rho)再转球面，避免纬度塌成水平直线。
#
# 对外命名约定（与 click_to_sphere 保持一致）：
#   theta = 水平经度（longitude, u 方向）    phi = 垂直纬度（latitude, v 方向）
#   pano_utils 内部的 PHI(azimuth)=本模块 theta；THETA(elevation)=本模块 phi。
import numpy as np
import cv2

import pano_utils as P


# ---------------- 基础坐标换算（ERP 像素 <-> 球面角，单位：度） ----------------
def click_to_sphere(x, y, W, H):
    """ERP 像素点击 -> (theta 水平经度, phi 垂直纬度)，单位度。"""
    theta = (x / W - 0.5) * 360.0
    phi = (0.5 - y / H) * 180.0
    return theta, phi


def sphere_to_erp_pixel(theta, phi, erp_w, erp_h):
    """(theta 水平经度, phi 垂直纬度) -> ERP 像素坐标。"""
    ex = (theta / 360.0 + 0.5) * erp_w
    ey = (0.5 - phi / 180.0) * erp_h
    return ex, ey


# ---------------- 逆投影：透视像素 -> 球面角（与 pano_utils 同一代码路径） ----------------
def persp_pixel_to_sphere(px, py, fov, out_w, out_h, theta0, phi0):
    """
    透视像素 (px,py) -> (theta 水平经度, phi 垂直纬度)，单位度。
    px,py 可为标量或数组；theta0=视中心水平经度，phi0=视中心垂直纬度。
    严格复用 pano_utils 的 pixel->camera->world->spherical 流程（含 rho 归一化）。
    """
    K = P.get_camera_matrix(np.deg2rad(fov), out_w, out_h)
    R = P.get_extrinsic_matrix(np.deg2rad(phi0), np.deg2rad(theta0))
    px = np.asarray(px, dtype=np.float32)
    py = np.asarray(py, dtype=np.float32)
    xyz = np.stack([px, py, np.ones_like(px)], axis=-1)   # (N,3) 齐次
    cam = P.pixel_to_camera(xyz, K)                        # 像素 -> 相机
    world = P.camera_to_world(cam, R)                      # 相机 -> 世界
    sp = P.cartesian_to_spherical(world)                   # [rho, theta_v(垂直), phi_h(水平)]
    theta_v = np.rad2deg(sp[..., 1])   # 垂直纬度 = 本模块 phi
    phi_h = np.rad2deg(sp[..., 2])     # 水平经度 = 本模块 theta
    return phi_h, theta_v


# ---------------- 前向投影：ERP -> 透视（复用 pano_utils.Equirec2Perspec） ----------------
def equirect_to_persp(erp, fov, theta0, phi0, out_h, out_w):
    """
    ERP 全景图 -> 以 (theta0 水平经度, phi0 垂直纬度) 为中心、FOV 的透视裁剪。
    直接调用 pano_utils.Equirec2Perspec（THETA=phi0, PHI=theta0），INTER_CUBIC + BORDER_WRAP。
    """
    return P.Equirec2Perspec(erp, fov, float(phi0), float(theta0),
                             height=out_h, width=out_w, is_rad=False)


# ---------------- 视锥掩码（透视 -> ERP） ----------------
def persp_to_erp_mask(fov, theta0, phi0, erp_h, erp_w, out_h=512, out_w=512):
    """生成 ERP 上的视锥掩码（0/1），用于左侧视锥叠加与 fovmask 保存。

    采用「逆投影」法（与 pano_utils.Perspec2Equirec 一致）：对每张 ERP 像素求其球面方向
    -> 相机空间 -> 透视除法，判定是否落在透视画面内且在相机前方。
    该方法对各纬度（含两极）均稳健，避免了旧版「采样透视网格再映射回 ERP」在极点附近因
    映射高度非线性而破碎成散点、导致视锥显示残缺的问题。
    """
    # ERP 像素中心 -> 球面角（弧度）：elevation(theta), azimuth(phi)
    xs = (np.arange(erp_w) + 0.5) / erp_w
    ys = (np.arange(erp_h) + 0.5) / erp_h
    uu, vv = np.meshgrid(xs, ys)                       # (H, W)
    theta_el = np.pi * (0.5 - vv)                      # 垂直纬度（弧度）
    phi_az = 2.0 * np.pi * (uu - 0.5)                  # 水平经度（弧度）
    sp = np.stack([np.ones_like(theta_el), theta_el, phi_az], axis=-1)  # (H, W, 3)
    world = P.spherical_to_cartesian(sp).astype(np.float64)
    # 内参/外参（与 Equirec2Perspec 正向路径一致：THETA=elevation=phi0, PHI=azimuth=theta0）
    K = P.get_camera_matrix(np.deg2rad(fov), out_w, out_h)
    R = P.get_extrinsic_matrix(np.deg2rad(phi0), np.deg2rad(theta0))
    cam = P.world_to_camera(world, R)                  # (H, W, 3)
    pix = P.camera_to_pixel(cam, K)                    # (H, W, 3)
    z = pix[..., 2]
    uv = pix[..., :2] / z[..., np.newaxis]
    mask = (z > 0) & (uv[..., 0] >= 0) & (uv[..., 0] < out_w) \
           & (uv[..., 1] >= 0) & (uv[..., 1] < out_h)
    return mask.astype(np.float32)


def draw_cones(erp, saved_views, current_view=None,
               faint_color=(0, 220, 220), faint_alpha=0.15, faint_thick=1,
               curr_color=(255, 70, 70), curr_alpha=0.40, curr_thick=3):
    """在 ERP 上同时绘制：已存样本视锥（半透明淡显）+ 当前编辑视锥（加粗高亮，带中心圆点）。

    saved_views / current_view 为 dict（或 dict 列表），需含：
        theta (水平经度/度), phi (垂直纬度/度), fov (度)，可选 view_id。
    - 已存视锥：按 view_id 去重，半透明填充 + 细描边，便于一眼看清覆盖、避免重复标注。
    - 当前编辑视锥：加粗描边 + 较高透明度填充 + 白圈中心点，明显突出。
    """
    H, W = erp.shape[:2]
    out = erp.astype(np.float32).copy()

    # 1) 已存样本视锥：去重后半透明填充 + 细描边
    seen = set()
    for v in saved_views:
        if not isinstance(v, dict):
            continue
        vid = v.get("view_id")
        if vid is not None:
            if vid in seen:
                continue
            seen.add(vid)
        if "theta" not in v or "phi" not in v or "fov" not in v:
            continue
        fov = float(v["fov"]); theta = float(v["theta"]); phi = float(v["phi"])
        if not np.isfinite(fov) or not np.isfinite(theta) or not np.isfinite(phi):
            continue
        mask = persp_to_erp_mask(fov, theta, phi, H, W)
        m = mask > 0.5
        col = np.array(faint_color, dtype=np.float32).reshape(1, 1, 3)
        out[m] = out[m] * (1 - faint_alpha) + col * faint_alpha
        contours, _ = cv2.findContours((mask * 255).astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, faint_color, faint_thick)
    out = np.clip(out, 0, 255).astype(np.uint8)

    # 2) 当前编辑视锥：加粗高亮 + 中心点
    if current_view is not None and isinstance(current_view, dict):
        fov = float(current_view["fov"]); theta = float(current_view["theta"]); phi = float(current_view["phi"])
        if np.isfinite(fov) and np.isfinite(theta) and np.isfinite(phi):
            mask = persp_to_erp_mask(fov, theta, phi, H, W)
            m = mask > 0.5
            basef = out.astype(np.float32)
            col = np.array(curr_color, dtype=np.float32).reshape(1, 1, 3)
            basef[m] = basef[m] * (1 - curr_alpha) + col * curr_alpha
            contours, _ = cv2.findContours((mask * 255).astype(np.uint8),
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(basef, contours, -1, curr_color, curr_thick)
            cx, cy = sphere_to_erp_pixel(theta, phi, W, H)
            cx, cy = int(round(cx)), int(round(cy))
            cv2.circle(basef, (cx, cy), 9, curr_color, -1)
            cv2.circle(basef, (cx, cy), 9, (255, 255, 255), 2)
            out = np.clip(basef, 0, 255).astype(np.uint8)
    return out


# ---------------- 透视框 -> ERP 区域 ----------------
def _theta_span(tt):
    """给定一组经度(度，任意值)，返回球面矩形的经度范围与是否跨 ±180 接缝。

    返回 (tmin, tmax, wraps)：
      - 不跨接缝(wraps=False)：覆盖区为单一区间 [tmin, tmax]（tmin<tmax，均∈[-180,180]）。
      - 跨接缝(wraps=True)：覆盖区为 [tmin, 180] ∪ [-180, tmax]
        （tmin 为高经度边、tmax 为低经度边，tmin>tmax，均∈[-180,180]），
        即经 ±180 接缝分成的左右两段。
    算法：将经度规整到 [0,360) 后排序，取最大空隙(含环绕空隙)的补集为最小覆盖弧；
    再用「覆盖弧是否包含 180°(≡-180°)」判定是否跨接缝——这比单纯比较跨度>180 更稳。
    """
    tt = np.sort(np.asarray(tt, dtype=np.float64) % 360.0)
    n = tt.size
    if n == 0:
        return 0.0, 0.0, False
    gaps = np.diff(tt)
    wrap_gap = (tt[0] + 360.0) - tt[-1]
    all_gaps = np.concatenate([gaps, [wrap_gap]])
    mg = float(all_gaps.max())
    idx = int(np.argmax(all_gaps))
    start = tt[idx + 1] if idx < n - 1 else tt[0]
    best_span = 360.0 - mg
    # 覆盖弧 [start, start+best_span] 是否包含 180°(≡-180°) → 跨接缝
    wraps = ((180.0 - start + 360.0) % 360.0) <= best_span
    if wraps:
        gap_lo = ((start + best_span + 180.0) % 360.0) - 180.0  # 低经度边(近-180)
        gap_hi = ((start + 180.0) % 360.0) - 180.0             # 高经度边(近+180)
        return gap_hi, gap_lo, True
    lo = ((start + 180.0) % 360.0) - 180.0
    hi = ((start + best_span + 180.0) % 360.0) - 180.0
    return lo, hi, False


def bbox_persp_to_erp(bbox_xywh, fov, theta0, phi0, out_w, out_h, erp_w, erp_h, sample=48):
    """透视框 (x,y,w,h) -> ERP 上的物体球面包围盒（球面 min/max theta, phi）。

    采用「框内密集采样 + 球面包围盒」法：对透视框内做网格采样，逐点反投影到球面角
    (theta 水平经度, phi 垂直纬度)，取 theta/phi 的 min/max 构成球面矩形。

    相比旧版「仅 4 角点直连多边形」，该方法在极点附近能正确保留框朝极点一侧向外
    弯曲的边界（4 角点直连会把这段弧削掉，导致高纬度区域被严重低估，约 3~5 倍）。

    返回 dict：
      theta_range : [tmin, tmax]  (度)
      phi_range   : [pmin, pmax]  (度)
      erp_wrap    : 是否跨 ±180 经度接缝
      polygon_px  : 球面矩形四角在 ERP 像素坐标（兼容旧字段/可视化）
      polygon_norm: 归一化版本
      bbox_px     : [xmin,ymin,xmax,ymax] ERP 像素外接矩形
    """
    x, y, w, h = bbox_xywh
    # 框内密集采样（向量化一次反投影）
    xs = np.linspace(x + 0.5, x + w - 0.5, sample)
    ys = np.linspace(y + 0.5, y + h - 0.5, sample)
    gx, gy = np.meshgrid(xs, ys)
    tt, pp = persp_pixel_to_sphere(gx.ravel(), gy.ravel(), fov, out_w, out_h, theta0, phi0)
    tt = tt.ravel(); pp = pp.ravel()
    valid = np.isfinite(tt) & np.isfinite(pp)
    tt = tt[valid]; pp = pp[valid]
    if tt.size == 0:
        return {"theta_range": [0.0, 0.0], "phi_range": [0.0, 0.0], "erp_wrap": False,
                "polygon_px": [], "polygon_norm": [], "bbox_px": [0, 0, 0, 0]}
    pmin, pmax = float(pp.min()), float(pp.max())
    tmin, tmax, wraps = _theta_span(tt)
    # 球面矩形四角 -> ERP 像素（用于 polygon_px / bbox_px / 兼容）
    corners_th = np.array([tmin, tmax, tmax, tmin], dtype=np.float64)
    corners_ph = np.array([pmin, pmin, pmax, pmax], dtype=np.float64)
    ex, ey = sphere_to_erp_pixel(corners_th, corners_ph, erp_w, erp_h)
    ex = np.clip(ex, 0, erp_w - 1)
    ey = np.clip(ey, 0, erp_h - 1)
    polygon_px = [[float(a), float(b)] for a, b in zip(ex, ey)]
    polygon_norm = [[float(a / erp_w), float(b / erp_h)] for a, b in zip(ex, ey)]
    if wraps:
        # 跨接缝时外接矩形覆盖整幅宽（左右两段），用全宽表示
        bbox_px = [0, int(min(ey)), erp_w - 1, int(max(ey))]
    else:
        bbox_px = [int(min(ex)), int(min(ey)), int(max(ex)), int(max(ey))]
    return {
        "theta_range": [tmin, tmax],
        "phi_range": [pmin, pmax],
        "erp_wrap": wraps,
        "polygon_px": polygon_px,
        "polygon_norm": polygon_norm,
        "bbox_px": bbox_px,
    }


def crop_erp_region(erp, bbox_erp):
    """按物体球面包围盒（球面矩形）裁出 ERP 子图。

    bbox_erp 需含 theta_range[lo,hi] / phi_range[pmin,pmax] / erp_wrap（新格式）。
    跨接缝(wrap)时水平拼接两侧列区间（[lo,180] 与 [-180,hi]），保证区域连续。
    兼容旧格式：仍接受 (polygon_px, erp_wrap) 双参数调用。
    """
    if isinstance(bbox_erp, (list, tuple)) and not isinstance(bbox_erp, dict):
        # 旧调用：crop_erp_region(erp, polygon_px, erp_wrap)
        return _crop_erp_region_legacy(erp, bbox_erp, False)
    H, W = erp.shape[:2]
    tmin, tmax = bbox_erp["theta_range"]
    pmin, pmax = bbox_erp["phi_range"]
    wraps = bbox_erp.get("erp_wrap", False)
    # phi(纬度) -> ERP y
    y0 = int(round((0.5 - pmax / 180.0) * H))
    y1 = int(round((0.5 - pmin / 180.0) * H))
    y0, y1 = max(0, min(y0, y1)), min(H - 1, max(y0, y1))
    if wraps:
        # 覆盖区 = [tmin,180] ∪ [-180,tmax]（tmin 高经度边, tmax 低经度边）
        xr0 = int(round((tmin / 360.0 + 0.5) * W))   # 高经度边 -> 右侧条起点
        xl1 = int(round((tmax / 360.0 + 0.5) * W))   # 低经度边 -> 左侧条终点
        left = erp[y0:y1 + 1, :xl1 + 1]      # 列 0..xl1 = 经度 [-180, tmax]（低经度侧）
        right = erp[y0:y1 + 1, xr0:]         # 列 xr0..W = 经度 [tmin, +180]（高经度侧）
        if left.size and right.size:
            # 顺序必须是 [高经度侧 | 低经度侧]：拼接处连接的是 +180 与 -180（同一子午线），
            # 经度连续、无缝。若写成 [left, right] 则接缝处出现 ~300° 经度跳变（原 bug）。
            sub = np.concatenate([right, left], axis=1)
        elif left.size:
            sub = left
        else:
            sub = right
    else:
        x0 = int(round((tmin / 360.0 + 0.5) * W))
        x1 = int(round((tmax / 360.0 + 0.5) * W))
        x0, x1 = max(0, min(x0, x1)), min(W - 1, max(x0, x1))
        sub = erp[y0:y1 + 1, x0:x1 + 1]
    return sub.copy(), sub.shape[1], sub.shape[0]


def _crop_erp_region_legacy(erp, polygon_px, erp_wrap):
    xs = [p[0] for p in polygon_px]
    ys = [p[1] for p in polygon_px]
    H, W = erp.shape[:2]
    miny, maxy = max(0, int(min(ys))), min(H - 1, int(max(ys)))
    if erp_wrap:
        cx = (int(min(xs)) + int(max(xs))) // 2
        shifted = np.roll(erp, -cx, axis=1)
        xs2 = [(x - cx) % W for x in xs]
        minx, maxx = int(min(xs2)), int(max(xs2))
        sub = shifted[miny:maxy + 1, minx:maxx + 1]
    else:
        minx, maxx = max(0, int(min(xs))), min(W - 1, int(max(xs)))
        sub = erp[miny:maxy + 1, minx:maxx + 1]
    return sub.copy(), sub.shape[1], sub.shape[0]


# ---------------- 经纬度划分 ----------------
def latitude_band(phi, high_th=45, mid_th=15):
    a = abs(phi)
    if a > high_th:
        return "high"
    elif a > mid_th:
        return "mid"
    return "low"


def longitude_boundary(theta, fov):
    left = (theta - fov / 2.0) < -180.0
    right = (theta + fov / 2.0) > 180.0
    if left and right:
        return "both"
    elif left:
        return "left"
    elif right:
        return "right"
    return "none"
