import numpy as np
import cv2

def get_camera_matrix(FOV: float, width: int, height: int) -> np.ndarray:
    """
    以图像左上角为原点，向右为 x，向下为 y，向前为 z 的相机图像坐标系。 CV标准
    """
    f = 0.5 * width / np.tan(0.5 * FOV)
    cx = width / 2.0
    cy = height / 2.0

    K = np.array([
        [f, 0, cx],
        [0, f, cy],
        [0, 0, 1]
    ], dtype=np.float32)
    return K


def get_extrinsic_matrix(THETA:float, PHI:float):

    # Default opencv的坐标轴，x往右，y往下，z轴往前
    elevation_vector = np.array([THETA, 0.0, 0.0], np.float32) #绕相机ｘ轴上下低头
    azimuth_vector = np.array([0, PHI, 0.0], np.float32) # 绕世界y轴左右摇头 加-保证phi为正是向右摇头，负是向左摇头

    # Use Rodrigues' formula to convert the
    # angle vector (simulatenous) to rotation matrix
    R1, _ = cv2.Rodrigues(elevation_vector) # 输出的是列旋转，R@v将v进行R的旋转
    R2, _ = cv2.Rodrigues(azimuth_vector)

    R =  R2 @ R1# 这是相机在世界坐标的位置表示R=[X,Y,Z]
    return R


def cartesian_to_spherical(points: np.ndarray) -> np.ndarray:
    assert points.shape[-1] == 3, "Input should have 3 (X, Y, Z) components"

    x, y, z = points[..., 0].copy(), points[..., 1].copy(), points[..., 2].copy()

    # Distance of points from the origin
    rho = np.linalg.norm(points, axis=-1)

    # Normalize the points on the sphere of the above radius
    # to get the points on the unit sphere
    x /= rho
    y /= rho
    z /= rho

    theta = np.arcsin(-y) # 左右方向
    phi = np.arctan2(x, z) # 上下方向

    return np.stack([rho, theta, phi], axis=-1)

def spherical_to_cartesian(sp_coords: np.ndarray) -> np.ndarray:
    assert sp_coords.shape[-1] == 3, "Input should have 3 (rho, theta, phi) components"

    rho = sp_coords[..., 0]
    theta = sp_coords[..., 1]
    phi = sp_coords[..., 2]

    x = rho * np.cos(theta) * np.sin(phi)
    y = -rho * np.sin(theta)
    z = rho * np.cos(theta) * np.cos(phi)

    return np.stack([x, y, z], axis=-1)


def spherical2equirect(sp_coords: np.ndarray,
                       erp_w: int,
                       erp_h: int)-> np.ndarray: # uv坐标系，u往右，v往下
    rho, theta, phi = sp_coords[..., 0], sp_coords[..., 1], sp_coords[..., 2]
    x = (phi / (2 * np.pi) + 0.5) * (erp_w)
    y = (0.5 - theta / (np.pi)) * (erp_h)
    erp_p = np.stack([x, y], dtype=np.float32, axis=-1)
    return erp_p

def equirect2spherical(points:np.ndarray, erp_w, erp_h): #uv坐标系u向右，v向下
    assert points.shape[-1] == 2, "Input should have 2 (x, y) components in erp"
    pointsf = points.astype(np.float32)
    u = pointsf[..., 0] / erp_w
    v = pointsf[..., 1] / erp_h
    theta = np.pi * (0.5 - v)
    phi = 2 * np.pi * (u - 0.5)
    return theta, phi




# 世界 → 相机
def world_to_camera(world_points: np.ndarray, R: np.ndarray) -> np.ndarray:
    """ 这里的R是相机在世界坐标的表示, 相机->世界 d_w = R d_c, R R(-1) = 1 => R(-1) = R.T
    d_c = R(-1) @ d_w = R.T @ d_w(列向量形式)
    d_c.T = d_w.T @ R(行向量形式)
    """
    return world_points @ R 

# 相机 → 像素
def camera_to_pixel(camera_points:np.ndarray, K:np.ndarray) -> np.ndarray:
    """
    d_p = K @ d_c(列向量形式)
    d_p.T = d_c.T @ K.T(行向量形式)
    """
    return camera_points @ K.T

# 像素 → 相机
def pixel_to_camera(pixel_points: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    d_c = K(-1) @ d_p(列向量形式)
    d_c.T = d_p.T @ K(-1).T(行向量形式)
    """
    K_inv = np.linalg.inv(K)
    return pixel_points @ K_inv.T

# 相机 → 世界
def camera_to_world(camera_points: np.ndarray, R: np.ndarray) -> np.ndarray:
    """ 这里的R是相机在世界坐标的表示, 相机->世界 d_w = R d_c, R R(-1) = 1 => R(-1) = R.T
    d_w = R @ d_c(列向量形式)
    d_w.T = d_c.T @ R.T(行向量形式)
    """
    return camera_points @ R.T


def Equirec2Perspec(img:np.ndarray,
                    FOV: float,
                    THETA: float,
                    PHI: float,
                    height: int=512,
                    width:int=512,
                    is_rad=False) -> np.ndarray:
    """
    Args:
        img (np.ndarray): Equirectangular image
        FOV (float): Field of view in degrees
        THETA (float): Elevation angle in degrees （上下看）
        PHI (float): Azimuthal angle in degrees  （左右看）
        height (int): Height of the perspective image
        width (int): Width of the perspective

    Returns:
        Perspective image
    """

    # Convert the angles to radians
    if not is_rad:
        FOV = np.deg2rad(FOV)
        THETA = np.deg2rad(THETA)
        PHI = np.deg2rad(PHI)

    img_height, img_width = img.shape[:2]
    # Compute the intrinsic camera matrix
    K = get_camera_matrix(FOV, width, height)

    # Compute the extrinsic matrix
    R = get_extrinsic_matrix(THETA, PHI)

    # step 1
    # Generate the image grid
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    x = x.flatten()
    y = y.flatten()
    # Convert the image grid to homogeneous coordinates
    z = np.ones_like(x)
    xyz = np.stack([x, y, z], axis=-1)
    
    # step 2
    # Convert the image grid to camera coordinates
    camera_coords = pixel_to_camera(xyz, K)
    
    # step 3
    # Convert the image grid to world coordinates
    world_coords = camera_to_world(camera_coords, R)

    # step 4
    # Convert the world coordinates to spherical coordinates
    sp_coords = cartesian_to_spherical(world_coords)

    # step 5
    # Convert the spherical coordinates to image coordinates
    XY = spherical2equirect(sp_coords, img_width, img_height)
    
    XY = XY.reshape(height, width, -1)
    
    # Generate the perspective image
    persp = cv2.remap(img, XY[..., 0], XY[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)

    return persp

def Perspec2Equirec(img: np.ndarray,
                    FOV: float,
                    THETA:float,
                    PHI:float,
                    equi_height:int,
                    equi_width:int,
                    is_rad=False) -> np.ndarray:
    # Convert the angles to radians
    if not is_rad:
        FOV = np.deg2rad(FOV)
        THETA = np.deg2rad(THETA)
        PHI = np.deg2rad(PHI)

    img_height, img_width = img.shape[:2]

    K = get_camera_matrix(FOV, img_width, img_height)
    R = get_extrinsic_matrix(THETA, PHI)

    # step 1
    # Generate the grid points for the equirectangular image
    u, v = np.meshgrid(np.linspace(0,1,equi_width), np.linspace(0,1,equi_height)) # 默认就是标准uv
    u = u.flatten()
    v = v.flatten()

    # Map the above equirect coordinates to spherical coordinates
    theta = np.pi * ( 0.5 - v)
    phi = 2 * np.pi * (u - 0.5)

    # step 2
    # Construct the spherical Coordinates
    sp_coords = np.stack([np.ones_like(theta), theta, phi], axis=-1)

    # step 3
    # Convert the spherical coordinates to cartesian (world) coordinates
    coords = spherical_to_cartesian(sp_coords).astype(np.float32)

    # step 4
    # Map the world coordinates to camera coordinates
    camera_coords = world_to_camera(coords, R)
    
    # step 5
    # Map the camera coordinates to pixel coordinates
    pixel_coords = camera_to_pixel(camera_coords, K)
    
    # step 5 透视除法
    # Project and x, y coordinates to the image plane and normalize
    uv = pixel_coords[..., :2] / pixel_coords[..., 2:3]
    uv = uv.astype(np.float32)

    # Mask out the points that are "behind" the camera
    mask = pixel_coords[..., 2] > 0

    mask *= np.where((uv[..., 0] >= 0)&
            (uv[...,0] < img_width)&
            (uv[...,1] >= 0)&
            (uv[...,1] < img_height), True, False)

    uv = uv.reshape(equi_height, equi_width, -1)
    mask = mask.reshape(equi_height, equi_width, -1)
    equirec = cv2.remap(img, uv[..., 0], uv[...,1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)

    if len(equirec.shape) == 2:
        # 说明输入的不是图片而是h*w的矩阵，要兼容
        mask = mask.squeeze(-1)
    
    equirec *= mask
    return equirec

# test1
# sp_p = np.array([[1, 0,0],[1, np.pi / 2, 0],[1, 0, np.pi]])
# erp_p = spherical2equirect(sp_p, 1024,512)
# print(equirect2spherical(erp_p, 1024,512))

# test2
# equ_img = cv2.imread("/data/wyh/datasets/se360_add_data/bedroom_pano_actjphsjszcmcs_obj0.png")
# persp_img = Equirec2Perspec(equ_img, 90, -42, -22, 512, 512)
# print(persp_img.shape)
# cv2.imwrite("output_perspective.png", persp_img)
# back_to_equ = Perspec2Equirec(persp_img, 90, -42, -22, 512, 1024)
# cv2.imwrite("output_panorama.png", back_to_equ)

# from PIL import Image
# # ✅ PIL 转 CV2 (彩色图，最常用)
# def pil_to_cv(pil_image):
#     # 1. PIL → numpy数组 (RGB格式)
#     rgb_array = np.array(pil_image)
#     # 2. RGB → BGR (CV2标准格式)
#     cv_image = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
#     return cv_image

# pil_img = Image.open("000014.png")
# # 2. 转换为CV2格式
# cv_img = pil_to_cv(pil_img)
# cv2.imwrite("cv_img.png", cv_img)