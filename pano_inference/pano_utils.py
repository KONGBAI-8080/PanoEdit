import numpy as np
import cv2

def get_camera_matrix(FOV: float, width: int, height: int) -> np.ndarray:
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

    elevation_vector = np.array([THETA, 0.0, 0.0], np.float32) 
    azimuth_vector = np.array([0, PHI, 0.0], np.float32) 

    # Use Rodrigues' formula to convert the
    # angle vector (simulatenous) to rotation matrix
    R1, _ = cv2.Rodrigues(elevation_vector) 
    R2, _ = cv2.Rodrigues(azimuth_vector)

    R =  R2 @ R1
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

    theta = np.arcsin(-y) 
    phi = np.arctan2(x, z) 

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
                       erp_h: int)-> np.ndarray:
    rho, theta, phi = sp_coords[..., 0], sp_coords[..., 1], sp_coords[..., 2]
    x = (phi / (2 * np.pi) + 0.5) * (erp_w)
    y = (0.5 - theta / (np.pi)) * (erp_h)
    erp_p = np.stack([x, y], dtype=np.float32, axis=-1)
    return erp_p

def equirect2spherical(points:np.ndarray, erp_w, erp_h):
    assert points.shape[-1] == 2, "Input should have 2 (x, y) components in erp"
    pointsf = points.astype(np.float32)
    u = pointsf[..., 0] / erp_w
    v = pointsf[..., 1] / erp_h
    theta = np.pi * (0.5 - v)
    phi = 2 * np.pi * (u - 0.5)
    return theta, phi




def world_to_camera(world_points: np.ndarray, R: np.ndarray) -> np.ndarray:
    return world_points @ R 

def camera_to_pixel(camera_points:np.ndarray, K:np.ndarray) -> np.ndarray:
    return camera_points @ K.T

def pixel_to_camera(pixel_points: np.ndarray, K: np.ndarray) -> np.ndarray:
    K_inv = np.linalg.inv(K)
    return pixel_points @ K_inv.T

def camera_to_world(camera_points: np.ndarray, R: np.ndarray) -> np.ndarray:
    return camera_points @ R.T


def Equirec2Perspec(img:np.ndarray,
                    FOV: float,
                    THETA: float,
                    PHI: float,
                    height: int=512,
                    width:int=512,
                    is_rad=False) -> np.ndarray:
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
    u, v = np.meshgrid(np.linspace(0,1,equi_width), np.linspace(0,1,equi_height))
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
        mask = mask.squeeze(-1)
    
    equirec *= mask
    return equirec
