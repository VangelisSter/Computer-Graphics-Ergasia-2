import numpy as np
from render_image import render_img

def lookat(eye: np.ndarray, up: np.ndarray, target: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    """
    Calculate the camera's view matrix (i.e., its coordinate frame transformation specified
    by a rotation matrix R, and a translation vector t).
    :return a tuple containing the rotation matrix R (3 x 3) and a translation vector t (1 x 3)
    """
    # Compute the Forward vector (Z-axis)
    # Normalize to ensure it's a unit vector
    z_axis = target - eye
    z_axis /= np.linalg.norm(z_axis)

    # Compute the Right vector (Y-axis)
    # Cross product of up and z_axis
    y_axis = up - np.dot(up, z_axis) * z_axis
    y_axis /= np.linalg.norm(y_axis)

    # Compute the true Up vector (X-axis)
    x_axis = np.cross(y_axis, z_axis)

    x_axis = x_axis.reshape(3,1) # Reshape to (3,1) for stacking
    y_axis = y_axis.reshape(3,1)
    z_axis = z_axis.reshape(3,1)

    # Construct the otation matrix R
    # The axes form the rows of the rotation matrix
    R = np.hstack([x_axis, y_axis, z_axis])

    # Compute Translation Vector t (3x1)
    # t = -R * eye
    t = -(R.T @ eye)

    return R.T, t

def perspective_project(pts: np.ndarray, focal: float, R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Project the specified 3d points pts on the image plane, according to a pinhole perspective projection model.

    # Transform points to camera coordinate system
    # Ensure t is a column vector (3, 1) for correct calculations with (3, N)
    t_vec = t.reshape(3, 1)
    pts_cam = (R @ pts) + t_vec

    # Extract camera coordinates
    x_c = pts_cam[0, :]
    y_c = pts_cam[1, :]
    z_c = pts_cam[2, :]


    # Apply the projection formula
    # Use a small epsilon to avoid division by zero for points at the origin
    z_safe = np.where(z_c == 0, 1e-9, z_c)
    
    x_proj = focal * (x_c / z_safe)
    y_proj = focal * (y_c / z_safe)

    # Pack the 2D coordinates and the depth values
    coords_2d = np.vstack([x_proj, y_proj])
    depths = z_c.reshape(1, -1) # Keep as (1, N) for consistency

    return coords_2d, depths

def rasterize(pts_2d: np.ndarray, plane_w: int, plane_h: int, res_w: int, res_h: int) -> np.ndarray:
    # Rasterize the incoming 2d points from the camera plane to image pixel coordinates

    # Extract x and y coordinates from the points array
    x_coords = pts_2d[0, :]
    y_coords = pts_2d[1, :]

    # Shift the origin from the center to the bottom-left corner
    # and scale the physical units to pixel units
    u = (x_coords + plane_w / 2) * (res_w / plane_w)
    v = (y_coords + plane_h / 2) * (res_h / plane_h)

    # Convert to integers (pixels)
    u_pixels = np.round(u).astype(int)
    v_pixels = np.round(v).astype(int)

    # Handle boundary conditions
    u_pixels = np.clip(u_pixels, 0, res_w)
    v_pixels = np.clip(v_pixels, 0, res_h)

    # Return as a (2, N) array
    return np.vstack([u_pixels, v_pixels])

def render_object(v_pos, v_clr, t_pos_idx, plane_h, plane_w,
                   res_h, res_w, focal, eye, up, target,
                   uvs, textImg, shading, frame_index, demo_num) -> np.ndarray:
    # Render the specified object from the specified camera.

    # Coordinate Frame Transformation (View Matrix)
    R, t = lookat(eye, up, target)

    # Perspective Projection
    # Returns 2D plane coordinates and the depth (z) of each vertex
    pts_2d, depths = perspective_project(v_pos, focal, R, t)

    # Rasterization
    # Converts camera plane coordinates to discrete pixel coordinates
    # Returns (2, N) array: [u_pixels, v_pixels]
    pts_pixel = rasterize(pts_2d, plane_w, plane_h, res_w, res_h)

    # Initialize the Canvas
    # Creating a white background for the image
    img = np.ones((res_h, res_w, 3), dtype=np.uint8) * 255


    # Prepare inputs for render_img
    # vertices need to be (N, 2)
    # depth needs to be (N,)
    vertices_2d = pts_pixel.T
    depth_values = depths.flatten()

    img = render_img(
        faces=t_pos_idx,
        vertices=vertices_2d,
        vcolors=v_clr,
        uvs=uvs,
        depth=depth_values,
        shading=shading,
        textImg=textImg,
        frame_index=frame_index,
        demo_num=demo_num
    )
    return img
