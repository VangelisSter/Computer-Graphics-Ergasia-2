import numpy as np
import trimesh
import cv2
import matplotlib.pyplot as plt
from multiprocessing import Pool
from camera_functions import render_object
from Trafo import Trafo



def demo1_render_frame_wrapper(frame_index) -> np.ndarray:
    # Calculate angle (0 to 2π)
    angle = (frame_index / total_frames) * (2 * np.pi)
    trafo.rotate(axis_y, angle, center)
    v_pos_rotated = trafo.xform_pnts(v_pos)

    frame = render_object(
        v_pos=v_pos_rotated,
        v_clr=None,
        t_pos_idx=t_pos_idx,
        plane_h=plane_h,
        plane_w=plane_w,
        res_h=res_h,
        res_w=res_w,
        focal=focal,
        eye=eye,
        up=up,
        target=target,
        uvs=uvs,
        textImg=texture_img,
        shading='tex',
        frame_index=frame_index,
        demo_num=1
        )
    
    plt.imsave(f"demo1/frame_{frame_index:02d}.png", frame)
    return frame

def demo2_render_frame_wrapper(frame_index) -> np.ndarray:
    # Calculate angle (0 to 2π)
    angle = (frame_index / total_frames) * (2 * np.pi)
    
    # Update camera eye position
    new_eye = np.array([
        radius * np.sin(angle),
        eye[1], # Keep original height
        - radius * np.cos(angle)
    ])
    
    # The lookat function inside render_object will handle the new orientation
    frame = render_object(
        v_pos=v_pos,
        v_clr=None,
        t_pos_idx=t_pos_idx,
        plane_h=plane_h,
        plane_w=plane_w,
        res_h=res_h,
        res_w=res_w,
        focal=focal,
        eye=new_eye,
        up=up,
        target=target,
        uvs=uvs,
        textImg=texture_img,
        shading='tex',
        frame_index=frame_index,
        demo_num=2
        )
    plt.imsave(f"demo2/frame_{frame_index:02d}.png", frame)
    return frame

def create_video_opencv(frames: np.ndarray, output_filename: str) -> None:

    total_frames, M, N, _ = frames.shape
    fps = total_frames
    
    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    # Note: OpenCV expects dimensions as (Width, Height)
    out = cv2.VideoWriter(output_filename, fourcc, fps, (M, N))

    for frame in frames:
        # openCV expects BGR color format by default, not RGB, so we need to convert it
        frame_bgr = cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_RGB2BGR)
        
        # Write the frame to the video
        out.write(frame_bgr)

    # Release the VideoWriter to finalize the file
    out.release()
    print(f"Video saved successfully as {output_filename}")


data = np.load("data.npy", allow_pickle=True).item()
mesh = trimesh.load("sphere.obj")

texture_path = "loony-repeat.png"
texture_img = plt.imread(texture_path)
# Matplotlib loads PNGs as floating point numbers (0.0 to 1.0).
# Canvas expects integers from 0 to 255. We must convert it .
if texture_img.dtype == np.float32 or texture_img.dtype == np.float64:
    texture_img = (texture_img * 255).astype(np.uint8)

    # Strip the alpha (transparency) channel if the PNG has one, keeping only RGB
if texture_img.shape[-1] == 4:
    texture_img = texture_img[..., :3]

# Camera Parameters
eye = data['k_cam_eye'].flatten()      # Convert (3,1) to (3,)
up = data['k_cam_up'].flatten()        # Convert (3,1) to (3,)
target = data['k_cam_target'].flatten() # Convert (3,1) to (3,)
radius = data['k_cam_radius']

# Physical Plane Dimensions and Focal Length
plane_h = data['k_sensor_height']
plane_w = data['k_sensor_width']
focal = data['k_f']

# Resolution
res_h = 512
res_w = 512

# Object parameters
v_pos = mesh.vertices
v_pos = v_pos.T
t_pos_idx = mesh.faces
uvs = data['v_uvs']
fps = data['k_fps']
duration = data['k_duration']
total_frames = fps * duration
axis_y = np.array([0, 1, 0])
center = np.array([0, 0, 0])
trafo = Trafo()

if __name__ == '__main__':

    with Pool() as p:
        frames_demo1: np.ndarray = p.map(demo1_render_frame_wrapper, range(int(total_frames)))
    print("All frames for demo1 rendered.")
    frames_demo1 = np.array(frames_demo1)
    print(frames_demo1.shape)
    with Pool() as p:
        frames_demo2: np.ndarray = p.map(demo2_render_frame_wrapper, range(int(total_frames)))
    frames_demo2 = np.array(frames_demo2)
    print("All frames for demo2 rendered.")
    print(frames_demo2.shape)
    create_video_opencv(frames_demo1, "demo1_output.mp4")
    create_video_opencv(frames_demo2, "demo2_output.mp4")   
    frames_demos = np.vstack([frames_demo1, frames_demo2])
    print(frames_demos.shape)
    create_video_opencv(frames_demos, "demo1_and_demo2_output.mp4")