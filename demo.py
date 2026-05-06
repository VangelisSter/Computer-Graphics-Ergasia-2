import numpy as np
import trimesh
import cv2
import matplotlib.pyplot as plt
from multiprocessing import Pool
from PIL import Image
from functions_file import render_object, bake_texture_to_vertices
from render_image import render_img
from Trafo import Trafo



def render_frame_wrapper(frame_index) -> np.ndarray:
    frames_demo1 = []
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
        shading='tex'
        )
    
    plt.imsave(f"demo1/frame_{frame_index:02d}.png", frame)
    return frame

def create_video_opencv(frames: np.ndarray) -> None:
    output_filename="output_render.mp4"
    total_frames, M, N, _ = frames.shape
    fps = total_frames
    
    # Define the codec and create VideoWriter object
    # 'mp4v' is a good standard codec for MP4 files
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    # Note: OpenCV expects dimensions as (Width, Height)
    out = cv2.VideoWriter(output_filename, fourcc, fps, (M, N))

    for frame in frames:
        # 1. Calculate your transforming vertices/UVs for this specific frame
        # current_vertices = calculate_animation_state(frame_idx)
        
        # 2. Render the frame using your optimized shading function
        # frame = t_shading_optimized(blank_img, current_vertices, uv, textImg)
        
        # --- Placeholder for your actual frame data ---
        # OpenCV expects BGR color format by default, not RGB.
        # If your renderer outputs RGB, convert it before writing:
        frame_bgr = cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_RGB2BGR)
        
        # 3. Write the frame to the video
        out.write(frame_bgr)

    # Release the VideoWriter to finalize the file
    out.release()
    print(f"Video saved successfully as {output_filename}")


data = np.load("data.npy", allow_pickle=True).item()
#data_prev = np.load("hw1.npy", allow_pickle=True).item()
mesh = trimesh.load("sphere.obj")

texture_path = "loony-repeat.png"
texture_img = plt.imread(texture_path)
#texture_img = Image.open('loony-repeat.png')
#material = trimesh.visual.material.SimpleMaterial(image=texture_img)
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

    # Physical Plane Dimensions and Focal Length
plane_h = data['k_sensor_height']
plane_w = data['k_sensor_width']
focal = data['k_f']

    # Resolution (as you mentioned before)
res_h = 512
res_w = 512

    # Object parameters
v_pos = mesh.vertices
v_pos = v_pos.T
t_pos_idx = mesh.faces
t_pos_idx = t_pos_idx
uvs = data['v_uvs']
    #texture_visuals = trimesh.visual.TextureVisuals(uv=data['v_uvs'], material=material)
    #mesh.visual = texture_visuals
    #mesh.visual = mesh.visual.to_color()
    #v_clr = mesh.visual.vertex_colors[:, :3]
    #v_clr = render_object(
    #        v_pos=v_pos,
    #        v_clr=None,
    #        t_pos_idx=t_pos_idx,
    #        plane_h=plane_h,
    #        plane_w=plane_w,
    #        res_h=res_h,
    #        res_w=res_w,
    #        focal=focal,
    #        eye=eye,
    #        up=up,
    #        target=target,
    #        uvs=uvs,
    #        textImg=texture_img,
    #        shading='tex'
    #        )

    #plt.imsave(f"demo1/Textured_image.png", v_clr)

    #v_clr = bake_texture_to_vertices(data['v_uvs'], texture_img)

    # Optional: Vertex Colors
    # Since 'v_clr' isn't in the dict, we can create a default gray for all vertices
    # Shape must match number of vertices: (128776, 3)


fps = data['k_fps']
duration = data['k_duration']
total_frames = fps * duration
axis_y = np.array([1, 0, 0])
center = np.array([0, 0, 0])
trafo = Trafo()

if __name__ == '__main__':

    with Pool() as p:
        frames_demo1: np.ndarray = p.map(render_frame_wrapper, range(int(total_frames)))
    print("All frames rendered.")
    frames_demo1 = np.array(frames_demo1)
    print(frames_demo1.shape)
    create_video_opencv(frames_demo1)
    