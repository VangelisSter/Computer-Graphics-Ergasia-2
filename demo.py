import numpy as np
import trimesh
import matplotlib.pyplot as plt
from functions_file import render_object
from Trafo import Trafo

data = np.load("data.npy", allow_pickle=True).item()
data_prev = np.load("hw1.npy", allow_pickle=True).item()
mesh = trimesh.load("sphere.obj")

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

# Object Geometry
# v_pos is already (3, 128776). 
# Note: If our previous function expected (N, 3), we use v_pos.T
#v_pos = data['v_pos'] 
v_pos = mesh.vertices
v_pos = v_pos.T
#t_pos_idx = data['t_pos_idx']
t_pos_idx = mesh.faces
print(v_pos.shape)
t_pos_idx = t_pos_idx
print(t_pos_idx.shape)
#v_clr = np.ones(( v_pos.shape[1], 3)) * 0.7
v_clr = data_prev['v_clr']

# Optional: Vertex Colors
# Since 'v_clr' isn't in the dict, we can create a default gray for all vertices
# Shape must match number of vertices: (128776, 3)


fps = data['k_fps']
print(fps)
duration = data['k_duration']
print(duration)
total_frames = fps * duration
print(total_frames)
axis_y = np.array([0, 1, 0])
center = np.array([0, 0, 0])
trafo = Trafo()

frames_demo1 = []

for i in range(int(total_frames)):
    angle = (i / total_frames) * (2 * np.pi)
    trafo.rotate(axis_y, angle, center)
    v_pos_rotated = trafo.xform_pnts(v_pos)

    frame = render_object(v_pos_rotated, v_clr, t_pos_idx, plane_h, plane_w,
                          res_h, res_w, focal, eye, up, target)

    frames_demo1.append(frame)
    plt.imsave(f"demo1/frame_{i:02d}.png", frame)

print(data)