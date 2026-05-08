import numpy as np

class Trafo:
    """
    Implements an affine transformation matrix
    """
    def __init__(self):
        self.rot_mat = np.eye(3)
        self.t_vec = np.zeros([3])
    
    def translate(self, t_vec: np.ndarray) -> None:
        """
        Adds the specified translation vector to the object's 
        translation vector
        """
        self.t_vec = self.t_vec + t_vec
    
    def rotate(self, axis: np.ndarray, angle: float, center: np.ndarray) -> None:
        """
        Calculates a rotation matrix from the specified axis angle components
        and composes it the the object's rotation matrix
        """
        # First ensure the axis is a unit vector
        u = axis / np.linalg.norm(axis)

        # Calculate the trigonometric values
        c = np.cos(angle)
        s = np.sin(angle)

        # Initialize the skew-symmetric cross protudct matrix
        K = np.array([
        [0, -u[2], u[1]],
        [u[2], 0, -u[0]],
        [-u[1], u[0], 0]
        ])

        # Now R = cos(a)I + sin(a)K + (1 - cos(a))(u ⊗ u)
        # We can calculate (u ⊗ u) from np.outer(u, u)
        rotation_matrix = (c * np.eye(3) +
                            s * K +
                            (1 - c) * np.outer(u, u))
        self.rot_mat = rotation_matrix @ self.rot_mat # matrix multiplication

    def xform_pnts(self, pts: np.ndarray) -> np.ndarray:
        """
        Transforms the incoming points w.r.t the object's
        affine transformation
        """
        # Initialize the affine matrix
        affine_matrix = np.eye(4)
        # Insert the rotation matrix and translation vector
        affine_matrix[:3, :3] = self.rot_mat
        affine_matrix[:3, 3] = self.t_vec.flatten()
        # We assume the input point is not in homogenous and it is 3xN
        ones = np.ones((1, pts.shape[1]))
        pts_homogenous = np.vstack([pts, ones])
        # Rh * p
        transformed_points_homogenous = affine_matrix @ pts_homogenous # Since it is 4xN
        # We keep the 3D coordinates
        transformed_points = transformed_points_homogenous[:3, :]

        return transformed_points # We want to return the same way we received, in 3xN

    def sys2sys(self, sys_src: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """
        Converts the incoming points defined in sys_src coordinate frame
        to the coordinate frame specified by the object's rotation matrix
        and an origin defined by t_vec.
        """

        # For the destination points it is true that P_dest = M_dest^-1 * M_src * P_src

        # Calculate the rotation matrix transpose
        rot_mat_transpose = self.rot_mat.T
        temp_matrix: np.ndarray = - rot_mat_transpose @ self.t_vec

        # Construct the object's (destination) affine matrix
        # Since we have no scaling we can calculate the inverse
        M_dest_inv = np.eye(4)
        M_dest_inv[:3, :3] = rot_mat_transpose
        M_dest_inv[:3, 3] = temp_matrix.flatten()

        # We assume that pts is 3xN, so we must make them homogenous
        ones = np.ones((1, pts.shape[1]))
        pts_homogenous = np.vstack([pts, ones])

        # Compute relative transformation matrix
        M_rel = M_dest_inv @ sys_src
        
        # Apply transformation 
        transformed_pts_homogenous = (M_rel @ pts_homogenous)

        # We keep the 3D coordinates
        return transformed_pts_homogenous[:3, :]