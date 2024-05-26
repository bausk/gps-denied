import cv2
import numpy as np

from processing.camera import Camera
from processing.motion_calculation import infer_dense_rotation_translation, infer_sparse_rotation_translation
from processing.optical_flow import SparseResult
from processing.base_tracking import BaseInference


default_camera = Camera(
    sensor_width_mm=1/2.3 * 25.4,
    hfov_deg=140,
    image_width_pixels=900,
    distortion_coefficients=np.array([-0.00091, -0.00091, 0.0, 0.0])
)


class CompoundVectorInferenceDense(BaseInference):
    def __init__(self, percentile) -> None:
        self.rotation_angles = []
        self.translation_vectors = []
        self.cumulative_motion_vector = np.array([0.0, 0.0])
        self.percentile: int = percentile

    def infer(self, vector_field: cv2.typing.MatLike):
        rotation_angle, translation_vector = infer_dense_rotation_translation(vector_field, self.percentile)
        self.rotation_angles.append(rotation_angle)
        self.translation_vectors.append(translation_vector)
        rotation_angle_rad = -np.radians(rotation_angle)
        rotation_matrix = np.array([[np.cos(rotation_angle_rad), -np.sin(rotation_angle_rad)],
                                     [np.sin(rotation_angle_rad), np.cos(rotation_angle_rad)]])
        self.cumulative_motion_vector = np.dot(rotation_matrix, self.cumulative_motion_vector)
        self.cumulative_motion_vector += translation_vector
        return self.cumulative_motion_vector
    
    def get_title_message(self):
        return f'{self.percentile}%'
    
    def get_parameter_message(self):
        return f'{self.percentile}%'


class CompoundVectorInferenceSparse(BaseInference):
    def __init__(self, camera=None, undistort=True) -> None:
        self.rotation_angles = []
        self.translation_vectors = []
        self.cumulative_motion_vector = np.array([0.0, 0.0])
        # Camera parameters
        if camera is None:
            camera = default_camera
        self.camera = camera
        self.undistort = undistort

    def infer(self, result: SparseResult):
        from_field, to_field = result.old_points, result.new_points

        if self.undistort:
            from_points_cartesian = self.camera.get_undistorted_points(from_field)
            to_points_cartesian = self.camera.get_undistorted_points(to_field)
        else:
            from_points_cartesian = from_field
            to_points_cartesian = to_field

        rotation_angle, translation_vector = infer_sparse_rotation_translation(from_points_cartesian, to_points_cartesian)

        # rotation_angle, translation_vector = infer_sparse_rotation_translation(from_field, to_field)
        self.rotation_angles.append(rotation_angle)
        self.translation_vectors.append(translation_vector)
        rotation_angle_rad = -np.radians(rotation_angle)
        rotation_matrix = np.array([[np.cos(rotation_angle_rad), -np.sin(rotation_angle_rad)],
                                     [np.sin(rotation_angle_rad), np.cos(rotation_angle_rad)]])
        self.cumulative_motion_vector = np.dot(rotation_matrix, self.cumulative_motion_vector)
        self.cumulative_motion_vector += translation_vector
        return self.cumulative_motion_vector
    
    def get_title_message(self):
        return 'SPRS'
    
    def get_parameter_message(self):
        return f'''UNDSTRT: {'Y' if self.undistort else 'N'}
        \nCAM: f{self.camera.focal_distance:.2f}
        \n{self.cumulative_motion_vector}
        '''


class StaticVectorInferenceSparse(BaseInference):
    def __init__(self, camera=None, undistort=True) -> None:
        self.starting_field: cv2.typing.MatLike = None
        if camera is None:
            camera = default_camera
        self.camera = camera
        self.undistort = undistort
        self.current_translation_vector = None

    def infer(self, result: SparseResult):
        """
        Static Spare Inference infers translation vector from the first frame to the current frame.
        To get point pairs, first frame needs to be filtered by the new valid positions filter.
        """
        to_field, valid_positions = result.new_pixels, result.valid_positions
        if self.starting_field is None:
            self.starting_field = result.original_points
            from_field = self.starting_field
        else:
            from_field = self.starting_field.reshape(-1, 1, 2)[valid_positions==1]
        
        if self.undistort:
            from_points_cartesian = self.camera.get_undistorted_points(from_field)
            to_points_cartesian = self.camera.get_undistorted_points(to_field)
        else:
            from_points_cartesian = from_field
            to_points_cartesian = to_field

        _, translation_vector = infer_sparse_rotation_translation(from_points_cartesian, to_points_cartesian)
        self.starting_field = from_field
        self.current_translation_vector = translation_vector
        return translation_vector

    def get_title_message(self):
        return 'SPRS-STATIC'

    def get_parameter_message(self):
        return f'''UNDSTRT: {'Y' if self.undistort else 'N'}
        \nCAM: f{self.camera.focal_distance:.2f}
        \n{self.current_translation_vector}
        '''
