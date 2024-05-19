import cv2
import numpy as np

from processing.motion_calculation import infer_dense_rotation_translation, infer_sparse_rotation_translation
from processing.optical_flow import SparseResult


class BaseInference:
    def infer(self, result):
        raise NotImplementedError()

    def get_message(self):
        return self.__class__.__name__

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
    
    def get_message(self):
        return f'{self.percentile}%'


class CompoundVectorInferenceSparse(BaseInference):
    def __init__(self) -> None:
        self.rotation_angles = []
        self.translation_vectors = []
        self.cumulative_motion_vector = np.array([0.0, 0.0])

    def infer(self, result: SparseResult):
        from_field, to_field = result.old_points, result.new_points
        rotation_angle, translation_vector = infer_sparse_rotation_translation(from_field, to_field)
        self.rotation_angles.append(rotation_angle)
        self.translation_vectors.append(translation_vector)
        rotation_angle_rad = -np.radians(rotation_angle)
        rotation_matrix = np.array([[np.cos(rotation_angle_rad), -np.sin(rotation_angle_rad)],
                                     [np.sin(rotation_angle_rad), np.cos(rotation_angle_rad)]])
        self.cumulative_motion_vector = np.dot(rotation_matrix, self.cumulative_motion_vector)
        self.cumulative_motion_vector += translation_vector
        return self.cumulative_motion_vector
    
    def get_message(self):
        return 'SPARSE'


class StaticVectorInferenceSparse:
    def __init__(self) -> None:
        self.starting_field: cv2.typing.MatLike = None

    def infer(self, result: SparseResult):
        from_field, to_field = result.old_points, result.new_points
        if self.starting_field is None:
            self.starting_field = from_field
        _, translation_vector = infer_sparse_rotation_translation(self.starting_field, to_field)
        return translation_vector

    def get_message(self):
        return 'SPARSE-STATIC'
