import cv2
import numpy as np

from preprocessing.plane import get_sparse_planes_from_optical_flow
from processing.matrix_operations import extract_rotation_translation


def infer_dense_rotation_translation(optical_flow_motion_field: np.ndarray, percentile=80):
    from_field, to_field = get_sparse_planes_from_optical_flow(
            optical_flow_motion_field,
            1.0,
            percentile
        )
    affine_transformation_matrix, inliers = cv2.estimateAffinePartial2D(
        from_field,
        to_field
    )

    theta, translation_vector = extract_rotation_translation(affine_transformation_matrix)
    return theta, translation_vector


def infer_sparse_rotation_translation(from_field: np.ndarray, to_field: np.ndarray):
    affine_transformation_matrix, inliers = cv2.estimateAffinePartial2D(
        from_field,
        to_field
    )

    theta, translation_vector = extract_rotation_translation(affine_transformation_matrix)
    return theta, translation_vector
