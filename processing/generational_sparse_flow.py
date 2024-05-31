from dataclasses import dataclass
from hmac import new
import numpy as np
import cv2

from processing.optical_flow import IOpticalFlow


class GenerationalLKFlow(IOpticalFlow):
    def __init__(self, OpticalFlowClass):
        self.OpticalFlowClass = OpticalFlowClass
        self.flow_processors = []
        self.starting_frames = []
        self.compound_vectors = []
        return super().__init__()

    def set1stFrame(self, frame):
        self.first_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def apply(self, frame):
        if self.p0 is None:
            self.set1stFrame(frame)

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # calculate optical flow
        p1, st, err = cv2.calcOpticalFlowPyrLK(self.old_gray, frame_gray,
                                               self.p0, None, **self.lk_params)

        # Select good points
        good_new = p1[st==1]
        good_old = self.p0[st==1]

        centerpoint = np.array([frame_gray.shape[1] // 2, frame_gray.shape[0] // 2])
        old_points = good_old - centerpoint
        new_points = good_new - centerpoint

        # Update the previous frame and previous points
        self.old_gray = frame_gray.copy()
        self.p0 = good_new.reshape(-1, 1, 2)

        # Pixels are calculated from top left corner of the image,
        # points are calculated from the center of the image.
        sparse_result = SparseResult(
            old_pixels = good_old,
            new_pixels = good_new,
            old_points = old_points,
            new_points = new_points,
            original_points = self.p0,
            valid_positions = st,

        )
        return frame, sparse_result
