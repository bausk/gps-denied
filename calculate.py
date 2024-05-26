# Better samples/python2/opt_flow.py
# for Raspberry Pi

## reference
# - http://www.pyimagesearch.com/2015/03/30/accessing-the-raspberry-pi-camera-with-opencv-and-python/
# - http://stackoverflow.com/questions/2601194/displaying-a-webcam-feed-using-opencv-and-python
# - http://opencv-python-tutroals.readthedocs.io/en/latest/py_tutorials/py_gui/py_video_display/py_video_display.html

import os
from typing import Optional
import click
import cv2
import numpy as np

from acquisition.video import get_camera
from postprocessing.sparse_hud import SparseLinesHUD
from postprocessing.videofile_write import MP4VideoWriter
from postprocessing.image_hud import ImageHUD
from processing import optical_flow
from processing.motion_tracking import CompoundVectorInferenceSparse, StaticVectorInferenceSparse, default_camera
from processing.pose_tracking import CompoundPoseInference


usage_text = '''
Hit following to switch to:
1 - Dense optical flow by HSV color image (default);
2 - Dense optical flow by lines;
3 - Dense optical flow by warped image;
4 - Lucas-Kanade method.

Hit 's' to save image.

Hit 'f' to flip image horizontally.

Hit ESC to exit.
'''

def reset_processor(key, previous_frame):
    message, type = {
        ord('1'): ('==> Dense_by_hsv', 'dense_hsv'),
        ord('2'): ('==> Dense_by_lines', 'dense_lines'),
        ord('3'): ('==> Dense_by_warp', 'dense_warp'),
        ord('4'): ('==> Lucas-Kanade', 'lucas_kanade')
    }.get(key, ('==> Dense_by_hsv', 'dense_hsv'))
    print(message)
    of_processor = optical_flow.CreateOpticalFlow(type)
    of_processor.set1stFrame(previous_frame)
    return of_processor

@click.command()
@click.option('--image_path', required=False, type=str, help='Path to the input video file')
@click.option('--step', required=False, type=float, help='Interval between captured frames in seconds, each frame if not specified')
@click.option('--crop', required=False, type=float, help='Percent of HFOV to retain, 100 percent by default')
@click.option('--maxwidth', required=False, type=int, help='Downsample to maximum width in pixels, no resize by default')
def main(image_path: Optional[str], crop: Optional[float], maxwidth: Optional[int], step: Optional[float]):

    base_name = os.path.basename(image_path)
    file_name_without_extension = os.path.splitext(base_name)[0]
    flipImage = False
    camera = get_camera(image_path, crop=crop, maxwidth=maxwidth)

    visuzalizer = ImageHUD()
    video_writer = MP4VideoWriter(file_name_without_extension)

    inference_pipelines = [
        # [
        #     optical_flow.DenseOpticalFlowByLines(),
        #     [
        #         CompoundVectorInferenceDense(percentile=80)
        #     ],
        #     DenseLinesHUD(step=32),
        # ],
        [
            optical_flow.LucasKanadeOpticalFlow(
                feature_params=dict(
                    maxCorners=100,
                    qualityLevel=0.3,
                    minDistance=7,
                    blockSize=7
                ),
                lk_params=dict(
                    winSize=(15, 15),
                    maxLevel=2,
                    criteria=(
                        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                        10,
                        0.03
                    )
                ),
            ),
            [
                CompoundVectorInferenceSparse(),
                CompoundVectorInferenceSparse(undistort=False),
                StaticVectorInferenceSparse(),
                StaticVectorInferenceSparse(undistort=False),
                CompoundPoseInference(50),
            ],
            SparseLinesHUD(),
        ],
    ]

    while True:
        frame = camera.capture()
        if frame is None:
            break

        if flipImage:
            frame = cv2.flip(frame, 1)

        visuzalizer.setImage(frame)
        color_position = 1

        # Camera calibration code showing undistorted frame and undistortion parameters
        # Todo: isolate into a dedicated calibration tool
        # for i in range(100):
        #     centerpoint = visuzalizer.centerpoint
        #     camera_matrix = np.array([[default_camera.focal_distance, 0, centerpoint[0]],
        #                 [0, default_camera.focal_distance, centerpoint[1]],
        #                 [0, 0, 1]])
        #     coeffs = np.array([
        #         0.0 - float(i)/100000, 0.0 - float(i)/100000, 0.0, 0.0
        #     ])
        #     undistorted_frame = cv2.undistort(frame, camera_matrix, coeffs)
        #     visuzalizer.frame = undistorted_frame
        #     visuzalizer.write_lowertext(f'{default_camera.focal_distance}, {coeffs[0], coeffs[1]}', 1)
        #     visuzalizer.render()
        #     video_writer.write_frame(visuzalizer.frame)

        # visuzalizer.setImage(frame)

        for processor, vector_inferences, inference_hud in inference_pipelines:
            inference_hud: SparseLinesHUD
            _, processor_result = processor.apply(frame)

            visuzalizer.frame = inference_hud.draw(visuzalizer, processor_result)

            for vector_inference in vector_inferences:
                motion_vector = vector_inference.infer(processor_result)

                visuzalizer.draw_central_vector(motion_vector, color_position)

                text = vector_inference.get_title_message()
                visuzalizer.write_uppertext(text, color_position)
                text = vector_inference.get_parameter_message()
                visuzalizer.write_lowertext(text, color_position)

                color_position += 1


        visuzalizer.render()
        video_writer.write_frame(visuzalizer.frame)

        ### key operation
        key = cv2.waitKey(1)
        if key == 27:         # exit on ESC
            print('Closing...')
            break
        elif key == ord('s'):   # save
            cv2.imwrite('img_raw.png', frame)
            cv2.imwrite('img_w_flow.png', img)
            print("Saved raw frame as 'img_raw.png' and displayed as 'img_w_flow.png'")
        elif key == ord('f'):   # save
            flipImage = not flipImage
            print("Flip image: " + {True: "ON", False: "OFF"}.get(flipImage))
        elif ord('1') <= key <= ord('3'):
            dense_processor = reset_processor(key, frame)

    ## finish
    video_writer.cleanup()
    camera.destroy()
    cv2.destroyWindow('preview')


if __name__ == '__main__':
    print(usage_text)
    main()
