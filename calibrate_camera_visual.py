import os
import time
from typing import Optional
import click
import cv2
import numpy as np

from acquisition.video import get_video_input
from postprocessing.videofile_write import MP4VideoWriter
from postprocessing.image_hud import ImageHUD
from processing.camera import Camera
from processing.motion_tracking import CompoundVectorInferenceSparse, StaticVectorInferenceSparse, default_camera


usage_text = '''
Visual camera calibration tool.

Hit 's' to save image.

Hit 'f' to flip image horizontally.

Hit ESC to exit.
'''

@click.command()
@click.option('--path', required=False, type=str, help='Path to the input video file')
@click.option('--crop', required=False, type=float, help='Percent of HFOV to retain, 100 percent by default')
@click.option('--maxwidth', required=False, type=int, help='Downsample to maximum width in pixels, no resize by default')
def main(path: Optional[str], crop: Optional[float], maxwidth: Optional[int]):

    base_name = os.path.basename(path)
    file_name_without_extension = os.path.splitext(base_name)[0]
    flipImage = False
    video_input = get_video_input(path, crop=crop, maxwidth=maxwidth)

    visuzalizer = ImageHUD()
    video_writer = MP4VideoWriter(file_name_without_extension)

    camera1 = None
    camera2 = None
    is_continue = True

    while is_continue:
        frame = video_input.capture()
        if frame is None:
            break

        if camera1 is None:
            camera1 = Camera(
                sensor_width_mm=1/2.3 * 25.4,
                hfov_deg=150,
                image_width_pixels=frame.shape[1],
                image_height_pixels=frame.shape[0],
                fisheye=False,
                distortion_coefficients=np.array([-0.00091, -0.00091, 0.0, 0.0]),
            )

        if camera2 is None:
            camera2 = Camera(
                sensor_width_mm=1/3 * 25.4,
                hfov_deg=150,
                image_width_pixels=frame.shape[1],
                image_height_pixels=frame.shape[0],
                fisheye=True,
                distortion_coefficients=np.array([-0.00091, -0.00091, 0.0, 0.0]),
            )

        if flipImage:
            frame = cv2.flip(frame, 1)

        visuzalizer.setImage(frame)
        color_position = 1

        for i in range(100):
            coeffs = np.array([
                0.0 - float(i)/50000, 0.0 - float(i)/50000, 0.0, 0.0
            ])
            undistorted_frame = cv2.undistort(frame, camera1.camera_matrix, coeffs)
            visuzalizer.frame = undistorted_frame
            visuzalizer.write_lowertext(f'''F: {camera1.focal_distance}, DISTRT:{coeffs[0], coeffs[1]}
            \nHFOV: {camera1.hfov_deg} FISHEYE: {camera1.fisheye}
            ''', color_position)
            visuzalizer.render()
            video_writer.write_frame(visuzalizer.frame)
            time.sleep(0.01)

            ### key operation
            key = cv2.waitKey(1)
            if key == 27:         # exit on ESC
                print('Closing...')
                is_continue = False
                break
            elif key == ord('s'):   # save
                video_writer.capture_screen_frame(visuzalizer.frame)
                print('Saved displayed frame')
            elif key == ord('f'):   # save
                flipImage = not flipImage
                print("Flip image: " + {True: "ON", False: "OFF"}.get(flipImage))

            undistorted_frame = cv2.undistort(frame, camera2.camera_matrix, coeffs)
            visuzalizer.frame = undistorted_frame
            visuzalizer.write_lowertext(f'''F: {camera2.focal_distance}, DISTRT:{coeffs[0], coeffs[1]}
            \nHFOV: {camera2.hfov_deg} FISHEYE: {camera2.fisheye}
            ''', color_position)
            visuzalizer.render()
            video_writer.write_frame(visuzalizer.frame)
            time.sleep(0.01)

            ### key operation
            key = cv2.waitKey(1)
            if key == 27:         # exit on ESC
                print('Closing...')
                is_continue = False
                break
            elif key == ord('s'):   # save
                video_writer.capture_screen_frame(visuzalizer.frame)
                print('Saved displayed frame')
            elif key == ord('f'):   # save
                flipImage = not flipImage
                print("Flip image: " + {True: "ON", False: "OFF"}.get(flipImage))

    ## finish
    video_writer.cleanup()
    video_input.destroy()
    cv2.destroyWindow('preview')


if __name__ == '__main__':
    print(usage_text)
    main()
