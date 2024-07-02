import os
from typing import Optional
import click
import cv2

from acquisition.video_input import get_video_input
from postprocessing.videofile_write import MP4VideoWriter

usage_text = '''
Record camera indefinitely.
'''


@click.command()
@click.option('--image_path', required=False, type=str, help='Path to the input video file')
@click.option('--crop', required=False, type=float, help='Percent of HFOV to retain, 100 percent by default')
@click.option('--maxwidth', required=False, type=int, help='Downsample to maximum width in pixels, no resize by default')
def main(image_path: Optional[str], crop: Optional[float], maxwidth: Optional[int]):

    base_name = os.path.basename(image_path or '')
    file_name_without_extension = os.path.splitext(base_name)[0]
    camera = get_video_input(image_path, crop=crop, maxwidth=maxwidth)

    video_writer = MP4VideoWriter(file_name_without_extension)
    frame_count = 0

    while True:
        frame = camera.capture()
        if frame is None:
            break
        video_writer.write_frame(frame)
        frame_count += 1

        if frame_count > 1200:
            video_writer.cleanup()
            del video_writer
            video_writer = MP4VideoWriter(file_name_without_extension)
            frame_count = 0

    ## finish
    video_writer.cleanup()
    camera.destroy()
    cv2.destroyWindow('preview')


if __name__ == '__main__':
    print(usage_text)
    main()
