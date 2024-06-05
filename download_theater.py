import sys
import click
import cv2
import numpy as np
import os
from dotenv import load_dotenv

from satellite.coordinates import LEVEL3_X_STEP_DEGREES, LEVEL3_Y_STEP_DEGREES, dms_to_decimal
from satellite.google_api import get_static_map


usage_text = '''
Download theater map.
'''

load_dotenv()


@click.command()
@click.option('--start', required=True, type=str, help='Start corner coordinates of the theater, lower left')
@click.option('--end', required=True, type=str, help='End corner coordinates of the theater, upper right')
def main(start: str, end: str):
    start_coords = start.split(',')
    end_coords = end.split(',')
    start_lat = dms_to_decimal(start_coords[0])
    start_lon = dms_to_decimal(start_coords[1])
    end_lat = dms_to_decimal(end_coords[0])
    end_lon = dms_to_decimal(end_coords[1])

    level_start_lat = round(start_lat / LEVEL3_Y_STEP_DEGREES) * LEVEL3_Y_STEP_DEGREES
    level_start_lon = round(start_lon / LEVEL3_X_STEP_DEGREES) * LEVEL3_X_STEP_DEGREES
    level_end_lat = round(end_lat / LEVEL3_Y_STEP_DEGREES) * LEVEL3_Y_STEP_DEGREES
    level_end_lon = round(end_lon / LEVEL3_X_STEP_DEGREES) * LEVEL3_X_STEP_DEGREES

    lat_exhausted = False
    lon_exhausted = False
    
    original_cwd = os.getcwd()
    dir_path = os.path.dirname(os.path.realpath(sys.argv[0]))
    os.chdir(dir_path)
    try:
        os.mkdir('theater')
    except FileExistsError:
        pass
    os.chdir('theater')
    
    current_lat = level_start_lat
    while not lat_exhausted:
        current_lon = level_start_lon
        while not lon_exhausted:
            normalized_lat = f'{current_lat:.6f}'
            normalized_lon = f'{current_lon:.6f}'
            image_name = f'GOOG_L03_V01_{normalized_lat}_{normalized_lon}.png'
            if os.path.exists(image_name):
                print(f'Image {image_name} already exists in theater DB')
            else:
                image = get_static_map(normalized_lat, normalized_lon, 3)
                cv2.imwrite(image_name, image)
                print(f'Image {image_name} saved')

            if current_lon > level_end_lon:
                lon_exhausted = True
            current_lon += LEVEL3_X_STEP_DEGREES
        lon_exhausted = False

        if current_lat > level_end_lat:
            lat_exhausted = True

        current_lat += LEVEL3_Y_STEP_DEGREES

    os.chdir(original_cwd)

if __name__ == '__main__':
    print(usage_text)
    main()
