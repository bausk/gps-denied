OpenCV OpticalFlow GPS Denied Navigator Module
==============================================

## About

Visual odometry implementation.

This is better version of 'samples/python2/opt_flow.py' included in OpenCV:

- Switchable to 4 types of optical flow methods,
- Not accumulating 'flow' for making it easy,
- Flipping video image horizontally for the use with webcam,
- Packing each methods into classes,
- Also runs on Raspberry Pi.

## Prior Art

Implementation was inspired by the following in order of development timeline:

**2024-05-20** https://github.com/daisukelab/cv_opt_flow/ - example structure

**2024-06-05** https://github.com/ClayFlannigan/icp - ICP implementation

Image stitching algorithm borrowed from, in order of development timeline:

**2024-06-05** https://stackoverflow.com/questions/58289029/stitching-aerial-images-in-python-with-open-cv


## Usage

#### Linux64

Use a miniconda or other anaconda install.

```
$ conda env create --name vio --file=environment.yml
$ python calculate.py --image_path=video_name.mp4
```

#### Orange PI 5

Assuming Python 3.10.x is installed, use virtualenv or otherwise install Orange PI specific dependencies:

```
$ pip install -r requirements-orangepi.txt
```

If USB camera is connected, main pipeline should work:

```
$ python calculate.py --maxwidth=1000
```

## Camera Calibration

Visual camera calibration is implemented in

```
$ python calibrate_camera_visual.py
```

Use parameters that seem to be visually okay. Currently, camera parameters haven't been worked out properly and should not be used.

##
