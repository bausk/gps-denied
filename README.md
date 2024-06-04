OpenCV OpticalFlow GPS Denied Navigator Module
==============================================

## About

This is a sample code of [Optical Flow](https://en.wikipedia.org/wiki/Optical_flow) casually with [OpenCV](http://opencv.org).

This is better version of 'samples/python2/opt_flow.py' included in OpenCV:

- Switchable to 4 types of optical flow methods,
- Not accumulating 'flow' for making it easy,
- Flipping video image horizontally for the use with webcam,
- Packing each methods into classes,
- Also runs on Raspberry Pi.

## Prior Art


## Prerequisites

#### Linux64

Use a miniconda or other anaconda install.

```
$ conda env create --name vio --file=environment.yml
$ python calculate.py --image_path=video_name.mp4
```

#### Orange PI 5

TBD