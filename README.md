# Camera lens tool

Wide camera lenses bend straight walls and shelves. With this tool you turn a few labelled knobs until the picture
looks right, then save the correction as a file you can use on live video.

It is for anyone who works with wide fixed cameras and wants straight pictures without learning lens maths.

![A hall with bent benches, and the same hall straightened](docs/before-after.jpg)

## Try it

You need [uv](https://docs.astral.sh/uv/) and a web browser.

    git clone https://github.com/pyultrasync/camera-lens-tool
    cd camera-lens-tool
    uv run lens demo

A page opens with a real photo and a drawn moving video, each before and after. Turn **Barrel** about 14 steps to
the left and watch the benches become straight. Press Ctrl+C in the terminal to stop.

![The page with its knobs, the photo and the video](docs/screen.png)

- **Save** writes the folder `lens-demo`. The next `lens demo` starts from it.
- **Pause**, then **Work on this frame**, puts the video frame in place of the photo.
- **Lens model** offers a second way to straighten, **Curve**, for lenses that give a round picture. Click the lens
  centre on the picture, open **Fine tuning** and fit the ring with **Lens circle**, then turn **Curve strength**.
- More knobs are folded below the main ones: fine tuning, move, stretch, flip and crop.

## Your own video

    uv run lens view <video or camera> <folder>

Give a video file, a camera address, or a camera number such as 0. If the folder already holds saved settings, the
tool starts from them.

The page is served on your computer only and loads nothing from the internet.

## What is saved

For a folder called `door`:

| File | What it is |
|---|---|
| `init_camera_config_door.json` | every knob value, so you can reopen it and keep tuning |
| `door.map.npy` | the correction itself |
| `door.jpg`, `door_corrected.png` | the picture before and after |

Load the correction once with `lens_map = numpy.load("door/door.map.npy")`. Then one line straightens each frame of
live video:

    corrected = cv2.remap(frame, lens_map, None, cv2.INTER_LINEAR)

## Limits

- You judge the result by eye. There is no automatic calibration and no accuracy number.
- One correction fits one picture size.
- Flat views from ceiling cameras are not included.
- It is not on PyPI; install it from a clone as above.

## Development

The page tests need Google Chrome.

    uv run ruff check .
    uv run pytest

## Licence and credit

The code is under Apache-2.0. The **Lens numbers** model uses [lensfunpy](https://github.com/letmaik/lensfunpy).

The photo is
["St. Joseph Church - Macton, ON (Interior)(Fisheye)"](https://commons.wikimedia.org/wiki/File:St._Joseph_Church_-_Macton,_ON_(Interior)(Fisheye).jpg)
by JFVoll, resized; the photo and its corrected copies here are under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0).
