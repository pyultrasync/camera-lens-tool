# Camera lens tool

Wide camera lenses bend straight walls and shelves. With this tool you turn a few labelled knobs until the picture
looks right, then save the correction as a file you can use on live video.

For a fisheye camera on the ceiling, it cuts the round picture into upright views. In rendered warehouse pictures with
nobody closer than 2.5 m, a people detector found 75 of 100 people in those views and 21 in the whole picture.
[Real ceiling footage is untested](#a-camera-on-the-ceiling).

It is for anyone with wide fixed cameras who wants straight pictures without learning lens maths.

![A hall with bent benches, and the same hall straightened](docs/before-after.jpg)

## Try it

You need [uv](https://docs.astral.sh/uv/) and a web browser.

    git clone https://github.com/pyultrasync/camera-lens-tool
    cd camera-lens-tool
    uv run lens demo

A page shows a real photo and a drawn video, each before and after. Turn **Barrel** about 14 steps to
the left and watch the benches become straight. Press Ctrl+C in the terminal to stop.

![The page with its knobs, the photo and the video](docs/screen.png)

- **Save** writes the folder `lens-demo`. The next `lens demo` starts from it.
- **Pause**, then **Work on this frame**, puts the video frame in place of the photo.
- **Lens model** offers a second way to straighten, **Curve**, for lenses that give a round picture. Click the lens
  centre on the picture, open **Fine tuning: the round lens picture** and fit the ring with **Lens circle**, then turn
  **Curve strength**.

## Your own video

    uv run lens view <video or camera> <folder>

Give a video file, a camera address, or a camera number such as 0. Settings already saved in
the folder are loaded.

The page runs on your computer only and loads nothing from the internet.

## A camera on the ceiling

A camera that looks straight down shows people lying, tilted or head down. **Ceiling views** cuts its round picture
into a flat top view of the middle and five views round it, in which people stand upright.

![A drawn ceiling picture with its slices, and the six views made from it](docs/ceiling-views.jpg)

1. Choose **Ceiling views** as the lens model.
2. Click the lens centre and fit the ring with **Lens circle**.
3. Check the rings by eye: someone whose feet are both just outside the orange ring should have their whole
   head inside the blue ring. **Inner edge** and **Top view** move them. The starting numbers keep a person 1.7 m tall whole in at
   least one view under 3 m and 6 m ceilings.

Under a 3 m ceiling the top view covers about 6 m of floor. The tool runs no detector. With one that
shrinks every picture to 640 pixels, and so misses people far out, this many of 100 were found:

| Rendered pictures | Whole picture | Top view and five views |
|---|---|---|
| Warehouse, nobody closer than 2.5 m | 21 | 75 |
| Rooms, everybody | 57 | 82 |
| Rooms, people under the camera | 71 | 72 |

The room pictures were picked for having someone under the camera. No real ceiling footage was tested.
[Credits](docs/credits.md)

## What is saved

For a folder called `door`:

| File | What it is |
|---|---|
| `init_camera_config_door.json` | every knob value, for later tuning |
| `door.map.npy` | the correction itself |
| `door.jpg`, `door_corrected.png` | the picture before and after |

A ceiling camera has a map and a picture for each view instead: `door_top.map.npy`, `door_top.png`,
`door_view1.map.npy`, `door_view1.png` and so on.

Load the correction once with `lens_map = numpy.load("door/door.map.npy")`. Then straighten each frame:

    corrected = cv2.remap(frame, lens_map, None, cv2.INTER_LINEAR)

`to_original(points, lens_map)` in `camera_lens_tool.lens` turns points of a corrected picture or view back into
the camera's picture.

## Where it can improve

Can you help? [Open an issue](https://github.com/pyultrasync/camera-lens-tool/issues).

- **Automatic calibration.** You judge the result by eye. A measured error would help.
- **Right under a ceiling camera.** Only the top view shows a whole person, and does no better than the whole picture.
- **Boxes on nobody.** In the warehouse, the views gave about 12 per 100 pictures, the whole picture 5.
- **Tall people and low ceilings.** At 3 m, someone 1.9 m tall can lose the top of the head at 0.85 to 1.0 m from the
  spot under the camera. At 2.5 m, set **Top view** to 65 percent and leave **Inner edge** as it is, or people near the
  camera can be cut in every view.
- **Real ceiling footage.** Any results would help.

By design, one correction fits one picture size, and ceiling views need a camera that looks straight down. More than 5
views need more **Overlap**: 50 percent for 6 views, 60 for 7 or 8.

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
