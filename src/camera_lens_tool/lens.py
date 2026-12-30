"""The lens maths: knob settings in, a map for cv2.remap out, and the folder it is saved in."""

import json
import math
from functools import lru_cache
from pathlib import Path

import cv2
import lensfunpy
import numpy as np

# Every key of the settings file. The last five describe a ceiling camera and are only kept.
DEFAULTS = {
    "model": "ptlens",  # or "curve"; each uses its own lens numbers and all the others are shared
    "x_factor": 0.027509,
    "y_factor": -0.054383,
    "z_factor": 0.0,
    "curve_strength": 1.6,
    "curve_shape": 0.01,
    "circle": 0.42,  # radius of the lens picture, in picture widths
    "centre_x": 0.0,  # how far the lens centre is from the middle, in picture widths and heights
    "centre_y": 0.0,
    "soft_rim": 0.0,
    "rotate": 0.0,
    "x_skew_factor": 0.0,
    "zoom": 1.0,
    "x_offset": 0.0,
    "y_offset": 0.0,
    "aspect_factor": 1.0,
    "limit_top": 0,
    "limit_bottom": 0,
    "limit_left": 0,
    "limit_right": 0,
    "flip": 0,
    "camera360": False,
    "upper_r": 0.7,
    "lower_r": 0.1,
    "overlap": 0.1,
    "middle_alpha": 0.25,
}

FOCAL_LENGTH = 28.0
CROP_FACTOR = 0.577
LENS_XML = """<lensdatabase version="1">
<mount><name>mount</name><compat>Generic</compat></mount>
<camera><maker>maker</maker><model>camera</model><mount>mount</mount><cropfactor>{crop}</cropfactor></camera>
<lens><maker>maker</maker><model>lens</model><mount>mount</mount><cropfactor>{crop}</cropfactor>
<aspect-ratio>4:3</aspect-ratio>
<calibration><distortion model="ptlens" focal="{focal}" a="{a}" b="{b}" c="{c}"/></calibration></lens>
</lensdatabase>"""


@lru_cache(maxsize=1)  # the slow step; turning any other knob reuses it
def bend(a, b, c, width, height):
    """Return, for each straightened pixel, the x and y it comes from under the ptlens lens model."""
    xml = LENS_XML.format(crop=CROP_FACTOR, focal=FOCAL_LENGTH, a=a, b=b, c=c)
    database = lensfunpy.Database(xml=xml)
    camera = database.find_cameras("maker", "camera")[0]
    lens = database.find_lenses(camera, "maker", "lens")[0]
    modifier = lensfunpy.Modifier(lens, camera.crop_factor, width, height)
    modifier.initialize(FOCAL_LENGTH, aperture=1.4, distance=10)
    rough = modifier.apply_geometry_distortion()
    # The library's fast arithmetic makes the map jump every 4 pixels, which shows as jagged edges. The model is
    # a cubic of the distance from the middle, so find that cubic on every 7th pixel and use it for all of them.
    middle = np.array([width - 1, height - 1]) / 2
    away = np.stack(np.meshgrid(np.arange(width), np.arange(height)), axis=2) - middle
    distance = np.hypot(away[..., 0], away[..., 1]) / width
    terms = away[::7, ::7, :, None] * distance[::7, ::7, None, None] ** np.arange(4)
    cubic = np.linalg.lstsq(terms.reshape(-1, 4), (rough[::7, ::7] - middle).ravel(), rcond=None)[0]
    smooth = middle + away * np.polynomial.polynomial.polyval(distance, cubic)[..., None]
    return smooth.astype(np.float32)


def curve(settings, width, height):
    """Return how far right of and below the lens centre each straightened pixel comes from."""
    across, down = np.meshgrid(np.arange(width) - width / 2, np.arange(height) - height / 2)
    distance, radius = np.hypot(across, down), settings["circle"] * width
    # An earlier version of this tool added a border until the lens centre was in the middle. This is the corner
    # of that picture.
    corner_across = width * (0.5 + abs(settings["centre_x"]))
    corner_down = height * (0.5 + abs(settings["centre_y"]))
    angle, corner = distance / radius, math.hypot(corner_across, corner_down) / radius
    if settings["soft_rim"]:
        steps = np.linspace(0, corner, 2000)
        soft = [settings["soft_rim"] * math.erf(step) for step in steps]
        angle, corner = np.interp(angle, steps, soft), soft[-1]
    outside = angle >= 1
    most = math.sin(min(corner, 1))
    share = np.sin(np.minimum(angle, 1)) / most
    strength, shape = settings["curve_strength"], settings["curve_shape"]
    source = radius * most * ((1 + strength * share) ** shape - 1) / ((1 + strength) ** shape - 1)
    pull = source / np.maximum(distance, 1e-9)
    return np.where(outside, -corner_across, across * pull), np.where(outside, -corner_down, down * pull)


def build_map(settings, width, height):
    """Turn the settings into a height x width x 2 float32 map for cv2.remap."""
    middle_across, middle_down = width / 2, height / 2
    if settings["model"] == "curve":
        across, down = curve(settings, width, height)
        middle_across += settings["centre_x"] * width
        middle_down += settings["centre_y"] * height
    else:
        source = bend(settings["x_factor"], settings["y_factor"], settings["z_factor"], width, height)
        across, down = source[..., 0] - middle_across, source[..., 1] - middle_down
    cos, sin = math.cos(settings["rotate"]), math.sin(settings["rotate"])
    across, down = across * cos - down * sin, across * sin + down * cos
    across = across + settings["x_offset"] * width
    down = down + settings["y_offset"] * height
    across = across * (1 + settings["x_skew_factor"] * (height / 2 - down) / (2 * height))
    if settings["aspect_factor"] > 1:
        across = across * settings["aspect_factor"]
    else:
        down = down * (2 - settings["aspect_factor"])
    full = np.stack([across + middle_across, down + middle_down], axis=2).astype(np.float32)
    top, bottom, left, right = (settings[f"limit_{side}"] for side in ("top", "bottom", "left", "right"))
    full = full[
        int(height * top / 100) : int(height * (1 - bottom / 100)),
        int(width * left / 100) : int(width * (1 - right / 100)),
    ]
    if settings["flip"]:
        full = np.rot90(full, 2)
    scale = 1 / settings["zoom"]
    full = cv2.resize(full, None, fx=scale, fy=scale)
    # As in an earlier version of this tool: the crop numbers cut once more, now as pixels, and a picture made
    # bigger is cut at the right and bottom, back to the size of the source.
    return full[top : height - bottom, left : width - right]


def correct(frame, lens_map):
    """Straighten one picture or video frame."""
    return cv2.remap(frame, lens_map, None, cv2.INTER_LINEAR)


def files_in(folder):
    """Return the settings, map, snapshot and corrected picture paths for a camera's folder."""
    folder = Path(folder).resolve()
    name = folder.name
    return (
        folder / f"init_camera_config_{name}.json",
        folder / f"{name}.map.npy",
        folder / f"{name}.jpg",
        folder / f"{name}_corrected.png",
    )


def save_folder(folder, settings, lens_map, picture):
    """Write the four files of one camera."""
    settings_file, map_file, picture_file, corrected_file = files_in(folder)
    settings_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(map_file, lens_map)
    cv2.imwrite(str(picture_file), picture)
    cv2.imwrite(str(corrected_file), correct(picture, lens_map))
    saved = dict(settings)
    if not settings["flip"]:
        del saved["flip"]  # an earlier version of this tool flips whenever the key is there
    settings_file.write_text(json.dumps(saved, indent=4, sort_keys=True))


def read_settings(saved):
    """Return the settings held in a settings file, written by this tool or an earlier version of it."""
    if "x_factor" not in saved:
        raise ValueError("This is not a knob settings file.")
    if saved.get("camera360"):
        raise ValueError("These settings are for a ceiling camera, which this version cannot straighten yet.")
    return {key: saved.get(key, DEFAULTS[key]) for key in DEFAULTS} | {"flip": int("flip" in saved)}


def open_folder(folder):
    """Return the settings in a folder, and its picture or None if it has none."""
    settings_file, _, picture_file, _ = files_in(folder)
    settings = read_settings(json.loads(settings_file.read_text()))
    return settings, cv2.imread(str(picture_file))
