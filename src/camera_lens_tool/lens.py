"""The lens maths: knob settings in, a map for cv2.remap out, and the folder it is saved in."""

import json
import math
import re
from functools import lru_cache
from pathlib import Path

import cv2
import lensfunpy
import numpy as np

# Every key of the settings file. The last eight describe a ceiling camera; a wall camera only keeps them.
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
    "views": 5,  # views round the top view
    "top_r": 0.5,  # how far out the top view looks, as a share of the lens circle; 0 for no top view
    "lower_r": 0.15,  # where the views round it start and end
    "upper_r": 0.9,
    "overlap": 0.4,  # how much wider a view is than its slice of the circle
    "lens_angle": 180,  # degrees the lens sees from rim to rim
    "middle_alpha": 0.25,  # only kept, for an earlier version of this tool
}
CEILING_KEYS_ADDED = ("views", "top_r", "lens_angle")  # an earlier version of this tool does not know them
VIEW_WIDTH, VIEW_HEIGHT = 900, 640  # the top view is VIEW_HEIGHT x VIEW_HEIGHT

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
    """Turn the settings into a height x width x 2 float32 map for cv2.remap.

    For a ceiling camera it holds all views side by side.
    """
    if settings["camera360"]:
        return np.hstack(list(view_maps(settings, width, height).values()))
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


def view_maps(settings, width, height):
    """Return the maps for cv2.remap of a ceiling camera by name: "top", then "view1", "view2" and so on.

    The top view is flat and looks straight down. The others are slices of the lens circle round it, unrolled
    with the rim at the top.
    """
    centre = width * (0.5 + settings["centre_x"]), height * (0.5 + settings["centre_y"])
    rim = settings["circle"] * width * math.sin(1)  # the ring the page shows, the same as for the curve
    maps = {}
    if settings["top_r"]:
        half_angle, middle = math.radians(settings["lens_angle"] / 2), (VIEW_HEIGHT - 1) / 2
        focal = middle / math.tan(settings["top_r"] * half_angle)
        across, down = np.meshgrid(np.arange(VIEW_HEIGHT) - middle, np.arange(VIEW_HEIGHT) - middle)
        distance = np.hypot(across, down)
        pull = np.arctan(distance / focal) / half_angle * rim / distance
        maps["top"] = across * pull, down * pull
    away = np.linspace(settings["upper_r"] * rim, settings["lower_r"] * rim, VIEW_HEIGHT)[:, None]
    slice_angle = 2 * math.pi / settings["views"]
    across_view = np.linspace(-0.5, 0.5, VIEW_WIDTH) * slice_angle * (1 + settings["overlap"])
    for number in range(settings["views"]):  # the first view looks right, the next ones follow clockwise
        angle = number * slice_angle + across_view
        maps[f"view{number + 1}"] = away * np.cos(angle), away * np.sin(angle)
    return {name: (np.stack(source, axis=2) + centre).astype(np.float32) for name, source in maps.items()}


def to_original(points, lens_map):
    """Return where points x, y of a corrected picture or view are in the original picture.

    A point outside the view is moved to its border first.
    """
    points = np.asarray(points, np.float32).reshape(-1, 1, 2)
    if not len(points):  # a frame without detections
        return points.reshape(0, 2)
    return cv2.remap(lens_map, points, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 2)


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
    """Write the files of one camera: the settings and picture, and a map and corrected picture for each view."""
    settings_file, map_file, picture_file, corrected_file = files_in(folder)
    folder = settings_file.parent
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(picture_file), picture)
    # Maps of an earlier save, perhaps of another kind of camera, must not be left to be loaded by mistake. A picture
    # goes only with its map, so nothing else in the folder is touched.
    own_map = re.compile(rf"({re.escape(folder.name)}(?:_top|_view\d+)?)\.map\.npy")
    for found in [own_map.fullmatch(path.name) for path in folder.iterdir()]:
        if found:
            (folder / found[0]).unlink()
            old_picture = corrected_file if found[0] == map_file.name else folder / f"{found[1]}.png"
            old_picture.unlink(missing_ok=True)
    if settings["camera360"]:
        for name, view_map in view_maps(settings, picture.shape[1], picture.shape[0]).items():
            np.save(folder / f"{folder.name}_{name}.map.npy", view_map)
            cv2.imwrite(str(folder / f"{folder.name}_{name}.png"), correct(picture, view_map))
    else:
        np.save(map_file, lens_map)
        cv2.imwrite(str(corrected_file), correct(picture, lens_map))
    saved = dict(settings)
    if not settings["flip"]:
        del saved["flip"]  # an earlier version of this tool flips whenever the key is there
    if not settings["camera360"]:
        for key in CEILING_KEYS_ADDED:
            del saved[key]
    settings_file.write_text(json.dumps(saved, indent=4, sort_keys=True))


def read_settings(saved):
    """Return the settings held in a settings file, written by this tool or an earlier version of it."""
    if "x_factor" not in saved:
        raise ValueError("This is not a knob settings file.")
    if not 2 <= saved.get("views", 2) <= 8:
        raise ValueError(f"These settings ask for {saved['views']} ceiling views. This tool makes 2 to 8.")
    return {key: saved.get(key, DEFAULTS[key]) for key in DEFAULTS} | {"flip": int("flip" in saved)}


def open_folder(folder):
    """Return the settings in a folder, and its picture or None if it has none."""
    settings_file, _, picture_file, _ = files_in(folder)
    settings = read_settings(json.loads(settings_file.read_text()))
    return settings, cv2.imread(str(picture_file))
