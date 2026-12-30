import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from camera_lens_tool.invented import grid_picture, through_wide_lens
from camera_lens_tool.lens import (
    DEFAULTS,
    build_map,
    correct,
    files_in,
    open_folder,
    read_settings,
    save_folder,
)
from camera_lens_tool.screen import KNOBS, turned

WIDTH, HEIGHT = 640, 360
RECORDED = np.load(Path(__file__).with_name("recorded_maps.npz"))


@pytest.mark.parametrize("name", [name for name in RECORDED.files if not name.endswith("_about")])
def test_map_matches_the_recording_of_an_earlier_version(name):
    """The recording holds every 16th pixel of maps made once by an earlier version of this tool."""
    about = json.loads(str(RECORDED[f"{name}_about"]))
    lens_map = build_map(DEFAULTS | about["changes"], *about["size"])
    assert (lens_map.dtype, list(lens_map.shape)) == (np.float32, about["output"])
    apart = np.abs(lens_map[::16, ::16] - RECORDED[name])
    assert apart.mean() < 0.2
    assert apart.max() < 1.1  # single recorded pixels carry the rounding of the lens library


def test_straightened_edges_are_smooth():
    lens_map = knob_turned("barrel", -14)
    for line in (lens_map[HEIGHT // 6, :, 1], lens_map[:, WIDTH // 6, 0]):
        assert np.abs(np.diff(line, 3)).max() < 0.01  # no pixel jumps away from its neighbours


def test_every_setting_is_in_the_recording():
    changes = [json.loads(str(RECORDED[name]))["changes"] for name in RECORDED.files if "_about" in name]
    with_a_knob = {key for knob in KNOBS.values() for key in knob["keys"]}
    assert {key for change in changes for key in change} == with_a_knob | {"model"}


def knob_turned(name, steps):
    return build_map(turned(DEFAULTS, KNOBS[name], steps), WIDTH, HEIGHT)


def dot_after(name, steps, x, y):
    """Return where a dot drawn at x, y is seen after turning one knob."""
    picture = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.circle(picture, (x, y), 6, 255, -1)
    seen_y, seen_x = np.nonzero(correct(picture, knob_turned(name, steps)) > 128)
    return seen_x.mean(), seen_y.mean()


def test_barrel_left_straightens_a_bowed_line_and_right_bows_it_more():
    scene = np.zeros((1280, 2240), np.uint8)
    cv2.line(scene, (0, 320), (2240, 320), 255, 8)

    def bow(picture):
        middle, side = (np.nonzero(picture[:, x] > 128)[0].mean() for x in (640, 200))
        return side - middle

    bowed = through_wide_lens(scene)
    left, right = (
        bow(correct(bowed, build_map(turned(DEFAULTS, KNOBS["barrel"], steps), 1280, 720)))
        for steps in (-15, 15)
    )
    assert abs(left) < bow(bowed) / 4
    assert right > bow(bowed)


@pytest.mark.parametrize("name", ["a", "b", "c"])
def test_each_lens_number_alone_bends_the_same_way_as_barrel(name):
    assert dot_after(name, -15, 600, 180)[0] > dot_after(name, 0, 600, 180)[0] + 1


def test_rotate_right_turns_the_picture_anticlockwise():
    assert dot_after("rotate", 10, 520, 180) == pytest.approx((515, 145), abs=3)


def test_skew_right_narrows_the_top_and_leaves_the_bottom():
    top, bottom = (dot_after("skew", 10, 500, y)[0] - dot_after("skew", 0, 500, y)[0] for y in (60, 300))
    assert top < -20 and abs(bottom) < 10


def test_scale_right_makes_the_picture_smaller_and_left_bigger():
    assert knob_turned("scale", 10).shape == (HEIGHT / 2, WIDTH / 2, 2)
    assert dot_after("scale", -5, 100, 100) == pytest.approx((200, 200), abs=5)


def test_saved_folder_reopens_and_its_map_works_with_opencv_alone(tmp_path):
    picture = grid_picture()
    settings = DEFAULTS | {"x_factor": -0.012491, "rotate": 0.1, "x_skew_factor": 0.15, "zoom": 1.3}
    lens_map = build_map(settings, 1280, 720)
    save_folder(tmp_path / "door", settings, lens_map, picture)

    assert sorted(path.name for path in (tmp_path / "door").iterdir()) == [
        "door.jpg",
        "door.map.npy",
        "door_corrected.png",
        "init_camera_config_door.json",
    ]
    reopened, snapshot = open_folder(tmp_path / "door")
    assert reopened == settings
    assert np.array_equal(np.load(tmp_path / "door" / "door.map.npy"), lens_map)
    assert np.abs(snapshot.astype(int) - picture).mean() < 3
    by_hand = cv2.remap(picture, np.load(tmp_path / "door" / "door.map.npy"), None, cv2.INTER_LINEAR)
    assert np.array_equal(cv2.imread(str(tmp_path / "door" / "door_corrected.png")), by_hand)


def test_move_right_moves_the_picture_right_and_up():
    x, y = dot_after("sideways", 0, 400, 180)
    assert dot_after("sideways", 10, 400, 180) == pytest.approx((x + WIDTH / 10, y), abs=3)
    assert dot_after("updown", 10, 400, 180) == pytest.approx((x, y - HEIGHT / 10), abs=3)


def test_stretch_right_narrows_the_picture_and_left_flattens_it():
    x, y = dot_after("stretch", 0, 500, 60)
    narrow, flat = dot_after("stretch", 20, 500, 60), dot_after("stretch", -20, 500, 60)
    assert narrow[0] < x - 20 and narrow[1] == pytest.approx(y, abs=2)
    assert flat[1] > y + 15 and flat[0] == pytest.approx(x, abs=2)


def test_flip_turns_the_picture_upside_down():
    x, y = dot_after("flip", 0, 500, 60)
    assert dot_after("flip", 1, 500, 60) == pytest.approx((WIDTH - x, HEIGHT - y), abs=2)


@pytest.mark.parametrize("side", ["top", "bottom", "left", "right"])
def test_crop_cuts_its_own_side(side):
    whole, cut = knob_turned(f"crop_{side}", 0), knob_turned(f"crop_{side}", 10)
    # Ten percent; at the top and left ten pixels more, as in an earlier version of this tool.
    kept = {
        "top": whole[HEIGHT // 10 + 10 :],
        "bottom": whole[: -HEIGHT // 10],
        "left": whole[:, WIDTH // 10 + 10 :],
        "right": whole[:, : -WIDTH // 10],
    }
    assert np.array_equal(cut, kept[side])


def curve_dot(name, steps, x, y):
    """Return where a dot drawn at x, y is seen under the curve model after turning one knob, and its area."""
    picture = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.circle(picture, (x, y), 6, 255, -1)
    settings = turned(DEFAULTS | {"model": "curve"}, KNOBS[name], steps)
    seen_y, seen_x = np.nonzero(correct(picture, build_map(settings, WIDTH, HEIGHT)) > 128)
    return seen_x.mean(), seen_y.mean(), len(seen_x)


@pytest.mark.parametrize("name, more, less", [("strength", 10, -10), ("shape", 0, 50), ("soft_rim", 1, 0)])
def test_curve_straightens_more_when_it_pulls_the_edges_in(name, more, less):
    assert curve_dot(name, more, 500, 180)[0] < curve_dot(name, less, 500, 180)[0] - 5


def test_lens_circle_hides_what_lies_beyond_it():
    white = np.full((HEIGHT, WIDTH), 255, np.uint8)
    white[0, 0] = 0  # everything beyond the circle shows the corner of the picture
    for steps, radius in ((-22, 0.2 * WIDTH), (-12, 0.3 * WIDTH)):
        lens_map = build_map(turned(DEFAULTS | {"model": "curve"}, KNOBS["circle"], steps), WIDTH, HEIGHT)
        shown = correct(white, lens_map)
        assert shown[HEIGHT // 2, int(WIDTH / 2 + radius) - 3] == 255
        assert shown[HEIGHT // 2, int(WIDTH / 2 + radius) + 3] == 0


def test_a_lens_centre_to_the_right_or_below_comes_to_the_middle():
    right, below = 0.1 * WIDTH, 0.1 * HEIGHT
    assert curve_dot("centre_across", 20, int(WIDTH / 2 + right), 180)[0] == pytest.approx(WIDTH / 2, abs=2)
    assert curve_dot("centre_down", 20, 320, int(HEIGHT / 2 + below))[1] == pytest.approx(HEIGHT / 2, abs=2)


def test_settings_file_of_an_earlier_version_is_read():
    """Invented values. An older file has no ceiling camera keys, and flips whenever the key is there."""
    old = {
        "x_factor": 0.0115,
        "y_factor": -0.0704,
        "z_factor": -0.016,
        "x_skew_factor": 0.1,
        "aspect_factor": 1.03,
        "rotate": 0.0349,
        "zoom": 1.2,
        "x_offset": 0.02,
        "y_offset": -0.01,
        "limit_top": 11,
        "limit_bottom": 0,
        "limit_left": 0,
        "limit_right": 12,
    }
    assert read_settings(old) == DEFAULTS | old
    assert read_settings(old | {"flip": True, "camera360": False, "upper_r": 0.6}) == DEFAULTS | old | {
        "flip": 1,
        "upper_r": 0.6,
    }


def test_flip_is_saved_only_when_it_is_on(tmp_path):
    for flip in (0, 1):
        settings = DEFAULTS | {"flip": flip}
        save_folder(tmp_path, settings, build_map(settings, 64, 48), np.zeros((48, 64, 3), np.uint8))
        assert ("flip" in json.loads(files_in(tmp_path)[0].read_text())) == bool(flip)
        assert open_folder(tmp_path)[0] == settings


def test_other_files_and_ceiling_cameras_are_refused():
    with pytest.raises(ValueError, match="not a knob settings file"):
        read_settings({"rotate_degree": 0})
    with pytest.raises(ValueError, match="ceiling camera"):
        read_settings(DEFAULTS | {"camera360": True})
