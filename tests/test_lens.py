import itertools
import json
import re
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
    to_original,
    view_maps,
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
    with_a_knob = {
        key for knob in KNOBS.values() if knob.get("models") != ["ceiling"] for key in knob["keys"]
    }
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


RIM = 0.5 * 720  # of the invented ceiling camera
CEILING = DEFAULTS | {"camera360": True, "circle": RIM / 1280 / np.sin(1)}
CEILING_MAPS = view_maps(CEILING, 1280, 720)


PERSON = {0: 0.3, 1.4: 0.5, 1.5: 0.2, 1.7: 0.2}  # how wide a person is at each height, in metres
PILLAR = {0: 0.5, 1.7: 0.5}


def draw_person(picture, right, below, colour, ceiling=3.0, shape=PERSON):
    """Draw an upright person as an ideal ceiling fisheye sees them, metres right of and below the camera.

    The lens hangs `ceiling` metres up, sees 180 degrees and fills the picture from top to bottom.
    """
    height, width = picture.shape[:2]
    turn, up = (part.ravel() for part in np.meshgrid(np.linspace(0, 2 * np.pi, 24), np.linspace(0, 1.7, 35)))
    half = np.interp(up, list(shape), list(shape.values())) / 2
    across, down = right + half * np.cos(turn), below + half * np.sin(turn)
    away = np.hypot(across, down)
    # The distance from the lens centre grows evenly with the angle from straight down.
    pull = np.arctan2(away, ceiling - up) / (np.pi / 2) * height / 2 / away
    outline = np.stack([width / 2 + across * pull, height / 2 + down * pull], axis=1)
    cv2.fillConvexPoly(picture, cv2.convexHull(np.rint(outline).astype(np.int32)), colour)


def views_holding(maps, spot, ceiling=3.0, shape=PERSON):
    """Return the names of the views that show the whole person: seen, and touching no edge of the view."""
    picture, whole = np.zeros((720, 1280), np.uint8), []
    draw_person(picture, *spot, 255, ceiling, shape)
    for name, view_map in maps.items():
        shown = correct(picture, view_map) > 128
        if shown[1:-1, 1:-1].any() and shown.sum() == shown[1:-1, 1:-1].sum():
            whole.append(name)
    return whole


def spot(degrees, distance):
    return distance * np.cos(np.radians(degrees)), distance * np.sin(np.radians(degrees))


# 0 is the middle of the first view, 36 a seam, 45 a corner of the top view, and 180 a seam where the top view is
# narrowest. Then once round the camera at three distances.
SPOTS = [spot(degrees, distance) for degrees in (0, 36, 45, 180) for distance in np.arange(0, 7.6, 0.1)]
SPOTS += [spot(degrees, distance) for distance in (1, 1.5, 4) for degrees in range(0, 360, 6)]


@pytest.mark.parametrize("shape", [PERSON, PILLAR])
@pytest.mark.parametrize("ceiling", [3.0, 6.0])
def test_a_person_is_whole_in_a_view_wherever_they_stand(ceiling, shape):
    assert [place for place in SPOTS if not views_holding(CEILING_MAPS, place, ceiling, shape)] == []


@pytest.mark.parametrize("views, percent", [(6, 50), (7, 60), (8, 60)])
def test_the_overlap_named_beside_the_views_knob_keeps_people_whole(views, percent):
    assert {str(views), str(percent)} <= set(re.findall(r"\d+", KNOBS["views"]["text"]))
    seams = [360 / views * (number + 0.5) for number in range(views)]
    # Past 2 m a person is narrow enough for any seam.
    near = [spot(degrees, distance) for degrees in [0, 45, *seams] for distance in np.arange(0.9, 2, 0.05)]
    default, wider = (
        view_maps(CEILING | {"views": views} | changes, 1280, 720)
        for changes in ({}, {"overlap": percent / 100})
    )
    assert not all(views_holding(default, place, 3.0, PILLAR) for place in near)
    for ceiling, shape in itertools.product((3.0, 6.0), (PERSON, PILLAR)):
        assert [place for place in near if not views_holding(wider, place, ceiling, shape)] == []


def test_a_low_ceiling_needs_a_wider_top_view():
    assert "2.5 m ceiling set it to 65 percent" in KNOBS["top"]["text"]
    near = [place for place in SPOTS if np.hypot(*place) < 4]
    assert not all(views_holding(CEILING_MAPS, place, 2.5, PILLAR) for place in near)
    wider = view_maps(CEILING | {"top_r": 0.65}, 1280, 720)
    assert all(views_holding(wider, place, 2.5, PILLAR) for place in near)


def test_a_person_stands_upright_in_the_views_round_the_top_view():
    assert views_holding(CEILING_MAPS, spot(0, 3.5)) == ["view1"]
    assert views_holding(CEILING_MAPS, spot(36, 3.5)) == ["view1", "view2"]
    picture = np.zeros((720, 1280), np.uint8)
    draw_person(picture, 3.5, 0, 255)
    rows, columns = np.nonzero(correct(picture, CEILING_MAPS["view1"]) > 128)
    head, feet = (columns[np.abs(rows - row) < 20].mean() for row in (rows.min(), rows.max()))
    assert (head, feet) == pytest.approx((449.5, 449.5), abs=5)
    assert np.ptp(rows) > 2 * np.ptp(columns)


def test_the_top_view_is_flat_and_its_floor_tiles_are_square():
    top = CEILING_MAPS["top"]
    assert top.shape == (640, 640, 2)
    away = to_original([[639, 319.5], [479.25, 319.5]], top)[:, 0] - 640
    # The edge looks 45 degrees out and sees the floor 3 m away, so half way to it is 1.5 m away.
    assert away == pytest.approx([RIM / 2, np.degrees(np.arctan(0.5)) / 90 * RIM], abs=0.1)
    narrow = view_maps(CEILING | {"lens_angle": 120}, 1280, 720)["top"]
    assert to_original([[479.25, 319.5]], narrow)[0, 0] - 640 == pytest.approx(
        np.degrees(np.arctan(np.tan(np.radians(30)) / 2)) / 60 * RIM, abs=0.1
    )


@pytest.mark.parametrize("views", [2, 8])
def test_a_view_point_goes_to_the_original_picture_and_back(views):
    settings = CEILING | {"views": views, "centre_x": 0.05, "centre_y": -0.03}
    maps = view_maps(settings, 1280, 720)
    assert list(maps) == ["top"] + [f"view{number}" for number in range(1, views + 1)]
    points = np.array([[0, 0], [320.5, 100.25], [899, 500], [17.3, 420.8]])
    for number in range(views):
        across, down = (to_original(points, maps[f"view{number + 1}"]) - (0.55 * 1280, 0.47 * 720)).T
        turn = (np.arctan2(down, across) / (2 * np.pi) * views - number + views / 2) % views - views / 2
        low = (0.9 - np.hypot(across, down) / RIM) / (0.9 - 0.15)
        assert np.stack([(turn / 1.4 + 0.5) * 899, low * 639], axis=1) == pytest.approx(points, abs=0.5)


def test_no_points_give_no_points_and_points_outside_a_view_move_to_its_border():
    view_map = CEILING_MAPS["view1"]
    assert to_original([], view_map).shape == (0, 2)
    assert to_original([[450, 700], [-5, 20]], view_map) == pytest.approx(
        view_map[[639, 20], [450, 0]], abs=0.01
    )


def test_slices_from_the_centre_are_the_ones_an_earlier_version_made():
    """The earlier formula, with its bottom edge at the lens centre: straight lines from the rim to the centre."""
    side, look, half = 1000, np.radians(72), np.radians(36 * 1.4)
    arc = look + np.linspace(-half, half, 900)
    rim = side / 2 + side / 2 * np.stack([np.cos(arc), np.sin(arc)], axis=1)
    earlier = rim + (side / 2 - rim) * np.linspace(0, 1, 640)[:, None, None]
    settings = CEILING | {"top_r": 0, "lower_r": 0, "upper_r": 1.0, "circle": 0.5 / np.sin(1)}
    maps = view_maps(settings, side, side)
    assert "top" not in maps
    assert np.abs(maps["view2"] - earlier).max() < 0.001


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


def test_a_wall_camera_folder_saves_the_same_settings_file(tmp_path):
    saved = DEFAULTS | {"x_factor": 0.0115, "limit_top": 11, "upper_r": 0.7, "lower_r": 0.1, "overlap": 0.1}
    for key in ("views", "top_r", "lens_angle", "flip"):
        del saved[key]
    text = json.dumps(saved, indent=4, sort_keys=True)
    files_in(tmp_path)[0].write_text(text)
    settings, _ = open_folder(tmp_path)
    save_folder(tmp_path, settings, build_map(settings, 64, 48), np.zeros((48, 64, 3), np.uint8))
    assert files_in(tmp_path)[0].read_text() == text


def test_a_ceiling_camera_saves_one_map_per_view_and_reopens(tmp_path):
    picture, folder = grid_picture(), tmp_path / "ceiling"
    for changes in (
        {},
        {"views": 3, "top_r": 0, "upper_r": 0.8},
    ):  # the second save leaves nothing of the first
        settings = CEILING | changes
        maps = view_maps(settings, 1280, 720)
        save_folder(folder, settings, build_map(settings, 1280, 720), picture)
        assert {path.name for path in folder.iterdir()} == {
            "ceiling.jpg",
            "init_camera_config_ceiling.json",
            *(f"ceiling_{name}.{kind}" for name in maps for kind in ("map.npy", "png")),
        }
        assert open_folder(folder)[0] == settings
        for name, view_map in maps.items():
            saved_map = np.load(folder / f"ceiling_{name}.map.npy")
            assert np.array_equal(saved_map, view_map)
            by_hand = cv2.remap(picture, saved_map, None, cv2.INTER_LINEAR)
            assert np.array_equal(cv2.imread(str(folder / f"ceiling_{name}.png")), by_hand)


def test_saving_another_kind_of_camera_leaves_no_old_map_and_no_other_file_is_touched(tmp_path):
    picture, folder = grid_picture(), tmp_path / "hall"
    folder.mkdir()
    own = [
        "hall.mp4",
        "hall_view1.jpg",
        "hall_top.png",
        "hall_viewer.png",
        "hall_floor.npy",
        "other_view1.map.npy",
    ]
    for name in own:
        (folder / name).write_text("mine")

    def tool_files(settings):
        save_folder(folder, settings, build_map(settings, 1280, 720), picture)
        return {path.name for path in folder.iterdir()} - set(own)

    kept = {"hall.jpg", "init_camera_config_hall.json"}
    wall = kept | {"hall.map.npy", "hall_corrected.png"}
    assert tool_files(DEFAULTS) == wall
    assert all((folder / name).read_text() == "mine" for name in own)
    sides = {f"hall_view{number}.{kind}" for number in (1, 2) for kind in ("map.npy", "png")}
    assert tool_files(CEILING | {"views": 2, "top_r": 0}) == kept | sides
    assert tool_files(DEFAULTS) == wall
    assert all((folder / name).read_text() == "mine" for name in own)


@pytest.mark.parametrize("views", [0, 9])
def test_a_number_of_views_the_tool_does_not_make_is_refused(views):
    with pytest.raises(ValueError, match=f"ask for {views} ceiling views"):
        read_settings(CEILING | {"views": views})


def test_other_files_are_refused():
    with pytest.raises(ValueError, match="not a knob settings file"):
        read_settings({"rotate_degree": 0})
