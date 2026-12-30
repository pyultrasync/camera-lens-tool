"""Use the page the way a person does, in a headless Chrome."""

import threading

import numpy as np
import pytest
from playwright.sync_api import expect, sync_playwright

from camera_lens_tool import invented
from camera_lens_tool.lens import DEFAULTS
from camera_lens_tool.screen import Screen, make_server

MAIN_KNOBS = {"barrel", "rotate", "skew", "scale"}
CURVE_KEYS = {
    "strength": ["curve_strength"],
    "shape": ["curve_shape"],
    "circle": ["circle"],
    "centre_across": ["centre_x"],
    "centre_down": ["centre_y"],
    "soft_rim": ["soft_rim"],
}
CEILING_KEYS = {
    "views": ["views"],
    "top": ["top_r"],
    "inner": ["lower_r"],
    "reach": ["upper_r"],
    "overlap": ["overlap"],
    "circle": ["circle"],
    "centre_across": ["centre_x"],
    "centre_down": ["centre_y"],
    "lens_angle": ["lens_angle"],
}
KEYS_MOVED = {
    "barrel": ["x_factor", "y_factor", "z_factor"],
    "rotate": ["rotate"],
    "skew": ["x_skew_factor"],
    "scale": ["zoom"],
    "a": ["x_factor"],
    "b": ["y_factor"],
    "c": ["z_factor"],
    "sideways": ["x_offset"],
    "updown": ["y_offset"],
    "stretch": ["aspect_factor"],
    "flip": ["flip"],
    "crop_top": ["limit_top"],
    "crop_bottom": ["limit_bottom"],
    "crop_left": ["limit_left"],
    "crop_right": ["limit_right"],
}


@pytest.fixture
def screen(tmp_path):
    invented.write_video(tmp_path / "moving.mp4")
    return Screen(str(tmp_path / "moving.mp4"), tmp_path / "door", invented.grid_picture())


@pytest.fixture
def page(screen):
    with make_server(screen) as server, sync_playwright() as playwright:
        threading.Thread(target=server.serve_forever).start()
        try:
            page = playwright.chromium.launch(channel="chrome").new_page()
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            expect(page.locator("#rate")).to_contain_text("frames per second")
            yield page
        finally:
            server.shutdown()


def settled(page, screen):
    page.evaluate("redrawn")
    return screen.settings


def knobs_on_screen(page):
    return {knob for knob in KEYS_MOVED | CURVE_KEYS | CEILING_KEYS if page.locator(f"#{knob}").is_visible()}


def unfold(page):
    for group in page.locator("summary:visible").all():
        group.click()


def turn_each(page, screen, knobs):
    """Turn every knob to the right and check that it moves its own settings only."""
    start = dict(settled(page, screen))
    for name, keys in knobs.items():
        slider = page.locator(f"#{name}")
        slider.press("ArrowRight")
        slider.press("ArrowRight")
        now = settled(page, screen)
        assert [key for key in start if now[key] != start[key]] == keys, name
        assert all((now[key] > start[key]) == (name != "sideways") for key in keys)
        page.locator(".knob", has=slider).get_by_text("Reset").click()
        assert settled(page, screen) == start, name


def test_curve_is_a_second_lens_model_with_its_own_knobs(page, screen):
    assert knobs_on_screen(page) == MAIN_KNOBS
    page.get_by_label("Curve", exact=True).check()
    assert knobs_on_screen(page) == MAIN_KNOBS - {"barrel"} | {"strength"}
    unfold(page)
    assert page.locator("summary:visible").count() == 4  # the fine tuning of the other lens model is hidden
    shared = set(KEYS_MOVED) - {"barrel", "a", "b", "c"}
    assert knobs_on_screen(page) == set(CURVE_KEYS) | shared
    turn_each(page, screen, CURVE_KEYS)

    page.get_by_role("button", name="Curve strength one step right").click()
    saved = dict(settled(page, screen))
    page.get_by_role("button", name="Save", exact=True).click()
    expect(page.locator("#message")).to_contain_text("Saved in")
    page.get_by_role("button", name="Reset all").click()
    assert settled(page, screen) == DEFAULTS | {"model": "curve"}
    page.get_by_label("Lens numbers").check()
    assert settled(page, screen) == DEFAULTS
    page.get_by_role("button", name="Reopen last save").click()
    expect(page.locator("#message")).to_contain_text("Reopened from")
    assert settled(page, screen) == saved
    expect(page.get_by_label("Curve", exact=True)).to_be_checked()
    assert knobs_on_screen(page) == set(CURVE_KEYS) | shared


def test_every_knob_then_save_and_reopen(page, screen):
    unfold(page)
    assert knobs_on_screen(page) == set(KEYS_MOVED)
    turn_each(page, screen, KEYS_MOVED)

    page.locator("#barrel").press("ArrowLeft")
    page.get_by_role("button", name="Rotate one step right").click()
    saved = dict(settled(page, screen))
    page.get_by_role("button", name="Save", exact=True).click()
    expect(page.locator("#message")).to_contain_text("Saved in")
    for _ in range(5):
        page.locator("#barrel").press("ArrowRight")
    page.get_by_role("button", name="Reopen last save").click()  # while turns are still on their way
    expect(page.locator("#message")).to_contain_text("Reopened from")
    assert settled(page, screen) == saved
    assert page.evaluate("state.settings") == saved
    expect(page.locator("output[for=barrel]")).to_have_text("-1 steps")

    old = {
        "name": "old.json",
        "mimeType": "application/json",
        "buffer": b'{"x_factor": 0.1, "limit_top": 45}',
    }
    page.locator("#file").set_input_files(old)
    expect(page.locator("#message")).to_have_text("Opened old.json")
    assert screen.settings == DEFAULTS | {"x_factor": 0.1, "limit_top": 45}
    expect(page.locator("output[for=crop_top]")).to_have_text("45 percent")
    page.get_by_role("button", name="Crop top one step left").click()
    assert settled(page, screen)["limit_top"] == 44  # not back to the end of the usual range

    page.get_by_role("button", name="Pause").click()
    page.wait_for_timeout(300)  # a frame may still be on its way

    def video(side):
        return page.evaluate(f"byId('video-{side}').toDataURL()")

    before, after = video("before"), video("after")
    page.get_by_role("button", name="Rotate one step right").click()
    page.wait_for_function("old => byId('video-after').toDataURL() !== old", arg=after)
    assert video("before") == before  # the same frame, corrected anew
    after = video("after")
    page.locator("#file").set_input_files(old)
    page.wait_for_function("old => byId('video-after').toDataURL() !== old", arg=after)
    assert video("before") == before

    with page.expect_response("**/before"):  # the page fetches the new picture
        page.get_by_role("button", name="Work on this frame").click()
    assert screen.picture is screen.shown


def test_ceiling_views_are_shown_saved_and_reopened(page, screen):
    page.get_by_label("Ceiling views").check()
    assert settled(page, screen) == DEFAULTS | {"camera360": True}
    page.get_by_text("Fine tuning: the lens angle").click()
    assert knobs_on_screen(page) == set(CEILING_KEYS)  # the ring that has to be fitted is not folded away
    turn_each(page, screen, CEILING_KEYS)

    def shown():
        for kind in ("after", "video-after"):
            names = page.locator(f"#{kind}-views figcaption").all_text_contents()
            yield [name.split(",")[0] for name in names]

    def turn_to(knob, times, key, count, top=True):
        for _ in range(times):
            page.locator(f"#{knob}").press(key)
        settings = settled(page, screen)
        names = ["Top view"] * top + [f"View {number}" for number in range(1, count + 1)]
        expect(page.locator("#video-after-views figure")).to_have_count(len(names))
        assert list(shown()) == [names, names]
        page.get_by_role("button", name="Save", exact=True).click()
        expect(page.locator("#message")).to_contain_text("Saved in")
        assert len(list(screen.folder.glob("door_*.map.npy"))) == len(names)
        assert (screen.folder / "door_top.map.npy").exists() == top
        return dict(settings)

    turn_to("views", 1, "ArrowRight", 6)
    saved = turn_to("top", 10, "ArrowLeft", 6, top=False)
    assert saved["top_r"] == 0

    page.get_by_label("Lens numbers").check()
    expect(page.locator("#after")).to_be_visible()
    expect(page.locator("#after-views")).to_be_hidden()
    page.get_by_label("Ceiling views").check()
    assert settled(page, screen) == saved  # looking at another lens model loses nothing
    page.get_by_role("button", name="Reset all").click()
    assert settled(page, screen) == DEFAULTS | {"camera360": True}
    page.get_by_role("button", name="Reopen last save").click()
    expect(page.locator("#message")).to_contain_text("Reopened from")
    assert settled(page, screen) == saved
    expect(page.get_by_label("Ceiling views")).to_be_checked()


def test_no_other_video_is_shown_as_ceiling_views(page):
    waiting = []
    page.route("**/turn", waiting.append)
    page.get_by_label("Ceiling views").check()
    page.wait_for_timeout(500)  # frames keep coming, still for a wall camera
    assert page.locator("#video-after-views figure").count() == 0
    waiting[0].continue_()
    expect(page.locator("#video-after-views figure")).to_have_count(6)


def test_ceiling_views_start_from_their_defaults_in_a_wall_camera_folder(page, screen):
    wall = DEFAULTS | {"upper_r": 0.7, "lower_r": 0.1, "overlap": 0.1}  # what a wall camera's file may hold
    screen.save(wall)
    page.reload()
    page.get_by_label("Ceiling views").check()
    assert settled(page, screen) == DEFAULTS | {"camera360": True}


def ring_on(page):
    """Return where the pink ring and cross are drawn on the picture before: x, y of every pixel."""
    found = page.evaluate("""() => {
        const {width, height} = byId("before"), found = [];
        const seen = byId("before").getContext("2d").getImageData(0, 0, width, height).data;
        for (let i = 0; i < seen.length; i += 4)
            if (seen[i] > 200 && seen[i + 1] < 60 && seen[i + 2] > 120) found.push([i / 4 % width, Math.floor(i / 4 / width)]);
        return found;
    }""")
    return np.array(found).reshape(-1, 2)


def test_click_sets_the_lens_centre_and_the_ring_shows_what_the_curve_reaches(page, screen):
    def click(across, down):
        box = page.locator("#before").bounding_box()
        page.locator("#before").click(position={"x": across * box["width"], "y": down * box["height"]})
        return settled(page, screen)

    assert click(0.6, 0.4) == DEFAULTS
    assert len(ring_on(page)) == 0
    expect(page.locator("#hint")).to_be_hidden()

    page.get_by_label("Curve", exact=True).check()
    expect(page.locator("#hint")).to_be_visible()
    settings = click(0.6, 0.4)
    assert (settings["centre_x"], settings["centre_y"]) == pytest.approx((0.1, -0.1), abs=0.004)
    assert page.locator("#centre_across").input_value() == "20"
    unfold(page)
    for _ in range(12):
        page.get_by_role("button", name="Lens circle one step left").click()
    settled(page, screen)

    centre = np.array([(0.5 + settings["centre_x"]) * 1280, (0.5 + settings["centre_y"]) * 720])
    ring = np.hypot(*(ring_on(page) - centre).T)
    reached = np.hypot(*(screen.lens_map.reshape(-1, 2) - centre).T)
    blank = (screen.lens_map == screen.lens_map[0, 0]).all(axis=2).ravel()
    assert ring.max() == pytest.approx(reached[~blank].max(), abs=4)
    assert np.sum(ring < 5) > 10  # the cross
    assert np.array_equal(screen.picture, invented.grid_picture())

    settings = click(0.95, 0.02)
    assert (settings["centre_x"], settings["centre_y"]) == pytest.approx((0.25, -0.25))

    old = page.evaluate("byId('before').toDataURL()")
    page.get_by_role("button", name="Work on this frame").click()
    page.wait_for_function("old => byId('before').toDataURL() !== old", arg=old)
    assert len(ring_on(page)) > 0
    page.get_by_label("Lens numbers").check()
    assert len(ring_on(page)) == 0


def test_pause_before_the_page_has_loaded_still_shows_the_video(page):
    waiting = []
    page.route("**/state", waiting.append)
    page.reload()
    page.get_by_role("button", name="Pause").click()
    waiting[0].continue_()
    page.wait_for_function("byId('video-before').width === 960 && byId('video-after').width === 960")
