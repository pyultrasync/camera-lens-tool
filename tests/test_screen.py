import json
import re
import threading
from http.client import HTTPConnection
from pathlib import Path

import cv2
import numpy as np
import pytest

from camera_lens_tool import invented
from camera_lens_tool import screen as screen_module
from camera_lens_tool.lens import DEFAULTS, build_map, correct, view_maps
from camera_lens_tool.screen import KNOBS, Screen, make_server


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "moving.mp4"
    invented.write_video(path)
    return str(path)


@pytest.fixture
def screen(video, tmp_path):
    return Screen(video, tmp_path / "door", invented.grid_picture())


@pytest.fixture
def ask(screen):
    """Return a function that sends one request to a running page server."""
    with make_server(screen) as server:
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}).start()

        def request(method, path, body=None, headers=None):
            connection = HTTPConnection(*server.server_address)
            # The server reads no body of a GET, and closing with one unread can cut its answer off.
            sent = None if body is None else json.dumps(body)
            connection.request(method, path, sent, headers or {})
            answer = connection.getresponse()
            content = answer.read()
            connection.close()
            return answer.status, content

        yield request
        server.shutdown()


def seen(content):
    return cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR).astype(int)


def test_turn_save_and_reopen_from_the_page(ask, screen):
    turned = DEFAULTS | {"rotate": 0.2, "zoom": 1.5}
    assert ask("POST", "/turn", turned)[0] == 200
    expected = correct(invented.grid_picture(), build_map(turned, 1280, 720))
    after = seen(ask("GET", "/after")[1])
    assert after.shape == expected.shape and np.abs(after - expected).mean() < 5

    assert ask("POST", "/save", turned)[0] == 200
    ask("POST", "/turn", DEFAULTS)
    assert ask("POST", "/reopen", {})[0] == 200
    state = json.loads(ask("GET", "/state")[1])
    assert state["settings"] == turned and state["saved"]
    assert np.array_equal(screen.lens_map, build_map(turned, 1280, 720))


def test_video_shows_before_and_after_with_the_saved_correction_and_loops(ask, screen, video):
    turned = DEFAULTS | {"rotate": 0.3}
    screen.save(turned)
    again = Screen(video, screen.folder)  # what `lens view` does with a saved folder
    frames = [seen(again.next_frame()) for _ in range(invented.FRAMES + 1)]
    both = frames[0]
    assert both.shape == (540, 1920, 3)
    before, after = both[:, :960].astype(np.uint8), both[:, 960:]
    assert np.abs(correct(before, build_map(turned, 960, 540)) - after).mean() < 8
    assert np.abs(frames[40] - frames[0]).mean() > 1
    assert np.array_equal(frames[invented.FRAMES], frames[0])
    assert ask("GET", "/frame")[0] == 200


def test_video_shows_the_ceiling_views_beside_the_frame(screen):
    screen.turn(DEFAULTS | {"camera360": True})
    both = seen(screen.next_frame())
    assert both.shape == (480, 853 + 480 + 5 * 675, 3)
    top = correct(screen.shown, view_maps(screen.settings, 1280, 720)["top"])
    assert np.abs(cv2.resize(top, (480, 480), interpolation=cv2.INTER_AREA) - both[:, 853:1333]).mean() < 8


def test_a_saved_map_gives_the_very_frames_the_tool_showed(video, screen):
    screen.turn(DEFAULTS | {"x_factor": -0.012491, "rotate": 0.1, "x_offset": 0.05, "limit_top": 11})
    shown = [correct(frame, screen.lens_map) for frame in frames_of(video)]
    screen.save(screen.settings)
    saved_map = np.load(screen.folder / "door.map.npy")
    reopened = Screen(video, screen.folder)
    for frame, before in zip(frames_of(video), shown, strict=True):
        assert np.array_equal(cv2.remap(frame, saved_map, None, cv2.INTER_LINEAR), before)
        assert np.array_equal(correct(frame, reopened.lens_map), before)


def frames_of(video):
    reader = cv2.VideoCapture(video)
    return [reader.read()[1] for _ in range(10)]


def test_a_camera_shows_its_newest_frame(tmp_path):
    for number in range(20):
        cv2.imwrite(str(tmp_path / f"{number:02}.png"), np.full((48, 64, 3), 10 * number, np.uint8))
    # Numbered pictures are read like a camera: not a file, no pace of their own.
    camera = Screen(str(tmp_path / "%02d.png"), tmp_path / "door")
    camera.camera_reader.join()
    assert seen(camera.next_frame())[20, 20] == pytest.approx([190] * 3, abs=3)


def test_a_folder_saved_for_another_picture_size_is_refused(screen, tmp_path):
    screen.save(DEFAULTS)
    small = str(tmp_path / "small.avi")
    video = cv2.VideoWriter(small, cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 240))
    video.write(np.zeros((240, 320, 3), np.uint8))
    video.release()
    with pytest.raises(ValueError, match="1280 x 720 picture, but this video is 320 x 240"):
        Screen(small, screen.folder)


def test_a_folder_of_an_earlier_version_opens(video, tmp_path):
    old = {"x_factor": 0.1, "rotate": 0.0349, "limit_left": 11}
    (tmp_path / "door").mkdir()
    (tmp_path / "door" / "init_camera_config_door.json").write_text(json.dumps(old))
    screen = Screen(video, tmp_path / "door")
    assert screen.settings == DEFAULTS | old
    assert np.array_equal(screen.lens_map, build_map(DEFAULTS | old, screen.width, screen.height))
    cv2.imwrite(str(tmp_path / "door" / "door.jpg"), np.full((720, 1280, 3), 200, np.uint8))
    screen.reopen()
    assert (screen.picture == 200).all()


def test_the_frame_shown_last_can_be_picked(screen):
    before = screen.picture
    for _ in range(30):
        frame = seen(screen.next_frame())[:, :960]
    screen.pick_frame()
    assert screen.picture is not before
    assert np.abs(cv2.resize(screen.picture, (960, 540)) - frame).mean() < 3


def test_the_demo_opens_on_the_photo(monkeypatch, tmp_path):
    opened = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["lens", "demo"])
    monkeypatch.setattr(screen_module, "show", opened.append)
    screen_module.main()
    photo = cv2.imread(str(Path(screen_module.__file__).with_name("hall.jpg")))
    assert photo.shape == (720, 1280, 3)
    assert np.array_equal(opened[0].picture, photo)


def test_a_failed_save_tells_the_page_why(ask, screen):
    screen.folder.write_text("a file in the way")
    status, reason = ask("POST", "/save", DEFAULTS)
    assert status == 500 and b"File exists" in reason


def test_every_knob_has_two_different_small_pictures(ask):
    for name in [name for name, knob in KNOBS.items() if knob.get("models") != ["ceiling"]]:
        low, high = (ask("GET", f"/knob/{name}/{end}") for end in ("low", "high"))
        assert low[0] == high[0] == 200
        assert np.abs(seen(low[1]) - seen(high[1])).mean() > 5


def test_page_is_local_only(ask, screen):
    with make_server(screen) as server:
        assert server.server_address[0] == "127.0.0.1"
    page = ask("GET", "/")[1].decode()
    assert not re.search(r"(https?:)?//[a-z0-9]", page.replace("// ", ""))
    assert ask("GET", "/state", headers={"Origin": "http://other.test"})[0] == 403
    assert ask("GET", "/state", headers={"Host": "other.test"})[0] == 403
