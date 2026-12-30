"""The knob screen: one local page, and the two commands that open it."""

import argparse
import json
import math
import queue
import tempfile
import threading
import webbrowser
from contextlib import suppress
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from camera_lens_tool import invented
from camera_lens_tool.lens import (
    DEFAULTS,
    build_map,
    correct,
    files_in,
    open_folder,
    read_settings,
    save_folder,
)

# One step is one key press in an earlier version of this tool, or one percent for a crop. low and high count
# steps from the default. Knobs with a group are folded away under its name; knobs with models show for those
# only, and the others for both wall camera models.
KNOBS = {
    "barrel": {
        "label": "Barrel",
        "text": "Left straightens lines that bow outwards. Right bows them more.",
        "keys": ["x_factor", "y_factor", "z_factor"],
        "models": ["ptlens"],
        "step": 0.002,
        "low": -30,
        "high": 30,
    },
    "strength": {
        "label": "Curve strength",
        "text": "Straightens lines that bow outwards. Right does more, left does less.",
        "keys": ["curve_strength"],
        "step": 0.1,
        "low": -15,
        "high": 34,
        "models": ["curve"],
    },
    "rotate": {
        "label": "Rotate",
        "text": "Levels a camera that hangs crooked.",
        "keys": ["rotate"],
        "step": math.pi / 180,
        "low": -45,
        "high": 45,
    },
    "skew": {
        "label": "Skew",
        "text": "For a camera that looks steeply down or up. Left widens the top, right narrows it.",
        "keys": ["x_skew_factor"],
        "step": 0.05,
        "low": -20,
        "high": 20,
    },
    "scale": {
        "label": "Scale",
        "text": "Left makes the picture bigger and cuts its right and bottom. Right makes it smaller.",
        "keys": ["zoom"],
        "step": 0.1,
        "low": -5,
        "high": 10,
    },
    "views": {
        "label": "Views",
        "text": "How many upright views stand round the top view. Each is one more picture for your detector. "
        "For 6 views set Overlap to 50 percent, for 7 or 8 to 60.",
        "keys": ["views"],
        "step": 1,
        "low": -3,
        "high": 3,
        "models": ["ceiling"],
    },
    "top": {
        "label": "Top view",
        "text": "How far out the flat picture from straight above looks. All the way left leaves it out. "
        "Under a 2.5 m ceiling set it to 65 percent.",
        "keys": ["top_r"],
        "step": 0.05,
        "low": -10,
        "high": 6,
        "models": ["ceiling"],
    },
    "inner": {
        "label": "Inner edge",
        "text": "Where the upright views start. Left brings them closer to the spot under the camera.",
        "keys": ["lower_r"],
        "step": 0.01,
        "low": -15,
        "high": 25,
        "models": ["ceiling"],
    },
    "reach": {
        "label": "Reach",
        "text": "How far out the upright views look. Right goes to the edge of the lens circle.",
        "keys": ["upper_r"],
        "step": 0.05,
        "low": -8,
        "high": 2,
        "models": ["ceiling"],
    },
    "overlap": {
        "label": "Overlap",
        "text": "How much neighbouring views share, so a person between two is whole in one of them.",
        "keys": ["overlap"],
        "step": 0.05,
        "low": -8,
        "high": 4,
        "models": ["ceiling"],
    },
    "a": {
        "label": "Lens number a",
        "text": "Bends the outer edge most.",
        "keys": ["x_factor"],
        "step": 0.002,
        "low": -50,
        "high": 50,
        "group": "Fine tuning: the three lens numbers inside Barrel",
        "models": ["ptlens"],
    },
    "b": {
        "label": "Lens number b",
        "text": "Bends the edge, and some of the middle.",
        "keys": ["y_factor"],
        "step": 0.002,
        "low": -50,
        "high": 50,
        "group": "Fine tuning: the three lens numbers inside Barrel",
        "models": ["ptlens"],
    },
    "c": {
        "label": "Lens number c",
        "text": "Bends the whole picture gently.",
        "keys": ["z_factor"],
        "step": 0.002,
        "low": -50,
        "high": 50,
        "group": "Fine tuning: the three lens numbers inside Barrel",
        "models": ["ptlens"],
    },
    "shape": {
        "label": "Curve shape",
        "text": "Left straightens the most, right the least.",
        "keys": ["curve_shape"],
        "step": 0.01,
        "low": 0,
        "high": 99,
        "models": ["curve"],
        "group": "Fine tuning: the curve",
    },
    "circle": {
        "label": "Lens circle",
        "text": "Fit the ring to the edge of the round lens picture. Nothing beyond it is used.",
        "keys": ["circle"],
        "step": 0.01,
        "low": -32,
        "high": 58,
        "models": ["curve", "ceiling"],
        "group": "Fine tuning: the round lens picture",
    },
    "centre_across": {
        "label": "Lens centre sideways",
        "text": "Where the lens looks straight ahead: left or right of the middle.",
        "keys": ["centre_x"],
        "step": 0.005,
        "low": -50,
        "high": 50,
        "models": ["curve", "ceiling"],
        "group": "Fine tuning: the round lens picture",
    },
    "centre_down": {
        "label": "Lens centre up and down",
        "text": "Where the lens looks straight ahead. Left is above the middle, right is below.",
        "keys": ["centre_y"],
        "step": 0.005,
        "low": -50,
        "high": 50,
        "models": ["curve", "ceiling"],
        "group": "Fine tuning: the round lens picture",
    },
    "soft_rim": {
        "label": "Soft rim",
        "text": "Straightens clearly more and fills more of the frame.",
        "keys": ["soft_rim"],
        "step": 1.1,  # the only value an earlier version of this tool used
        "low": 0,
        "high": 1,
        "models": ["curve"],
        "group": "Fine tuning: the curve",
    },
    "lens_angle": {
        "label": "Lens angle",
        "text": "Degrees the lens sees from edge to edge, from its data sheet. It keeps the top view flat.",
        "keys": ["lens_angle"],
        "step": 5,
        "low": -12,
        "high": 8,
        "models": ["ceiling"],
        "group": "Fine tuning: the lens angle",
    },
    "sideways": {
        "label": "Move sideways",
        "text": "Slides the picture left or right.",
        "keys": ["x_offset"],
        "unit": "percent",
        "step": -0.01,  # a smaller x_offset moves the picture right
        "low": -50,
        "high": 50,
        "group": "Move, stretch and flip",
    },
    "updown": {
        "label": "Move up and down",
        "text": "Slides the picture. Left is down, right is up.",
        "keys": ["y_offset"],
        "unit": "percent",
        "step": 0.01,
        "low": -50,
        "high": 50,
        "group": "Move, stretch and flip",
    },
    "stretch": {
        "label": "Stretch",
        "text": "Left makes the picture flatter, right makes it narrower.",
        "keys": ["aspect_factor"],
        "step": 0.01,
        "low": -50,
        "high": 50,
        "group": "Move, stretch and flip",
    },
    "flip": {
        "label": "Flip",
        "text": "Turns the picture upside down. Skew, move and crop then work the other way round.",
        "keys": ["flip"],
        "step": 1,
        "low": 0,
        "high": 1,
        "group": "Move, stretch and flip",
    },
    "crop_top": {
        "label": "Crop top",
        "text": "Cuts a strip off the top.",
        "keys": ["limit_top"],
        "unit": "percent",
        "step": 1,
        "low": 0,
        "high": 30,
        "group": "Crop",
    },
    "crop_bottom": {
        "label": "Crop bottom",
        "text": "Cuts a strip off the bottom.",
        "keys": ["limit_bottom"],
        "unit": "percent",
        "step": 1,
        "low": 0,
        "high": 30,
        "group": "Crop",
    },
    "crop_left": {
        "label": "Crop left",
        "text": "Cuts a strip off the left side.",
        "keys": ["limit_left"],
        "unit": "percent",
        "step": 1,
        "low": 0,
        "high": 30,
        "group": "Crop",
    },
    "crop_right": {
        "label": "Crop right",
        "text": "Cuts a strip off the right side.",
        "keys": ["limit_right"],
        "unit": "percent",
        "step": 1,
        "low": 0,
        "high": 30,
        "group": "Crop",
    },
}


def turned(settings, knob, steps):
    """Return the settings after turning one knob by a number of steps."""
    return settings | {key: settings[key] + steps * knob["step"] for key in knob["keys"]}


@lru_cache
def knob_picture(name, end):
    """Pass a small grid through the real maths with one knob at its low or high end."""
    width, height, tile = 384, 288, 48
    grid = np.full((height, width, 3), 255, np.uint8)
    cv2.rectangle(grid, (tile, tile), (2 * tile, 2 * tile), (60, 120, 240), -1)
    for x in range(tile, width, tile):
        cv2.line(grid, (x, 0), (x, height), (92, 74, 62), 6)
    for y in range(tile, height, tile):
        cv2.line(grid, (0, y), (width, y), (92, 74, 62), 6)
    settings = turned(DEFAULTS, KNOBS[name], KNOBS[name][end])
    settings["model"] = KNOBS[name].get("models", ["ptlens"])[0]
    result = same_size(correct(grid, build_map(settings, width, height)), width, height)
    return encoded(".png", cv2.resize(result, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))


def same_size(picture, width, height):
    """Put a smaller picture in the top left of a dark one of the given size."""
    down, across = picture.shape[:2]
    return cv2.copyMakeBorder(
        picture, 0, height - down, 0, width - across, cv2.BORDER_CONSTANT, value=(44, 36, 32)
    )


def with_height(picture, height):
    down, across = picture.shape[:2]
    return cv2.resize(picture, (round(across * height / down), height), interpolation=cv2.INTER_AREA)


def encoded(kind, picture):
    return cv2.imencode(kind, picture)[1].tobytes()


class Screen:
    """What the page shows: a snapshot, a video, the settings and their map."""

    def __init__(self, source, folder, picture=None):
        self.folder = folder
        self.is_file = Path(str(source)).is_file()
        self.video = cv2.VideoCapture(source)
        self.video_lock = threading.Lock()
        found, frame = self.video.read()
        if not found:
            raise ValueError(f"No video could be read from {source}")
        self.height, self.width = frame.shape[:2]
        self.shown = frame
        self.picture = frame if picture is None else picture
        self.turn(DEFAULTS)
        if self.is_saved():
            self.reopen()
        if not self.is_file:
            self.newest = queue.Queue(maxsize=1)
            self.camera_reader = threading.Thread(target=self.read_camera, daemon=True)
            self.camera_reader.start()

    def is_saved(self):
        return files_in(self.folder)[0].exists()

    def turn(self, settings):
        self.lens_map = build_map(settings, self.width, self.height)
        self.settings = settings

    def save(self, settings):
        self.turn(settings)
        save_folder(self.folder, settings, self.lens_map, self.picture)

    def reopen(self):
        settings, picture = open_folder(self.folder)
        if picture is None:  # only a settings file was put there
            picture = self.picture
        if picture.shape[:2] != (self.height, self.width):
            raise ValueError(
                f"{self.folder} was saved for a {picture.shape[1]} x {picture.shape[0]} picture, "
                f"but this video is {self.width} x {self.height}"
            )
        self.turn(settings)
        self.picture = picture

    def open_settings(self, saved):
        self.turn(read_settings(saved))

    def pick_frame(self):
        """Work on the video frame that was shown last."""
        self.picture = self.shown

    def state(self):
        return {
            "knobs": KNOBS,
            "defaults": DEFAULTS,
            "settings": self.settings,
            "width": self.width,
            "height": self.height,
            "folder": str(Path(self.folder).resolve()),
            "saved": self.is_saved(),
            "file_frames_per_second": self.video.get(cv2.CAP_PROP_FPS) if self.is_file else 0,
        }

    def corrected_picture(self):
        return encoded(".jpg", correct(self.picture, self.lens_map))

    def read_camera(self):
        """Keep only the newest camera frame, so a slow page never falls behind."""
        while True:
            found, frame = self.video.read()
            if not found:
                return
            with suppress(queue.Empty):
                self.newest.get_nowait()
            self.newest.put(frame)

    def read_file(self):
        with self.video_lock:
            found, frame = self.video.read()
            if not found:  # the end: play it again
                self.video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                _, frame = self.video.read()
        return frame

    def next_frame(self):
        """Move the video on by one frame and return it."""
        try:
            self.shown = self.read_file() if self.is_file else self.newest.get(timeout=10)
        except queue.Empty:
            raise ValueError("The camera stopped sending pictures. Start the tool again.") from None
        return self.shown_frame()

    def shown_frame(self):
        """Return the video frame on screen, before on the left and after on the right."""
        # Shrunk for the screen only: packing a full size picture takes far longer than correcting it.
        if self.settings["camera360"]:
            before, views = self.shown, correct(self.shown, self.lens_map)
            return encoded(".jpg", np.hstack([with_height(picture, 480) for picture in (before, views)]))
        after = same_size(correct(self.shown, self.lens_map), self.width, self.height)
        both = np.hstack([self.shown, after])
        shrink = min(1, 960 / self.width)
        return encoded(".jpg", cv2.resize(both, None, fx=shrink, fy=shrink))


def make_server(screen):
    """Serve the page on this computer only, on any free port."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/knob/"):
                _, _, name, end = self.path.split("/")
                self.answer("image/png", lambda: knob_picture(name, end))
            elif self.path == "/":
                self.answer("text/html; charset=utf-8", Path(__file__).with_name("page.html").read_bytes)
            elif self.path == "/state":
                self.answer("application/json", lambda: json.dumps(screen.state()).encode())
            elif self.path == "/before":
                self.answer("image/jpeg", lambda: encoded(".jpg", screen.picture))
            elif self.path == "/after":
                self.answer("image/jpeg", screen.corrected_picture)
            elif self.path == "/frame":
                self.answer("image/jpeg", screen.next_frame)
            elif self.path == "/shown":
                self.answer("image/jpeg", screen.shown_frame)
            else:
                self.send_error(404)

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/turn":
                self.answer("text/plain", lambda: screen.turn(json.loads(body)))
            elif self.path == "/save":
                self.answer("text/plain", lambda: screen.save(json.loads(body)))
            elif self.path == "/open":
                self.answer("text/plain", lambda: screen.open_settings(json.loads(body)))
            elif self.path == "/pick":
                self.answer("text/plain", screen.pick_frame)
            elif self.path == "/reopen":
                self.answer("text/plain", screen.reopen)
            else:
                self.send_error(404)

        def answer(self, kind, make_body):
            # Another web site open in the same browser must not read the camera or write the folder.
            here = f"127.0.0.1:{self.server.server_port}"
            if (
                self.headers["Host"] != here
                or self.headers.get("Origin", f"http://{here}") != f"http://{here}"
            ):
                self.send_error(403)
                return
            try:
                status, body = 200, make_body() or b""
            except (OSError, ValueError) as problem:
                status, kind, body = 500, "text/plain; charset=utf-8", str(problem).encode()
            with suppress(ConnectionError):  # the tab was closed or reloaded while this was on its way
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, *_):
            """Keep the terminal quiet."""

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def show(screen):
    """Open the page and serve it until Ctrl+C."""
    with make_server(screen) as server:
        address = f"http://127.0.0.1:{server.server_port}/"
        print(f"The lens tool is open at {address}\nPress Ctrl+C here to stop it.", flush=True)
        webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


def main():
    parser = argparse.ArgumentParser(prog="lens", description="Straighten a wide camera picture with knobs.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="try the knobs on a photo and a drawn video; saves to ./lens-demo")
    view = commands.add_parser("view", help="the same screen for your own video or camera")
    view.add_argument("source", help="a video file, a camera address, or a camera number such as 0")
    view.add_argument("folder", help="where this camera is saved, and reopened from if it was saved before")
    choice = parser.parse_args()
    try:
        if choice.command == "view":
            show(Screen(int(choice.source) if choice.source.isdigit() else choice.source, choice.folder))
        else:
            with tempfile.TemporaryDirectory() as temporary:
                video = f"{temporary}/moving.mp4"
                print("Drawing the video, a few seconds.", flush=True)
                invented.write_video(video)
                photo = cv2.imread(str(Path(__file__).with_name("hall.jpg")))
                show(Screen(video, "lens-demo", photo))
    except (OSError, ValueError) as problem:
        parser.exit(1, f"{problem}\n")
