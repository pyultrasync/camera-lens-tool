"""An invented grid picture and video, seen through an invented wide lens. No real camera is involved."""

import cv2
import numpy as np

WIDTH, HEIGHT = 1280, 720
FRAMES, FRAMES_PER_SECOND = 100, 25
SCENE_WIDTH, SCENE_HEIGHT, TILE = 2240, 1280, 80
BULGE = 0.3


def through_wide_lens(scene):
    """Look at the straight scene through a lens that bows its lines outwards."""
    across, down = np.meshgrid(np.arange(WIDTH) - WIDTH / 2, np.arange(HEIGHT) - HEIGHT / 2)
    pull = 1 / (1 - BULGE * (across**2 + down**2) / (WIDTH / 2) ** 2)
    across, down = across * pull + SCENE_WIDTH / 2, down * pull + SCENE_HEIGHT / 2
    return cv2.remap(scene, across.astype(np.float32), down.astype(np.float32), cv2.INTER_LINEAR)


def straight_grid():
    """Draw the straight scene: a tiled wall with a few coloured tiles to keep your bearings."""
    scene = np.full((SCENE_HEIGHT, SCENE_WIDTH, 3), (236, 242, 245), np.uint8)
    coloured = {
        (8, 4): (92, 142, 232),
        (19, 4): (178, 148, 76),
        (8, 11): (120, 168, 96),
        (19, 11): (92, 188, 236),
    }
    for (column, row), colour in coloured.items():
        cv2.rectangle(scene, (column * TILE, row * TILE), ((column + 1) * TILE, (row + 1) * TILE), colour, -1)
    for x in range(0, SCENE_WIDTH, TILE):
        cv2.line(scene, (x, 0), (x, SCENE_HEIGHT), (92, 74, 62), 4)
    for y in range(0, SCENE_HEIGHT, TILE):
        cv2.line(scene, (0, y), (SCENE_WIDTH, y), (92, 74, 62), 4)
    return scene


def grid_picture():
    """Return the grid as the invented camera sees it."""
    return through_wide_lens(straight_grid())


def write_video(path):
    """Write a short looping video of shapes that move along the grid lines."""
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FRAMES_PER_SECOND, (WIDTH, HEIGHT))
    grid = straight_grid()
    for number in range(FRAMES):
        done = number / FRAMES
        scene = grid.copy()
        x, y = int(done * SCENE_WIDTH), int(done * SCENE_HEIGHT)
        cv2.circle(scene, (x, 5 * TILE), 44, (60, 90, 226), -1)
        cv2.circle(scene, (SCENE_WIDTH - x, 11 * TILE), 44, (170, 120, 40), -1)
        cv2.rectangle(scene, (10 * TILE - 36, y - 36), (10 * TILE + 36, y + 36), (70, 150, 60), -1)
        cv2.rectangle(
            scene,
            (18 * TILE - 36, SCENE_HEIGHT - y - 36),
            (18 * TILE + 36, SCENE_HEIGHT - y + 36),
            (40, 160, 230),
            -1,
        )
        video.write(through_wide_lens(scene))
    video.release()
