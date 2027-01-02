"""The Push-T simulation that LeWorldModel's Push-T checkpoint was trained on.

A reduced copy of stable-worldmodel's `swm/PushT-v1` (commit 21446f1, MIT License,
Copyright (c) 2026 GalilAI-group, https://github.com/galilai-group/stable-worldmodel),
without its variations: a disc pushes a T. Same physics and images. The terms of that license are
those in this repository's LICENSE.
"""

import cv2
import numpy as np
import pygame
import pymunk

SIZE = 512  # of the world, which is drawn at this size and then reduced
IMAGE = 224
STEPS_PER_SECOND = 10
DT = 0.01
ACTION_SCALE = 100

AGENT = (65, 105, 225)
BLOCK = (119, 136, 153)
GOAL = (144, 238, 144)
WALL = (211, 211, 211)
GOAL_POSE = (256, 256, np.pi / 4)  # drawn always: it isn't the goal of a test


class PushT:
    """A state is [agent x, y, block x, y, angle, agent velocity x, y]."""

    def __init__(self):
        self.space = pymunk.Space()
        self.space.gravity = 0, 0
        self.space.damping = 0
        for a, b in [((5, 506), (5, 5)), ((5, 5), (506, 5)), ((506, 5), (506, 506)), ((5, 506), (506, 506))]:
            self.space.add(pymunk.Segment(self.space.static_body, a, b, 2))

        self.agent = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.space.add(self.agent, pymunk.Circle(self.agent, 15))

        s = 30
        bar = [(-2 * s, s), (2 * s, s), (2 * s, 0), (-2 * s, 0)]
        stem = [(-s / 2, s), (-s / 2, 4 * s), (s / 2, 4 * s), (s / 2, s)]
        # Twice the bar's moment, and not the stem's: as in the original.
        self.block = pymunk.Body(1, 2 * pymunk.moment_for_poly(1, bar))
        shapes = [pymunk.Poly(self.block, bar), pymunk.Poly(self.block, stem)]
        self.block.center_of_gravity = (shapes[0].center_of_gravity + shapes[1].center_of_gravity) / 2
        self.space.add(self.block, *shapes)

    def set_state(self, state):
        state = [float(value) for value in state]
        self.agent.velocity = tuple(state[5:7])
        self.agent.position = tuple(state[:2])
        self.block.angle = state[4]
        self.block.position = tuple(state[2:4])
        self.space.step(DT)

    def state(self):
        return np.array([*self.agent.position, *self.block.position, self.block.angle % (2 * np.pi),
                         *self.agent.velocity])

    def step(self, action):
        """`action`: where to go from here, in hundreds of pixels."""
        target = self.agent.position + np.asarray(action, dtype=np.float64) * ACTION_SCALE
        for _ in range(int(1 / (DT * STEPS_PER_SECOND))):
            acceleration = 100 * (target - self.agent.position) - 20 * np.array(self.agent.velocity)
            self.agent.velocity = tuple(np.array(self.agent.velocity) + acceleration * DT)
            self.space.step(DT)
        return self.state()

    def render(self):
        """[224, 224, 3], RGB, 8 bits."""
        canvas = pygame.Surface((SIZE, SIZE))
        canvas.fill((255, 255, 255))
        goal = pymunk.Body(1, 1)
        goal.position = GOAL_POSE[:2]
        goal.angle = GOAL_POSE[2]
        for shape in self.block.shapes:
            pygame.draw.polygon(canvas, GOAL, [_round(goal.local_to_world(v)) for v in shape.get_vertices()])
        # In the order in which pymunk's debug_draw() goes over them
        for shape in _drawing_order(self.space):
            if isinstance(shape, pymunk.Segment):
                _thick_line(canvas, shape.a, shape.b, shape.radius, WALL)
            elif isinstance(shape, pymunk.Circle):
                center = _round(self.agent.position)
                pygame.draw.circle(canvas, AGENT, center, round(shape.radius))
                pygame.draw.circle(canvas, _light(AGENT), center, round(shape.radius - 4))
            else:
                points = [self.block.local_to_world(v) for v in shape.get_vertices()]
                pygame.draw.polygon(canvas, _light(BLOCK), [_round(p) for p in points])
                for a, b in zip(points, points[1:] + points[:1]):
                    _thick_line(canvas, a, b, 2, BLOCK)
        image = np.transpose(pygame.surfarray.array3d(canvas), (1, 0, 2))
        return cv2.resize(image, (IMAGE, IMAGE))


def reached(goal, state):
    """Whether agent and block are less than 20 pixels off together, and the block less than 20 degrees."""
    turn = abs(goal[4] - state[4]) % (2 * np.pi)
    return bool(np.linalg.norm(goal[:4] - state[:4]) < 20 and min(turn, 2 * np.pi - turn) < np.pi / 9)


def _round(point):
    return round(point[0]), round(point[1])


def _light(color):
    return tuple(int(min(1.2 * c, 255)) for c in color)


def _drawing_order(space):
    order = {pymunk.Segment: 1, pymunk.Circle: 0, pymunk.Poly: 2}
    return sorted(space.shapes, key=lambda shape: order[type(shape)])


def _thick_line(canvas, a, b, radius, color):
    a, b = _round(a), _round(b)
    pygame.draw.lines(canvas, color, False, [a, b], round(max(1, radius * 2)))
    across = [abs(b[1] - a[1]), abs(b[0] - a[0])]
    if across != [0, 0]:
        scale = radius / (across[0] ** 2 + across[1] ** 2) ** 0.5
        x, y = round(across[0] * scale), round(across[1] * scale)
        pygame.draw.polygon(canvas, color, [(a[0] - x, a[1] - y), (a[0] + x, a[1] + y),
                                            (b[0] + x, b[1] + y), (b[0] - x, b[1] - y)])
        pygame.draw.circle(canvas, color, a, round(radius))
        pygame.draw.circle(canvas, color, b, round(radius))
