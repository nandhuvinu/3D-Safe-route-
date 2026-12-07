#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
 SAFEROUTE 3D  -  SMART CAMPUS FIRE EVACUATION MOVIE        (single-file build)
==============================================================================
 Python + PyOpenGL + Pygame + NumPy + Pillow.   Everything lives in this file.

 Run the movie      :  python saferoute3d.py
 Record the MP4     :  python saferoute3d.py --record saferoute3d_movie.mp4
 Headless self-test :  python saferoute3d.py --selftest
 Keys               :  SPACE pause | R start/stop recording | S screenshot |
                       H hide HUD | ESC quit
 Options            :  --no-brigade-cuts  keeps the original camera edit (the fire engine
                       still drives in; only the extra cut-away shots are switched off)

 NEW IN THIS BUILD  :  * Flag of India on the assembly-point pole (saffron / white / green + Ashoka Chakra)
                       * The lecturer phones the fire station -> alert is sent -> fire engine is dispatched
                       * Fire engine (siren, flashing lights) drives in, crew deploy hoses, water jets
                         control the lab fire while the students are evacuating

 The movie plays by itself from the first frame to the last.  Every number on
 screen (evacuated / inside / assembled / percentage) is computed from the
 real state of each simulated person, never from a timer or a random value.
"""
import os
import sys
import math
import time
import random
import heapq
import bisect
import shutil
import argparse
import subprocess

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import OpenGL
OpenGL.ERROR_CHECKING = ("--debug-gl" in sys.argv)   # much faster when False
OpenGL.ERROR_LOGGING = False
import pygame
from OpenGL.GL import *
from OpenGL.GLU import *
from PIL import Image, ImageDraw, ImageFont

# ----------------------------------------------------------------------------
#  GLOBAL CONSTANTS
# ----------------------------------------------------------------------------
FPS = 30
FLOOR_H = 4.0
NFLOORS = 3
BLD_X = 36.0            # building half length (x)
BLD_Z = 9.0             # building half depth  (z)
STAIR_X = 30.0          # x where corridor ends and stairwell begins
WALL_T = 0.30
DOOR_HW = 1.0           # half width of a door opening
CORR_X = [-28.5, -22.5, -7.5, 0.0, 7.5, 22.5, 28.5]
FIRE_FLOOR = 1
FIRE_POS = (-27.2, FIRE_FLOOR * FLOOR_H, -7.6)     # burning lab bench
T_FIRE = 40.0           # movie time at which the fire starts
T_END = 158.0           # movie length in seconds
INF = 1e18
TAU = math.tau

SCENES = [
    (0.0,   "SCENE 1 - SMART CAMPUS INTRODUCTION"),
    (16.0,  "SCENE 2 - NORMAL COLLEGE DAY"),
    (40.0,  "SCENE 3 - EMERGENCY FIRE DETECTION"),
    (48.0,  "SCENE 4 - STUDENTS AND TEACHERS REACT"),
    (62.0,  "SCENE 5 - THREE-FLOOR EVACUATION"),
    (82.0,  "SCENE 6 - SMART EVACUATION ROUTES"),
    (94.0,  "SCENE 7 - STUDENTS EXIT THE COLLEGE"),
    (108.0, "SCENE 8 - OUTDOOR ASSEMBLY POINT"),
    (132.0, "SCENE 9 - FINAL CINEMATIC ENDING"),
]

# ----------------------------------------------------------------------------
#  FIRE BRIGADE TIMELINE  (lecturer calls 112 -> engine dispatched -> drives in -> controls the fire)
# ----------------------------------------------------------------------------
T_CALL = T_FIRE + 6.0               # the lecturer phones the fire station (movie time, seconds)
T_DISPATCH = T_CALL + 2.5           # fire engine leaves the station
ENGINE_STATION = (-337.0, 66.0)     # fire-station apron, west of the campus beside the main road
ENGINE_PARK = (-31.0, -17.0)        # parking spot behind the chemistry-lab wing
ENGINE_SPEED = 11.0                 # cruise speed in m/s
SPRAY_DELAY = 5.6                   # seconds between parking and the first water
CONTROL_TIME = 20.0                 # seconds of spraying until the fire is completely out
LANE_X = -60.0                      # fire-engine access lane along the west side of the college
ROAD_Z = 51.5                       # engine lane on the main road (traffic keeps left)
MONITOR_LOCAL = (0.0, 3.1, -1.2)    # roof water-monitor pivot (engine local coordinates)
BRIGADE_CUTAWAYS = True             # extra camera cut-aways for the fire-brigade scene


# ----------------------------------------------------------------------------
#  SMALL MATH HELPERS
# ----------------------------------------------------------------------------
def clamp(v, a=0.0, b=1.0):
    return a if v < a else (b if v > b else v)


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(e0, e1, x):
    t = clamp((x - e0) / (e1 - e0))
    return t * t * (3.0 - 2.0 * t)


def smoother(t):
    t = clamp(t)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def lerp3(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def angle_diff(a, b):
    return (b - a + math.pi) % TAU - math.pi


def rounded_path(pts, radii, steps=14):
    """Polyline with rounded (quadratic Bezier) corners.
    Returns (dense points, cumulative length of every point, arc length of each corner apex)."""
    out = [tuple(pts[0])]
    apex = []
    for i in range(1, len(pts) - 1):
        a, p, b = pts[i - 1], pts[i], pts[i + 1]
        l1, l2 = math.hypot(p[0] - a[0], p[1] - a[1]), math.hypot(b[0] - p[0], b[1] - p[1])
        r = min(radii[i], 0.45 * l1, 0.45 * l2)
        d1 = ((p[0] - a[0]) / l1, (p[1] - a[1]) / l1)
        d2 = ((b[0] - p[0]) / l2, (b[1] - p[1]) / l2)
        e = (p[0] - d1[0] * r, p[1] - d1[1] * r)
        x = (p[0] + d2[0] * r, p[1] + d2[1] * r)
        out.append(e)
        for k in range(1, steps):
            u = k / steps
            w0, w1, w2 = (1 - u) ** 2, 2 * (1 - u) * u, u * u
            out.append((w0 * e[0] + w1 * p[0] + w2 * x[0], w0 * e[1] + w1 * p[1] + w2 * x[1]))
            if k == steps // 2:
                apex.append(len(out) - 1)
        out.append(x)
    out.append(tuple(pts[-1]))
    cum = [0.0]
    for i in range(1, len(out)):
        cum.append(cum[-1] + math.hypot(out[i][0] - out[i - 1][0], out[i][1] - out[i - 1][1]))
    return out, cum, [cum[i] for i in apex]


def ballistic_v0(src, dst, g=9.8):
    """Launch velocity of a water droplet that flies from src to dst; returns (v0, flight time)."""
    dx, dy, dz = dst[0] - src[0], dst[1] - src[1], dst[2] - src[2]
    T = clamp(math.sqrt(dx * dx + dy * dy + dz * dz) / 10.0, 0.6, 1.2)
    return (dx / T, dy / T + 0.5 * g * T, dz / T), T


def split_gaps(a, b, gaps):
    """Split [a,b] into solid pieces, leaving the (g0,g1) gaps open."""
    segs, cur = [], a
    for g0, g1 in sorted(gaps):
        if g0 > cur:
            segs.append((cur, g0))
        cur = max(cur, g1)
    if cur < b:
        segs.append((cur, b))
    return segs


# ----------------------------------------------------------------------------
#  BUILDING LAYOUT  (rooms, walls, furniture) - pure data, no OpenGL
# ----------------------------------------------------------------------------
class Room:
    def __init__(self, rid, floor, side, idx):
        self.id, self.floor, self.side, self.idx = rid, floor, side, idx
        self.x0 = [-30.0, -15.0, 0.0, 15.0][idx]
        self.x1 = self.x0 + 15.0
        self.xc = 0.5 * (self.x0 + self.x1)
        self.sgn = -1.0 if side == 'N' else 1.0
        if side == 'N':
            self.z0, self.z1 = -BLD_Z, -2.0
        else:
            self.z0, self.z1 = 2.0, BLD_Z
        self.y = floor * FLOOR_H
        self.board_z = self.sgn * (BLD_Z - 0.2)
        self.face = math.pi if side == 'N' else 0.0        # direction students face
        self.is_lab = (floor == FIRE_FLOOR and side == 'N' and idx == 0)
        num = 100 * (floor + 1) + (idx + 1 if side == 'N' else 5 + idx)
        self.name = ("CHEMISTRY LAB " if self.is_lab else "ROOM ") + str(num)
        self.seats = []
        self.students = []
        self.teacher = None
        self.rin = -1                     # navigation node just inside the door
        self.door_pos = (self.xc, self.sgn * 2.0)


class Layout:
    SEAT_UV = [(-4.0, 3.3), (0.0, 3.3), (4.0, 3.3), (-2.0, 5.2), (2.0, 5.2)]

    def __init__(self, rng):
        self.rooms = []
        for f in range(NFLOORS):
            for side in ('N', 'S'):
                for i in range(4):
                    if side == 'S' and f == 0 and i in (1, 2):
                        continue                     # ground floor south = lobby
                    self.rooms.append(Room(len(self.rooms), f, side, i))
        self.walls = [[] for _ in range(NFLOORS)]     # (x0,z0,x1,z1,kind)
        self.lintels = [[] for _ in range(NFLOORS)]   # (x0,z0,x1,z1)
        self.furniture = []                           # (x0,z0,x1,z1,floor)
        self._build_walls()
        for r in self.rooms:
            n = 5 if rng.random() < 0.6 else 4
            for k in range(n):
                u, v = self.SEAT_UV[k]
                r.seats.append((r.xc + u, r.board_z - r.sgn * v))
            for (sx, sz) in r.seats:                                  # desks
                zc = sz + r.sgn * 0.8
                self.furniture.append((sx - 0.6, zc - 0.275, sx + 0.6, zc + 0.275, r.floor))
            tz = r.board_z - r.sgn * 1.0                              # teacher desk
            self.furniture.append((r.xc - 0.9, tz - 0.35, r.xc + 0.9, tz + 0.35, r.floor))
            if r.is_lab:
                self.furniture.append((-29.6, -8.5, -25.6, -7.0, r.floor))   # lab bench

    def rooms_on(self, f):
        return [r for r in self.rooms if r.floor == f]

    def _wall_z(self, f, z, a, b, gaps, kind):
        for s0, s1 in split_gaps(a, b, gaps):
            self.walls[f].append((s0, z - WALL_T / 2, s1, z + WALL_T / 2, kind))
        for g0, g1 in gaps:
            self.lintels[f].append((g0, z - WALL_T / 2, g1, z + WALL_T / 2))

    def _wall_x(self, f, x, a, b, gaps, kind):
        for s0, s1 in split_gaps(a, b, gaps):
            self.walls[f].append((x - WALL_T / 2, s0, x + WALL_T / 2, s1, kind))
        for g0, g1 in gaps:
            self.lintels[f].append((x - WALL_T / 2, g0, x + WALL_T / 2, g1))

    def _build_walls(self):
        for f in range(NFLOORS):
            rf = self.rooms_on(f)
            for side, zc in (('N', -2.0), ('S', 2.0)):
                gaps = [(r.xc - DOOR_HW, r.xc + DOOR_HW) for r in rf if r.side == side]
                if side == 'S' and f == 0:
                    gaps.append((-3.0, 3.0))               # lobby opening
                self._wall_z(f, zc, -30.0, 30.0, gaps, 'int')
            for x in (-15.0, 0.0, 15.0):
                self._wall_x(f, x, -9.0, -2.0, [], 'int')
            for x in ((-15.0, 15.0) if f == 0 else (-15.0, 0.0, 15.0)):
                self._wall_x(f, x, 2.0, 9.0, [], 'int')
            for x in (-30.0, 30.0):
                self._wall_x(f, x, -9.0, 9.0, [(-1.0, 1.0)], 'int')
            self._wall_z(f, -9.0, -36.0, 36.0, [], 'ext')
            self._wall_z(f, 9.0, -36.0, 36.0, [(-1.5, 1.5)] if f == 0 else [], 'ext')
            for x in (-36.0, 36.0):
                self._wall_x(f, x, -9.0, 9.0, [(-1.0, 1.0)] if f == 0 else [], 'ext')

    def walkable(self, x, z, y):
        """True if a person may stand at (x,z) at height y (walls = False)."""
        ax, az = abs(x), abs(z)
        if ax < BLD_X + 0.2 and az < BLD_Z + 0.2:
            f = int(round(y / FLOOR_H))
            if f == 0:
                if az >= BLD_Z - 0.2 and ax < 1.4:
                    return True
                if ax >= BLD_X - 0.2 and az < 0.9:
                    return True
            if ax >= BLD_X - 0.15 or az >= BLD_Z - 0.15:
                return False
            if ax >= STAIR_X + 0.2:
                return True                                   # stairwell
            if ax >= STAIR_X - 0.3:
                return az < 0.9                               # stair door gap
            if az < 1.85:
                return True                                   # corridor
            if 1.7 <= az <= 2.3:
                for r in self.rooms_on(f):
                    if abs(x - r.xc) < 0.85 and (z * r.sgn) > 0:
                        return True
                return f == 0 and z > 0 and ax < 2.8
            for r in self.rooms_on(f):
                if r.x0 + 0.15 < x < r.x1 - 0.15 and r.z0 + 0.15 < z < r.z1 - 0.15:
                    return True
            return f == 0 and z > 2.3 and ax < 14.85
        return True


# ----------------------------------------------------------------------------
#  NAVIGATION GRAPH  (connected evacuation paths incl. stairs and exits)
# ----------------------------------------------------------------------------
class Edge:
    __slots__ = ("a", "b", "length", "kind", "g", "idx", "oneway")

    def __init__(self, a, b, length, kind, g, oneway):
        self.a, self.b, self.length, self.kind, self.g, self.oneway = a, b, length, kind, g, oneway
        self.idx = -1


class NavGraph:
    def __init__(self):
        self.px, self.py, self.pz, self.kind, self.floor = [], [], [], [], []
        self.adj = []
        self.edges = []          # directed edges
        self.geoms = []          # (a, b, kind) undirected geometry
        self.corr = {}
        self.sin = {}
        self.land = {}
        self.exits = []
        self.exit_doors = []     # (node, x, y, z, nx, nz) positions for exit signs
        self.radj = None

    def add(self, x, y, z, floor, kind):
        self.px.append(x); self.py.append(y); self.pz.append(z)
        self.kind.append(kind); self.floor.append(floor); self.adj.append([])
        return len(self.px) - 1

    def pos(self, n):
        return (self.px[n], self.py[n], self.pz[n])

    def link(self, a, b, kind, oneway=False):
        d = math.sqrt((self.px[a] - self.px[b]) ** 2 + (self.py[a] - self.py[b]) ** 2 +
                      (self.pz[a] - self.pz[b]) ** 2)
        g = len(self.geoms)
        self.geoms.append((a, b, kind))
        e1 = Edge(a, b, d, kind, g, oneway)
        e1.idx = len(self.edges); self.edges.append(e1); self.adj[a].append(e1)
        if not oneway:
            e2 = Edge(b, a, d, kind, g, False)
            e2.idx = len(self.edges); self.edges.append(e2); self.adj[b].append(e2)

    def build(self, lay):
        for f in range(NFLOORS):
            y = f * FLOOR_H
            prev = None
            for x in CORR_X:
                n = self.add(x, y, 0.0, f, 'corr')
                self.corr[(f, x)] = n
                if prev is not None:
                    self.link(prev, n, 'corr')
                prev = n
            for r in lay.rooms_on(f):
                c = self.corr[(f, r.xc)]
                door = self.add(r.xc, y, r.sgn * 2.0, f, 'door')
                rin = self.add(r.xc, y, r.sgn * 3.0, f, 'room')
                r.rin = rin
                self.link(c, door, 'door')
                self.link(door, rin, 'room')
            if f == 0:
                c = self.corr[(0, 0.0)]
                lob = self.add(0.0, 0.0, 5.0, 0, 'lobby')
                md = self.add(0.0, 0.0, 9.0, 0, 'exitdoor')
                xm = self.add(0.0, 0.0, 12.5, 0, 'exit')
                self.link(c, lob, 'lobby'); self.link(lob, md, 'lobby'); self.link(md, xm, 'exit')
                self.exits.append(xm)
                self.exit_doors.append((md, 0.0, 0.0, 8.75, 0.0, -1.0))
        for sx in (-1.0, 1.0):
            for f in range(NFLOORS):
                y = f * FLOOR_H
                dn = self.add(sx * 30.0, y, 0.0, f, 'stairdoor')
                sin = self.add(sx * 31.5, y, 0.0, f, 'stair_in')
                self.link(self.corr[(f, sx * 28.5)], dn, 'door')
                self.link(dn, sin, 'door')
                self.sin[(f, sx)] = sin
                self.exit_doors.append((dn, sx * 29.85, y, 0.0, -sx, 0.0))
            for f in (1, 2):
                y = f * FLOOR_H
                sa = self.add(sx * 31.5, y, 1.5, f, 'stair')
                sb = self.add(sx * 31.5, y - 2.0, 7.5, f, 'stair')
                sc = self.add(sx * 34.5, y - 2.0, 7.5, f, 'stair')
                sd = self.add(sx * 34.5, y - 4.0, 1.5, f - 1, 'stair')
                land = self.add(sx * 34.5, y - 4.0, 0.0, f - 1, 'landing')
                self.land[(f - 1, sx)] = land
                self.link(self.sin[(f, sx)], sa, 'flat', True)
                self.link(sa, sb, 'stair', True)
                self.link(sb, sc, 'flat', True)
                self.link(sc, sd, 'stair', True)
                self.link(sd, land, 'flat', True)
                if f - 1 >= 1:
                    self.link(land, self.sin[(f - 1, sx)], 'flat', True)
                else:
                    self.link(self.sin[(0, sx)], land, 'flat')
                    ed = self.add(sx * 36.0, 0.0, 0.0, 0, 'exitdoor')
                    xe = self.add(sx * 39.0, 0.0, 0.0, 0, 'exit')
                    self.link(land, ed, 'exit'); self.link(ed, xe, 'exit')
                    self.exits.append(xe)
                    self.exit_doors.append((ed, sx * 35.8, 0.0, 0.0, -sx, 0.0))
        self.radj = [[] for _ in self.px]
        for e in self.edges:
            self.radj[e.b].append(e)

    def nearest_corr(self, f, x):
        best, bd = None, 1e9
        for cx in CORR_X:
            d = abs(cx - x)
            if d < bd:
                bd, best = d, self.corr[(f, cx)]
        return best


# ----------------------------------------------------------------------------
#  ASSEMBLY POINT GEOMETRY
# ----------------------------------------------------------------------------
ASM_BLOCKS = {0: (-17.0, -6.0), 1: (-5.5, 5.5), 2: (6.0, 17.0)}   # x ranges per floor group
ASM_ZBACK = 31.5
ASM_ROWSTEP = 1.2
ASM_COLS = [4, 3, 5, 2, 6, 1, 7, 0, 8]
ASM_ENTRY_Z = 17.5
TEACHER_Z = 24.2

SKIN = [(0.96, 0.80, 0.66), (0.87, 0.68, 0.52), (0.74, 0.54, 0.38), (0.58, 0.40, 0.27), (0.42, 0.28, 0.19)]
SHIRT = [(0.20, 0.45, 0.85), (0.85, 0.25, 0.25), (0.20, 0.70, 0.40), (0.95, 0.75, 0.20), (0.60, 0.30, 0.75),
         (0.95, 0.50, 0.15), (0.25, 0.75, 0.80), (0.90, 0.90, 0.90), (0.90, 0.45, 0.60)]
PANTS = [(0.15, 0.20, 0.40), (0.20, 0.20, 0.22), (0.35, 0.28, 0.20), (0.25, 0.35, 0.50)]
HAIR = [(0.08, 0.06, 0.05), (0.20, 0.12, 0.06), (0.40, 0.25, 0.10), (0.55, 0.40, 0.20), (0.75, 0.70, 0.65)]
TSHIRT = [(0.15, 0.20, 0.35), (0.30, 0.15, 0.20), (0.20, 0.30, 0.25), (0.35, 0.35, 0.40), (0.45, 0.30, 0.20)]
MOVING_MODES = ('wp', 'nav', 'outside', 'pmove', 'tmove', 'gmove')


# ----------------------------------------------------------------------------
#  HUMAN  (student / teacher): behaviour state machine + animation variables
# ----------------------------------------------------------------------------
class Human:
    def __init__(self, hid, role, floor, rng, x, y, z, heading, room=None):
        self.id, self.role, self.floor, self.room, self.rng = hid, role, floor, room, rng
        self.home_floor = floor
        self.bx, self.by, self.bz = x, y, z
        self.x, self.y, self.z = x, y, z
        self.heading = heading
        self.home_heading = heading
        self.face_dir = heading
        self.mode = 'ppause'
        self.timer = rng.uniform(0.5, 3.0)
        self.speed = 0.0
        self.sit = self.run = self.walk = self.stair = 0.0
        self.alert = self.point = self.write = 0.0
        self.phone = self.phone_tgt = 0.0          # 1.0 = talking on the phone (left hand at the ear)
        self.head_yaw = 0.0
        self.phase = rng.uniform(0, TAU)
        self.idle_t = rng.uniform(0, 50)
        self.has_seg = False
        self.sx = self.sy = self.sz = self.tx = self.ty = self.tz = 0.0
        self.seg_len = 1.0
        self.seg_s = 0.0
        self.seg_kind = 'flat'
        self.seg_heading = heading
        self.dirx, self.dirz = math.sin(heading), math.cos(heading)
        self.route = []
        self.cur = -1
        self.nxt = -1
        self.cur_edge = None
        self.after_node = -1
        self.react_at = None
        self.inside = True
        self.left_room = False
        self.ghost = 0.0
        self.stuck = 0.0
        self.lane = rng.uniform(0.20, 0.60)
        self.lane_out = rng.uniform(-1.8, 1.8)
        self.ox = self.oz = 0.0
        self.rerouted = False
        self.flip_t = -9.0
        self.guide_t = 0.0
        self.guide_heading = heading
        self.pace = None
        self.pace_i = 0
        self.exit_t = None
        self.asm_t = None
        self.slot = None
        self.seat = (x, z)
        self.is_lab = bool(room is not None and room.is_lab)
        self.female = rng.random() < 0.5
        # appearance
        self.skin = rng.choice(SKIN)
        self.hair = rng.choice(HAIR)
        self.pants = rng.choice(PANTS)
        if role == 'teacher':
            self.shirt = rng.choice(TSHIRT)
            self.scale = rng.uniform(1.00, 1.06)
            self.bag = None
            self.vwalk = rng.uniform(0.55, 0.8)
            self.vrun = rng.uniform(2.0, 2.4)
        else:
            self.shirt = rng.choice(SHIRT)
            self.scale = rng.uniform(0.93, 1.03)
            self.bag = rng.choice(SHIRT)
            self.vwalk = rng.uniform(1.1, 1.45)
            self.vrun = rng.uniform(2.7, 3.7)
        self.shoe = (0.12, 0.12, 0.14)

    # ----------------------------------------------------------- segments
    def begin_segment(self, tx, ty, tz, kind):
        self.sx, self.sy, self.sz = self.bx, self.by, self.bz
        self.tx, self.ty, self.tz = tx, ty, tz
        dx, dz = tx - self.sx, tz - self.sz
        self.seg_len = max(1e-4, math.hypot(dx, dz))
        self.seg_s = 0.0
        self.seg_kind = kind
        self.has_seg = True
        if self.seg_len > 1e-3:
            self.seg_heading = math.atan2(dx, dz)
            self.dirx, self.dirz = dx / self.seg_len, dz / self.seg_len

    def _pop_route(self):
        x, y, z, kind = self.route.pop(0)
        self.begin_segment(x, y, z, kind)

    def _nav_next(self, sim):
        e = sim.choose_edge(self.cur)
        if e is None:
            self.has_seg = False
            return
        if self.cur_edge is not None and e.b == self.cur_edge.a and not self.cur_edge.oneway:
            sim.reroutes += 1
        if not self.rerouted and sim.t >= T_FIRE and self.role == 'student':
            e0 = sim.choose_edge0(self.cur)
            if e0 is not None and e0.b != e.b:
                self.rerouted = True
                sim.rerouted_people += 1
        self.cur_edge = e
        self.nxt = e.b
        tx, ty, tz = sim.graph.pos(e.b)
        self.begin_segment(tx, ty, tz, e.kind)

    def _arrive(self, sim):
        self.bx, self.by, self.bz = self.tx, self.ty, self.tz
        self.has_seg = False
        m = self.mode
        if m == 'nav':
            self.cur = self.nxt
            k = sim.graph.kind[self.cur]
            if k == 'exit':
                sim.on_exit(self)
                if self.route:
                    self._pop_route()
                return
            if k == 'door':
                self.left_room = True
            self._nav_next(sim)
        elif self.route:
            self._pop_route()
        else:
            self._route_done(sim)

    def _route_done(self, sim):
        m = self.mode
        if m == 'tmove':
            self.mode, self.timer = 'tpause', self.rng.uniform(3.0, 6.0)
        elif m == 'pmove':
            self.mode, self.timer = 'ppause', self.rng.uniform(2.0, 5.0)
        elif m == 'gmove':
            self.mode, self.guide_t = 'guide', 0.0
        elif m == 'wp':
            self.cur = self.after_node
            self.cur_edge = None
            self.mode = 'nav'
            self._nav_next(sim)
        elif m == 'outside':
            self.mode = 'assembled'
            self.asm_t = sim.t

    def _step(self, dist, sim):
        guard = 0
        while dist > 1e-7 and self.has_seg and guard < 24:
            guard += 1
            rem = self.seg_len - self.seg_s
            if dist < rem:
                self.seg_s += dist
                dist = 0.0
            else:
                self.seg_s = self.seg_len
                dist -= rem
                self._arrive(sim)
        if self.has_seg:
            t = self.seg_s / self.seg_len
            self.bx = self.sx + (self.tx - self.sx) * t
            self.by = self.sy + (self.ty - self.sy) * t
            self.bz = self.sz + (self.tz - self.sz) * t

    def consider_flip(self, sim):
        """Turn around mid-corridor if the way ahead became much worse."""
        e = self.cur_edge
        if self.mode != 'nav' or e is None or e.oneway or not self.has_seg:
            return
        if sim.t - self.flip_t < 2.5:
            return
        rev = sim.rev_edge.get(e.idx)
        if rev is None:
            return
        uf = sim.ecost[e.idx] / max(e.length, 1e-3)
        ub = sim.ecost[rev.idx] / max(rev.length, 1e-3)
        fwd = (self.seg_len - self.seg_s) * uf + sim.D[e.b]
        back = self.seg_s * ub + sim.D[e.a]
        if back + 8.0 < fwd:
            self.cur_edge = rev
            self.nxt = rev.b
            tx, ty, tz = sim.graph.pos(rev.b)
            self.begin_segment(tx, ty, tz, rev.kind)
            self.flip_t = sim.t
            sim.reroutes += 1

    # ----------------------------------------------------------- behaviour
    def _turn_to(self, target, dt, rate):
        d = angle_diff(self.heading, target)
        self.heading += clamp(d, -rate * dt, rate * dt)

    def _to_notice(self, sim):
        prev = self.mode
        self.react_at = None
        self.speed = 0.0
        if self.role == 'teacher':
            self.mode, self.timer = 'alert', self.rng.uniform(1.6, 2.4)
            return
        self.mode = 'notice'
        self.timer = self.rng.uniform(0.9, 1.7) if prev == 'seated' else self.rng.uniform(0.4, 0.9)

    def _start_evac(self, sim):
        g = sim.graph
        r = self.room
        if self.role == 'student' and r is not None and not self.left_room:
            y = r.y
            self.route = [(self.seat[0], y, r.sgn * 3.0, 'walk'), (r.xc, y, r.sgn * 3.0, 'walk')]
            self.after_node = r.rin
        else:
            n = g.nearest_corr(self.floor, self.bx)
            self.route = [(g.px[n], self.by, 0.0, 'walk')]
            self.after_node = n
        self.mode = 'wp'
        self.cur_edge = None
        self.has_seg = False

    def _teacher_to_post(self, sim):
        r = self.room
        y, s = r.y, r.sgn
        tz = r.board_z - s * 1.0
        pts = []
        if self.bx < r.xc + 5.3:
            pts.append((r.xc + 5.4, y, self.bz, 'walk'))
        pts += [(r.xc + 5.4, y, s * 3.0, 'walk'), (r.xc, y, s * 3.0, 'walk'),
                (r.xc, y, s * 2.0, 'walk'), (r.xc, y, s * 1.2, 'walk'), (r.xc + 1.6, y, s * 1.3, 'walk')]
        self.route = pts
        self.mode = 'gmove'
        self.has_seg = False
        self.guide_heading = self.heading

    def _idle_move(self, sim):
        r = self.room
        if self.role == 'teacher':
            a, b = self.pace
            self.pace_i ^= 1
            p = b if self.pace_i else a
            self.route = [(p[0], p[1], p[2], 'walk')]
            self.mode = 'tmove'
        else:
            x = self.rng.uniform(-26.0, 26.0)
            if abs(x - self.bx) < 5.0:
                x = self.bx + (8.0 if self.bx < 0 else -8.0)
            self.route = [(x, self.by, 0.0, 'corr')]
            self.mode = 'pmove'
        self.has_seg = False

    def _target_speed(self, sim):
        m = self.mode
        if m in ('nav', 'wp', 'gmove'):
            v = self.vrun
            if self.seg_kind == 'stair':
                v *= 0.78
            elif m == 'wp':
                v *= 0.8
            return v
        if m == 'outside':
            d = 99.0
            if self.slot is not None:
                d = math.hypot(self.slot[0] - self.bx, self.slot[1] - self.bz)
                if not self.route:
                    return min(self.vrun, 0.7 + d * 0.55)
                if len(self.route) == 1:
                    return min(self.vrun, 0.9 + d * 0.5)
            return self.vrun
        return self.vwalk

    def _follow(self, dt, sim, vt):
        if not self.has_seg:
            if self.mode == 'nav':
                self._nav_next(sim)
            elif self.route:
                self._pop_route()
            else:
                self._route_done(sim)
        if not self.has_seg:
            vt = 0.0
        if self.ghost > 0:
            self.ghost -= dt
            f = 1.0
        else:
            f = sim.queue_factor(self)
        if f < 0.25 and vt > 0:
            self.stuck += dt
            if self.stuck > 3.0:
                self.ghost, self.stuck = 1.5, 0.0
        else:
            self.stuck = max(0.0, self.stuck - dt)
        vt *= f
        acc = 6.0 if vt < self.speed else 3.5
        self.speed += clamp(vt - self.speed, -acc * dt, acc * dt)
        if self.has_seg:
            self._step(self.speed * dt, sim)
            self._turn_to(self.seg_heading, dt, 9.0 if self.speed > 0.5 else 4.0)
        else:
            self.speed = max(0.0, self.speed - 6.0 * dt)

    def update(self, dt, sim):
        m = self.mode
        t = sim.t
        self.idle_t += dt
        if self.react_at is not None and t >= self.react_at and m in ('seated', 'tpause', 'tmove', 'ppause', 'pmove'):
            self._to_notice(sim)
            m = self.mode
        tgt_alert = tgt_point = tgt_write = 0.0
        if m == 'seated':
            self._turn_to(self.home_heading, dt, 3.0)
            self.head_yaw = math.sin(self.idle_t * 0.45 + self.id) * 0.30
            tgt_write = 0.6 + 0.4 * math.sin(self.idle_t * 1.7 + self.id)
        elif m in ('tpause', 'ppause'):
            self.speed = max(0.0, self.speed - 5.0 * dt)
            self.timer -= dt
            if m == 'tpause':
                self._turn_to(self.home_heading, dt, 2.5)
                tgt_write = 1.0
                self.head_yaw = math.sin(self.idle_t * 0.8) * 0.25
            else:
                self.head_yaw = math.sin(self.idle_t * 0.9 + self.id) * 0.4
            if self.timer <= 0:
                self._idle_move(sim)
        elif m in ('tmove', 'pmove'):
            self._follow(dt, sim, self.vwalk)
            self.head_yaw *= 0.9
        elif m == 'notice':
            self.timer -= dt
            self.speed = max(0.0, self.speed - 5.0 * dt)
            fx, fz = sim.fire_xz
            ang = angle_diff(self.heading, math.atan2(fx - self.bx, fz - self.bz))
            self.head_yaw += (clamp(ang, -1.1, 1.1) - self.head_yaw) * min(1.0, 6.0 * dt)
            tgt_alert = 0.45
            if self.timer < 0.9:
                self.sit = max(0.0, self.sit - dt / 0.8)
            if self.timer <= 0:
                self._start_evac(sim)
        elif m == 'alert':
            self.timer -= dt
            self.speed = max(0.0, self.speed - 5.0 * dt)
            tgt_alert = 1.0
            self.head_yaw = math.sin(self.idle_t * 3.0) * 0.5
            if self.timer <= 0:
                self._teacher_to_post(sim)
        elif m == 'gmove':
            self._follow(dt, sim, self.vrun)
            tgt_alert = 0.5
            self.head_yaw *= 0.9
        elif m == 'guide':
            self.guide_t += dt
            self.speed = max(0.0, self.speed - 6.0 * dt)
            r = self.room
            if int(self.idle_t * 2) % 2 == 0 or self.guide_t < 0.1:
                n = sim.graph.corr[(self.floor, r.xc)]
                self.guide_heading = sim.flow_heading(n, self.guide_heading)
            self._turn_to(self.guide_heading, dt, 5.0)
            tgt_point = 1.0
            self.head_yaw = math.sin(self.idle_t * 2.0) * 0.4
            cleared = all(s.left_room or s.mode in ('nav', 'outside', 'assembled') for s in r.students)
            if (cleared and self.guide_t > 2.5) or self.guide_t > 16.0:
                n = sim.graph.corr[(self.floor, r.xc)]
                self.route = [(sim.graph.px[n], self.by, 0.0, 'walk')]
                self.after_node = n
                self.mode = 'wp'
                self.cur_edge = None
                self.has_seg = False
        elif m in ('wp', 'nav', 'outside'):
            self._follow(dt, sim, self._target_speed(sim))
            if self.role == 'teacher' and m != 'wp':
                tgt_point = 0.5 if (m == 'nav' and self.speed > 0.5) else 0.0
            self.head_yaw *= 0.92
        elif m == 'assembled':
            self.speed = max(0.0, self.speed - 5.0 * dt)
            self._turn_to(self.face_dir, dt, 3.0)
            self.head_yaw = math.sin(self.idle_t * 0.5 + self.id) * 0.5
            if self.role == 'teacher':
                tgt_point = 0.0
                tgt_write = 0.0
                tgt_alert = 0.0 if int(self.idle_t * 0.25 + self.id) % 3 else 0.5
        self._finish_pose(dt, tgt_alert, tgt_point, tgt_write)

    def _finish_pose(self, dt, tgt_alert, tgt_point, tgt_write):
        k = min(1.0, 6.0 * dt)
        run_t = clamp((self.speed - 1.9) / 1.3)
        self.run += (run_t - self.run) * k
        self.walk += (clamp(self.speed / 0.5) - self.walk) * k
        st_t = 1.0 if (self.has_seg and self.seg_kind == 'stair' and self.speed > 0.2) else 0.0
        self.stair += (st_t - self.stair) * min(1.0, 8.0 * dt)
        self.alert += (tgt_alert - self.alert) * k
        self.point += (tgt_point - self.point) * k
        self.write += (tgt_write - self.write) * k
        self.phone += (self.phone_tgt - self.phone) * k
        ds = self.speed * dt
        if self.stair > 0.5:
            stride = 1.0
        else:
            stride = lerp(1.45, 2.5, self.run)
        self.phase += TAU * ds / stride
        lane_t = self.lane if (self.has_seg and self.seg_kind in ('corr', 'stair', 'flat')) else 0.0
        if self.mode == 'outside' and self.has_seg:
            lane_t = self.lane_out
        wx, wz = -self.dirz * lane_t, self.dirx * lane_t       # keep-right lane target
        ex, ez = wx - self.ox, wz - self.oz
        el = math.hypot(ex, ez)
        mx = 1.4 * dt
        if el > mx:
            ex, ez = ex * mx / el, ez * mx / el
        self.ox += ex
        self.oz += ez
        self.x = self.bx + self.ox
        self.z = self.bz + self.oz
        self.y = self.by


# ----------------------------------------------------------------------------
#  FIRE BRIGADE  (fire engine + crew).  Everything is a pure function of the movie time.
# ----------------------------------------------------------------------------
class Firefighter:
    def __init__(self, role, a, b, delay, face):
        self.role, self.a, self.b, self.delay, self.face = role, a, b, delay, face
        self.x, self.z = a
        self.dir_h = math.atan2(b[0] - a[0], b[1] - a[1])
        self.heading = self.dir_h
        self.plen = max(1e-3, math.hypot(b[0] - a[0], b[1] - a[1]))
        self.speed = 0.0
        self.phase = 0.0
        self.walked = 0.0
        self.visible = False


class FireBrigade:
    """Lecturer phones 112 -> fire engine dispatched -> engine drives in and parks behind the lab wing ->
    crew deploys, hose line + roof monitor spray the burning lab until the fire is out."""
    DEPLOY = 3.2          # seconds a crew member needs to walk from the cab to his post

    def __init__(self, teacher):
        self.teacher = teacher
        sx, sz = ENGINE_STATION
        px, pz = ENGINE_PARK
        pts = [(sx, sz), (sx, ROAD_Z), (LANE_X, ROAD_Z), (LANE_X, pz), (px, pz)]
        self.path, self.cum, self.corner_s = rounded_path(pts, (0.0, 9.0, 16.0, 16.0, 0.0))
        self.L = self.cum[-1]
        # ---- speed profile: accelerate, slow down in the corners, brake smoothly into the parking spot
        h = 1.0 / 120.0
        ts, ss, vs = [0.0], [0.0], [0.0]
        s = v = tt = 0.0
        while s < self.L - 0.02 and tt < 300.0:
            rem = self.L - s
            vt = ENGINE_SPEED
            for cs in self.corner_s:
                vt = min(vt, 6.0 + 0.45 * abs(s - cs))
            vt = min(vt, 0.3 + math.sqrt(10.0 * rem))
            acc = 3.2 if vt > v else 6.5
            v += clamp(vt - v, -acc * h, acc * h)
            s += v * h
            tt += h
            ts.append(tt)
            ss.append(s)
            vs.append(v)
        tt += 0.05
        ts.append(tt)
        ss.append(self.L)
        vs.append(0.0)
        self.ts, self.ss, self.vs, self.drive_T = ts, ss, vs, tt
        self.t_park = T_DISPATCH + self.drive_T
        self.t_spray = self.t_park + SPRAY_DELAY
        self.t_out = self.t_spray + CONTROL_TIME
        # ---- crew posts (engine parked facing east; the college wall is on its +z side)
        door = (px + 2.6, pz + 1.55)
        pump_pos = (px - 1.4, pz + 2.1)
        nz_pos = (px + 1.7, pz + 5.2)
        ff3_pos = (px + 0.3, pz + 3.7)
        face_fire = lambda p: math.atan2(FIRE_POS[0] - p[0], FIRE_POS[2] - p[1])
        self.crew = [Firefighter('pump', door, pump_pos, 0.8, math.pi),
                     Firefighter('nozzle', door, nz_pos, 1.5, face_fire(nz_pos)),
                     Firefighter('hose', door, ff3_pos, 2.2, face_fire(ff3_pos))]
        hh = face_fire(nz_pos)
        self.nozzle_pos = (nz_pos[0] + 1.1 * math.sin(hh), 1.39, nz_pos[1] + 1.1 * math.cos(hh))
        self.hose = [(px - 1.4, 0.70, pz + 1.30), (px - 1.0, 0.12, pz + 2.4), (px - 0.2, 0.10, pz + 3.3),
                     (px + 0.6, 0.10, pz + 4.0), (px + 1.2, 0.10, pz + 4.6),
                     (nz_pos[0] + 0.2 * math.sin(hh), 1.10, nz_pos[1] + 0.2 * math.cos(hh))]
        # ---- live state
        self.t = 0.0
        self.s = 0.0
        self.speed = 0.0
        self.x, self.z, self.heading = self.pose_at(0.0)
        self.wheel = 0.0
        self.lights = False
        self.siren_on = False
        self.control = 0.0
        self.phase = 'standby'
        self.monitor_yaw, self.monitor_pitch = 0.0, 0.35
        self.monitor_tip = (self.x, 3.1, self.z)
        self.hose_visible = False

    def pose_at(self, s):
        cum, path = self.cum, self.path
        i = bisect.bisect_right(cum, s) - 1
        i = max(0, min(len(path) - 2, i))
        while i < len(path) - 2 and cum[i + 1] - cum[i] < 1e-6:
            i += 1
        x0, z0 = path[i]
        x1, z1 = path[i + 1]
        u = clamp((s - cum[i]) / max(1e-6, cum[i + 1] - cum[i]))
        return x0 + (x1 - x0) * u, z0 + (z1 - z0) * u, math.atan2(x1 - x0, z1 - z0)

    def time_at_x(self, xq):
        """Movie time at which the engine first reaches x >= xq on its way in."""
        for i, s in enumerate(self.ss):
            if self.pose_at(s)[0] >= xq:
                return T_DISPATCH + self.ts[i]
        return self.t_park

    def update(self, dt, t):
        self.t = t
        if self.teacher is not None:
            self.teacher.phone_tgt = 1.0 if T_CALL - 0.4 <= t < T_CALL + 5.0 else 0.0
        self.lights = t >= T_CALL + 1.2
        self.siren_on = (T_DISPATCH - 0.3) <= t < (self.t_out + 3.0)
        # ---- engine position
        td = t - T_DISPATCH
        if td <= 0.0:
            s = v = 0.0
        elif td >= self.drive_T:
            s, v = self.L, 0.0
        else:
            i = bisect.bisect_right(self.ts, td) - 1
            u = clamp((td - self.ts[i]) / max(1e-9, self.ts[i + 1] - self.ts[i]))
            s = lerp(self.ss[i], self.ss[i + 1], u)
            v = lerp(self.vs[i], self.vs[i + 1], u)
        self.s, self.speed = s, v
        self.x, self.z, self.heading = self.pose_at(s)
        self.wheel = s / 0.55
        # ---- fire control (1.0 = fire completely out)
        self.control = 0.0 if t < self.t_spray else smoothstep(0.0, 1.0, (t - self.t_spray) / CONTROL_TIME)
        if t < T_CALL:
            self.phase = 'standby'
        elif t < T_DISPATCH:
            self.phase = 'alerted'
        elif t < self.t_park:
            self.phase = 'enroute'
        elif t < self.t_spray:
            self.phase = 'onsite'
        elif self.control < 1.0:
            self.phase = 'controlling'
        else:
            self.phase = 'controlled'
        # ---- crew
        for f in self.crew:
            tw = t - self.t_park - f.delay
            f.visible = tw >= 0.0
            u = smoother(tw / self.DEPLOY) if f.visible else 0.0
            f.x = lerp(f.a[0], f.b[0], u)
            f.z = lerp(f.a[1], f.b[1], u)
            walked = u * f.plen
            if dt > 1e-6:
                f.speed += (abs(walked - f.walked) / dt - f.speed) * min(1.0, 10.0 * dt)
                tgt = f.dir_h if u < 0.97 else f.face
                f.heading += angle_diff(f.heading, tgt) * min(1.0, 8.0 * dt)
            f.walked = walked
            f.phase = walked * TAU / 1.6
        self.hose_visible = t >= self.t_park + 1.5 + self.DEPLOY
        # ---- roof monitor: swings from "straight ahead" onto the fire while the crew deploys
        ch, sh = math.cos(self.heading), math.sin(self.heading)
        mx, my, mz = MONITOR_LOCAL
        pivot = (self.x + mx * ch + mz * sh, my, self.z - mx * sh + mz * ch)
        tgt = (FIRE_POS[0] + 0.3, FIRE_POS[1] + 1.7, FIRE_POS[2])
        v0, _ = ballistic_v0(pivot, tgt)
        lx, lz = v0[0] * ch - v0[2] * sh, v0[0] * sh + v0[2] * ch
        aim = smoother((t - self.t_park - 1.0) / 3.0)
        self.monitor_yaw = lerp(0.0, math.atan2(lx, lz), aim)
        self.monitor_pitch = lerp(0.35, math.atan2(v0[1], math.hypot(lx, lz)), aim)
        yw, pt = self.monitor_yaw, self.monitor_pitch
        ldx, ldy, ldz = math.sin(yw) * math.cos(pt), math.sin(pt), math.cos(yw) * math.cos(pt)
        self.monitor_tip = (pivot[0] + ldx * ch + ldz * sh, pivot[1] + ldy, pivot[2] - ldx * sh + ldz * ch)

    def jets_now(self, t):
        """[(source, target), ...] of the water jets that are running at movie time t."""
        if t < self.t_spray or t > self.t_out + 1.0:
            return []
        return [(self.monitor_tip, (FIRE_POS[0] + 0.3, FIRE_POS[1] + 1.7, FIRE_POS[2])),
                (self.nozzle_pos, (FIRE_POS[0] - 0.4, FIRE_POS[1] + 2.6, FIRE_POS[2] + 0.2))]   # lobbed over the floor slab into the lab


# ----------------------------------------------------------------------------
#  SIMULATION  (fire, smoke field, alarm, routing, evacuation, headcount)
# ----------------------------------------------------------------------------
class Simulation:
    def __init__(self, seed=11):
        self.rng = random.Random(seed)
        self.lay = Layout(self.rng)
        self.graph = NavGraph()
        self.graph.build(self.lay)
        g = self.graph
        ex = g.exits
        self.exit_main = [n for n in ex if g.px[n] == 0.0][0]
        self.exit_w = [n for n in ex if g.px[n] < -1][0]
        self.exit_e = [n for n in ex if g.px[n] > 1][0]
        self.out_paths = {
            self.exit_main: [(0.0, 12.5), (0.0, ASM_ENTRY_Z)],
            self.exit_w: [(-39.0, 0.0), (-41.0, 11.0), (-22.0, 19.0)],
            self.exit_e: [(39.0, 0.0), (41.0, 11.0), (22.0, 19.0)],
        }
        self.t = 0.0
        self.fire_xz = (FIRE_POS[0], FIRE_POS[2])
        self.fire_i = 0.0
        self.detected = False
        self.alarm_t = None
        self.lab_alerted = False
        self.D = [INF] * len(g.px)
        self.ecost = [1.0] * len(g.edges)
        self.gsmoke = [0.0] * len(g.geoms)
        self.last_replan = -9.0
        self.reroutes = 0
        self.rerouted_people = 0
        self.D0 = None
        self.rev_edge = {}
        for e in g.edges:
            if not e.oneway:
                for e2 in g.adj[e.b]:
                    if e2.b == e.a and e2.g == e.g:
                        self.rev_edge[e.idx] = e2
        self.humans, self.students, self.teachers = [], [], []
        self.asm_count = {0: 0, 1: 0, 2: 0}
        self.asm_tcount = {0: 0, 1: 0, 2: 0}
        self.grid = {}
        self.complete_t = None
        self.first_exit_t = None
        self._spawn_people()
        self.trees = self._make_trees()
        lab_room = [r for r in self.lay.rooms if r.is_lab][0]
        self.brigade = FireBrigade(lab_room.teacher)       # lecturer -> fire station -> fire engine
        self.replan()
        self.D0 = list(self.D)                 # smoke-free baseline routes
        self.ec0 = list(self.ecost)

    # -------------------------------------------------------------- people
    def _spawn_people(self):
        rng = self.rng
        hid = 0
        for r in self.lay.rooms:
            tz = r.board_z - r.sgn * 1.0
            a = (r.xc + 1.8, r.y, tz)
            b = (r.xc + 5.0, r.y, tz)
            th = Human(hid, 'teacher', r.floor, rng, a[0], a[1], a[2], r.face, room=r)
            hid += 1
            th.mode, th.pace = 'tpause', (a, b)
            th.timer = rng.uniform(1.0, 4.0)
            r.teacher = th
            self.humans.append(th)
            self.teachers.append(th)
            for (sx, sz) in r.seats:
                s = Human(hid, 'student', r.floor, rng, sx, r.y, sz, r.face, room=r)
                hid += 1
                s.mode, s.sit = 'seated', 1.0
                r.students.append(s)
                self.humans.append(s)
                self.students.append(s)
        for f, n in ((0, 2), (1, 3), (2, 3)):
            for k in range(n):
                x = rng.uniform(-24.0, 24.0)
                h = Human(hid, 'student', f, rng, x, f * FLOOR_H, 0.0, math.pi / 2 if k % 2 else -math.pi / 2)
                hid += 1
                h.mode, h.timer = 'ppause', rng.uniform(0.2, 2.5)
                h.pace = None
                self.humans.append(h)
                self.students.append(h)

    def _make_trees(self):
        rng = random.Random(5)
        polys = []
        for path in self.out_paths.values():
            polys.append(path + [(0.0, 17.5)])
        polys.append([(0.0, 12.5), (0.0, 58.0)])

        def near_path(x, z):
            for p in polys:
                for i in range(len(p) - 1):
                    ax, az = p[i]
                    bx, bz = p[i + 1]
                    dx, dz = bx - ax, bz - az
                    L2 = dx * dx + dz * dz
                    u = clamp(((x - ax) * dx + (z - az) * dz) / L2) if L2 > 0 else 0.0
                    if math.hypot(x - (ax + u * dx), z - (az + u * dz)) < 4.5:
                        return True
            return False

        trees = []
        tries = 0
        while len(trees) < 70 and tries < 4000:
            tries += 1
            x, z = rng.uniform(-120, 120), rng.uniform(-95, 115)
            if abs(x) < 46 and -16 < z < 15:
                continue
            if abs(x) < 26 and 13 <= z < 42:
                continue
            if abs(x) < 8 and 9 < z < 62:
                continue
            if 46 <= z <= 64:
                continue
            if abs(x) < 44 and -76 < z < -18:
                continue
            if 42 < x < 92 and -4 < z < 48:
                continue
            if near_path(x, z):
                continue
            if any(math.hypot(x - t[0], z - t[1]) < 6.0 for t in trees):
                continue
            trees.append((x, z, rng.uniform(0.85, 1.35), rng.randint(0, 1)))
        # keep the original tree positions; only drop trees standing on the fire-engine access lane
        trees = [tr for tr in trees if not (-70 < tr[0] < -48 and -26 < tr[1] < 64)]
        return trees

    # ------------------------------------------------------------ fire/smoke
    def smoke_at(self, x, y, z):
        if self.t < T_FIRE:
            return 0.0
        tf = self.t - T_FIRE
        A = min(1.4, tf / 20.0)
        L = 2.5 + 0.9 * tf
        dy = y - FIRE_POS[1]
        if -2.0 <= dy <= 2.0:
            if tf > 3.0 and -30.0 < x < -15.0 and z < -2.0:
                return 1.5
            d = math.hypot(x + 22.5, z)
            s = A * math.exp(-(d / L) ** 2) * (1.0 - 0.3 * abs(dy) / 2.0)
            return min(1.5, s)
        if 2.0 < dy <= 6.0:
            s = 0.55 * A * math.exp(-(abs(x + 22.5) / (0.8 * L)) ** 2) * smoothstep(12.0, 27.0, tf)
            return min(1.5, s)
        return 0.0

    def replan(self):
        g = self.graph
        self.last_replan = self.t
        gs = self.gsmoke
        for gi, (a, b, k) in enumerate(g.geoms):
            pa, pb = g.pos(a), g.pos(b)
            gs[gi] = max(self.smoke_at(*pa), self.smoke_at(*pb),
                         self.smoke_at(0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2])))
        for e in g.edges:
            s = gs[e.g]
            c = e.length * (1.0 + 10.0 * s) + (60.0 if s > 0.8 else 0.0)
            if e.kind == 'stair':
                c *= 1.35
            self.ecost[e.idx] = c
        D = [INF] * len(g.px)
        heap = []
        for x in g.exits:
            D[x] = 0.0
            heap.append((0.0, x))
        heapq.heapify(heap)
        while heap:
            d, u = heapq.heappop(heap)
            if d > D[u]:
                continue
            for e in g.radj[u]:
                nd = d + self.ecost[e.idx]
                if nd < D[e.a]:
                    D[e.a] = nd
                    heapq.heappush(heap, (nd, e.a))
        self.D = D
        for h in self.humans:
            if h.mode == 'nav':
                h.consider_flip(self)

    def choose_edge(self, u):
        best, bc = None, INF
        D, ec = self.D, self.ecost
        for e in self.graph.adj[u]:
            d = D[e.b]
            if d >= INF:
                continue
            c = ec[e.idx] + d
            if c < bc:
                bc, best = c, e
        return best

    def choose_edge0(self, u):
        best, bc = None, INF
        for e in self.graph.adj[u]:
            d = self.D0[e.b]
            if d >= INF:
                continue
            c = self.ec0[e.idx] + d
            if c < bc:
                bc, best = c, e
        return best

    def flow_heading(self, node, default):
        e = self.choose_edge(node)
        if e is None:
            return default
        g = self.graph
        return math.atan2(g.px[e.b] - g.px[node], g.pz[e.b] - g.pz[node])

    def edge_flow_dir(self, e):
        """True if people flow a->b along this directed edge (downhill in D)."""
        return self.D[e.b] < self.D[e.a] - 0.4

    # -------------------------------------------------------------- events
    def _trigger_alarm(self):
        self.detected = True
        self.alarm_t = self.t
        rng = self.rng
        for h in self.humans:
            if h.react_at is not None or h.mode not in ('seated', 'tpause', 'tmove', 'ppause', 'pmove'):
                continue
            if h.role == 'teacher':
                h.react_at = self.t + rng.uniform(0.8, 1.8)
            elif h.mode in ('ppause', 'pmove'):
                h.react_at = self.t + rng.uniform(0.6, 1.8)
            else:
                d = math.hypot(h.bx - self.fire_xz[0], h.bz - self.fire_xz[1]) if h.floor == FIRE_FLOOR else 99.0
                base = 0.5 if d < 8.0 else 1.0
                h.react_at = self.t + base + rng.uniform(0.0, 4.0)

    def _alert_lab(self):
        self.lab_alerted = True
        lab = [r for r in self.lay.rooms if r.is_lab][0]
        for h in lab.students + [lab.teacher]:
            h.react_at = T_FIRE + 2.3 + self.rng.uniform(0.0, 1.8)

    def assign_slot(self, h):
        f = h.home_floor
        x0, x1 = ASM_BLOCKS[f]
        rng = self.rng
        if h.role == 'student':
            i = self.asm_count[f]
            self.asm_count[f] += 1
            row, col = i // 9, ASM_COLS[i % 9]
            h.slot = (x0 + 0.5 + col * 1.2 + rng.uniform(-0.12, 0.12), ASM_ZBACK - row * ASM_ROWSTEP + rng.uniform(-0.1, 0.1))
            h.face_dir = math.pi + rng.uniform(-0.45, 0.45)
        else:
            i = self.asm_tcount[f]
            self.asm_tcount[f] += 1
            h.slot = (x0 + 0.7 + i * 1.4, TEACHER_Z)
            h.face_dir = 0.0

    def on_exit(self, h):
        h.inside = False
        h.exit_t = self.t
        if self.first_exit_t is None and h.role == 'student':
            self.first_exit_t = self.t
        h.mode = 'outside'
        self.assign_slot(h)
        path = self.out_paths[h.cur]
        h.route = [(x, 0.0, z, 'walk') for (x, z) in path[1:]] + [(h.slot[0], 0.0, h.slot[1], 'walk')]
        h.cur_edge = None

    def queue_factor(self, h):
        dirx, dirz = math.sin(h.heading), math.cos(h.heading)
        cx, cz = int(h.x // 1.5), int(h.z // 1.5)
        f = 1.0
        grid = self.grid
        for ix in (cx - 1, cx, cx + 1):
            for iz in (cz - 1, cz, cz + 1):
                for o in grid.get((ix, iz), ()):
                    if o is h or abs(o.y - h.y) > 1.2:
                        continue
                    dx, dz = o.x - h.x, o.z - h.z
                    d = math.hypot(dx, dz)
                    if d < 1e-4 or d > 1.0:
                        continue
                    if (dx * dirx + dz * dirz) / d < 0.35:
                        continue
                    if abs(-dx * dirz + dz * dirx) > 0.42:
                        continue                      # beside me, not in my way
                    if o.speed > 0.3 and (math.sin(o.heading) * dirx + math.cos(o.heading) * dirz) < 0.2:
                        continue
                    f = min(f, clamp((d - 0.45) / 0.5, 0.0, 1.0))
        return f

    # --------------------------------------------------------------- update
    def update(self, dt):
        self.t += dt
        t = self.t
        self.brigade.update(dt, t)
        if t >= T_FIRE:
            tf = t - T_FIRE
            self.fire_i = (1.0 - math.exp(-tf / 16.0)) * (1.0 - self.brigade.control)   # firefighters put it out
            if not self.lab_alerted:
                self._alert_lab()
            if not self.detected and self.fire_i > 0.30:
                self._trigger_alarm()
            if t - self.last_replan >= 0.4:
                self.replan()
        grid = {}
        for h in self.humans:
            if h.mode in MOVING_MODES:
                grid.setdefault((int(h.x // 1.5), int(h.z // 1.5)), []).append(h)
        self.grid = grid
        for h in self.humans:
            h.update(dt, self)
        if self.complete_t is None and self.detected:
            if all(s.mode == 'assembled' for s in self.students):
                self.complete_t = t

    def counts(self):
        total = len(self.students)
        evac = 0
        asm = 0
        for s in self.students:
            if not s.inside:
                evac += 1
                if s.mode == 'assembled':
                    asm += 1
        return total, evac, total - evac, asm

    def teacher_counts(self):
        tot = len(self.teachers)
        return tot, sum(1 for h in self.teachers if h.mode == 'assembled')

    def danger_geoms(self, thr=0.5):
        return [gi for gi, s in enumerate(self.gsmoke) if s > thr]


# ----------------------------------------------------------------------------
#  HEADLESS SELF-TEST  (python saferoute3d.py --selftest)
# ----------------------------------------------------------------------------
def run_selftest(verbose=True):
    sim = Simulation()
    g = sim.graph
    ok = True

    def check(cond, msg):
        nonlocal ok
        if not cond:
            ok = False
        print(("  PASS  " if cond else "  FAIL  ") + msg)

    print("SafeRoute 3D self-test")
    unreachable = [n for n in range(len(g.px)) if sim.D[n] >= INF and g.kind[n] != 'exit']
    check(not unreachable, "every navigation node can reach a building exit (%d nodes)" % len(g.px))
    check(len(sim.students) > 80, "students: %d, teachers: %d" % (len(sim.students), len(sim.teachers)))
    dt = 1.0 / FPS
    prev = {h.id: (h.x, h.y, h.z) for h in sim.humans}
    bad_wall = bad_desk = teleports = 0
    min_pair = 9.0
    marks = {}
    max_speed_seen = 0.0
    n_frames = int(T_END / dt)
    for fi in range(n_frames):
        sim.update(dt)
        tot, ev, ins, asm = sim.counts()
        if ev + ins != tot:
            check(False, "headcount invariant broken")
        for h in sim.humans:
            px, py, pz = prev[h.id]
            d = math.sqrt((h.x - px) ** 2 + (h.y - py) ** 2 + (h.z - pz) ** 2)
            if d > 0.2:
                teleports += 1
            prev[h.id] = (h.x, h.y, h.z)
            if not sim.lay.walkable(h.x, h.z, h.y):
                bad_wall += 1
                if bad_wall < 4:
                    print("   wall hit: human %d mode=%s at (%.2f,%.2f,%.2f)" % (h.id, h.mode, h.x, h.y, h.z))
            if h.inside and h.mode not in ('seated', 'tpause', 'alert', 'notice'):
                f = int(round(h.y / FLOOR_H))
                for (x0, z0, x1, z1, ff) in sim.lay.furniture:
                    if ff == f and x0 - 0.05 < h.x < x1 + 0.05 and z0 - 0.05 < h.z < z1 + 0.05:
                        bad_desk += 1
        if fi % 15 == 0 and sim.detected:
            moving = [h for h in sim.humans if h.mode in MOVING_MODES and h.inside]
            for i in range(len(moving)):
                for j in range(i + 1, len(moving)):
                    a, b = moving[i], moving[j]
                    if abs(a.y - b.y) < 1.0:
                        min_pair = min(min_pair, math.hypot(a.x - b.x, a.z - b.z))
        t = sim.t
        for pct in (1, 25, 50, 75, 100):
            if pct not in marks and tot and ev * 100.0 >= pct * tot:
                marks[pct] = t
    check(teleports == 0, "no teleporting (frame jumps > 0.2 m): %d" % teleports)
    check(bad_wall == 0, "nobody inside a wall or outside walkable space: %d violations" % bad_wall)
    check(bad_desk == 0, "nobody walked through desks/benches: %d violations" % bad_desk)
    tot, ev, ins, asm = sim.counts()
    check(asm == tot and ins == 0, "all %d students evacuated and at the assembly point" % tot)
    tt, ta = sim.teacher_counts()
    check(ta == tt, "all %d teachers at the assembly point" % tt)
    print("  info  alarm at t=%.1fs | first student outside t=%.1fs | complete t=%s" %
          (sim.alarm_t or -1, sim.first_exit_t or -1, ("%.1fs" % sim.complete_t) if sim.complete_t else "never"))
    print("  info  evacuated milestones (s): " + ", ".join("%d%%=%.1f" % (k, v) for k, v in sorted(marks.items())))
    print("  info  students whose route differs from the smoke-free route: %d | turn-arounds: %d | closest approach of moving people: %.2f m" % (sim.rerouted_people, sim.reroutes, min_pair))
    ends_ok = sim.complete_t is not None and sim.complete_t < SCENES[-1][0] - 4.0
    check(ends_ok, "evacuation completes before the final aerial scene starts (t=%.0fs)" % SCENES[-1][0])
    b = sim.brigade
    print("  info  lecturer calls t=%.1fs | engine leaves t=%.1fs | engine parks t=%.1fs | first water t=%.1fs | fire out t=%.1fs" %
          (T_CALL, T_DISPATCH, b.t_park, b.t_spray, b.t_out))
    check(T_FIRE < T_CALL < T_DISPATCH < b.t_park < b.t_spray < b.t_out < T_END - 15.0,
          "fire-brigade timeline is in order and finishes before the movie ends")
    check(b.phase == 'controlled' and sim.fire_i == 0.0, "fire engine crew puts the lab fire out")
    inside = [p for p in b.path if abs(p[0]) < BLD_X + 1.0 and abs(p[1]) < BLD_Z + 1.0]
    check(not inside, "fire engine route never crosses the building footprint")
    check(abs(b.x - ENGINE_PARK[0]) < 0.05 and abs(b.z - ENGINE_PARK[1]) < 0.05, "fire engine ends exactly in its parking spot")
    print("RESULT: " + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return ok


# ============================================================================
#                              RENDERING  SECTION
# ============================================================================
CUBE_LIST = 0
QUADRIC = None


def gl_helpers_init():
    """Compile the unit cube used for every person / dynamic box."""
    global CUBE_LIST, QUADRIC
    QUADRIC = gluNewQuadric()
    gluQuadricNormals(QUADRIC, GLU_SMOOTH)
    CUBE_LIST = glGenLists(1)
    glNewList(CUBE_LIST, GL_COMPILE)
    glBegin(GL_QUADS)
    for n, vs in (((1, 0, 0), ((.5, -.5, -.5), (.5, .5, -.5), (.5, .5, .5), (.5, -.5, .5))),
                  ((-1, 0, 0), ((-.5, -.5, .5), (-.5, .5, .5), (-.5, .5, -.5), (-.5, -.5, -.5))),
                  ((0, 1, 0), ((-.5, .5, -.5), (-.5, .5, .5), (.5, .5, .5), (.5, .5, -.5))),
                  ((0, -1, 0), ((-.5, -.5, .5), (-.5, -.5, -.5), (.5, -.5, -.5), (.5, -.5, .5))),
                  ((0, 0, 1), ((-.5, -.5, .5), (.5, -.5, .5), (.5, .5, .5), (-.5, .5, .5))),
                  ((0, 0, -1), ((.5, -.5, -.5), (-.5, -.5, -.5), (-.5, .5, -.5), (.5, .5, -.5)))):
        glNormal3f(*n)
        for v in vs:
            glVertex3f(*v)
    glEnd()
    glEndList()


def cbox(cx, cy, cz, sx, sy, sz):
    """Dynamic box (centre + size) from the shared cube list."""
    glPushMatrix()
    glTranslatef(cx, cy, cz)
    glScalef(sx, sy, sz)
    glCallList(CUBE_LIST)
    glPopMatrix()


def _q(n, v0, v1, v2, v3, uw, vh):
    glNormal3f(*n)
    glTexCoord2f(0, 0); glVertex3f(*v0)
    glTexCoord2f(uw, 0); glVertex3f(*v1)
    glTexCoord2f(uw, vh); glVertex3f(*v2)
    glTexCoord2f(0, vh); glVertex3f(*v3)


def sbox(x0, y0, z0, x1, y1, z1, su=2.0, sv=None):
    """Static textured box (use inside display lists)."""
    sv = su if sv is None else sv
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    glBegin(GL_QUADS)
    _q((1, 0, 0), (x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0), dz / su, dy / sv)
    _q((-1, 0, 0), (x0, y0, z1), (x0, y0, z0), (x0, y1, z0), (x0, y1, z1), dz / su, dy / sv)
    _q((0, 1, 0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0), dz / su, dx / su)
    _q((0, -1, 0), (x0, y0, z1), (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), dx / su, dz / su)
    _q((0, 0, 1), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), dx / su, dy / sv)
    _q((0, 0, -1), (x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0), dx / su, dy / sv)
    glEnd()


def flat(x0, z0, x1, z1, y, su=4.0):
    glBegin(GL_QUADS)
    glNormal3f(0, 1, 0)
    glTexCoord2f(x0 / su, z0 / su); glVertex3f(x0, y, z0)
    glTexCoord2f(x0 / su, z1 / su); glVertex3f(x0, y, z1)
    glTexCoord2f(x1 / su, z1 / su); glVertex3f(x1, y, z1)
    glTexCoord2f(x1 / su, z0 / su); glVertex3f(x1, y, z0)
    glEnd()


def col(r, g, b, a=1.0):
    glColor4f(r, g, b, a)


def new_list(fn):
    lid = glGenLists(1)
    glNewList(lid, GL_COMPILE)
    fn()
    glEndList()
    return lid


# ----------------------------------------------------------------------------
#  TEXTURES (all procedural: NumPy + Pillow)
# ----------------------------------------------------------------------------
def _noise(n, seed, octs=((4, .5), (16, .3), (64, .2))):
    rng = np.random.default_rng(seed)
    acc = np.zeros((n, n), np.float32)
    tw = 0.0
    for k, w in octs:
        a = (rng.random((k, k)) * 255).astype(np.uint8)
        im = Image.fromarray(a).resize((n, n), Image.BICUBIC)
        acc += np.asarray(im, np.float32) / 255.0 * w
        tw += w
    return acc / tw


def _rgb(arr):
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), 'RGB')


def _tinted(n, seed, base, amp):
    nz = _noise(n, seed)[..., None]
    return np.array(base, np.float32)[None, None, :] + (nz - 0.5) * np.array(amp, np.float32)[None, None, :]


def make_grass():
    return _rgb(_tinted(256, 1, (66, 118, 50), (70, 80, 40)))


def make_asphalt():
    return _rgb(_tinted(256, 2, (58, 59, 64), (26, 26, 28)))


def make_pave():
    a = _tinted(256, 3, (176, 172, 164), (24, 24, 24))
    im = _rgb(a)
    d = ImageDraw.Draw(im)
    for i in range(0, 256, 64):
        d.line([(i, 0), (i, 255)], fill=(130, 127, 120), width=2)
        d.line([(0, i), (255, i)], fill=(130, 127, 120), width=2)
    return im


def make_plaster():
    return _rgb(_tinted(128, 4, (228, 224, 214), (14, 14, 14)))


def make_tile():
    im = Image.new('RGB', (128, 128), (205, 200, 190))
    d = ImageDraw.Draw(im)
    for i in range(2):
        for j in range(2):
            c = (206, 201, 190) if (i + j) % 2 == 0 else (184, 180, 172)
            d.rectangle([i * 64, j * 64, i * 64 + 63, j * 64 + 63], fill=c)
    d.line([(0, 0), (0, 127)], fill=(140, 136, 128), width=2)
    d.line([(0, 0), (127, 0)], fill=(140, 136, 128), width=2)
    d.line([(64, 0), (64, 127)], fill=(140, 136, 128), width=2)
    d.line([(0, 64), (127, 64)], fill=(140, 136, 128), width=2)
    return im


def make_wood():
    n = _noise(128, 6, ((2, .6), (24, .4)))
    streak = np.sin(np.arange(128)[None, :] * 0.35 + n * 6.0)[..., None] * 14
    base = np.array((150, 104, 62), np.float32)[None, None, :]
    return _rgb(base + streak + (n[..., None] - 0.5) * 30)


def make_roof():
    im = _rgb(_tinted(128, 7, (92, 94, 104), (16, 16, 16)))
    d = ImageDraw.Draw(im)
    for i in range(0, 128, 32):
        d.line([(0, i), (127, i)], fill=(70, 72, 80), width=2)
    return im


def make_facade():
    im = Image.new('RGB', (256, 256), (226, 216, 196))
    d = ImageDraw.Draw(im)
    for k in range(2):
        x0 = 24 + k * 118
        d.rectangle([x0 - 4, 56, x0 + 84, 196], fill=(110, 112, 118))
        d.rectangle([x0, 60, x0 + 80, 192], fill=(120, 164, 200))
        d.rectangle([x0, 60, x0 + 80, 100], fill=(150, 190, 222))
        d.line([(x0 + 40, 60), (x0 + 40, 192)], fill=(110, 112, 118), width=3)
        d.line([(x0, 126), (x0 + 80, 126)], fill=(110, 112, 118), width=3)
    d.rectangle([0, 238, 255, 255], fill=(196, 186, 168))
    return im


def make_board():
    im = Image.new('RGB', (256, 64), (240, 242, 244))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 255, 63], outline=(120, 120, 126), width=4)
    for k, y in enumerate((16, 30, 44)):
        d.line([(14, y), (40 + 70 * ((k * 53) % 3 + 1), y + (k % 2) * 3)], fill=(40, 70, 160), width=2)
    return im


def make_sprite(kind, n=128):
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    cx = cy = (n - 1) / 2.0
    dx, dy = (xx - cx) / cx, (yy - cy) / cy
    r = np.sqrt(dx * dx + dy * dy)
    if kind == 'glow':
        a = np.clip(1.0 - r, 0, 1) ** 2.2
        rgb = np.full((n, n, 3), 255, np.float32)
    elif kind == 'smoke':
        nz = _noise(n, 9)
        a = np.clip(1.0 - r, 0, 1) ** 1.2 * (0.55 + 0.6 * nz)
        rgb = np.full((n, n, 3), 255, np.float32)
    else:   # flame: tall teardrop
        w = np.clip(1.0 - np.abs(dx) / (0.55 * (1.0 - 0.8 * np.clip((yy / n), 0, 1)) + 0.12), 0, 1)
        h = np.clip(1.0 - np.abs(dy + 0.1) * 0.95, 0, 1)
        a = (w * h) ** 1.1
        rgb = np.full((n, n, 3), 255, np.float32)
    out = np.dstack([rgb, np.clip(a, 0, 1) * 255])
    return Image.fromarray(out.astype(np.uint8), 'RGBA')


FONT_CACHE = {}


def load_font(size, bold=True):
    key = (size, bold)
    if key in FONT_CACHE:
        return FONT_CACHE[key]
    names = (["arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"] if bold else
             ["arial.ttf", "segoeui.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"])
    f = None
    for nme in names:
        try:
            f = ImageFont.truetype(nme, size)
            break
        except Exception:
            continue
    if f is None:
        try:
            f = ImageFont.load_default(size)
        except Exception:
            f = ImageFont.load_default()
    FONT_CACHE[key] = f
    return f


def upload_texture(img, mip=True, clamp=False):
    img = img.convert('RGBA')
    w, h = img.size
    data = img.tobytes()
    tid = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tid)
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    wrap = GL_CLAMP_TO_EDGE if clamp else GL_REPEAT
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrap)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrap)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    if mip:
        gluBuild2DMipmaps(GL_TEXTURE_2D, GL_RGBA, w, h, GL_RGBA, GL_UNSIGNED_BYTE, data)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    else:
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, data)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    return tid


class TextCache:
    """Text -> texture, cached.  Used by the 3D signs and the 2D HUD."""

    def __init__(self):
        self.cache = {}

    def get(self, text, size, color=(255, 255, 255), bold=True, bg=None, pad=6, outline=True):
        key = (text, size, color, bold, bg, pad, outline)
        hit = self.cache.get(key)
        if hit:
            return hit
        if len(self.cache) > 600:
            for k in list(self.cache)[:200]:
                glDeleteTextures([self.cache.pop(k)[0]])
        font = load_font(size, bold)
        try:
            bb = ImageDraw.Draw(Image.new('RGB', (4, 4))).textbbox((0, 0), text, font=font)
        except Exception:
            text = text.encode('ascii', 'replace').decode()
            bb = ImageDraw.Draw(Image.new('RGB', (4, 4))).textbbox((0, 0), text, font=font)
        w, h = bb[2] - bb[0] + pad * 2 + 4, bb[3] - bb[1] + pad * 2 + 4
        im = Image.new('RGBA', (w, h), bg if bg else (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        tx, ty = pad + 2 - bb[0], pad + 2 - bb[1]
        if outline and not bg:
            for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                d.text((tx + ox, ty + oy), text, font=font, fill=(0, 0, 0, 200))
        d.text((tx, ty), text, font=font, fill=tuple(color) + (255,))
        tid = upload_texture(im, mip=False, clamp=True)
        self.cache[key] = (tid, w, h)
        return self.cache[key]


def make_sign_image(text, w, h, bg, fg, border=None, size=None):
    im = Image.new('RGB', (w, h), bg)
    d = ImageDraw.Draw(im)
    if border:
        d.rectangle([3, 3, w - 4, h - 4], outline=border, width=max(3, h // 16))
    f = load_font(size or int(h * 0.55))
    bb = d.textbbox((0, 0), text, font=f)
    d.text(((w - (bb[2] - bb[0])) / 2 - bb[0], (h - (bb[3] - bb[1])) / 2 - bb[1]), text, font=f, fill=fg)
    return im


def make_warning_image():
    im = Image.new('RGBA', (128, 128), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.polygon([(64, 6), (122, 116), (6, 116)], fill=(230, 20, 20, 255), outline=(255, 255, 255, 255))
    d.polygon([(64, 24), (106, 106), (22, 106)], fill=(255, 255, 255, 255))
    f = load_font(76)
    bb = d.textbbox((0, 0), "!", font=f)
    d.text((64 - (bb[2] - bb[0]) / 2 - bb[0], 66 - (bb[3] - bb[1]) / 2 - bb[1]), "!", font=f, fill=(220, 20, 20, 255))
    return im


class Textures:
    def __init__(self):
        self.t = {}
        self.t['grass'] = upload_texture(make_grass())
        self.t['asphalt'] = upload_texture(make_asphalt())
        self.t['pave'] = upload_texture(make_pave())
        self.t['plaster'] = upload_texture(make_plaster())
        self.t['tile'] = upload_texture(make_tile())
        self.t['wood'] = upload_texture(make_wood())
        self.t['roof'] = upload_texture(make_roof())
        self.t['facade'] = upload_texture(make_facade())
        self.t['board'] = upload_texture(make_board())
        self.t['glow'] = upload_texture(make_sprite('glow'), mip=False, clamp=True)
        self.t['smoke'] = upload_texture(make_sprite('smoke'), mip=False, clamp=True)
        self.t['flame'] = upload_texture(make_sprite('flame'), mip=False, clamp=True)
        self.t['warn'] = upload_texture(make_warning_image(), mip=False, clamp=True)
        self.t['exit'] = upload_texture(make_sign_image("EXIT  >>", 256, 96, (14, 130, 60), (255, 255, 255), (255, 255, 255)), clamp=True)
        self.t['exit_out'] = upload_texture(make_sign_image("EMERGENCY EXIT", 384, 96, (14, 130, 60), (255, 255, 255), (255, 255, 255), 44), clamp=True)
        self.t['college'] = upload_texture(make_sign_image("SMART CAMPUS COLLEGE", 1536, 192, (16, 36, 92), (255, 255, 255), (240, 190, 40), 112), clamp=True)
        self.t['assembly'] = upload_texture(make_sign_image("OUTDOOR ASSEMBLY POINT", 1024, 160, (14, 130, 60), (255, 255, 255), (255, 255, 255), 84), clamp=True)
        self.t['danger'] = upload_texture(make_sign_image("DANGER - FIRE", 384, 96, (200, 20, 20), (255, 255, 255), (255, 255, 255), 52), clamp=True)
        self.t['station'] = upload_texture(make_sign_image("FIRE STATION", 1536, 160, (150, 15, 15), (255, 255, 255), (255, 255, 255), 100), clamp=True)
        self.t['fire_eng'] = upload_texture(make_sign_image("FIRE & RESCUE  101 / 112", 1024, 160, (150, 15, 15), (255, 255, 255), (255, 255, 255), 80), clamp=True)
        for f, nm in enumerate(("GROUND FLOOR GROUP", "FIRST FLOOR GROUP", "SECOND FLOOR GROUP")):
            self.t['grp%d' % f] = upload_texture(make_sign_image(nm, 512, 80, (20, 40, 90), (255, 255, 255), (255, 255, 255), 40), clamp=True)
        self.text = TextCache()

    def bind(self, name):
        glBindTexture(GL_TEXTURE_2D, self.t[name])


# ----------------------------------------------------------------------------
#  STATIC SCENE: campus + building display lists
# ----------------------------------------------------------------------------
class StaticScene:
    def __init__(self, sim, tex):
        self.sim, self.tex = sim, tex
        self.lay = sim.lay
        self.sign_ids = {}
        self.L = {}
        T = tex
        # texture uploads must never happen inside glNewList, so make them first
        for r in self.lay.rooms:
            self.sign_ids[r.id] = T.text.get(r.name, 30, (255, 255, 255), True, (25, 45, 95, 255), 8, False)
        self.L['campus'] = new_list(self._campus)
        self.L['slabs'] = new_list(self._slabs)
        self.L['stairs'] = new_list(self._stairs)
        self.L['int'] = new_list(self._walls_int)
        self.L['ext'] = new_list(self._walls_ext)
        self.L['roof'] = new_list(self._roof)
        self.L['rooftop'] = new_list(self._rooftop)
        self.L['furn'] = new_list(self._furniture)
        self.L['lamps'] = new_list(self._lamps)
        self.L['signs'] = new_list(self._room_signs)
        self.L['trees'] = [new_list(lambda: self._tree(0)), new_list(lambda: self._tree(1))]
        self.L['lamp_post'] = new_list(self._lamp_post)

    # ---- campus ----------------------------------------------------------
    def _campus(self):
        T = self.tex
        glEnable(GL_TEXTURE_2D)
        T.bind('grass'); col(1, 1, 1)
        flat(-400, -400, 400, 400, 0.0, 6.0)
        T.bind('asphalt'); col(1, 1, 1)
        flat(-400, 48, 400, 62, 0.02, 6.0)                       # main road
        flat(-4, 9, 4, 48, 0.02, 6.0)                            # avenue to the main gate
        flat(46, -2, 90, 46, 0.02, 6.0)                          # parking
        flat(-64, -20, -56, 48, 0.025, 6.0)                      # fire-engine access lane (west side)
        flat(-64, -20, -12, -12, 0.025, 6.0)                     # rear service apron behind the lab wing
        T.bind('pave'); col(1, 1, 1)
        flat(-44, 9.2, 44, 13, 0.03, 4.0)                        # front walk
        flat(-44, -10, -36.2, 13, 0.03, 4.0)                     # side walks
        flat(36.2, -10, 44, 13, 0.03, 4.0)
        flat(-24, 13, 24, 40, 0.03, 4.0)                         # assembly plaza
        flat(-46, 9.0, -40, 13.2, 0.04, 4.0)
        glDisable(GL_TEXTURE_2D)
        # group markings on the plaza
        for f, c in ((0, (0.35, 0.55, 0.95)), (1, (0.35, 0.8, 0.45)), (2, (0.95, 0.65, 0.25))):
            x0, x1 = ASM_BLOCKS[f]
            col(*c, 1.0)
            flat(x0 - 0.3, ASM_ZBACK - 7.3, x1 + 0.3, ASM_ZBACK + 1.0, 0.045, 100.0)
            col(1, 1, 1)
            flat(x0 - 0.3, ASM_ZBACK - 7.3, x1 + 0.3, ASM_ZBACK - 7.2, 0.05, 100.0)
            flat(x0 - 0.3, ASM_ZBACK + 0.9, x1 + 0.3, ASM_ZBACK + 1.0, 0.05, 100.0)
        # lane markings
        col(0.95, 0.95, 0.9)
        for x in range(-390, 390, 12):
            flat(x, 54.9, x + 6, 55.1, 0.04, 100.0)
        for i in range(10):
            flat(47 + i * 4.2, 2, 47.2 + i * 4.2, 14, 0.04, 100.0)
            flat(47 + i * 4.2, 24, 47.2 + i * 4.2, 36, 0.04, 100.0)
        # football ground with running track
        col(0.62, 0.38, 0.28); flat(-44, -78, 44, -20, 0.02, 100.0)
        for i in range(10):
            g = 0.30 + 0.05 * (i % 2)
            col(0.2, g + 0.28, 0.2); flat(-34 + i * 6.8, -70, -34 + (i + 1) * 6.8, -28, 0.04, 100.0)
        col(1, 1, 1)
        for (a, b, c, d) in ((-34, -70, 34, -69.8), (-34, -28.2, 34, -28), (-34, -70, -33.8, -28),
                             (33.8, -70, 34, -28), (-0.1, -70, 0.1, -28)):
            flat(a, b, c, d, 0.05, 100.0)
        for gx in (-34, 34):
            col(0.95, 0.95, 0.95)
            for sz in (-53, -45):
                glPushMatrix(); glTranslatef(gx, 0, sz); glScalef(0.2, 2.4, 0.2); glCallList(CUBE_LIST); glPopMatrix()
            glPushMatrix(); glTranslatef(gx, 2.4, -49); glScalef(0.2, 0.2, 8.0); glCallList(CUBE_LIST); glPopMatrix()
        # parking: cars
        carcols = [(0.75, 0.1, 0.1), (0.1, 0.25, 0.7), (0.85, 0.85, 0.88), (0.12, 0.12, 0.14), (0.9, 0.75, 0.1), (0.15, 0.5, 0.3)]
        rnd = random.Random(21)
        for i in range(9):
            for row in (8.5, 30.0):
                if rnd.random() < 0.3:
                    continue
                x = 49 + i * 4.2
                c = rnd.choice(carcols)
                col(*c)
                glPushMatrix(); glTranslatef(x, 0.55, row); glScalef(1.8, 0.7, 4.2); glCallList(CUBE_LIST); glPopMatrix()
                col(c[0] * .8, c[1] * .8, c[2] * .8)
                glPushMatrix(); glTranslatef(x, 1.15, row - 0.2); glScalef(1.6, 0.55, 2.2); glCallList(CUBE_LIST); glPopMatrix()
                col(0.05, 0.05, 0.05)
                for wx in (-0.85, 0.85):
                    for wz in (-1.3, 1.3):
                        glPushMatrix(); glTranslatef(x + wx, 0.3, row + wz); glScalef(0.2, 0.6, 0.6); glCallList(CUBE_LIST); glPopMatrix()
        # perimeter wall and benches
        col(0.7, 0.68, 0.62)
        for (x0, z0, x1, z1) in ((-130, -130, 130, -129), (-130, 129, 130, 130), (-130, -130, -129, 47.5), (-130, 62.5, -129, 130), (129, -130, 130, 130)):
            glPushMatrix(); glTranslatef((x0 + x1) / 2, 0.8, (z0 + z1) / 2)
            glScalef(max(1.0, x1 - x0), 1.6, max(1.0, z1 - z0)); glCallList(CUBE_LIST); glPopMatrix()
        col(0.45, 0.3, 0.15)
        for bx in (-22, -14, 14, 22):
            glPushMatrix(); glTranslatef(bx, 0.45, 41.5); glScalef(2.0, 0.12, 0.5); glCallList(CUBE_LIST); glPopMatrix()
        # assembly sign posts
        T.bind('pave')
        col(0.3, 0.3, 0.3)
        for px in (-9.5, 9.5):
            glPushMatrix(); glTranslatef(px, 1.8, 39.0); glScalef(0.15, 3.6, 0.15); glCallList(CUBE_LIST); glPopMatrix()
        glEnable(GL_TEXTURE_2D)
        T.bind('assembly'); col(1, 1, 1)
        glBegin(GL_QUADS); glNormal3f(0, 0, -1)
        glTexCoord2f(0, 1); glVertex3f(9.5, 2.0, 38.9)
        glTexCoord2f(1, 1); glVertex3f(-9.5, 2.0, 38.9)
        glTexCoord2f(1, 0); glVertex3f(-9.5, 3.9, 38.9)
        glTexCoord2f(0, 0); glVertex3f(9.5, 3.9, 38.9)
        glEnd()
        for f in range(3):
            x0, x1 = ASM_BLOCKS[f]
            T.bind('grp%d' % f)
            xc = 0.5 * (x0 + x1)
            glBegin(GL_QUADS); glNormal3f(0, 0, -1)
            glTexCoord2f(0, 1); glVertex3f(xc + 3.2, 0.6, ASM_ZBACK + 1.5)
            glTexCoord2f(1, 1); glVertex3f(xc - 3.2, 0.6, ASM_ZBACK + 1.5)
            glTexCoord2f(1, 0); glVertex3f(xc - 3.2, 1.6, ASM_ZBACK + 1.5)
            glTexCoord2f(0, 0); glVertex3f(xc + 3.2, 1.6, ASM_ZBACK + 1.5)
            glEnd()
        glDisable(GL_TEXTURE_2D)
        # flag pole
        col(0.8, 0.8, 0.82)
        glPushMatrix(); glTranslatef(-12, 4.5, 15.5); glScalef(0.15, 9.0, 0.15); glCallList(CUBE_LIST); glPopMatrix()
        col(0.95, 0.78, 0.2)                                      # golden finial
        glPushMatrix(); glTranslatef(-12, 9.12, 15.5); gluSphere(QUADRIC, 0.14, 10, 8); glPopMatrix()
        self._fire_station()

    def _fire_station(self):
        """Fire station west of the campus (the fire engine starts from its apron)."""
        T = self.tex
        glEnable(GL_TEXTURE_2D)
        T.bind('pave'); col(0.85, 0.85, 0.85)
        flat(-366, 61.0, -308, 70.0, 0.03, 4.0)                   # apron
        T.bind('plaster'); col(0.93, 0.92, 0.88)
        sbox(-360, 0, 70, -314, 8.5, 92, 4.0)                     # building
        col(0.78, 0.10, 0.08)
        sbox(-360.1, 5.6, 69.9, -313.9, 7.0, 92.1, 4.0)           # red band
        col(0.30, 0.30, 0.34)
        sbox(-360.6, 8.5, 69.4, -313.4, 8.9, 92.6, 4.0)           # roof slab
        col(0.80, 0.80, 0.82)
        sbox(-312, 0, 84, -307.5, 18, 89, 4.0)                    # hose-drying tower
        glDisable(GL_TEXTURE_2D)
        for cx in (-352.0, -337.0, -322.0):                       # three open engine bays
            col(0.07, 0.07, 0.09)
            sbox(cx - 4.6, 0.0, 69.82, cx + 4.6, 4.8, 70.02, 4.0)
            col(0.85, 0.85, 0.88)
            sbox(cx - 5.0, 4.8, 69.8, cx + 5.0, 5.1, 70.05, 4.0)
        glEnable(GL_TEXTURE_2D)
        T.bind('station'); col(1, 1, 1)
        glBegin(GL_QUADS); glNormal3f(0, 0, -1)
        glTexCoord2f(0, 1); glVertex3f(-331.0, 5.75, 69.8)
        glTexCoord2f(1, 1); glVertex3f(-343.0, 5.75, 69.8)
        glTexCoord2f(1, 0); glVertex3f(-343.0, 7.0, 69.8)
        glTexCoord2f(0, 0); glVertex3f(-331.0, 7.0, 69.8)
        glEnd()
        glDisable(GL_TEXTURE_2D)

    def _tree(self, kind):
        col(0.38, 0.25, 0.14)
        glPushMatrix(); glTranslatef(0, 1.2, 0); glScalef(0.4, 2.4, 0.4); glCallList(CUBE_LIST); glPopMatrix()
        if kind == 0:
            for i, (r, h, y) in enumerate(((2.4, 3.2, 1.6), (1.9, 2.8, 3.4), (1.3, 2.4, 5.0))):
                col(0.10, 0.36 + 0.04 * i, 0.16)
                glPushMatrix(); glTranslatef(0, y, 0); glRotatef(-90, 1, 0, 0)
                gluCylinder(QUADRIC, r, 0.0, h, 14, 1)
                glPopMatrix()
        else:
            col(0.18, 0.5, 0.2)
            glPushMatrix(); glTranslatef(0, 3.8, 0); gluSphere(QUADRIC, 2.3, 14, 10); glPopMatrix()
            col(0.22, 0.58, 0.24)
            glPushMatrix(); glTranslatef(1.1, 4.5, 0.6); gluSphere(QUADRIC, 1.5, 12, 8); glPopMatrix()

    def _lamp_post(self):
        col(0.25, 0.25, 0.28)
        glPushMatrix(); glTranslatef(0, 2.5, 0); glScalef(0.15, 5.0, 0.15); glCallList(CUBE_LIST); glPopMatrix()
        glPushMatrix(); glTranslatef(0.4, 5.0, 0); glScalef(1.0, 0.12, 0.25); glCallList(CUBE_LIST); glPopMatrix()

    # ---- building ----------------------------------------------------------
    def _slabs(self):
        T = self.tex
        glEnable(GL_TEXTURE_2D)
        T.bind('tile'); col(1, 1, 1)
        sbox(-36.4, -0.4, -9.4, 36.4, 0.02, 9.4, 3.0)
        for f in (1, 2):
            y = f * FLOOR_H
            sbox(-30.0, y - 0.25, -9.2, 30.0, y, 9.2, 3.0)
            for sx in (-1.0, 1.0):
                xa, xb = sorted((sx * 30.0, sx * 36.2))
                sbox(xa, y - 0.25, -9.2, xb, y, 1.5, 3.0)
                sbox(xa, y - 2.25, 7.5, xb, y - 2.0, 9.2, 3.0)
        glDisable(GL_TEXTURE_2D)

    def _stairs(self):
        T = self.tex
        glEnable(GL_TEXTURE_2D)
        T.bind('pave'); col(0.95, 0.95, 0.95)
        rise = 2.0 / 12.0
        for sx in (-1.0, 1.0):
            for f in (1, 2):
                y = f * FLOOR_H
                for k in range(12):          # flight 1 (down towards +z)
                    top = y - rise * (k + 1)
                    xa, xb = sorted((sx * 30.3, sx * 32.7))
                    sbox(xa, top - 0.45, 1.5 + 0.5 * k, xb, top, 2.0 + 0.5 * k, 2.0)
                for k in range(12):          # flight 2 (down towards -z)
                    top = y - 2.0 - rise * (k + 1)
                    xa, xb = sorted((sx * 33.3, sx * 35.7))
                    sbox(xa, top - 0.45, 7.5 - 0.5 * (k + 1), xb, top, 7.5 - 0.5 * k, 2.0)
                # hand rails
                col(0.3, 0.3, 0.34)
                xr = sx * 33.0
                for (z0, z1, y0, y1) in ((1.5, 7.5, y, y - 2.0), (7.5, 1.5, y - 2.0, y - 4.0)):
                    glBegin(GL_QUADS); glNormal3f(1, 0, 0)
                    glVertex3f(xr, y0 + 0.9, z0); glVertex3f(xr, y1 + 0.9, z1)
                    glVertex3f(xr, y1 + 1.0, z1); glVertex3f(xr, y0 + 1.0, z0)
                    glEnd()
                col(0.95, 0.95, 0.95)
        glDisable(GL_TEXTURE_2D)

    def _walls_int(self):
        T = self.tex
        glEnable(GL_TEXTURE_2D)
        T.bind('plaster')
        for f in range(NFLOORS):
            y = f * FLOOR_H
            for (x0, z0, x1, z1, kind) in self.lay.walls[f]:
                if kind == 'int':
                    sbox(x0, y, z0, x1, y + 3.75, z1, 3.0)
            for (x0, z0, x1, z1) in self.lay.lintels[f]:
                cx, cz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
                if abs(cz) < 8.5 and abs(cx) < 35.5:          # interior door openings only
                    sbox(x0, y + 2.3, z0, x1, y + 3.75, z1, 3.0)
        glDisable(GL_TEXTURE_2D)

    def _walls_ext(self):
        T = self.tex
        glEnable(GL_TEXTURE_2D)
        T.bind('facade')
        for f in range(NFLOORS):
            y = f * FLOOR_H
            for (x0, z0, x1, z1, kind) in self.lay.walls[f]:
                if kind == 'ext':
                    L = max(x1 - x0, z1 - z0)
                    sbox(x0, y, z0, x1, y + FLOOR_H - 0.05, z1, 6.0, FLOOR_H)
            if f == 0:
                for (x0, z0, x1, z1) in self.lay.lintels[0]:
                    cx, cz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
                    if abs(cz) > 8.5 or abs(cx) > 35.5:
                        sbox(x0, y + 2.4, z0, x1, y + FLOOR_H - 0.05, z1, 6.0, FLOOR_H)
        glDisable(GL_TEXTURE_2D)

    def _roof(self):
        T = self.tex
        glEnable(GL_TEXTURE_2D)
        T.bind('roof')
        sbox(-36.5, 11.95, -9.5, 36.5, 12.3, 9.5, 3.0)
        for (x0, z0, x1, z1) in ((-36.5, -9.5, 36.5, -9.2), (-36.5, 9.2, 36.5, 9.5), (-36.5, -9.5, -36.2, 9.5), (36.2, -9.5, 36.5, 9.5)):
            sbox(x0, 12.3, z0, x1, 13.0, z1, 3.0)
        glDisable(GL_TEXTURE_2D)

    def _rooftop(self):
        T = self.tex
        col(0.35, 0.35, 0.4)
        for px in (-14.0, 14.0):
            glPushMatrix(); glTranslatef(px, 14.3, 8.5); glScalef(0.25, 2.6, 0.25); glCallList(CUBE_LIST); glPopMatrix()
        glEnable(GL_TEXTURE_2D)
        T.bind('college'); col(1, 1, 1)
        glBegin(GL_QUADS); glNormal3f(0, 0, 1)
        glTexCoord2f(0, 1); glVertex3f(-16.0, 13.0, 8.7)
        glTexCoord2f(1, 1); glVertex3f(16.0, 13.0, 8.7)
        glTexCoord2f(1, 0); glVertex3f(16.0, 17.0, 8.7)
        glTexCoord2f(0, 0); glVertex3f(-16.0, 17.0, 8.7)
        glEnd()
        glDisable(GL_TEXTURE_2D)
        col(0.12, 0.2, 0.45)
        glPushMatrix(); glTranslatef(0, 15.0, 8.55); glScalef(32.4, 4.2, 0.2); glCallList(CUBE_LIST); glPopMatrix()

    def _furniture(self):
        T = self.tex
        glEnable(GL_TEXTURE_2D)
        T.bind('wood'); col(1, 1, 1)
        for r in self.lay.rooms:
            y, s = r.y, r.sgn
            for (sx, sz) in r.seats:
                zc = sz + s * 0.8
                sbox(sx - 0.6, y + 0.72, zc - 0.275, sx + 0.6, y + 0.77, zc + 0.275, 1.0)
                sbox(sx - 0.58, y, zc - 0.25, sx - 0.54, y + 0.72, zc + 0.25, 1.0)
                sbox(sx + 0.54, y, zc - 0.25, sx + 0.58, y + 0.72, zc + 0.25, 1.0)
                sbox(sx - 0.25, y + 0.44, sz - s * 0.30, sx + 0.25, y + 0.48, sz + s * 0.20, 1.0)
                sbox(sx - 0.25, y + 0.48, sz - s * 0.31, sx + 0.25, y + 0.9, sz - s * 0.27, 1.0)
            tz = r.board_z - s * 1.0
            sbox(r.xc - 0.9, y, tz - 0.35, r.xc + 0.9, y + 0.8, tz + 0.35, 1.0)
            if r.is_lab:
                T.bind('pave'); col(0.4, 0.4, 0.42)
                sbox(-29.6, y, -8.5, -25.6, y + 0.9, -7.0, 1.0)
                T.bind('wood'); col(1, 1, 1)
            # door leaf (open)
            sbox(r.xc - 1.0, y, r.sgn * 2.0, r.xc - 0.95, y + 2.1, r.sgn * 2.0 + s * 0.95, 1.0)
        T.bind('board'); col(1, 1, 1)
        for r in self.lay.rooms:
            y, s = r.y, r.sgn
            zb = s * 8.83
            glBegin(GL_QUADS); glNormal3f(0, 0, -s)
            glTexCoord2f(0, 0); glVertex3f(r.xc - 3.0, y + 1.0, zb)
            glTexCoord2f(1, 0); glVertex3f(r.xc + 3.0, y + 1.0, zb)
            glTexCoord2f(1, 1); glVertex3f(r.xc + 3.0, y + 2.3, zb)
            glTexCoord2f(0, 1); glVertex3f(r.xc - 3.0, y + 2.3, zb)
            glEnd()
        glDisable(GL_TEXTURE_2D)

    def _lamps(self):
        col(1.0, 0.97, 0.88)
        for f in range(NFLOORS):
            y = f * FLOOR_H + 3.68
            for r in self.lay.rooms_on(f):
                zm = 0.5 * (r.z0 + r.z1)
                for dx in (-3.5, 3.5):
                    sbox(r.xc + dx - 0.7, y, zm - 0.12, r.xc + dx + 0.7, y + 0.06, zm + 0.12, 4.0)
            for x in (-24.0, -12.0, 0.0, 12.0, 24.0):
                sbox(x - 0.7, y, -0.12, x + 0.7, y + 0.06, 0.12, 4.0)

    def _room_signs(self):
        T = self.tex
        glEnable(GL_TEXTURE_2D)
        col(1, 1, 1)
        for r in self.lay.rooms:
            tid, w, h = self.sign_ids[r.id]
            y0 = r.y + 2.35
            zc = r.sgn * 1.84
            wd = min(2.6, 0.012 * w)
            glBindTexture(GL_TEXTURE_2D, tid)
            xs = 1.0 if r.sgn > 0 else -1.0                     # text must read left-to-right from the corridor
            glBegin(GL_QUADS); glNormal3f(0, 0, -r.sgn)
            glTexCoord2f(0, 1); glVertex3f(r.xc + xs * wd / 2, y0, zc)
            glTexCoord2f(1, 1); glVertex3f(r.xc - xs * wd / 2, y0, zc)
            glTexCoord2f(1, 0); glVertex3f(r.xc - xs * wd / 2, y0 + 0.4, zc)
            glTexCoord2f(0, 0); glVertex3f(r.xc + xs * wd / 2, y0 + 0.4, zc)
            glEnd()
        glDisable(GL_TEXTURE_2D)


# ----------------------------------------------------------------------------
#  FIRE + SMOKE PARTICLES  (pooled NumPy arrays, vertex-array rendering)
# ----------------------------------------------------------------------------
class Particles:
    NF = 170
    NS = 560
    NW = 700
    OFF = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32)
    UV = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)

    def __init__(self):
        self.rng = np.random.default_rng(4)
        NF, NS = self.NF, self.NS
        self.fpos = np.zeros((NF, 3), np.float32)
        self.fvel = np.zeros((NF, 3), np.float32)
        self.fage = np.ones(NF, np.float32)
        self.flife = np.full(NF, 0.5, np.float32)
        self.fsize = np.ones(NF, np.float32)
        self.spos = np.zeros((NS, 3), np.float32)
        self.svel = np.zeros((NS, 3), np.float32)
        self.sage = np.ones(NS, np.float32)
        self.slife = np.full(NS, 0.5, np.float32)
        self.ssize = np.ones(NS, np.float32)
        self.skind = np.zeros(NS, np.int8)
        self.wpos = np.zeros((self.NW, 3), np.float32)       # water droplets (kind 0) and steam (kind 1)
        self.wvel = np.zeros((self.NW, 3), np.float32)
        self.wage = np.ones(self.NW, np.float32)
        self.wlife = np.full(self.NW, 0.5, np.float32)
        self.wsize = np.ones(self.NW, np.float32)
        self.wkind = np.zeros(self.NW, np.int8)
        self.wacc = [0.0, 0.0, 0.0]
        self.facc = 0.0
        self.sacc = [0.0, 0.0, 0.0]
        self.door_x = -22.5
        self.last = None

    def reset(self):
        self.fage[:] = 1.0
        self.flife[:] = 0.5
        self.sage[:] = 1.0
        self.slife[:] = 0.5
        self.wage[:] = 1.0
        self.wlife[:] = 0.5

    def update_water(self, dt, sim):
        """Water jets of the fire engine (ballistic droplets) and the steam where they hit the fire."""
        b = sim.brigade
        R = self.rng.random
        jets = b.jets_now(sim.t)
        if jets and dt > 0:
            rate = 170.0 * (1.0 - 0.45 * b.control)
            for k, (src, dst) in enumerate(jets):
                self.wacc[k] += rate * dt
                n = int(self.wacc[k])
                self.wacc[k] -= n
                if not n:
                    continue
                dead = np.flatnonzero(self.wage >= self.wlife)[:n]
                m = len(dead)
                if not m:
                    continue
                v0, T = ballistic_v0(src, dst)
                self.wpos[dead] = np.array(src, np.float32) + (R((m, 3)) - 0.5) * 0.06
                self.wvel[dead, 0] = v0[0] + (R(m) - 0.5) * 0.7
                self.wvel[dead, 1] = v0[1] + (R(m) - 0.5) * 0.6
                self.wvel[dead, 2] = v0[2] + (R(m) - 0.5) * 0.7
                self.wage[dead] = 0.0
                self.wlife[dead] = T * (0.96 + 0.08 * R(m))
                self.wsize[dead] = 0.10 + 0.07 * R(m)
                self.wkind[dead] = 0
            self.wacc[2] += 26.0 * (1.0 - 0.6 * b.control) * dt
            n = int(self.wacc[2])
            self.wacc[2] -= n
            if n:
                dead = np.flatnonzero(self.wage >= self.wlife)[:n]
                m = len(dead)
                if m:
                    fx, fy, fz = FIRE_POS
                    self.wpos[dead, 0] = fx + (R(m) - 0.5) * 1.6
                    self.wpos[dead, 1] = fy + 1.0 + R(m) * 0.8
                    self.wpos[dead, 2] = fz + (R(m) - 0.5) * 1.0
                    self.wvel[dead, 0] = (R(m) - 0.5) * 0.3
                    self.wvel[dead, 1] = 0.6 + R(m) * 0.6
                    self.wvel[dead, 2] = (R(m) - 0.5) * 0.3
                    self.wage[dead] = 0.0
                    self.wlife[dead] = 2.5 + R(m) * 1.5
                    self.wsize[dead] = 0.5 + 0.4 * R(m)
                    self.wkind[dead] = 1
        live = self.wage < self.wlife
        self.wage += dt
        self.wpos += self.wvel * dt
        self.wvel[:, 1] -= np.where(live & (self.wkind == 0), 9.8 * dt, 0.0)

    def update(self, dt, sim):
        rng = self.rng
        self.update_water(dt, sim)
        tf = sim.t - T_FIRE
        if tf < 0:
            return
        i = sim.fire_i
        fx, fy, fz = FIRE_POS
        # ---- flames ----------------------------------------------------
        self.facc += 75.0 * i * dt
        n = int(self.facc)
        self.facc -= n
        if n:
            dead = np.flatnonzero(self.fage >= self.flife)[:n]
            m = len(dead)
            if m:
                r = 0.25 + 0.55 * i
                self.fpos[dead, 0] = fx + (rng.random(m) - 0.5) * 2 * r
                self.fpos[dead, 1] = fy + 0.95 + rng.random(m) * 0.1
                self.fpos[dead, 2] = fz + (rng.random(m) - 0.5) * 2 * r * 0.7
                self.fvel[dead, 0] = (rng.random(m) - 0.5) * 0.3
                self.fvel[dead, 1] = (0.9 + rng.random(m) * 0.9) * (0.6 + 0.8 * i)
                self.fvel[dead, 2] = (rng.random(m) - 0.5) * 0.3
                self.fage[dead] = 0.0
                self.flife[dead] = 0.5 + rng.random(m) * 0.5
                self.fsize[dead] = (0.35 + rng.random(m) * 0.35) * (0.6 + 0.9 * i)
        self.fage += dt
        self.fpos += self.fvel * dt
        self.fvel[:, 0] += (rng.random(self.NF) - 0.5) * 2.0 * dt
        self.fvel[:, 2] += (rng.random(self.NF) - 0.5) * 2.0 * dt
        # ---- smoke -----------------------------------------------------
        door_open = sim.alarm_t is not None and sim.t > sim.alarm_t + 3.0
        rates = [6.0 + 50.0 * i, (30.0 * i) if door_open else 0.0, 28.0 * smoothstep(14.0, 40.0, tf) * (1.0 - 0.85 * sim.brigade.control)]
        want = []
        for k in range(3):
            self.sacc[k] += rates[k] * dt
            c = int(self.sacc[k])
            self.sacc[k] -= c
            want.append(c)
        total = sum(want)
        if total:
            dead = np.flatnonzero(self.sage >= self.slife)[:total]
            pos = 0
            for k in range(3):
                idx = dead[pos:pos + want[k]]
                pos += want[k]
                m = len(idx)
                if not m:
                    continue
                R = rng.random
                if k == 0:
                    self.spos[idx, 0] = fx + (R(m) - 0.5) * 0.6
                    self.spos[idx, 1] = fy + 1.2 + R(m) * 0.4
                    self.spos[idx, 2] = fz + (R(m) - 0.5) * 0.6
                    self.svel[idx, 0] = (R(m) - 0.5) * 0.4
                    self.svel[idx, 1] = 0.7 + R(m) * 0.4
                    self.svel[idx, 2] = (R(m) - 0.5) * 0.4
                    self.slife[idx] = 5.0 + R(m) * 4.0
                    self.ssize[idx] = 0.5 + R(m) * 0.6
                elif k == 1:
                    sgn = np.where(R(m) < 0.5, -1.0, 1.0)
                    self.spos[idx, 0] = self.door_x + (R(m) - 0.5) * 0.8
                    self.spos[idx, 1] = fy + 2.3 + R(m) * 0.7
                    self.spos[idx, 2] = -1.0 + (R(m) - 0.5) * 0.8
                    self.svel[idx, 0] = sgn * (0.5 + R(m) * 0.9)
                    self.svel[idx, 1] = R(m) * 0.2
                    self.svel[idx, 2] = (R(m) - 0.5) * 0.2
                    self.slife[idx] = 6.0 + R(m) * 4.0
                    self.ssize[idx] = 0.6 + R(m) * 0.7
                else:
                    self.spos[idx, 0] = fx + (R(m) - 0.5) * 2.0
                    self.spos[idx, 1] = fy + 2.0 + R(m) * 0.8
                    self.spos[idx, 2] = -9.4 - R(m) * 0.3
                    self.svel[idx, 0] = 0.7 + (R(m) - 0.5) * 0.4
                    self.svel[idx, 1] = 1.3 + R(m) * 0.8
                    self.svel[idx, 2] = -0.25 - R(m) * 0.2
                    self.slife[idx] = 12.0 + R(m) * 8.0
                    self.ssize[idx] = 0.9 + R(m) * 0.9
                self.sage[idx] = 0.0
                self.skind[idx] = k
        live = self.sage < self.slife
        self.sage += dt
        self.spos += self.svel * dt
        self.svel[:, 0] += (rng.random(self.NS) - 0.5) * 0.9 * dt
        self.svel[:, 2] += (rng.random(self.NS) - 0.5) * 0.9 * dt
        P, V = self.spos, self.svel
        k0 = (self.skind == 0) & live
        ceil = fy + 3.65
        if k0.any():
            near = k0 & (P[:, 1] > ceil - 0.8)
            d = P[:, [0, 2]] - np.array([fx, fz], np.float32)
            nrm = np.maximum(np.linalg.norm(d, axis=1), 0.3)[:, None]
            V[:, [0, 2]] += np.where(near[:, None], d / nrm * 0.45 * dt, 0.0)
            V[:, 1] = np.where(near, V[:, 1] * max(0.0, 1.0 - 3.0 * dt), V[:, 1])
        k1 = (self.skind == 1) & live
        for mask, box in ((k0, ((0, -29.6, -15.4), (2, -8.7, -2.3), (1, fy + 0.3, ceil))),
                          (k1, ((0, -29.5, 29.5), (2, -1.75, 1.75), (1, fy + 0.3, ceil)))):
            if mask.any():
                for ax, lo, hi in box:
                    c = np.clip(P[:, ax], lo, hi)
                    hit = mask & (c != P[:, ax])
                    P[:, ax] = np.where(mask, c, P[:, ax])
                    V[:, ax] = np.where(hit, 0.0, V[:, ax])
        if k1.any():
            Lc = 3.0 + 0.8 * tf
            far = k1 & (np.abs(P[:, 0] - self.door_x) > Lc)
            self.sage[far] = self.slife[far]

    def draw(self, tex, eye, right, up, fwd, sim):
        tf = sim.t - T_FIRE
        if tf < 0:
            return
        glPushAttrib(GL_ENABLE_BIT | GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_CURRENT_BIT)
        glPushClientAttrib(GL_CLIENT_VERTEX_ARRAY_BIT)
        glDisable(GL_LIGHTING)
        glDisable(GL_FOG)
        glDisable(GL_CULL_FACE)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glDepthMask(GL_FALSE)
        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_COLOR_ARRAY)
        glEnableClientState(GL_TEXTURE_COORD_ARRAY)
        # ---------------- smoke (alpha blended, sorted back to front)
        live = np.flatnonzero(self.sage < self.slife)
        if len(live):
            P = self.spos[live]
            depth = (P - np.array(eye, np.float32)) @ fwd
            order = np.argsort(-depth)
            live = live[order]
            P = self.spos[live]
            age = self.sage[live]
            life = self.slife[live]
            kind = self.skind[live]
            u = np.clip(age / life, 0, 1)
            growth = np.array([1.2, 1.0, 2.6], np.float32)[kind]
            S = self.ssize[live] * (1.0 + growth * u)
            base = np.array([0.22, 0.20, 0.17], np.float32)[kind]
            a = base * (1.0 - u) ** 0.7 * np.clip(age / 0.8, 0, 1)
            grey = np.array([0.17, 0.16, 0.30], np.float32)[kind]
            n = len(live)
            vt = (P[:, None, :] + S[:, None, None] * self.OFF[None, :, 0:1] * right[None, None, :] +
                  S[:, None, None] * self.OFF[None, :, 1:2] * up[None, None, :]).astype(np.float32)
            cl = np.empty((n, 4, 4), np.float32)
            cl[:, :, 0] = grey[:, None]
            cl[:, :, 1] = grey[:, None] * 0.97
            cl[:, :, 2] = grey[:, None] * 0.95
            cl[:, :, 3] = a[:, None]
            uv = np.ascontiguousarray(np.broadcast_to(self.UV, (n, 4, 2)), dtype=np.float32)
            tex.bind('smoke')
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glVertexPointer(3, GL_FLOAT, 0, vt)
            glColorPointer(4, GL_FLOAT, 0, cl)
            glTexCoordPointer(2, GL_FLOAT, 0, uv)
            glDrawArrays(GL_QUADS, 0, 4 * n)
        # ---------------- flames (additive)
        live = np.flatnonzero(self.fage < self.flife)
        if len(live):
            P = self.fpos[live]
            u = np.clip(self.fage[live] / self.flife[live], 0, 1)
            S = self.fsize[live] * (1.0 - 0.55 * u)
            n = len(live)
            vt = (P[:, None, :] + S[:, None, None] * self.OFF[None, :, 0:1] * right[None, None, :] * 0.8 +
                  S[:, None, None] * self.OFF[None, :, 1:2] * up[None, None, :] * 1.5).astype(np.float32)
            cl = np.empty((n, 4, 4), np.float32)
            cl[:, :, 0] = 1.0
            cl[:, :, 1] = (0.95 - 0.7 * u)[:, None]
            cl[:, :, 2] = (0.55 - 0.5 * u)[:, None]
            cl[:, :, 3] = ((1.0 - u) ** 0.7 * 0.85)[:, None]
            uv = np.ascontiguousarray(np.broadcast_to(self.UV, (n, 4, 2)), dtype=np.float32)
            tex.bind('flame')
            glBlendFunc(GL_SRC_ALPHA, GL_ONE)
            glVertexPointer(3, GL_FLOAT, 0, vt)
            glColorPointer(4, GL_FLOAT, 0, cl)
            glTexCoordPointer(2, GL_FLOAT, 0, uv)
            glDrawArrays(GL_QUADS, 0, 4 * n)
        # ---------------- water jets (droplets) and steam
        for kv, texname in ((0, 'glow'), (1, 'smoke')):
            live = np.flatnonzero((self.wage < self.wlife) & (self.wkind == kv))
            if not len(live):
                continue
            P = self.wpos[live]
            age, life = self.wage[live], self.wlife[live]
            u = np.clip(age / life, 0, 1)
            n = len(live)
            if kv == 0:
                S = self.wsize[live]
                a = np.full(n, 0.80, np.float32)
                rgb = (0.62, 0.84, 1.0)
            else:
                S = self.wsize[live] * (1.0 + 2.4 * u)
                a = (0.30 * (1.0 - u) * np.clip(age / 0.5, 0, 1)).astype(np.float32)
                rgb = (0.93, 0.95, 0.97)
            vt = (P[:, None, :] + S[:, None, None] * self.OFF[None, :, 0:1] * right[None, None, :] +
                  S[:, None, None] * self.OFF[None, :, 1:2] * up[None, None, :]).astype(np.float32)
            cl = np.empty((n, 4, 4), np.float32)
            cl[:, :, 0], cl[:, :, 1], cl[:, :, 2] = rgb
            cl[:, :, 3] = a[:, None]
            uv = np.ascontiguousarray(np.broadcast_to(self.UV, (n, 4, 2)), dtype=np.float32)
            tex.bind(texname)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glVertexPointer(3, GL_FLOAT, 0, vt)
            glColorPointer(4, GL_FLOAT, 0, cl)
            glTexCoordPointer(2, GL_FLOAT, 0, uv)
            glDrawArrays(GL_QUADS, 0, 4 * n)
        glPopClientAttrib()
        glPopAttrib()

    # glow halo around the fire (called by the renderer)
    def draw_glow(self, tex, right, up, sim, t):
        i = sim.fire_i
        if i <= 0.0:
            return
        fx, fy, fz = FIRE_POS
        flick = 0.8 + 0.2 * math.sin(t * 23.0) * math.sin(t * 7.3 + 1.0)
        glPushAttrib(GL_ENABLE_BIT | GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_CURRENT_BIT)
        glDisable(GL_LIGHTING)
        glDisable(GL_FOG)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glDepthMask(GL_FALSE)
        tex.bind('glow')
        for size, a, c in ((2.2 + 3.2 * i, 0.55 * i * flick, (1.0, 0.55, 0.18)),
                           (5.0 + 6.0 * i, 0.22 * i * flick, (1.0, 0.35, 0.08))):
            glColor4f(c[0], c[1], c[2], a)
            cx, cy, cz = fx, fy + 1.3, fz
            glBegin(GL_QUADS)
            for (ox, oy, u_, v_) in ((-1, -1, 0, 0), (1, -1, 1, 0), (1, 1, 1, 1), (-1, 1, 0, 1)):
                glTexCoord2f(u_, v_)
                glVertex3f(cx + (right[0] * ox + up[0] * oy) * size, cy + (right[1] * ox + up[1] * oy) * size,
                           cz + (right[2] * ox + up[2] * oy) * size)
            glEnd()
        glPopAttrib()


# ----------------------------------------------------------------------------
#  SCENE RENDERER  (everything that moves or changes)
# ----------------------------------------------------------------------------
class SceneRenderer:
    def __init__(self, sim, tex, static):
        self.sim, self.tex, self.static = sim, tex, static
        self.particles = Particles()
        self.geom_edges = {}
        for e in sim.graph.edges:
            self.geom_edges.setdefault(e.g, []).append(e)
        self.alarm_lamps = []
        for f in range(NFLOORS):
            y = f * FLOOR_H
            for x in (-24.0, -8.0, 8.0, 24.0):
                self.alarm_lamps.append((x, y + 3.5, 1.5))
            for r in sim.lay.rooms_on(f):
                self.alarm_lamps.append((r.xc + 1.4, y + 3.3, r.sgn * 2.6))
        self.eye = (0, 10, 50)
        self.right = np.array([1, 0, 0], np.float32)
        self.up = np.array([0, 1, 0], np.float32)
        self.fwd = np.array([0, 0, -1], np.float32)
        self.sun = (0.3, 0.8, 0.5)

    # ------------------------------------------------------------- sky/fog
    def sky_colors(self, t):
        k = smoothstep(96.0, T_END, t)
        top = lerp3((0.28, 0.50, 0.86), (0.30, 0.36, 0.62), k)
        hor = lerp3((0.80, 0.88, 0.96), (0.98, 0.68, 0.46), k)
        return top, hor

    def draw_sky(self, w, h, t):
        top, hor = self.sky_colors(t)
        glPushAttrib(GL_ENABLE_BIT | GL_DEPTH_BUFFER_BIT)
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)
        glDisable(GL_FOG)
        glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity()
        glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity()
        glBegin(GL_QUADS)
        glColor3f(*hor); glVertex2f(-1, -1); glVertex2f(1, -1)
        glColor3f(*top); glVertex2f(1, 1); glVertex2f(-1, 1)
        glEnd()
        glPopMatrix()
        glMatrixMode(GL_PROJECTION); glPopMatrix()
        glMatrixMode(GL_MODELVIEW)
        glPopAttrib()

    def setup_lights(self, t):
        sim = self.sim
        k = smoothstep(96.0, T_END, t)
        el = math.radians(lerp(56.0, 22.0, clamp(t / T_END)))
        az = -0.85
        self.sun = (math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az))
        sc = lerp3((1.0, 0.97, 0.90), (1.0, 0.70, 0.42), k)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glLightfv(GL_LIGHT0, GL_POSITION, (self.sun[0], self.sun[1], self.sun[2], 0.0))
        glLightfv(GL_LIGHT0, GL_DIFFUSE, (sc[0] * 0.95, sc[1] * 0.95, sc[2] * 0.95, 1.0))
        glLightfv(GL_LIGHT0, GL_SPECULAR, (0.0, 0.0, 0.0, 1.0))
        glLightfv(GL_LIGHT0, GL_AMBIENT, (0.0, 0.0, 0.0, 1.0))
        amb = (0.34, 0.35, 0.40)
        if sim.alarm_t is not None:
            pulse = 0.5 + 0.5 * math.sin((t - sim.alarm_t) * 9.0)
            amb = (amb[0] + 0.30 * pulse, amb[1] - 0.06 * pulse, amb[2] - 0.08 * pulse)
        glLightModelfv(GL_LIGHT_MODEL_AMBIENT, (amb[0], amb[1], amb[2], 1.0))
        glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE)
        i = sim.fire_i
        if i > 0.01:
            flick = 0.75 + 0.25 * math.sin(t * 21.0) * math.sin(t * 6.1)
            glEnable(GL_LIGHT1)
            glLightfv(GL_LIGHT1, GL_POSITION, (FIRE_POS[0], FIRE_POS[1] + 1.2, FIRE_POS[2], 1.0))
            glLightfv(GL_LIGHT1, GL_DIFFUSE, (1.0 * 2.2 * i * flick, 0.5 * 2.2 * i * flick, 0.15 * 2.2 * i * flick, 1.0))
            glLightfv(GL_LIGHT1, GL_SPECULAR, (0.0, 0.0, 0.0, 1.0))
            glLightf(GL_LIGHT1, GL_CONSTANT_ATTENUATION, 0.45)
            glLightf(GL_LIGHT1, GL_LINEAR_ATTENUATION, 0.10)
            glLightf(GL_LIGHT1, GL_QUADRATIC_ATTENUATION, 0.03)
        else:
            glDisable(GL_LIGHT1)

    # ------------------------------------------------------------- humans
    def _draw_human(self, h, d, t):
        s = h.scale
        amp = lerp(0.38, 0.85, h.run) * h.walk
        st, sit = h.stair, h.sit
        thighs, knees, extents, arm_sw = [], [], [], []
        for side in (-1, 1):
            p = h.phase + (math.pi if side > 0 else 0.0)
            sn, cs = math.sin(p), math.cos(p)
            thigh = amp * sn + st * 0.55 * max(0.0, cs) * h.walk
            knee = (0.12 + max(0.0, cs + 0.3) * (0.45 + 0.6 * h.run + 0.5 * st)) * h.walk
            thigh = lerp(thigh, 1.55, sit)
            knee = lerp(min(knee, 2.0), 1.55, sit)
            thighs.append(thigh)
            knees.append(knee)
            extents.append(0.43 * math.cos(thigh) + 0.43 * math.cos(thigh - knee))
            arm_sw.append(-0.9 * amp * sn)
        pel = max(extents) + 0.04
        lean = 0.04 + 0.20 * h.run + 0.08 * st
        shirt, pants, skin, hair = h.shirt, h.pants, h.skin, h.hair
        glPushMatrix()
        glTranslatef(h.x, h.y, h.z)
        glRotatef(math.degrees(h.heading), 0, 1, 0)
        glScalef(s, s, s)
        full = d < 20.0
        # legs
        for k, side in enumerate((-1, 1)):
            glPushMatrix()
            glTranslatef(side * 0.10, pel, 0.0)
            glRotatef(-math.degrees(thighs[k]), 1, 0, 0)
            glColor3f(*pants)
            cbox(0, -0.215, 0, 0.16, 0.43, 0.17)
            glTranslatef(0, -0.43, 0)
            glRotatef(math.degrees(knees[k]), 1, 0, 0)
            if full:
                cbox(0, -0.215, 0, 0.14, 0.43, 0.15)
                glColor3f(*h.shoe)
                cbox(0, -0.45, 0.05, 0.14, 0.06, 0.26)
            else:
                cbox(0, -0.23, 0.02, 0.14, 0.46, 0.2)
            glPopMatrix()
        # torso, head, arms
        glPushMatrix()
        glTranslatef(0, pel, 0)
        glRotatef(math.degrees(lean + 0.04 * sit), 1, 0, 0)
        glColor3f(*pants)
        cbox(0, 0.03, 0, 0.34, 0.14, 0.20)
        glColor3f(*shirt)
        cbox(0, 0.30, 0, 0.38, 0.58, 0.21)
        if h.bag is not None and sit < 0.5 and h.role == 'student':
            glColor3f(*h.bag)
            cbox(0, 0.33, -0.17, 0.28, 0.36, 0.14)
        glColor3f(*skin)
        cbox(0, 0.60, 0, 0.08, 0.06, 0.08)
        glPushMatrix()
        glTranslatef(0, 0.63, 0)
        glRotatef(math.degrees(h.head_yaw), 0, 1, 0)
        glColor3f(*skin)
        cbox(0, 0.12, 0, 0.20, 0.22, 0.21)
        glColor3f(*hair)
        cbox(0, 0.235, -0.012, 0.22, 0.08, 0.23)
        if h.female:
            cbox(0, 0.07, -0.115, 0.22, 0.26, 0.06)
        if full:
            glColor3f(0.05, 0.05, 0.06)
            cbox(-0.05, 0.14, 0.108, 0.03, 0.03, 0.01)
            cbox(0.05, 0.14, 0.108, 0.03, 0.03, 0.01)
        glPopMatrix()
        # arms
        for k, side in enumerate((-1, 1)):
            arm = arm_sw[k]
            elbow = 0.15 + 0.9 * h.run * h.walk + 0.25 * h.walk
            if h.write > 0.01:
                if h.role == 'student':
                    wv = h.write
                    arm = lerp(arm, 0.95 + 0.08 * math.sin(h.idle_t * 5.0 + side), min(1.0, wv))
                    elbow = lerp(elbow, 1.15, min(1.0, wv))
                elif side > 0:
                    arm = lerp(arm, 1.95 + 0.18 * math.sin(h.idle_t * 5.0), h.write)
                    elbow = lerp(elbow, 0.35, h.write)
            if h.point > 0.01 and side > 0:
                arm = lerp(arm, 1.55 + 0.12 * math.sin(h.idle_t * 6.0), h.point)
                elbow = lerp(elbow, 0.1, h.point)
            if h.alert > 0.01:
                arm = lerp(arm, 2.6 + 0.3 * math.sin(h.idle_t * 9.0 + side * 1.7), h.alert)
                elbow = lerp(elbow, 0.25, h.alert)
            phone_hand = h.phone > 0.01 and side < 0
            if phone_hand:                                   # left hand holds the phone to the ear
                arm = lerp(arm, 1.3, h.phone)
                elbow = lerp(elbow, 2.3, h.phone)
            glPushMatrix()
            glTranslatef(side * 0.245, 0.54, 0.0)
            if phone_hand:
                glRotatef(-35.0 * h.phone, 0, 0, 1)
            glRotatef(-math.degrees(arm), 1, 0, 0)
            glColor3f(*shirt)
            cbox(0, -0.14, 0, 0.09, 0.28, 0.10)
            glTranslatef(0, -0.28, 0)
            glRotatef(-math.degrees(elbow), 1, 0, 0)
            glColor3f(*skin)
            cbox(0, -0.13, 0, 0.08, 0.26, 0.09)
            if phone_hand and h.phone > 0.5:
                glColor3f(0.04, 0.04, 0.06)
                cbox(0.0, -0.27, 0.02, 0.055, 0.15, 0.03)
                glColor3f(0.35, 0.8, 1.0)
                cbox(0.028, -0.27, 0.02, 0.004, 0.12, 0.025)
            glPopMatrix()
        glPopMatrix()
        glPopMatrix()

    def _draw_far_human(self, h):
        glPushMatrix()
        glTranslatef(h.x, h.y, h.z)
        glColor3f(*h.pants)
        cbox(0, 0.45, 0, 0.3, 0.9, 0.2) if h.sit < 0.5 else cbox(0, 0.25, 0.1, 0.3, 0.5, 0.4)
        glColor3f(*h.shirt)
        cbox(0, 1.2 * (0.6 + 0.4 * (1 - h.sit)), 0, 0.38, 0.6, 0.2)
        glPopMatrix()

    def draw_humans(self, t):
        ex, ey, ez = self.eye
        fw = self.fwd
        vis = []
        for h in self.sim.humans:
            dx, dy, dz = h.x - ex, h.y + 1.0 - ey, h.z - ez
            if dx * fw[0] + dy * fw[1] + dz * fw[2] < -1.5:
                continue
            d2 = dx * dx + dy * dy + dz * dz
            if d2 > 170.0 * 170.0:
                continue
            vis.append((h, d2))
        # contact shadows
        glPushAttrib(GL_ENABLE_BIT | GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_CURRENT_BIT | GL_POLYGON_BIT)
        glDisable(GL_LIGHTING)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_FALSE)
        glEnable(GL_POLYGON_OFFSET_FILL)
        glPolygonOffset(-2.0, -2.0)
        self.tex.bind('glow')
        glColor4f(0, 0, 0, 0.55)
        glBegin(GL_QUADS)
        for h, d2 in vis:
            if d2 > 90.0 * 90.0:
                continue
            r = 0.55
            y = h.y + 0.02
            glTexCoord2f(0, 0); glVertex3f(h.x - r, y, h.z - r)
            glTexCoord2f(1, 0); glVertex3f(h.x + r, y, h.z - r)
            glTexCoord2f(1, 1); glVertex3f(h.x + r, y, h.z + r)
            glTexCoord2f(0, 1); glVertex3f(h.x - r, y, h.z + r)
        glEnd()
        glPopAttrib()
        glDisable(GL_TEXTURE_2D)
        for h, d2 in vis:
            if d2 < 45.0 * 45.0:
                self._draw_human(h, math.sqrt(d2), t)
            else:
                self._draw_far_human(h)

    # --------------------------------------------------------- environment
    def draw_trees(self, t):
        ex, ey, ez = self.eye
        fw = self.fwd
        for (x, z, sc, kind) in self.sim.trees:
            dx, dz = x - ex, z - ez
            if dx * fw[0] + (0 - ey) * fw[1] + dz * fw[2] < -6.0 or dx * dx + dz * dz > 260.0 ** 2:
                continue
            sw = 1.6 * math.sin(t * 1.1 + x * 0.37 + z * 0.21)
            glPushMatrix()
            glTranslatef(x, 0, z)
            glRotatef(sw, 1, 0, 0)
            glRotatef(0.6 * sw, 0, 0, 1)
            glScalef(sc, sc, sc)
            glCallList(self.static.L['trees'][kind])
            glPopMatrix()
        glPushMatrix()
        for lx, lz in ((-6, 20), (6, 20), (-6, 36), (6, 36), (-30, 16), (30, 16), (-52, 4), (52, 4)):
            glPushMatrix(); glTranslatef(lx, 0, lz); glCallList(self.static.L['lamp_post']); glPopMatrix()
        glPopMatrix()

    def draw_flag(self, t):
        """Flag of India: saffron / white / green stripes + navy Ashoka Chakra (24 spokes), waving on the pole."""
        FX, FY, FZ = -12.0, 8.9, 15.5            # hoist point = top of the pole
        FW, FH = 3.6, 2.4                        # 3 : 2 proportions
        N = 24

        def wave(u):
            return math.sin(t * 4.0 - u * 5.0) * 0.30 * u

        def nrm(u):
            a = t * 4.0 - u * 5.0
            dz = 0.30 * (math.sin(a) - 5.0 * u * math.cos(a)) / FW
            ln = math.sqrt(1.0 + dz * dz)
            return -dz / ln, 0.0, 1.0 / ln

        glPushAttrib(GL_ENABLE_BIT | GL_CURRENT_BIT)
        glDisable(GL_CULL_FACE)
        glDisable(GL_TEXTURE_2D)
        for si, c in enumerate(((1.0, 0.60, 0.20), (1.0, 1.0, 1.0), (0.07, 0.53, 0.03))):   # saffron, white, green
            glColor3f(*c)
            y0 = FY - FH * si / 3.0
            y1 = FY - FH * (si + 1) / 3.0
            glBegin(GL_QUAD_STRIP)
            for i in range(N + 1):
                u = i / float(N)
                glNormal3f(*nrm(u))
                z = FZ + wave(u)
                glVertex3f(FX + u * FW, y0, z)
                glVertex3f(FX + u * FW, y1, z)
            glEnd()
        # Ashoka Chakra in the middle of the white stripe (drawn on both faces of the cloth)
        cx, cy = FX + 0.5 * FW, FY - 0.5 * FH
        R = 0.34

        def V(dx, dy, off):
            x = cx + dx
            return x, cy + dy, FZ + wave((x - FX) / FW) + off

        for off in (0.014, -0.014):
            glColor3f(0.0, 0.0, 0.50)               # navy blue
            glBegin(GL_QUAD_STRIP)
            for i in range(49):
                a = TAU * i / 48.0
                ca, sa = math.cos(a), math.sin(a)
                glNormal3f(*nrm((cx + R * ca - FX) / FW))
                glVertex3f(*V(R * ca, R * sa, off))
                glVertex3f(*V(0.84 * R * ca, 0.84 * R * sa, off))
            glEnd()
            glBegin(GL_TRIANGLE_FAN)
            glNormal3f(*nrm(0.5))
            glVertex3f(*V(0.0, 0.0, off))
            for i in range(17):
                a = TAU * i / 16.0
                glVertex3f(*V(0.13 * R * math.cos(a), 0.13 * R * math.sin(a), off))
            glEnd()
            glBegin(GL_QUADS)                        # 24 spokes
            glNormal3f(*nrm(0.5))
            for k in range(24):
                a = TAU * k / 24.0
                ca, sa = math.cos(a), math.sin(a)
                wx, wy = -sa * 0.016, ca * 0.016
                for (r_, sg) in ((0.10 * R, -1.0), (0.10 * R, 1.0), (0.86 * R, 1.0), (0.86 * R, -1.0)):
                    glVertex3f(*V(r_ * ca + sg * wx, r_ * sa + sg * wy, off))
            glEnd()
        glPopAttrib()

    # ------------------------------------------------------ fire brigade
    def _tube(self, p0, p1, r):
        dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        L = math.sqrt(dx * dx + dy * dy + dz * dz)
        if L < 1e-4:
            return
        glPushMatrix()
        glTranslatef(p0[0], p0[1], p0[2])
        if abs(dx) + abs(dy) > 1e-6:
            glRotatef(math.degrees(math.acos(clamp(dz / L, -1.0, 1.0))), -dy, dx, 0.0)
        elif dz < 0:
            glRotatef(180.0, 1, 0, 0)
        gluCylinder(QUADRIC, r, r, L, 8, 1)
        glPopMatrix()

    def draw_brigade(self, t):
        self.draw_fire_engine(t)
        self.draw_firefighters(t)

    def draw_fire_engine(self, t):
        b = self.sim.brigade
        ex, ey, ez = self.eye
        if math.hypot(b.x - ex, b.z - ez) > 450.0:
            return
        flash = math.sin(t * 13.0) > 0.0
        sh, ch = math.sin(b.heading), math.cos(b.heading)
        glPushAttrib(GL_ENABLE_BIT | GL_CURRENT_BIT | GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_POLYGON_BIT)
        # soft ground shadow
        glDisable(GL_LIGHTING)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_FALSE)
        glEnable(GL_POLYGON_OFFSET_FILL)
        glPolygonOffset(-2.0, -2.0)
        self.tex.bind('glow')
        glColor4f(0, 0, 0, 0.55)
        glBegin(GL_QUADS)
        for (a_, c_, u_, v_) in ((-1, -1, 0, 0), (1, -1, 1, 0), (1, 1, 1, 1), (-1, 1, 0, 1)):
            lx, lz = a_ * 2.3, c_ * 5.4
            glTexCoord2f(u_, v_)
            glVertex3f(b.x + lx * ch + lz * sh, 0.04, b.z - lx * sh + lz * ch)
        glEnd()
        glDepthMask(GL_TRUE)
        glDisable(GL_TEXTURE_2D)
        glDisable(GL_BLEND)
        glEnable(GL_LIGHTING)
        glPushMatrix()
        glTranslatef(b.x, 0.0, b.z)
        glRotatef(math.degrees(b.heading), 0, 1, 0)
        RED = (0.80, 0.06, 0.06)
        glColor3f(0.10, 0.10, 0.11); cbox(0, 0.62, 0.0, 2.2, 0.45, 8.6)                  # chassis
        glColor3f(*RED)
        cbox(0, 1.85, -1.3, 2.5, 1.95, 5.6)                                             # equipment body
        cbox(0, 1.90, 2.75, 2.5, 2.10, 2.5)                                             # cab
        glColor3f(0.95, 0.82, 0.10)                                                     # reflective stripes
        for sx in (-1.265, 1.265):
            cbox(sx, 1.0, 0.0, 0.03, 0.14, 8.0)
        glColor3f(0.74, 0.75, 0.78)                                                     # roller shutters
        for sx in (-1.27, 1.27):
            cbox(sx, 1.95, -1.4, 0.04, 1.2, 4.4)
        glColor3f(0.10, 0.17, 0.26)                                                     # glass
        cbox(0, 2.25, 4.03, 2.2, 0.85, 0.06)
        for sx in (-1.265, 1.265):
            cbox(sx, 2.25, 2.85, 0.04, 0.80, 1.5)
        glColor3f(0.78, 0.78, 0.80)                                                     # roof ladder
        for sx in (-0.7, 0.7):
            cbox(sx, 2.9, -1.0, 0.07, 0.10, 5.0)
        for k in range(8):
            cbox(0, 2.9, -3.3 + k * 0.62, 1.4, 0.05, 0.05)
        cbox(0, 0.78, 4.28, 2.4, 0.28, 0.22)                                            # bumper
        glColor3f(0.08, 0.08, 0.09); cbox(0, 1.30, 4.04, 1.6, 0.55, 0.05)               # grille
        for (wx, wz) in ((-1.12, 2.8), (1.12, 2.8), (-1.12, -2.4), (1.12, -2.4)):       # wheels
            glPushMatrix()
            glTranslatef(wx, 0.55, wz)
            glRotatef(90, 0, 1, 0)
            glTranslatef(0, 0, -0.2)
            glColor3f(0.05, 0.05, 0.05)
            gluCylinder(QUADRIC, 0.55, 0.55, 0.4, 14, 1)
            gluDisk(QUADRIC, 0.0, 0.55, 14, 1)
            glTranslatef(0, 0, 0.4)
            gluDisk(QUADRIC, 0.0, 0.55, 14, 1)
            glRotatef(math.degrees(b.wheel), 0, 0, 1)
            glColor3f(0.78, 0.78, 0.80)
            cbox(0.30, 0, 0.01, 0.22, 0.07, 0.02)
            cbox(-0.30, 0, 0.01, 0.22, 0.07, 0.02)
            glPopMatrix()
        mx, my, mz = MONITOR_LOCAL                                                      # roof water monitor
        glColor3f(0.85, 0.86, 0.90); cbox(mx, my - 0.15, mz, 0.35, 0.20, 0.35)
        glPushMatrix()
        glTranslatef(mx, my, mz)
        glRotatef(math.degrees(b.monitor_yaw), 0, 1, 0)
        glRotatef(-math.degrees(b.monitor_pitch), 1, 0, 0)
        glColor3f(0.90, 0.12, 0.08)
        gluCylinder(QUADRIC, 0.09, 0.065, 1.0, 10, 1)
        glPopMatrix()
        glDisable(GL_LIGHTING)                                                          # glowing parts
        glColor3f(0.08, 0.08, 0.08); cbox(0, 3.03, 3.0, 2.0, 0.12, 0.45)                # light bar
        glColor3f(*((1.0, 0.12, 0.10) if (b.lights and flash) else (0.35, 0.05, 0.05)))
        cbox(-0.5, 3.16, 3.0, 0.8, 0.14, 0.34)
        glColor3f(*((0.15, 0.40, 1.0) if (b.lights and not flash) else (0.05, 0.08, 0.30)))
        cbox(0.5, 3.16, 3.0, 0.8, 0.14, 0.34)
        glColor3f(1.0, 0.95, 0.80)
        for sx in (-0.85, 0.85):
            cbox(sx, 1.0, 4.07, 0.38, 0.20, 0.05)
        glColor3f(0.80, 0.05, 0.05)
        for sx in (-0.95, 0.95):
            cbox(sx, 1.2, -4.13, 0.28, 0.35, 0.04)
        glEnable(GL_TEXTURE_2D)                                                         # "FIRE & RESCUE" lettering
        glEnable(GL_LIGHTING)
        self.tex.bind('fire_eng')
        glColor3f(1, 1, 1)
        glBegin(GL_QUADS)
        glNormal3f(1, 0, 0)
        glTexCoord2f(0, 1); glVertex3f(1.30, 1.45, -0.1)
        glTexCoord2f(1, 1); glVertex3f(1.30, 1.45, -3.9)
        glTexCoord2f(1, 0); glVertex3f(1.30, 2.05, -3.9)
        glTexCoord2f(0, 0); glVertex3f(1.30, 2.05, -0.1)
        glNormal3f(-1, 0, 0)
        glTexCoord2f(0, 1); glVertex3f(-1.30, 1.45, -3.9)
        glTexCoord2f(1, 1); glVertex3f(-1.30, 1.45, -0.1)
        glTexCoord2f(1, 0); glVertex3f(-1.30, 2.05, -0.1)
        glTexCoord2f(0, 0); glVertex3f(-1.30, 2.05, -3.9)
        glEnd()
        glPopMatrix()
        glPopAttrib()

    def _draw_firefighter(self, f, t):
        sp = clamp(f.speed / 1.4)
        amp = 0.55 * sp
        pump_t = t * 2.6
        COAT = (0.84, 0.64, 0.14)
        glPushMatrix()
        glTranslatef(f.x, 0.0, f.z)
        glRotatef(math.degrees(f.heading), 0, 1, 0)
        glScalef(1.05, 1.05, 1.05)
        for side in (-1, 1):                                                           # legs
            sw = amp * math.sin(f.phase + (math.pi if side > 0 else 0.0))
            glPushMatrix()
            glTranslatef(side * 0.10, 0.90, 0.0)
            glRotatef(-math.degrees(sw), 1, 0, 0)
            glColor3f(0.13, 0.15, 0.30); cbox(0, -0.40, 0, 0.17, 0.80, 0.19)
            glColor3f(0.07, 0.07, 0.07); cbox(0, -0.83, 0.04, 0.18, 0.16, 0.30)
            glPopMatrix()
        glPushMatrix()
        glTranslatef(0, 0.90, 0)
        glRotatef(math.degrees(0.05 + 0.08 * sp), 1, 0, 0)
        glColor3f(*COAT); cbox(0, 0.32, 0, 0.44, 0.66, 0.26)                            # turn-out coat
        glColor3f(0.92, 0.92, 0.86)
        cbox(0, 0.20, 0, 0.45, 0.06, 0.27)
        cbox(0, 0.44, 0, 0.45, 0.05, 0.27)                                              # reflective bands
        glColor3f(0.20, 0.20, 0.22); cbox(0, 0.36, -0.20, 0.30, 0.46, 0.14)             # breathing set
        glColor3f(0.75, 0.55, 0.40); cbox(0, 0.70, 0, 0.08, 0.06, 0.08)
        glColor3f(0.80, 0.60, 0.45); cbox(0, 0.84, 0, 0.20, 0.22, 0.21)                 # head
        glColor3f(0.82, 0.07, 0.05)
        cbox(0, 0.97, 0, 0.27, 0.10, 0.29)                                              # helmet
        cbox(0, 0.93, -0.16, 0.26, 0.04, 0.12)
        for side in (-1, 1):                                                            # arms
            arm_sw = -0.9 * amp * math.sin(f.phase + (math.pi if side > 0 else 0.0))
            if f.role == 'pump':
                a_r = (0.9 + 0.45 * math.sin(pump_t)) if side > 0 else 0.6
                e_r = 0.9
            else:
                a_r, e_r = 1.30, 0.25
            arm = lerp(a_r, arm_sw, sp)
            elbow = lerp(e_r, 0.2 + 0.5 * sp, sp)
            glPushMatrix()
            glTranslatef(side * 0.29, 0.58, 0)
            glRotatef(-math.degrees(arm), 1, 0, 0)
            glColor3f(*COAT); cbox(0, -0.15, 0, 0.11, 0.30, 0.12)
            glTranslatef(0, -0.30, 0)
            glRotatef(-math.degrees(elbow), 1, 0, 0)
            glColor3f(*COAT); cbox(0, -0.14, 0, 0.10, 0.28, 0.11)
            glColor3f(0.10, 0.10, 0.10); cbox(0, -0.30, 0, 0.10, 0.10, 0.11)
            glPopMatrix()
        glPopMatrix()
        if f.role == 'nozzle':
            glColor3f(0.85, 0.65, 0.20)
            cbox(0, 1.32, 0.75, 0.10, 0.10, 0.60)                                        # nozzle
        glPopMatrix()

    def draw_firefighters(self, t):
        b = self.sim.brigade
        ex, ey, ez = self.eye
        if math.hypot(b.x - ex, b.z - ez) > 200.0:
            return
        for f in b.crew:
            if f.visible:
                self._draw_firefighter(f, t)
        if b.hose_visible:
            glColor3f(0.55, 0.08, 0.06)
            for i in range(len(b.hose) - 1):
                self._tube(b.hose[i], b.hose[i + 1], 0.07)

    def draw_brigade_fx(self, t):
        """Alert rings + data packets (lecturer -> fire station) and the engine's flashing light glow."""
        sim = self.sim
        b = sim.brigade
        right, up = self.right, self.up
        ex, ey, ez = self.eye
        glPushAttrib(GL_ENABLE_BIT | GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_CURRENT_BIT | GL_LINE_BIT)
        glDisable(GL_LIGHTING)
        glDisable(GL_FOG)
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glDepthMask(GL_FALSE)
        ta = t - T_CALL
        if -0.3 < ta < 6.0 and b.teacher is not None:
            T = b.teacher
            hx, hy, hz = T.x, T.y + 1.95, T.z
            fade = clamp((ta + 0.3) / 0.5) * (1.0 - smoothstep(4.6, 6.0, ta))
            glLineWidth(3.0)
            for k in range(3):
                ph = ((ta + 0.3) * 0.75 + k / 3.0) % 1.0
                r = 0.35 + 2.6 * ph
                glColor4f(0.35, 0.95, 1.0, (1.0 - ph) ** 1.4 * fade)
                glBegin(GL_LINE_LOOP)
                for i in range(40):
                    a = TAU * i / 40.0
                    ca, sa = math.cos(a) * r, math.sin(a) * r
                    glVertex3f(hx + right[0] * ca + up[0] * sa, hy + right[1] * ca + up[1] * sa,
                               hz + right[2] * ca + up[2] * sa)
                glEnd()
            if ta > 0.2:
                glEnable(GL_TEXTURE_2D)
                self.tex.bind('glow')
                glBegin(GL_QUADS)
                for k in range(12):
                    u = (ta * 0.5 + k / 12.0) % 1.0
                    px, py, pz = lerp3((hx, hy, hz), (b.x, 3.0, b.z), u)
                    de = math.sqrt((px - ex) ** 2 + (py - ey) ** 2 + (pz - ez) ** 2)
                    sz = 0.18 + 0.012 * de
                    glColor4f(1.0, 0.85, 0.25, 0.9 * fade)
                    self._billboard(px, py, pz, sz, sz, right, up)
                glEnd()
                glDisable(GL_TEXTURE_2D)
        if b.lights:
            glEnable(GL_TEXTURE_2D)
            self.tex.bind('glow')
            ch, sh = math.cos(b.heading), math.sin(b.heading)
            red_on = math.sin(t * 13.0) > 0.0
            glBegin(GL_QUADS)
            for lx, c in ((-0.5, (1.0, 0.1, 0.05)), (0.5, (0.15, 0.4, 1.0))):
                if (lx < 0) != red_on:
                    continue
                wx, wz = b.x + lx * ch + 3.0 * sh, b.z - lx * sh + 3.0 * ch
                de = math.sqrt((wx - ex) ** 2 + (3.2 - ey) ** 2 + (wz - ez) ** 2)
                sz = 0.9 + 0.02 * de
                glColor4f(c[0], c[1], c[2], 0.85)
                self._billboard(wx, 3.2, wz, sz, sz, right, up)
            glEnd()
        glPopAttrib()

    def draw_clouds(self, t):
        glPushAttrib(GL_ENABLE_BIT | GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_CURRENT_BIT)
        glDisable(GL_LIGHTING)
        glDisable(GL_FOG)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_FALSE)
        self.tex.bind('smoke')
        k = smoothstep(96.0, T_END, t)
        c = lerp3((1.0, 1.0, 1.0), (1.0, 0.82, 0.68), k)
        glColor4f(c[0], c[1], c[2], 0.55)
        glBegin(GL_QUADS)
        rnd = random.Random(3)
        for i in range(10):
            cx = rnd.uniform(-260, 260) + t * 1.2
            cx = (cx + 300) % 600 - 300
            cz = rnd.uniform(-260, 200)
            sz = rnd.uniform(40, 80)
            y = 120 + rnd.uniform(0, 25)
            glTexCoord2f(0, 0); glVertex3f(cx - sz, y, cz - sz * 0.6)
            glTexCoord2f(1, 0); glVertex3f(cx + sz, y, cz - sz * 0.6)
            glTexCoord2f(1, 1); glVertex3f(cx + sz, y, cz + sz * 0.6)
            glTexCoord2f(0, 1); glVertex3f(cx - sz, y, cz + sz * 0.6)
        glEnd()
        glPopAttrib()

    def draw_building_shadow(self):
        sx, sy, sz = self.sun
        hgt = 13.0
        ox, oz = -sx / max(sy, 0.1) * hgt, -sz / max(sy, 0.1) * hgt
        base = [(-36.5, -9.5), (36.5, -9.5), (36.5, 9.5), (-36.5, 9.5)]
        pts = base + [(x + ox, z + oz) for (x, z) in base]
        pts = sorted(set(pts))

        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        lo, up = [], []
        for p in pts:
            while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
                lo.pop()
            lo.append(p)
        for p in reversed(pts):
            while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
                up.pop()
            up.append(p)
        hull = lo[:-1] + up[:-1]
        glPushAttrib(GL_ENABLE_BIT | GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_CURRENT_BIT)
        glDisable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_FALSE)
        glColor4f(0, 0, 0, 0.30)
        glBegin(GL_POLYGON)
        for (x, z) in hull:
            glVertex3f(x, 0.045, z)
        glEnd()
        glPopAttrib()

    # ------------------------------------------------------ emergency system
    def _billboard(self, cx, cy, cz, w, h, right, up):
        glTexCoord2f(0, 0); glVertex3f(cx - right[0] * w - up[0] * h, cy - right[1] * w - up[1] * h, cz - right[2] * w - up[2] * h)
        glTexCoord2f(1, 0); glVertex3f(cx + right[0] * w - up[0] * h, cy + right[1] * w - up[1] * h, cz + right[2] * w - up[2] * h)
        glTexCoord2f(1, 1); glVertex3f(cx + right[0] * w + up[0] * h, cy + right[1] * w + up[1] * h, cz + right[2] * w + up[2] * h)
        glTexCoord2f(0, 1); glVertex3f(cx - right[0] * w + up[0] * h, cy - right[1] * w + up[1] * h, cz - right[2] * w + up[2] * h)

    def draw_exit_signs(self, t):
        sim, g = self.sim, self.sim.graph
        glPushAttrib(GL_ENABLE_BIT | GL_CURRENT_BIT | GL_COLOR_BUFFER_BIT)
        glDisable(GL_LIGHTING)
        glEnable(GL_TEXTURE_2D)
        glDisable(GL_CULL_FACE)
        pulse = 0.82 + 0.18 * math.sin(t * 4.0) if sim.alarm_t is not None else 0.9
        for (node, x, y, z, nx, nz) in g.exit_doors:
            rx, rz = nz, -nx                       # reading direction seen from the front
            w, h = 0.75, 0.28
            cy = y + 2.72
            self.tex.bind('exit')
            glColor3f(pulse, pulse, pulse)
            glBegin(GL_QUADS)
            for (s, v, u_, v_) in ((-1, -1, 0, 0), (1, -1, 1, 0), (1, 1, 1, 1), (-1, 1, 0, 1)):
                glTexCoord2f(u_, v_)
                glVertex3f(x + rx * w * s + nx * 0.03, cy + h * v, z + rz * w * s + nz * 0.03)
            glEnd()
        outs = [(0.0, 2.85, 9.22, 0.0, 1.0), (-36.22, 2.85, 0.0, -1.0, 0.0), (36.22, 2.85, 0.0, 1.0, 0.0)]
        self.tex.bind('exit_out')
        glColor3f(pulse, pulse, pulse)
        for (x, cy, z, nx, nz) in outs:
            rx, rz = nz, -nx
            w, h = 1.3, 0.33
            glBegin(GL_QUADS)
            for (s, v, u_, v_) in ((-1, -1, 0, 0), (1, -1, 1, 0), (1, 1, 1, 1), (-1, 1, 0, 1)):
                glTexCoord2f(u_, v_)
                glVertex3f(x + rx * w * s, cy + h * v, z + rz * w * s)
            glEnd()
        glPopAttrib()

    def draw_alarm_lamps(self, t):
        sim = self.sim
        if sim.alarm_t is None:
            return
        on = math.sin((t - sim.alarm_t) * 9.0) > -0.15
        glPushAttrib(GL_ENABLE_BIT | GL_CURRENT_BIT | GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glDisable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)
        for (x, y, z) in self.alarm_lamps:
            glColor3f(1.0 if on else 0.35, 0.05 if on else 0.02, 0.05 if on else 0.02)
            glPushMatrix(); glTranslatef(x, y, z)
            gluSphere(QUADRIC, 0.17, 8, 6)
            glPopMatrix()
        if on:
            glEnable(GL_TEXTURE_2D)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE)
            glDepthMask(GL_FALSE)
            self.tex.bind('glow')
            glColor4f(1.0, 0.1, 0.1, 0.8)
            glBegin(GL_QUADS)
            for (x, y, z) in self.alarm_lamps:
                self._billboard(x, y, z, 0.9, 0.9, self.right, self.up)
            glEnd()
        glPopAttrib()

    def draw_fire_props(self, t):
        sim = self.sim
        i = sim.fire_i
        if i <= 0.0:
            return
        fx, fy, fz = FIRE_POS
        glPushAttrib(GL_ENABLE_BIT | GL_CURRENT_BIT | GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_POLYGON_BIT)
        glDisable(GL_TEXTURE_2D)
        glColor3f(0.05 + 0.1 * (1 - i), 0.04, 0.03)
        cbox(fx, fy + 0.93, fz, 3.3, 0.06, 1.35)               # charred bench top
        cbox(fx - 0.2, fy + 1.1, fz, 0.7 + i, 0.3 * i + 0.05, 0.6)
        glDisable(GL_LIGHTING)
        for k in range(5):
            fl = 0.5 + 0.5 * math.sin(t * (9.0 + k * 3.1) + k)
            glColor3f(1.0, 0.35 + 0.35 * fl, 0.05)
            cbox(fx - 0.9 + k * 0.45, fy + 0.98, fz + 0.12 * math.sin(k * 3.0), 0.22, 0.07, 0.22)
        # soot on wall and ceiling
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_FALSE)
        glEnable(GL_POLYGON_OFFSET_FILL)
        glPolygonOffset(-2.0, -2.0)
        self.tex.bind('glow')
        glColor4f(0, 0, 0, 0.62 * i)
        w, h = 1.6 + 2.8 * i, 1.2 + 2.0 * i
        glBegin(GL_QUADS)
        glTexCoord2f(0, 0); glVertex3f(fx - w, fy + 0.9, -8.86)
        glTexCoord2f(1, 0); glVertex3f(fx + w, fy + 0.9, -8.86)
        glTexCoord2f(1, 1); glVertex3f(fx + w, fy + 0.9 + 2.0 * h, -8.86)
        glTexCoord2f(0, 1); glVertex3f(fx - w, fy + 0.9 + 2.0 * h, -8.86)
        glEnd()
        c = 2.0 + 3.5 * i
        glBegin(GL_QUADS)
        glTexCoord2f(0, 0); glVertex3f(fx - c, fy + 3.73, fz - c * 0.8)
        glTexCoord2f(1, 0); glVertex3f(fx + c, fy + 3.73, fz - c * 0.8)
        glTexCoord2f(1, 1); glVertex3f(fx + c, fy + 3.73, fz + c * 0.8)
        glTexCoord2f(0, 1); glVertex3f(fx - c, fy + 3.73, fz + c * 0.8)
        glEnd()
        glPopAttrib()

    def draw_route_system(self, t):
        """Green evacuation arrows, red danger zones and warning signs."""
        sim, g = self.sim, self.sim.graph
        if not sim.detected:
            return
        pulse = 0.5 + 0.5 * math.sin(t * 6.0)
        glPushAttrib(GL_ENABLE_BIT | GL_CURRENT_BIT | GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_POLYGON_BIT)
        glDisable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)
        glDisable(GL_CULL_FACE)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_FALSE)
        glEnable(GL_POLYGON_OFFSET_FILL)
        glPolygonOffset(-3.0, -3.0)
        # --- red danger floor patches
        danger = []
        glColor4f(1.0, 0.05, 0.05, 0.16 + 0.16 * pulse)
        glBegin(GL_QUADS)
        for gi, s in enumerate(sim.gsmoke):
            if s > 0.5 and g.geoms[gi][2] in ('corr', 'door', 'lobby', 'flat'):
                a, b, k = g.geoms[gi]
                ax, ay, az = g.pos(a)
                bx, by, bz = g.pos(b)
                dx, dz = bx - ax, bz - az
                L = math.hypot(dx, dz) or 1.0
                nx, nz = -dz / L * 1.6, dx / L * 1.6
                yy = min(ay, by) + 0.07
                glVertex3f(ax + nx, yy, az + nz); glVertex3f(ax - nx, yy, az - nz)
                glVertex3f(bx - nx, yy, bz - nz); glVertex3f(bx + nx, yy, bz + nz)
                danger.append((0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz)))
        glEnd()
        # --- green arrows
        glColor4f(0.1, 1.0, 0.3, 0.92)
        glBegin(GL_TRIANGLES)
        ph = (t * 0.9) % 1.0
        spacing = 2.4
        for gi, edges in self.geom_edges.items():
            if sim.gsmoke[gi] > 0.55:
                continue
            e = None
            for cand in edges:
                if sim.D[cand.a] < INF and sim.D[cand.b] < sim.D[cand.a] - 0.4:
                    e = cand
            if e is None:
                continue
            ax, ay, az = g.pos(e.a)
            bx, by, bz = g.pos(e.b)
            dx, dz = bx - ax, bz - az
            L = math.hypot(dx, dz)
            L3 = e.length
            if L < 0.3:
                continue
            fx, fz = dx / L, dz / L
            sx, sz = -fz, fx
            nA = max(1, int(L3 / spacing))
            for k in range(nA):
                u = (k + ph) / nA
                px, py, pz = ax + dx * u, ay + (by - ay) * u + 0.1, az + dz * u
                for (p0, p1, p2) in (((0.0, 0.5), (-0.38, -0.05), (0.38, -0.05)),
                                     ((-0.11, -0.05), (-0.11, -0.5), (0.11, -0.05)),
                                     ((0.11, -0.05), (-0.11, -0.5), (0.11, -0.5))):
                    for (q0, q1) in (p0, p1, p2):
                        glVertex3f(px + fx * q1 + sx * q0, py, pz + fz * q1 + sz * q0)
        # outdoor arrows (exit -> assembly point)
        for path in sim.out_paths.values():
            pts = path
            for i in range(len(pts) - 1):
                ax, az = pts[i]
                bx, bz = pts[i + 1]
                dx, dz = bx - ax, bz - az
                L = math.hypot(dx, dz)
                if L < 0.5:
                    continue
                fx, fz = dx / L, dz / L
                sx, sz = -fz, fx
                nA = max(1, int(L / 3.0))
                for k in range(nA):
                    u = (k + ph) / nA
                    px, pz = ax + dx * u, az + dz * u
                    for (p0, p1, p2) in (((0.0, 0.7), (-0.55, -0.1), (0.55, -0.1)),
                                         ((-0.16, -0.1), (-0.16, -0.7), (0.16, -0.1)),
                                         ((0.16, -0.1), (-0.16, -0.7), (0.16, -0.7))):
                        for (q0, q1) in (p0, p1, p2):
                            glVertex3f(px + fx * q1 + sx * q0, 0.1, pz + fz * q1 + sz * q0)
        glEnd()
        # --- warning triangles + DANGER sign
        glEnable(GL_TEXTURE_2D)
        glDepthMask(GL_FALSE)
        self.tex.bind('warn')
        glColor4f(1, 1, 1, 0.6 + 0.4 * pulse)
        glBegin(GL_QUADS)
        for (x, y, z) in danger[:14]:
            self._billboard(x, y + 2.3, z, 0.45, 0.45, self.right, self.up)
        glEnd()
        self.tex.bind('danger')
        glColor4f(1, 1, 1, 0.5 + 0.5 * pulse)
        glBegin(GL_QUADS); glNormal3f(0, 0, 1)
        y0 = FIRE_FLOOR * FLOOR_H + 2.85
        glTexCoord2f(0, 0); glVertex3f(-23.5, y0, -1.82)
        glTexCoord2f(1, 0); glVertex3f(-21.5, y0, -1.82)
        glTexCoord2f(1, 1); glVertex3f(-21.5, y0 + 0.5, -1.82)
        glTexCoord2f(0, 1); glVertex3f(-23.5, y0 + 0.5, -1.82)
        glEnd()
        glPopAttrib()

    def draw_walls(self, xray):
        """Building shell: opaque at the start, then see-through 'glass dollhouse'."""
        ext_a = lerp(1.0, 0.20, xray)
        int_a = lerp(1.0, 0.30, xray)
        roof_a = lerp(1.0, 0.0, smoothstep(0.0, 0.7, xray))
        glPushAttrib(GL_ENABLE_BIT | GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_CURRENT_BIT)
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        for (lid, a) in ((self.static.L['int'], int_a), (self.static.L['ext'], ext_a), (self.static.L['roof'], roof_a)):
            if a <= 0.01:
                continue
            glDepthMask(GL_TRUE if a > 0.98 else GL_FALSE)
            glColor4f(1, 1, 1, a)
            glCallList(lid)
        glPopAttrib()

    # ------------------------------------------------------------ main draw
    def render(self, eye, right, up, fwd, t, xray):
        self.eye, self.right, self.up, self.fwd = eye, right, up, fwd
        sim, S = self.sim, self.static
        top, hor = self.sky_colors(t)
        glFogfv(GL_FOG_COLOR, (hor[0], hor[1], hor[2], 1.0))
        glFogi(GL_FOG_MODE, GL_EXP2)
        glFogf(GL_FOG_DENSITY, 0.0021)
        glEnable(GL_FOG)
        self.setup_lights(t)
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_NORMALIZE)
        glColor4f(1, 1, 1, 1)
        self.draw_clouds(t)
        # opaque static
        for key in ('campus', 'slabs', 'stairs', 'furn', 'rooftop', 'signs'):
            glColor4f(1, 1, 1, 1)
            glCallList(S.L[key])
        self.draw_building_shadow()
        glDisable(GL_LIGHTING)
        glColor3f(1, 1, 1)
        glCallList(S.L['lamps'])
        glEnable(GL_LIGHTING)
        self.draw_trees(t)
        self.draw_flag(t)
        self.draw_humans(t)
        self.draw_brigade(t)
        self.draw_fire_props(t)
        glDisable(GL_LIGHTING)
        self.draw_exit_signs(t)
        self.draw_alarm_lamps(t)
        glEnable(GL_LIGHTING)
        # translucent
        self.draw_route_system(t)
        self.draw_walls(xray)
        glDisable(GL_LIGHTING)
        self.draw_brigade_fx(t)
        self.particles.draw(self.tex, eye, right, up, fwd, sim)
        self.particles.draw_glow(self.tex, right, up, sim, t)
        glEnable(GL_LIGHTING)
        glDisable(GL_FOG)


# ----------------------------------------------------------------------------
#  CINEMATIC CAMERA DIRECTOR  (fully automatic, smooth blends, dip-to-black cuts)
# ----------------------------------------------------------------------------
class Shot:
    def __init__(self, t0, t1, fn, cut=False, blend=1.8, tau=0.0, name=None):
        self.t0, self.t1, self.fn, self.cut, self.blend, self.tau = t0, t1, fn, cut, blend, tau
        self.name = name


def find_room(sim, f, side, idx):
    return [r for r in sim.lay.rooms if r.floor == f and r.side == side and r.idx == idx][0]


class CameraDirector:
    def __init__(self, sim):
        self.sim = sim
        rS = find_room(sim, 2, 'S', 2)           # classroom shot
        rN = find_room(sim, 1, 'N', 1)           # reaction shot (next to the lab)
        walker = [h for h in sim.students if h.room is None and h.floor == 1][0]
        tracked = find_room(sim, 2, 'N', 2).students[0]   # second-floor student we follow down the stairs
        self.tracked = tracked

        def hp(h, dy=1.2):
            return (h.x, h.y + dy, h.z)

        def orbit(cx, cz, r, h, a):
            return (cx + r * math.sin(a), h, cz + r * math.cos(a))

        def behind(h, dist, up, look):
            dx, dz = math.sin(h.heading), math.cos(h.heading)
            return ((h.x - dx * dist), h.y + up, (h.z - dz * dist)), (h.x + dx * look, h.y + 1.25, h.z + dz * look)

        def s1(u, t):
            return orbit(0, 12, lerp(150, 108, u), lerp(95, 58, u), lerp(0.95, -0.35, smoother(u))), (0, 6, 10), 50

        def s2(u, t):
            return lerp3((-72, 24, 64), (42, 19, 58), smoother(u)), (0, 7, 0), 48

        def s3(u, t):
            y = rS.y
            return (rS.xc - 6.7 + 1.6 * u, y + 2.45, rS.z0 + 0.7), (rS.xc + 0.5 + 1.0 * u, y + 1.1, 6.2), 62

        def s4(u, t):
            e, tg = behind(walker, 3.4, 1.7, 2.5)
            e = (clamp(e[0], -28.8, 28.8), e[1], clamp(e[2], -1.5, 1.5))
            return e, tg, 62

        def s5(u, t):
            return lerp3((-38, 9, 44), (38, 12, 40), smoother(u)), (0, 5.5, 0), 52

        def s6(u, t):
            return lerp3((-23.0, 5.9, -4.4), (-24.6, 5.6, -5.0), u), (FIRE_POS[0], FIRE_POS[1] + 1.2, FIRE_POS[2]), 55

        def s7(u, t):
            return lerp3((-8.0, 5.8, 0.9), (-12.0, 5.7, 0.6), u), (-22.0, 5.6, -1.2), 66

        def s8(u, t):
            y = rN.y
            return lerp3((rN.xc + 6.6, y + 2.6, -8.2), (rN.xc + 6.0, y + 2.3, -7.6), u), (rN.xc - 1.0, y + 1.0, -3.4), 64

        def s9(u, t):
            return lerp3((1.0, 5.9, 0.9), (-2.5, 5.8, 1.0), u), (-7.5, 5.1, -1.4), 62

        def s10(u, t):
            h = tracked
            e, tg = behind(h, 3.6, 1.8, 2.4)
            return e, tg, 62

        def stair_eye(y, z0, z1, u):
            sx = 1.0 if tracked.x >= 0 else -1.0
            return (sx * 35.0, y, lerp(z0, z1, u))

        def s11(u, t):
            return stair_eye(9.8, -4.5, -1.0, u), hp(tracked, 0.9), 66

        def s12(u, t):
            return stair_eye(5.9, -4.5, -2.0, u), hp(tracked, 0.9), 66

        def s13(u, t):
            return lerp3((-3.0, 5.9, 0.9), (-6.0, 5.8, 1.1), u), (-19.0, 5.0, -0.5), 66

        def s14(u, t):
            return lerp3((-30, 40, 30), (30, 42, 28), smoother(u)), (0, 6, 0), 55

        def s15(u, t):
            return lerp3((49, 2.4, -7), (47, 2.2, -5), u), (38, 1.4, 0), 60

        def s16(u, t):
            return lerp3((22, 3.5, 28), (28, 3.5, 30), u), (39, 1.2, 6), 55

        def s17(u, t):
            return orbit(0, 27, lerp(24, 20, u), lerp(5, 8, u), lerp(0.2, 1.3, smoother(u))), (0, 1.8, 26), 52

        def s18(u, t):
            return lerp3((12, 2.4, 21), (-10, 2.6, 22), smoother(u)), (0, 1.6, 30), 50

        def s19(u, t):
            return orbit(0, 8, lerp(105, 78, u), lerp(62, 86, u), lerp(0.5, -0.9, smoother(u))), lerp3((-14, 12, -4), (0, 6, 12), u), 50

        self.shots = [
            Shot(0, 9, s1), Shot(9, 16, s2, blend=3.5),
            Shot(16, 24, s3, cut=True), Shot(24, 31, s4, cut=True, tau=0.30), Shot(31, 40, s5, cut=True),
            Shot(40, 45, s6, cut=True), Shot(45, 48, s7, blend=1.0),
            Shot(48, 55, s8, cut=True), Shot(55, 62, s9, blend=1.2),
            Shot(62, 67, s10, cut=True, tau=0.30), Shot(67, 75, s11, cut=True, tau=0.30), Shot(75, 82, s12, cut=True, tau=0.30),
            Shot(82, 88, s13, cut=True), Shot(88, 94, s14, cut=True),
            Shot(94, 101, s15, cut=True), Shot(101, 108, s16, cut=True),
            Shot(108, 120, s17, cut=True), Shot(120, 132, s18, blend=2.5),
            Shot(132, T_END, s19, cut=True),
        ]
        self.state = None
        self.last_k = -1
        self.cut_name, self.cut_t0, self.last_cut = None, 0.0, None

        # ---------------- fire-brigade cut-aways (they play ON TOP of the normal edit; the evacuation keeps running)
        brig = sim.brigade
        ltch = find_room(sim, FIRE_FLOOR, 'N', 0).teacher          # the lecturer in the burning chemistry lab

        def c1(u, t):                                               # lecturer phones the fire station
            fx, fz = math.sin(ltch.heading), math.cos(ltch.heading)
            lx, lz = -math.cos(ltch.heading), math.sin(ltch.heading)     # his left side (phone hand)
            e = (ltch.x + fx * 1.7 + lx * 1.0, ltch.y + lerp(1.6, 1.75, u), ltch.z + fz * 1.7 + lz * 1.0)
            return e, (ltch.x, ltch.y + 1.5, ltch.z), 50

        def c2(u, t):                                               # fire engine rolls out of the station
            return lerp3((-314.0, 3.4, 63.0), (-318.0, 3.6, 58.0), u), (brig.x, 1.8, brig.z), 52

        def c3(u, t):                                               # chase shot on the main road
            fx, fz = math.sin(brig.heading), math.cos(brig.heading)
            rx, rz = math.cos(brig.heading), -math.sin(brig.heading)
            d = lerp(15.0, 10.0, u)
            e = (brig.x - fx * d + rx * 6.5, 4.4, brig.z - fz * d + rz * 6.5)
            return e, (brig.x + fx * 5.0, 1.8, brig.z + fz * 5.0), 55

        def c4(u, t):                                               # engine arrives behind the lab wing
            return lerp3((-45.0, 2.8, -26.0), (-40.0, 3.4, -24.5), u), (brig.x + 2.0, 1.7, brig.z), 55

        def c5(u, t):                                               # water jets on the burning lab
            return lerp3((-53.0, 3.4, -11.0), (-47.0, 5.2, -13.5), u), lerp3((-29.0, 4.3, -11.0), (-27.5, 5.0, -9.5), u), 58

        def c6(u, t):                                               # fire under control
            return lerp3((-12.0, 9.5, -34.0), (-17.0, 11.0, -31.0), u), (-29.0, 4.2, -12.0), 55

        tB = brig.time_at_x(-150.0)
        self.cuts = []
        if BRIGADE_CUTAWAYS:
            self.cuts = [
                Shot(T_CALL - 0.2, T_CALL + 2.4, c1, cut=True, tau=0.25, name="SCENE 3B - LECTURER ALERTS THE FIRE STATION"),
                Shot(T_CALL + 2.4, T_DISPATCH + 3.2, c2, cut=True, tau=0.12, name="SCENE 3C - FIRE ENGINE DISPATCHED"),
                Shot(tB - 1.2, tB + 2.8, c3, cut=True, tau=0.12, name="SCENE 5A - FIRE ENGINE RACES TO THE CAMPUS"),
                Shot(brig.t_park - 3.0, brig.t_park + 2.2, c4, cut=True, tau=0.15, name="SCENE 6A - FIRE ENGINE ARRIVES AT THE COLLEGE"),
                Shot(brig.t_spray, brig.t_spray + 5.0, c5, cut=True, name="SCENE 6B - FIREFIGHTERS CONTROL THE FIRE"),
                Shot(brig.t_out - 3.0, brig.t_out + 0.8, c6, cut=True, name="SCENE 7A - FIRE UNDER CONTROL"),
            ]

    def index(self, t):
        k = 0
        for i, s in enumerate(self.shots):
            if t >= s.t0:
                k = i
        return k

    def pose(self, t, dt):
        """Cut-aways (fire brigade) override the normal edit while they play."""
        cw = None
        for c in self.cuts:
            if c.t0 <= t < c.t1:
                cw = c
                break
        if cw is not None:
            u = clamp((t - cw.t0) / max(1e-3, cw.t1 - cw.t0))
            eye, tgt, fov = cw.fn(u, t)
            fade = max(1.0 - smoothstep(0.0, 0.35, t - cw.t0), 1.0 - clamp((cw.t1 - t) / 0.35))
            if self.last_cut is not cw or self.state is None:
                self.state = [eye, tgt, fov]
            else:
                a = 1.0 - math.exp(-dt / cw.tau) if (cw.tau > 0 and dt > 0) else 1.0
                self.state = [lerp3(self.state[0], eye, a), lerp3(self.state[1], tgt, a), lerp(self.state[2], fov, a)]
            self.last_cut = cw
            self.cut_name, self.cut_t0 = cw.name, cw.t0
            return self.state[0], self.state[1], self.state[2], fade
        self.cut_name = None
        if self.last_cut is not None:                  # first frame after a cut-away: snap back to the normal edit
            self.last_cut = None
            self.state = None
        e, g, f, fade = self._pose_main(t, dt)
        for c in self.cuts:
            if 0.0 <= t - c.t1 < 0.35:
                fade = max(fade, 1.0 - (t - c.t1) / 0.35)
        return e, g, f, fade

    def _pose_main(self, t, dt):
        k = self.index(t)
        s = self.shots[k]
        u = clamp((t - s.t0) / max(1e-3, s.t1 - s.t0))
        eye, tgt, fov = s.fn(u, t)
        if k > 0 and not s.cut and (t - s.t0) < s.blend:
            pe, pt, pf = self.shots[k - 1].fn(1.0, t)
            b = smoother((t - s.t0) / s.blend)
            eye, tgt, fov = lerp3(pe, eye, b), lerp3(pt, tgt, b), lerp(pf, fov, b)
        fade = 0.0
        if s.cut:
            fade = max(fade, 1.0 - smoothstep(0.0, 0.45, t - s.t0))
        if k + 1 < len(self.shots) and self.shots[k + 1].cut:
            fade = max(fade, 1.0 - clamp((s.t1 - t) / 0.45))
        if self.state is None or (k != self.last_k and s.cut):
            self.state = [eye, tgt, fov]
        else:
            a = 1.0 - math.exp(-dt / s.tau) if (s.tau > 0 and dt > 0) else 1.0
            self.state = [lerp3(self.state[0], eye, a), lerp3(self.state[1], tgt, a), lerp(self.state[2], fov, a)]
        self.last_k = k
        return self.state[0], self.state[1], self.state[2], fade


# ----------------------------------------------------------------------------
#  HUD / EMERGENCY UI / ROUTE MAP
# ----------------------------------------------------------------------------
class Hud:
    def __init__(self, textcache):
        self.tc = textcache
        self.show = True

    def begin(self, w, h):
        glPushAttrib(GL_ENABLE_BIT | GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_CURRENT_BIT | GL_LINE_BIT | GL_POINT_BIT)
        glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity()
        glOrtho(0, w, h, 0, -1, 1)
        glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity()
        for cap in (GL_DEPTH_TEST, GL_LIGHTING, GL_FOG, GL_CULL_FACE, GL_TEXTURE_2D):
            glDisable(cap)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_FALSE)

    def end(self):
        glMatrixMode(GL_PROJECTION); glPopMatrix()
        glMatrixMode(GL_MODELVIEW); glPopMatrix()
        glPopAttrib()

    def rect(self, x, y, w, h, c):
        glDisable(GL_TEXTURE_2D)
        glColor4f(*c)
        glBegin(GL_QUADS)
        glVertex2f(x, y); glVertex2f(x + w, y); glVertex2f(x + w, y + h); glVertex2f(x, y + h)
        glEnd()

    def text(self, s, x, y, size, color=(255, 255, 255), anchor='l', alpha=1.0, bold=True):
        tid, tw, th = self.tc.get(s, max(8, int(size)), tuple(color), bold)
        if anchor == 'c':
            x -= tw / 2
        elif anchor == 'r':
            x -= tw
        glEnable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, tid)
        glColor4f(1, 1, 1, alpha)
        glBegin(GL_QUADS)
        glTexCoord2f(0, 0); glVertex2f(x, y)
        glTexCoord2f(1, 0); glVertex2f(x + tw, y)
        glTexCoord2f(1, 1); glVertex2f(x + tw, y + th)
        glTexCoord2f(0, 1); glVertex2f(x, y + th)
        glEnd()
        glDisable(GL_TEXTURE_2D)
        return th

    def scene_name(self, t):
        name = SCENES[0][1]
        t0 = 0.0
        for (ts, nm) in SCENES:
            if t >= ts:
                name, t0 = nm, ts
        return name, t0

    def draw(self, w, h, t, sim, fade, fps, cut=None):
        s = h / 720.0
        brg = sim.brigade
        bar = int(0.055 * h)
        self.begin(w, h)
        total, evac, inside, asm = sim.counts()
        tt, ta = sim.teacher_counts()
        pct = 100.0 * evac / max(1, total)
        done = sim.complete_t is not None
        final_t = SCENES[-1][0]
        if self.show:
            # ---------- title / scene name (top-left)
            nm, t0 = self.scene_name(t)
            if cut:
                nm, t0 = cut
            self.rect(0, bar, 470 * s, 74 * s, (0, 0, 0, 0.45))
            self.text("SAFEROUTE 3D", 18 * s, bar + 6 * s, 30 * s, (255, 255, 255))
            self.text(nm, 18 * s, bar + 44 * s, 17 * s, (255, 210, 80))
            # ---------- status (top-right)
            fire_on = t >= T_FIRE
            lines = [("FIRE DETECTION", "ACTIVE - FIRE DETECTED" if sim.detected else ("MONITORING" if not fire_on else "SENSING SMOKE..."),
                      (255, 70, 60) if sim.detected else (120, 230, 140)),
                     ("ALARM", "SOUNDING" if sim.alarm_t is not None else "STANDBY", (255, 70, 60) if sim.alarm_t is not None else (120, 230, 140)),
                     ("EVACUATION", "COMPLETE" if done else ("IN PROGRESS" if sim.detected else "STANDBY"),
                      (120, 255, 150) if done else ((255, 190, 60) if sim.detected else (200, 200, 200)))]
            if brg.phase == 'standby':
                lines.append(("FIRE BRIGADE", "STANDBY", (200, 200, 200)))
            elif brg.phase == 'alerted':
                lines.append(("FIRE BRIGADE", "ALERTED", (255, 190, 60)))
            elif brg.phase == 'enroute':
                lines.append(("FIRE BRIGADE", "EN ROUTE - ETA %d s" % math.ceil(max(0.0, brg.t_park - t)), (255, 190, 60)))
            elif brg.phase == 'onsite':
                lines.append(("FIRE BRIGADE", "ON SITE", (255, 150, 60)))
            elif brg.phase == 'controlling':
                lines.append(("FIRE BRIGADE", "SPRAYING - FIRE %d%%" % int(round(100.0 * (1.0 - brg.control))), (255, 110, 60)))
            else:
                lines.append(("FIRE BRIGADE", "FIRE CONTROLLED", (120, 255, 150)))
            pw = 330 * s
            self.rect(w - pw - 14 * s, bar + 6 * s, pw, 107 * s, (0, 0, 0, 0.5))
            for i, (a, b, c) in enumerate(lines):
                yy = bar + 12 * s + i * 25 * s
                self.text(a + ":", w - pw - 4 * s, yy, 16 * s, (200, 210, 225), 'l', 1.0, False)
                self.text(b, w - 24 * s, yy, 16 * s, c, 'r')
            # ---------- headcount panel (bottom-left)
            if t >= 16.0:
                ph = 178 * s
                py = h - bar - ph - 12 * s
                self.rect(14 * s, py, 330 * s, ph, (0, 0, 0, 0.55))
                self.text("EVACUATION HEADCOUNT", 26 * s, py + 6 * s, 17 * s, (255, 210, 80))
                rows = [("TOTAL STUDENTS", total, (255, 255, 255)), ("EVACUATED (OUT OF BUILDING)", evac, (120, 255, 150)),
                        ("STILL INSIDE", inside, (255, 120, 100) if inside else (200, 200, 200)),
                        ("SAFE AT ASSEMBLY POINT", asm, (120, 220, 255))]
                for i, (a, v, c) in enumerate(rows):
                    yy = py + 34 * s + i * 22 * s
                    self.text(a, 26 * s, yy, 14 * s, (210, 215, 225), 'l', 1.0, False)
                    self.text(str(v), 330 * s, yy, 15 * s, c, 'r')
                by = py + 126 * s
                self.rect(26 * s, by, 300 * s, 16 * s, (1, 1, 1, 0.18))
                self.rect(26 * s, by, 300 * s * pct / 100.0, 16 * s, (0.2, 0.9, 0.35, 0.95))
                self.text("%.0f%% EVACUATED" % pct, 176 * s, by - 1 * s, 14 * s, (255, 255, 255), 'c')
                self.text("TEACHERS AT ASSEMBLY %d/%d   |   REROUTED %d" % (ta, tt, sim.rerouted_people), 26 * s, by + 22 * s, 12 * s, (190, 200, 215), 'l', 1.0, False)
            # ---------- route map (bottom-right)
            if t >= 16.0:
                self.route_map(w, h, s, bar, sim, t)
            # ---------- banners
            if sim.alarm_t is not None and not done:
                dtA = t - sim.alarm_t
                if dtA < 14.0:
                    fl = 0.5 + 0.5 * math.sin(dtA * 8.0)
                    self.rect(0, h * 0.14, w, 62 * s, (0.75, 0.04, 0.04, 0.55 + 0.25 * fl))
                    self.text("FIRE DETECTED - EVACUATE IMMEDIATELY", w / 2, h * 0.14 + 8 * s, 42 * s, (255, 255, 255), 'c')
                else:
                    self.rect(w / 2 - 250 * s, bar + 6 * s, 500 * s, 36 * s, (0.7, 0.05, 0.05, 0.7))
                    self.text("FIRE ALARM ACTIVE - EVACUATION IN PROGRESS", w / 2, bar + 11 * s, 20 * s, (255, 255, 255), 'c')
            tc = t - T_CALL
            if -0.2 < tc < 6.0:
                self.rect(w / 2 - 330 * s, h * 0.14 + 70 * s, 660 * s, 40 * s, (0.05, 0.25, 0.6, 0.78))
                self.text("LECTURER CALLING FIRE STATION  -  112" if tc < 2.5 else "ALERT SENT  -  FIRE ENGINE DISPATCHED",
                          w / 2, h * 0.14 + 76 * s, 24 * s, (255, 255, 255), 'c')
            if 0.0 <= t - brg.t_park < 4.5:
                self.rect(w / 2 - 330 * s, h * 0.14 + 70 * s, 660 * s, 40 * s, (0.75, 0.45, 0.02, 0.78))
                self.text("FIRE ENGINE ON SITE  -  CREW DEPLOYING HOSES", w / 2, h * 0.14 + 76 * s, 24 * s, (255, 255, 255), 'c')
            if 0.0 <= t - brg.t_out < 7.0:
                a = smoothstep(brg.t_out, brg.t_out + 0.8, t)
                self.rect(w / 2 - 330 * s, h * 0.14 + 70 * s, 660 * s, 40 * s, (0.05, 0.5, 0.18, 0.78 * a))
                self.text("FIRE UNDER CONTROL  -  FIRE BRIGADE SUCCESS", w / 2, h * 0.14 + 76 * s, 24 * s, (255, 255, 255), 'c', a)
            if done and t < final_t + 12.0:
                a = smoothstep(sim.complete_t, sim.complete_t + 1.0, t)
                self.rect(0, h * 0.14, w, 62 * s, (0.05, 0.5, 0.18, 0.7 * a))
                self.text("ALL STUDENTS SUCCESSFULLY EVACUATED", w / 2, h * 0.14 + 8 * s, 42 * s, (255, 255, 255), 'c', a)
            # ---------- scene caption
            if 0.3 < t - t0 < 4.0 and t > 2.0:
                a = smoothstep(0.3, 1.0, t - t0) * (1.0 - smoothstep(3.0, 4.0, t - t0))
                self.text(nm, w / 2, h * 0.80, 30 * s, (255, 255, 255), 'c', a)
        # ---------- intro titles
        if t < 16.0:
            a = smoothstep(1.0, 2.2, t) * (1.0 - smoothstep(6.5, 8.0, t))
            if a > 0.01:
                self.text("SAFEROUTE 3D", w / 2, h * 0.30, 110 * s, (255, 255, 255), 'c', a)
                self.text("SMART CAMPUS FIRE EVACUATION SYSTEM", w / 2, h * 0.30 + 128 * s, 34 * s, (255, 210, 80), 'c', a)
            a2 = smoothstep(9.0, 10.0, t) * (1.0 - smoothstep(14.5, 15.8, t))
            if a2 > 0.01:
                self.rect(0, h * 0.78 - 8 * s, w, 70 * s, (0.05, 0.12, 0.35, 0.65 * a2))
                self.text("SMART CAMPUS COLLEGE", w / 2, h * 0.78, 46 * s, (255, 255, 255), 'c', a2)
        # ---------- final statistics + end titles
        if t >= final_t + 3.0:
            a = smoothstep(final_t + 3.0, final_t + 5.0, t)
            self.rect(w / 2 - 260 * s, h * 0.20, 520 * s, 262 * s, (0, 0, 0, 0.6 * a))
            self.text("FINAL EVACUATION STATISTICS", w / 2, h * 0.20 + 10 * s, 24 * s, (255, 210, 80), 'c', a)
            st = [("Students evacuated", "%d / %d" % (evac, total)), ("Students still inside", str(inside)),
                  ("Students at assembly point", "%d / %d" % (asm, total)), ("Teachers at assembly point", "%d / %d" % (ta, tt)),
                  ("Evacuation completed in", ("%.0f s after alarm" % (sim.complete_t - sim.alarm_t)) if done else "in progress"),
                  ("Fire brigade on site", "%.0f s after the call" % (brg.t_park - T_CALL)),
                  ("Lab fire", "UNDER CONTROL" if brg.control >= 1.0 else "BURNING"),
                  ("Final status", "ALL SAFE" if (done and inside == 0) else "IN PROGRESS")]
            for i, (a_, b_) in enumerate(st):
                yy = h * 0.20 + 46 * s + i * 25 * s
                self.text(a_, w / 2 - 240 * s, yy, 17 * s, (215, 220, 230), 'l', a, False)
                self.text(b_, w / 2 + 240 * s, yy, 17 * s, (120, 255, 150), 'r', a)
        ft = T_END - 14.0
        if t >= ft:
            a = smoothstep(ft, ft + 2.5, t)
            self.rect(0, 0, w, h, (0, 0, 0, 0.55 * a))
            self.text("SAFEROUTE 3D", w / 2, h * 0.30, 120 * s, (255, 255, 255), 'c', a)
            self.text("SMART CAMPUS FIRE EVACUATION SYSTEM", w / 2, h * 0.30 + 140 * s, 40 * s, (255, 210, 80), 'c', smoothstep(ft + 1.5, ft + 4.0, t))
            self.text("STUDENT SAFETY - OUR PRIORITY", w / 2, h * 0.30 + 200 * s, 34 * s, (140, 235, 170), 'c', smoothstep(ft + 3.5, ft + 6.0, t))
        # ---------- letterbox, fades
        self.rect(0, 0, w, bar, (0, 0, 0, 1))
        self.rect(0, h - bar, w, bar, (0, 0, 0, 1))
        f = max(fade, 1.0 - smoothstep(0.0, 1.2, t), smoothstep(T_END - 1.4, T_END, t))
        if f > 0.001:
            self.rect(0, 0, w, h, (0, 0, 0, clamp(f)))
        self.end()

    def route_map(self, w, h, s, bar, sim, t):
        g = sim.graph
        pw = 300 * s
        sc = (pw - 20 * s) / 72.0
        strip = 18.0 * sc
        gap = 6 * s
        ph = 3 * strip + 2 * gap + 34 * s
        x0 = w - pw - 14 * s
        y0 = h - bar - ph - 12 * s
        self.rect(x0, y0, pw, ph, (0, 0, 0, 0.58))
        self.text("EVACUATION ROUTE MAP", x0 + pw / 2, y0 + 4 * s, 15 * s, (255, 210, 80), 'c')
        pulse = 0.5 + 0.5 * math.sin(t * 6.0)

        def P(f, x, z):
            ys = y0 + 28 * s + (2 - f) * (strip + gap)
            return x0 + 10 * s + (x + 36.0) * sc, ys + (z + 9.0) * sc

        for f in range(3):
            ax, ay = P(f, -36.0, -9.0)
            self.rect(ax, ay, 72 * sc, strip, (0.12, 0.14, 0.2, 0.9))
            cx, cy = P(f, -30.0, -2.0)
            self.rect(cx, cy, 60 * sc, 4 * sc, (0.3, 0.33, 0.4, 0.9))
            for sx in (-36.0, 30.0):
                bx, by = P(f, sx, -9.0)
                self.rect(bx, by, 6 * sc, strip, (0.2, 0.28, 0.4, 0.9))
            self.text("GF" if f == 0 else ("1F" if f == 1 else "2F"), ax + 3 * s, ay + 1 * s, 12 * s, (230, 230, 240))
            if f == 0:
                for (n, ex, ey, ez, nx, nz) in g.exit_doors:
                    if g.kind[n] == 'exitdoor':
                        qx, qy = P(0, ex, ez)
                        self.rect(qx - 3 * s, qy - 3 * s, 6 * s, 6 * s, (0.2, 1.0, 0.4, 1.0))
        # arrows / danger on the plan
        glDisable(GL_TEXTURE_2D)
        glLineWidth(max(1.0, 2.0 * s))
        glBegin(GL_LINES)
        for gi, (a, b, k) in enumerate(g.geoms):
            if k == 'room':
                continue
            f = int(round(min(g.py[a], g.py[b]) / FLOOR_H + 0.01))
            f = max(0, min(2, f))
            ax, ay = P(f, g.px[a], g.pz[a])
            bx, by = P(f, g.px[b], g.pz[b])
            if sim.gsmoke[gi] > 0.5:
                glColor4f(1.0, 0.15, 0.1, 0.5 + 0.5 * pulse)
            elif sim.detected:
                dA, dB = sim.D[a], sim.D[b]
                if abs(dA - dB) < 0.4:
                    continue
                glColor4f(0.2, 1.0, 0.4, 0.9)
            else:
                continue
            glVertex2f(ax, ay); glVertex2f(bx, by)
        glEnd()
        # fire + people
        if sim.fire_i > 0.0:
            fx, fy = P(FIRE_FLOOR, FIRE_POS[0], FIRE_POS[2])
            r = (4 + 4 * pulse) * s
            self.rect(fx - r, fy - r, 2 * r, 2 * r, (1.0, 0.3, 0.05, 0.95))
        glPointSize(max(2.0, 3.5 * s))
        glBegin(GL_POINTS)
        for hm in sim.humans:
            if not hm.inside:
                continue
            f = max(0, min(2, int(round(hm.y / FLOOR_H))))
            px, py = P(f, hm.x, hm.z)
            if hm.role == 'teacher':
                glColor4f(0.3, 0.9, 1.0, 1.0)
            else:
                glColor4f(1.0, 1.0, 0.6, 1.0)
            glVertex2f(px, py)
        glEnd()
        glLineWidth(1.0)
        glPointSize(1.0)


# ----------------------------------------------------------------------------
#  MP4 RECORDER  (ffmpeg pipe -> libx264, falls back to OpenCV)
# ----------------------------------------------------------------------------
class Recorder:
    def __init__(self):
        self.proc = None
        self.cv = None
        self.path = None
        self.frames = 0
        self.w = self.h = 0

    @property
    def active(self):
        return self.proc is not None or self.cv is not None

    def start(self, path, w, h, fps):
        self.path, self.w, self.h, self.frames = path, w, h, 0
        ff = shutil.which("ffmpeg")
        if not ff:
            try:
                import imageio_ffmpeg
                ff = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ff = None
        if ff:
            cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (w, h),
                   "-r", str(fps), "-i", "-", "-vf", "vflip", "-an", "-c:v", "libx264", "-preset", "medium",
                   "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
            try:
                self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
                print("[record] ffmpeg started -> %s" % path)
                return True
            except Exception as ex:
                print("[record] ffmpeg failed to start (%s), trying OpenCV" % ex)
        try:
            import cv2
            self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if self.cv.isOpened():
                print("[record] OpenCV writer started -> %s" % path)
                return True
        except Exception as ex:
            print("[record] OpenCV unavailable: %s" % ex)
        self.cv = None
        print("[record] No MP4 encoder found. Install ffmpeg (winget install Gyan.FFmpeg) or: pip install opencv-python")
        return False

    def capture(self):
        if not self.active:
            return
        glPixelStorei(GL_PACK_ALIGNMENT, 1)
        data = glReadPixels(0, 0, self.w, self.h, GL_RGB, GL_UNSIGNED_BYTE)
        if isinstance(data, np.ndarray):
            data = data.tobytes()
        try:
            if self.proc is not None:
                self.proc.stdin.write(data)
            else:
                arr = np.frombuffer(data, np.uint8).reshape(self.h, self.w, 3)
                self.cv.write(np.ascontiguousarray(arr[::-1, :, ::-1]))
            self.frames += 1
        except Exception as ex:
            print("[record] write failed: %s" % ex)
            self.stop()

    def stop(self):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=120)
            except Exception:
                pass
            self.proc = None
            print("[record] saved %s (%d frames)" % (self.path, self.frames))
        if self.cv is not None:
            self.cv.release()
            self.cv = None
            print("[record] saved %s (%d frames)" % (self.path, self.frames))


# ----------------------------------------------------------------------------
#  ALARM SOUND (generated, no audio files needed)
# ----------------------------------------------------------------------------
class Siren:
    def __init__(self, enabled=True, kind='alarm'):
        self.snd = None
        self.ch = None
        self.playing = False
        if not enabled:
            return
        try:
            sr = 22050
            pygame.mixer.init(frequency=sr, size=-16, channels=1, buffer=512)
            if kind == 'engine':                       # rising / falling fire-engine wail
                t = np.arange(int(sr * 2.0)) / sr
                f = 700.0 + 380.0 * (0.5 - 0.5 * np.cos(TAU * 0.5 * t))
                wave = np.sin(np.cumsum(TAU * f / sr)) * 0.26
            else:                                      # two-tone building fire alarm
                t = np.arange(int(sr * 1.6)) / sr
                f = np.where((t * 2.5) % 1.0 < 0.5, 880.0, 1180.0)
                wave = np.sin(np.cumsum(TAU * f / sr)) * 0.30
            self.snd = pygame.mixer.Sound(buffer=(wave * 32767).astype(np.int16).tobytes())
        except Exception as ex:
            print("[audio] disabled (%s)" % ex)
            self.snd = None

    def update(self, on, vol=1.0):
        if self.snd is None:
            return
        if on and not self.playing:
            self.ch = self.snd.play(loops=-1)
            self.playing = True
        if on and self.ch is not None:
            try:
                self.ch.set_volume(vol)
            except Exception:
                pass
        elif not on and self.playing:
            self.snd.fadeout(1200)
            self.playing = False


# ----------------------------------------------------------------------------
#  APPLICATION
# ----------------------------------------------------------------------------
class App:
    def __init__(self, args):
        self.args = args
        self.w, self.h = args.size
        self.rec = Recorder()
        self.t = 0.0
        self.paused = False
        self.fps_smooth = 0.0
        self.eye = (0.0, 10.0, 50.0)

    def init_scene(self):
        """Build every GL object. Needs a current OpenGL context."""
        glViewport(0, 0, self.w, self.h)
        glClearColor(0.6, 0.75, 0.9, 1.0)
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)
        glEnable(GL_NORMALIZE)
        glShadeModel(GL_SMOOTH)
        glHint(GL_PERSPECTIVE_CORRECTION_HINT, GL_NICEST)
        gl_helpers_init()
        self.tex = Textures()
        self.sim = Simulation(self.args.seed)
        self.static = StaticScene(self.sim, self.tex)
        self.scene = SceneRenderer(self.sim, self.tex, self.static)
        self.director = CameraDirector(self.sim)
        self.hud = Hud(self.tex.text)
        self.siren = Siren(not self.args.no_audio)
        self.eng_siren = Siren(not self.args.no_audio, 'engine')

    def step(self, dt):
        self.sim.update(dt)
        self.scene.particles.update(dt, self.sim)
        self.t = self.sim.t
        alarm_on = self.sim.alarm_t is not None and self.sim.complete_t is None and self.t < SCENES[-1][0]
        self.siren.update(alarm_on)
        b = self.sim.brigade                           # fire-engine siren gets louder as the camera gets closer
        d = math.hypot(b.x - self.eye[0], b.z - self.eye[2])
        self.eng_siren.update(b.siren_on, clamp(1.15 - d / 220.0, 0.10, 1.0))

    def render(self, dt):
        t = self.t
        eye, tgt, fov, fade = self.director.pose(t, dt)
        self.eye = eye
        aspect = self.w / float(self.h)
        glViewport(0, 0, self.w, self.h)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self.scene.draw_sky(self.w, self.h, t)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(fov, aspect, 0.3, 700.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        gluLookAt(eye[0], eye[1], eye[2], tgt[0], tgt[1], tgt[2], 0.0, 1.0, 0.0)
        f = np.array([tgt[0] - eye[0], tgt[1] - eye[1], tgt[2] - eye[2]], np.float32)
        f /= max(1e-6, float(np.linalg.norm(f)))
        r = np.cross(f, np.array([0, 1, 0], np.float32))
        r /= max(1e-6, float(np.linalg.norm(r)))
        u = np.cross(r, f)
        xray = smoothstep(11.0, 17.0, t)
        self.scene.render(eye, r.astype(np.float32), u.astype(np.float32), f, t, xray)
        cut = (self.director.cut_name, self.director.cut_t0) if self.director.cut_name else None
        self.hud.draw(self.w, self.h, t, self.sim, fade, self.fps_smooth, cut)

    def screenshot(self):
        glPixelStorei(GL_PACK_ALIGNMENT, 1)
        data = glReadPixels(0, 0, self.w, self.h, GL_RGB, GL_UNSIGNED_BYTE)
        if isinstance(data, np.ndarray):
            data = data.tobytes()
        img = Image.frombytes("RGB", (self.w, self.h), data).transpose(Image.FLIP_TOP_BOTTOM)
        name = "saferoute3d_shot_%04d.png" % int(self.t * 10)
        img.save(name)
        print("[screenshot] %s" % name)

    def run(self):
        clock = pygame.time.Clock()
        if self.args.record:
            self.start_recording(self.args.record)
        running = True
        end_hold = 0.0
        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        running = False
                    elif ev.key == pygame.K_SPACE:
                        self.paused = not self.paused
                    elif ev.key == pygame.K_h:
                        self.hud.show = not self.hud.show
                    elif ev.key == pygame.K_s:
                        self.screenshot()
                    elif ev.key == pygame.K_r:
                        if self.rec.active:
                            self.rec.stop()
                        else:
                            self.start_recording("saferoute3d_movie.mp4")
            if self.rec.active:
                dt = 1.0 / FPS                         # fixed step => video is perfectly in sync
            else:
                dt = min(clock.tick(60) / 1000.0, 0.05)
            if not self.paused and self.t < T_END:
                self.step(dt)
            self.render(dt if not self.paused else 0.0)
            if self.rec.active:
                self.rec.capture()
            pygame.display.flip()
            if dt > 0:
                self.fps_smooth = 0.9 * self.fps_smooth + 0.1 * (1.0 / dt)
            if self.t >= T_END:
                end_hold += dt
                if self.rec.active:
                    if end_hold > 1.0:
                        self.rec.stop()
                        if self.args.record:
                            running = False
                elif self.args.exit_at_end and end_hold > 3.0:
                    running = False
            pygame.display.set_caption("SAFEROUTE 3D  |  t=%.1fs  |  %.0f fps%s" %
                                       (self.t, self.fps_smooth, "  |  REC" if self.rec.active else ""))
        self.rec.stop()

    def start_recording(self, path):
        if self.w % 2 or self.h % 2:
            print("[record] window size must be even for H.264; resize with --size 1280x720")
            return
        if self.rec.start(path, self.w, self.h, FPS):
            print("[record] fixed %d fps timeline, recording from movie time t=%.1fs" % (FPS, self.t))


def parse_args():
    ap = argparse.ArgumentParser(description="SafeRoute 3D - Smart Campus fire evacuation movie")
    ap.add_argument("--record", nargs="?", const="saferoute3d_movie.mp4", default=None, metavar="FILE.mp4",
                    help="record the whole movie (fixed 30 fps) to an MP4 and quit when it ends")
    ap.add_argument("--size", default="1280x720", help="window size, e.g. 1920x1080 (must be even)")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--seed", type=int, default=11, help="random seed for the crowd")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--exit-at-end", action="store_true", help="close the window after the final title")
    ap.add_argument("--no-brigade-cuts", action="store_true",
                    help="keep the original camera edit (the fire engine still appears in the world and in the HUD)")
    ap.add_argument("--selftest", action="store_true", help="run the headless logic checks and exit")
    ap.add_argument("--debug-gl", action="store_true", help="enable PyOpenGL error checking (slower)")
    a = ap.parse_args()
    try:
        w, h = [int(v) for v in a.size.lower().split("x")]
    except Exception:
        w, h = 1280, 720
    a.size = (w, h)
    return a


def main():
    args = parse_args()
    if args.no_brigade_cuts:
        globals()['BRIGADE_CUTAWAYS'] = False
    if args.selftest:
        sys.exit(0 if run_selftest() else 1)
    pygame.init()
    flags = pygame.OPENGL | pygame.DOUBLEBUF | (pygame.FULLSCREEN if args.fullscreen else 0)
    try:
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 4)
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
        pygame.display.set_mode(args.size, flags)
    except Exception:
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 0)
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 0)
        pygame.display.set_mode(args.size, flags)
    pygame.display.set_caption("SAFEROUTE 3D")
    try:
        glEnable(GL_MULTISAMPLE)
    except Exception:
        pass
    app = App(args)
    app.w, app.h = pygame.display.get_surface().get_size()
    try:
        app.init_scene()
        app.run()
    finally:
        try:
            app.rec.stop()
        except Exception:
            pass
        pygame.quit()


if __name__ == "__main__":
    main()
