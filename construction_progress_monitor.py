#!/usr/bin/env python3
"""
Construction progress monitor -- visible built-area change in a
marked zone from one fixed camera, versus a baseline.

What it does (pure OpenCV/NumPy pixels, no model file):
    * Structure mask -- pixels that are not open sky/background:
      grey level below a measured threshold (concrete frame,
      formwork, crane steel and shadowed openings are far darker
      than the pale sky in the demo footage) OR strong Canny
      edge pixels (dilated), then morphology (closing bridges
      slab/column gaps, opening drops specks). Measured values
      are documented at the constants below.
    * Marked zone -- a configurable rectangle (--zone
      x0,y0,x1,y1 in the 1280x720 working frame) drawn around
      the structure being built, including some sky above the
      current roofline so growth has somewhere to register.
      BUILT-AREA COVERAGE % = structure-mask pixels inside the
      zone as a percentage of the zone. EDGE DENSITY % = Canny
      edge pixels inside the zone (formwork/slab/column detail
      raises it as floors are added).
    * Baseline -- the first ~1.5 s of a run (or of each loop
      pass) is averaged into a baseline coverage / edge density.
      CHANGE = smoothed coverage minus baseline, in percentage
      points. That is the progress signal: compare today's
      fixed-camera frame against the baseline frame, not against
      a guess.
    * States: BASELINE (learning), STABLE (|change| below the
      change threshold), STRUCTURE CHANGE (change sustained at
      or beyond +/- the threshold, default 2.5 points, for
      1.5 s -- a crane load crossing the zone for a moment does
      not log an event). Every state change is timestamped in
      <output>_events.log with a <output>_summary.txt beside
      the output video.
    * Live board: coverage %, baseline %, change points, edge
      density vs baseline, peak coverage, change-event count
      and a coverage history strip.

Honest limits -- read before trusting a number:
    * Coverage % is VISIBLE BUILT-AREA CHANGE inside one marked
      zone of one camera view. It is NOT surveyed completion,
      not a percentage of the whole building, and not a
      substitute for a quantity surveyor / site inspection.
      Work inside the frame (fit-out, services, curing) is
      invisible to it.
    * The mask is brightness/edge based. Bright sunlit concrete
      can approach sky brightness; dark storm cloud, shadow,
      dust, a crane/load parked in the zone, scaffolding nets
      and neighbouring buildings all count as "structure".
      Thresholds were measured on the demo footage; a different
      site, season or camera needs them checked and the zone
      re-placed.
    * The camera must be FIXED (the whole point of a progress
      camera). Panning, zooming or re-aiming between baseline
      and later frames moves the building inside the zone and
      the change reading moves with it.
    * On a short clip a real building barely changes, so
      STABLE is the correct, honest result. Genuine growth is
      verified in simulation (below), where a structure rises
      through the same pixel pipeline.

Demo calibration (default zone 240,300,960,720): fixed-camera
timelapse of a concrete frame under construction with two
tower cranes; the zone wraps the main frame plus sky above its
roofline. For your own site, place the zone around the
structure plus headroom for the floors still to come, e.g.
--zone 300,150,1000,720.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (a rendered site -- sky, ground, a
                concrete frame growing floor by floor with a
                tower crane -- fed through the SAME mask, zone
                and state logic, judged only from rendered
                pixels; it never reads the simulation's ground
                truth. Simulation is an internal logic check
                only, never a demo of real performance.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python construction_progress_monitor.py --source pick
    python construction_progress_monitor.py
    python construction_progress_monitor.py --source 0
    python construction_progress_monitor.py --source site.mp4 --loop --out demo.mp4
    python construction_progress_monitor.py --simulate --duration 40 --out sim.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.

Author: Abdul Hanan
"""

import argparse
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

WORK_W = 1280
WORK_H = 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
PANEL_W = WORK_W - VIDEO_W          # 320
CANVAS_H = VIDEO_H + STRIP_H        # 720

ANALYSE_EVERY = 3                   # pixel pipeline every 3rd frame

# Default marked zone (x0, y0, x1, y1) in the 1280x720 working
# frame: calibrated for the demo clip (concrete frame centre
# frame, sky above the roofline inside the zone). Re-place it
# around your own structure with --zone.
ZONE_DEFAULT = (240, 300, 960, 720)

# Structure colour/edge test, measured on the demo footage
# (Mixkit 31450, fixed-camera construction timelapse, sampled
# every 2 s over 0-14 s inside the default zone): grey<130
# alone covers 62.0-63.3% of the zone (the concrete frame,
# openings and cranes), while the pale sky and cloud sit well
# above 150. The full mask below (grey<135 OR dilated edges,
# then morphology) reads 66.7-67.5% on the same samples and
# Canny(60,160) after blur gives edge density 4.3-5.2%
# (slab/column/formwork detail). So the mask separates
# structure from sky with the cloud band the closest
# neighbour, and the reading is stable to about +/-0.4 points
# while cranes work -- which is why the change threshold
# below sits at 2.5 points.
STRUCTURE_GREY_MAX = 135
CANNY_LOW, CANNY_HIGH = 60, 160

BASELINE_S = 1.5                    # baseline learning window
COVERAGE_EMA_ALPHA = 0.08           # per analysis round (10/s)
CHANGE_PTS = 2.5                    # sustained |change| = event
CHANGE_CLEAR_PTS = 1.5              # hysteresis exit
SUSTAIN_S = 1.5                     # state enter/leave persistence

STATE_COLOURS = {
    "BASELINE": (0, 220, 255),      # cyan (BGR)
    "STABLE": (60, 230, 120),       # green
    "STRUCTURE CHANGE": (0, 190, 255),  # amber
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def pick_file():
    """Open a file-picker dialog so the user can choose a video."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            path = filedialog.askopenfilename(
                title="Choose a video file",
                filetypes=[("Video files",
                            "*.mp4 *.avi *.mov *.mkv *.webm *.m4v"),
                           ("All files", "*.*")],
            )
        finally:
            root.destroy()
    except Exception:
        return None
    return path or None


def open_source(source):
    """Return a cv2.VideoCapture for a path, webcam index or picker."""
    if source == "pick":
        path = pick_file()
        if not path:
            print("No file chosen. Pass --source <video file> or a "
                  "webcam index (e.g. --source 0).")
            sys.exit(1)
        source = path
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Could not open video source: {source!r}")
        sys.exit(1)
    return cap


def parse_zone(text):
    try:
        parts = [int(p) for p in text.split(",")]
    except ValueError:
        parts = []
    if len(parts) != 4:
        print("--zone must be x0,y0,x1,y1 (pixels, 1280x720 frame)")
        sys.exit(1)
    x0, y0, x1, y1 = parts
    x0 = min(max(x0, 0), WORK_W - 2)
    x1 = min(max(x1, x0 + 1), WORK_W)
    y0 = min(max(y0, 0), WORK_H - 2)
    y1 = min(max(y1, y0 + 1), WORK_H)
    return (x0, y0, x1, y1)


# ---------------------------------------------------------------------------
# Pixel pipeline -- shared by real and simulation modes. Reads
# pixels only; the simulation is judged through this same code.
# ---------------------------------------------------------------------------
def structure_masks(frame):
    """Return (structure mask, edge mask), both 0/255 full-frame.

    Structure = darker-than-sky pixels OR dilated strong edges,
    cleaned by morphology so slab/column gaps bridge and specks
    (birds, distant cloud texture) drop out.
    """
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(grey, (5, 5), 0),
                      CANNY_LOW, CANNY_HIGH)
    dark = (grey < STRUCTURE_GREY_MAX).astype(np.uint8) * 255
    edge_fat = cv2.dilate(
        edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.bitwise_or(dark, edge_fat)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return mask, edges


class ProgressMonitor:
    """Zone coverage / edge density vs baseline, states, events."""

    def __init__(self, zone=ZONE_DEFAULT, change_pts=CHANGE_PTS):
        self.zone = zone
        self.change_pts = change_pts
        self.events = []            # (t, text)
        self.rounds = 0
        self.now = 0.0
        self.mask = np.zeros((WORK_H, WORK_W), dtype=np.uint8)
        self.edges = np.zeros((WORK_H, WORK_W), dtype=np.uint8)
        self.coverage_pct = 0.0     # structure % of the zone
        self.coverage_smooth = None
        self.edge_pct = 0.0         # edge % of the zone
        self.edge_smooth = None
        self.baseline_coverage = None
        self.baseline_edge = None
        self._baseline_until = None
        self._base_cov = []
        self._base_edge = []
        self.change_pts_now = 0.0   # smoothed coverage - baseline
        self.edge_change_pts = 0.0
        self.state = "BASELINE"
        self._candidate = None
        self._candidate_since = None
        self.history = deque(maxlen=600)   # (t, smoothed coverage)
        # Run counters.
        self.change_events = 0
        self.peak_coverage = 0.0
        self._cov_sum = 0.0
        self._cov_n = 0
        self.coverage_min = None
        self._edge_sum = 0.0
        self.state_seconds = {"BASELINE": 0.0, "STABLE": 0.0,
                              "STRUCTURE CHANGE": 0.0}
        self._last_t = None

    def _log(self, t, text):
        self.events.append((t, text))

    def _reset_baseline(self, t):
        self.baseline_coverage = None
        self.baseline_edge = None
        self._baseline_until = t + BASELINE_S
        self._base_cov = []
        self._base_edge = []
        self.coverage_smooth = None
        self.edge_smooth = None
        self.change_pts_now = 0.0
        self.edge_change_pts = 0.0
        self._candidate = None
        self._candidate_since = None
        self.state = "BASELINE"

    def on_loop(self, t):
        """Video wrapped: the scene jumps back, so the baseline
        is relearned (a wrap must not look like the building
        suddenly shrinking/growing). Cumulative counters
        continue; an open change state is closed in the log."""
        if self.state == "STRUCTURE CHANGE":
            self._log(t, "STRUCTURE CHANGE END -- video looped, "
                         "state reset")
        self._reset_baseline(t)
        self._log(t, "LOOP -- video wrapped, baseline relearned")

    def update(self, frame, t):
        self.rounds += 1
        if self._last_t is not None:
            self.state_seconds[self.state] += t - self._last_t
        self._last_t = t
        self.now = t
        if self._baseline_until is None:
            self._reset_baseline(t)
        x0, y0, x1, y1 = self.zone
        self.mask, self.edges = structure_masks(frame)
        zone_mask = self.mask[y0:y1, x0:x1]
        zone_edges = self.edges[y0:y1, x0:x1]
        self.coverage_pct = (100.0 * np.count_nonzero(zone_mask)
                             / zone_mask.size)
        self.edge_pct = (100.0 * np.count_nonzero(zone_edges)
                         / zone_edges.size)

        if self.coverage_smooth is None:
            self.coverage_smooth = self.coverage_pct
            self.edge_smooth = self.edge_pct
        else:
            self.coverage_smooth += COVERAGE_EMA_ALPHA * (
                self.coverage_pct - self.coverage_smooth)
            self.edge_smooth += COVERAGE_EMA_ALPHA * (
                self.edge_pct - self.edge_smooth)
        self.history.append((t, self.coverage_smooth))

        if self.baseline_coverage is None:
            self._base_cov.append(self.coverage_pct)
            self._base_edge.append(self.edge_pct)
            if t >= self._baseline_until and self._base_cov:
                self.baseline_coverage = float(
                    np.mean(self._base_cov))
                self.baseline_edge = float(np.mean(self._base_edge))
                self.state = "STABLE"
                self._log(
                    t, f"BASELINE set -- coverage "
                       f"{self.baseline_coverage:.1f}% of zone, "
                       f"edge density {self.baseline_edge:.1f}%")
        else:
            self.change_pts_now = (self.coverage_smooth
                                   - self.baseline_coverage)
            self.edge_change_pts = (self.edge_smooth
                                    - self.baseline_edge)
            self._update_state(t)

        self._cov_sum += self.coverage_smooth
        self._cov_n += 1
        self._edge_sum += self.edge_smooth
        self.coverage_min = (self.coverage_smooth
                             if self.coverage_min is None
                             else min(self.coverage_min,
                                      self.coverage_smooth))
        self.peak_coverage = max(self.peak_coverage,
                                 self.coverage_smooth)

    def _desired_state(self):
        if self.state == "STRUCTURE CHANGE":
            if abs(self.change_pts_now) >= CHANGE_CLEAR_PTS:
                return "STRUCTURE CHANGE"
            return "STABLE"
        if abs(self.change_pts_now) >= self.change_pts:
            return "STRUCTURE CHANGE"
        return "STABLE"

    def _update_state(self, t):
        desired = self._desired_state()
        if desired == self.state:
            self._candidate = None
            self._candidate_since = None
            return
        if self._candidate != desired:
            self._candidate = desired
            self._candidate_since = t
            return
        if t - self._candidate_since < SUSTAIN_S:
            return
        self.state = desired
        self._candidate = None
        self._candidate_since = None
        if desired == "STRUCTURE CHANGE":
            self.change_events += 1
            direction = ("grew" if self.change_pts_now > 0
                         else "shrank")
            self._log(
                t, f"STRUCTURE CHANGE -- built area {direction} "
                   f"{self.change_pts_now:+.1f} pts vs baseline "
                   f"(coverage {self.coverage_smooth:.1f}% vs "
                   f"{self.baseline_coverage:.1f}%, edge density "
                   f"{self.edge_smooth:.1f}% vs "
                   f"{self.baseline_edge:.1f}%)")
        else:
            self._log(
                t, f"STRUCTURE CHANGE END -> STABLE -- change "
                   f"{self.change_pts_now:+.1f} pts vs baseline")

    def summary(self, duration_s, frames, loop_passes):
        n = max(self._cov_n, 1)
        return {
            "frames": frames,
            "duration_s": round(duration_s, 1),
            "rounds": self.rounds,
            "coverage_mean": round(self._cov_sum / n, 1),
            "coverage_min": round(self.coverage_min or 0.0, 1),
            "coverage_peak": round(self.peak_coverage, 1),
            "coverage_final": round(self.coverage_smooth or 0.0, 1),
            "baseline_coverage": (None if self.baseline_coverage
                                  is None else round(
                                      self.baseline_coverage, 1)),
            "change_final": round(self.change_pts_now, 1),
            "edge_mean": round(self._edge_sum / n, 1),
            "edge_final": round(self.edge_smooth or 0.0, 1),
            "baseline_edge": (None if self.baseline_edge is None
                              else round(self.baseline_edge, 1)),
            "edge_change_final": round(self.edge_change_pts, 1),
            "state_final": self.state,
            "state_seconds": {k: round(v, 1) for k, v in
                              self.state_seconds.items()},
            "change_events": self.change_events,
            "loop_passes": loop_passes,
            "events": self.events,
        }


# ---------------------------------------------------------------------------
# Simulation -- rendered site, same pixel pipeline. Sky, ground,
# a neighbouring finished block, a tower crane, and a concrete
# frame that grows floor by floor inside the default zone, holds,
# then the cycle restarts. 40 s cycle. Judged only from rendered
# pixels: concrete/openings are darker than the sky threshold and
# slab/column edges feed the same edge test as real footage.
# ---------------------------------------------------------------------------
class SiteSim:
    CYCLE_S = 40.0
    # Building top row keyframes (cycle second, top row): the
    # frame starts ~3 floors up and grows to fill most of the
    # zone height, holds, then the cycle resets.
    KEYS = ((0, 560), (5, 560), (30, 350), (38, 350), (40, 350))
    FLOOR_H = 52
    BX0, BX1 = 360, 860             # building columns span
    GROUND_Y = 660

    def __init__(self, w=WORK_W, h=WORK_H, fps=FPS):
        self.w, self.h, self.fps = w, h, fps
        self.t = 0.0
        rng = np.random.default_rng(7)
        self._noise = [rng.integers(0, 256, (h, w, 3),
                                     dtype=np.uint8)
                       for _ in range(8)]
        self._noise_i = 0

    @staticmethod
    def _smoothstep(x):
        x = min(max(x, 0.0), 1.0)
        return x * x * (3 - 2 * x)

    def _top_row(self, ct):
        for (t0, y0), (t1, y1) in zip(self.KEYS, self.KEYS[1:]):
            if t0 <= ct <= t1:
                if t1 == t0:
                    return float(y1)
                frac = self._smoothstep((ct - t0) / (t1 - t0))
                return y0 + frac * (y1 - y0)
        return float(self.KEYS[-1][1])

    def frame(self):
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # Pale sky gradient (grey well above the threshold).
        for y in range(self.GROUND_Y):
            shade = 205 - int(35 * y / self.GROUND_Y)
            img[y, :] = (shade + 18, shade + 6, shade - 12)
        # Slow cloud band.
        cx = int((self.t * 9) % (self.w + 420)) - 210
        cv2.ellipse(img, (cx, 120), (210, 34), 0, 0, 360,
                    (232, 230, 226), -1)
        cv2.ellipse(img, (cx + 150, 96), (140, 26), 0, 0, 360,
                    (238, 236, 232), -1)
        # Ground / site slab (mid grey-brown, below threshold --
        # it sits mostly below the zone, like a real site apron).
        cv2.rectangle(img, (0, self.GROUND_Y), (self.w, self.h),
                      (96, 104, 112), -1)
        # Neighbouring finished block, left, outside the zone.
        cv2.rectangle(img, (40, 300), (215, self.GROUND_Y),
                      (118, 122, 126), -1)
        for wy in range(330, self.GROUND_Y - 30, 56):
            for wx in range(62, 190, 42):
                cv2.rectangle(img, (wx, wy), (wx + 24, wy + 32),
                              (52, 58, 66), -1)
        # Growing concrete frame inside the zone.
        ct = self.t % self.CYCLE_S
        top = int(round(self._top_row(ct)))
        # Shadowed interior first, then slabs and columns.
        cv2.rectangle(img, (self.BX0, top), (self.BX1, self.GROUND_Y),
                      (58, 60, 64), -1)
        floor_top = top
        while floor_top < self.GROUND_Y:
            cv2.rectangle(img, (self.BX0 - 8, floor_top),
                          (self.BX1 + 8, floor_top + 12),
                          (128, 130, 132), -1)
            floor_top += self.FLOOR_H
        for cxp in range(self.BX0, self.BX1 + 1, 100):
            cv2.rectangle(img, (cxp - 9, top), (cxp + 9, self.GROUND_Y),
                          (122, 124, 126), -1)
        # Rebar sticks above the current top slab.
        for rx in range(self.BX0 + 16, self.BX1, 34):
            cv2.line(img, (rx, top), (rx, top - 26), (45, 45, 48), 2)
        # Tower crane right of the building, jib swinging slowly,
        # hook load rising and falling (activity that must NOT
        # by itself log a structure change).
        mast_x = 1010
        cv2.rectangle(img, (mast_x - 10, 190), (mast_x + 10, self.GROUND_Y),
                      (30, 120, 180), -1)
        swing = int(70 * np.sin(self.t * 0.35))
        jib_end = mast_x - 430 + swing
        cv2.line(img, (mast_x, 205), (jib_end, 205), (30, 120, 180), 7)
        cv2.line(img, (mast_x, 205), (mast_x + 150, 205),
                   (30, 120, 180), 7)
        hook_x = jib_end + 60
        hook_y = 300 + int(60 * (0.5 + 0.5 * np.sin(self.t * 0.8)))
        cv2.line(img, (hook_x, 205), (hook_x, hook_y), (40, 40, 40), 2)
        cv2.rectangle(img, (hook_x - 26, hook_y), (hook_x + 26, hook_y + 14),
                      (70, 72, 76), -1)
        tile = self._noise[self._noise_i % len(self._noise)]
        self._noise_i += 1
        img = cv2.addWeighted(img, 1.0, tile, 0.06, -7.7)
        self.t += 1.0 / self.fps
        return img


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
_AMBER = np.full((WORK_H, WORK_W, 3), (0, 170, 255), dtype=np.uint8)


def overlay(frame, mon):
    out = frame.copy()
    # Structure mask tint, blended only where the mask sits and
    # only inside the marked zone (the measured area).
    x0, y0, x1, y1 = mon.zone
    blended = cv2.addWeighted(frame, 0.78, _AMBER, 0.22, 0)
    zone_mask = np.zeros_like(mon.mask)
    zone_mask[y0:y1, x0:x1] = mon.mask[y0:y1, x0:x1]
    cv2.copyTo(blended, zone_mask, out)
    # Edge pixels in cyan inside the zone (detail density).
    zone_edges = np.zeros_like(mon.edges)
    zone_edges[y0:y1, x0:x1] = mon.edges[y0:y1, x0:x1]
    out[zone_edges > 0] = (255, 220, 0)
    colour = STATE_COLOURS[mon.state]
    cv2.rectangle(out, (x0, y0), (x1, y1), colour, 3)
    label = "MARKED ZONE (built area measured here)"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                  0.62, 2)
    ly = max(y0 - 10, th + 12)
    cv2.rectangle(out, (x0 + 2, ly - th - 8), (x0 + 18 + tw, ly + 6),
                  (15, 15, 15), -1)
    cv2.putText(out, label, (x0 + 10, ly),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, colour, 2)
    cov = mon.coverage_smooth or 0.0
    base = mon.baseline_coverage
    text = (f"BUILT AREA {cov:.1f}% of zone"
            + (f"  ({mon.change_pts_now:+.1f} pts vs baseline)"
               if base is not None else "  (learning baseline)"))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX,
                                  0.72, 2)
    ly = min(y1 - 14, WORK_H - 12)
    cv2.rectangle(out, (x0 + 2, ly - th - 10), (x0 + 18 + tw, ly + 8),
                  (15, 15, 15), -1)
    cv2.putText(out, text, (x0 + 10, ly),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, colour, 2)
    return out


def draw_strip(mon, w=VIDEO_W, h=STRIP_H):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (24, 24, 24)
    colour = STATE_COLOURS[mon.state]
    cov = mon.coverage_smooth or 0.0
    if mon.state == "BASELINE":
        status = f"BASELINE -- BUILT AREA {cov:.1f}% OF ZONE"
    elif mon.state == "STABLE":
        status = (f"STABLE -- BUILT AREA {cov:.1f}% "
                  f"({mon.change_pts_now:+.1f} pts)")
    else:
        status = (f"!! STRUCTURE CHANGE {mon.change_pts_now:+.1f} "
                  f"pts -- {cov:.1f}% !!")
    cv2.putText(img, status, (24, 52), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, colour, 3)
    cv2.putText(img, "Visible built-area change in the marked "
                     "zone -- not surveyed completion.",
                (24, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (220, 220, 220), 2)
    cv2.putText(img, "Fixed camera required: panning/zoom or "
                     "dark cloud moves the reading.",
                (24, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (165, 165, 165), 1)
    if mon.events:
        et, text = mon.events[-1]
        cv2.putText(img, f"last: {et:.1f}s {text}"[:78],
                    (24, 164), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (190, 190, 190), 1)
    return img


def draw_panel(mon, t, mode_label, w=PANEL_W, h=CANVAS_H):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (18, 18, 18)
    cov = mon.coverage_smooth or 0.0
    base = (f"{mon.baseline_coverage:.1f}%"
            if mon.baseline_coverage is not None else "--")
    base_edge = (f"{mon.baseline_edge:.1f}%"
                 if mon.baseline_edge is not None else "--")
    lines = [
        ("CONSTRUCTION", 0.72, (0, 220, 255), 2),
        ("PROGRESS", 0.72, (0, 220, 255), 2),
        (mode_label, 0.55, (200, 200, 200), 1),
        (f"t = {t:5.1f} s", 0.55, (200, 200, 200), 1),
        ("", 0.5, (0, 0, 0), 1),
        (f"BUILT: {cov:.1f}%", 0.85, STATE_COLOURS[mon.state], 2),
        (f"STATE: {mon.state}", 0.62, STATE_COLOURS[mon.state], 2),
        (f"baseline: {base}", 0.55, (235, 235, 235), 1),
        (f"change: {mon.change_pts_now:+.1f} pts", 0.55,
         (235, 235, 235), 1),
        (f"edge density: {(mon.edge_smooth or 0):.1f}%", 0.55,
         (235, 235, 235), 1),
        (f"edge baseline: {base_edge}", 0.55, (200, 200, 200), 1),
        (f"peak built: {mon.peak_coverage:.1f}%", 0.55,
         (200, 200, 200), 1),
        (f"change events: {mon.change_events}", 0.55,
         (200, 200, 200), 1),
        ("", 0.5, (0, 0, 0), 1),
        ("COVERAGE HISTORY", 0.55, (235, 235, 235), 2),
    ]
    y = 36
    for text, scale, colour, thick in lines:
        if text:
            cv2.putText(img, text, (14, y),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, colour,
                        thick)
        y += 30
    # Coverage history graph (0-100% of zone).
    gx, gy, gw, gh = 24, y + 4, w - 48, 150
    cv2.rectangle(img, (gx, gy), (gx + gw, gy + gh), (70, 70, 70), 2)
    if mon.baseline_coverage is not None:
        by = int(gy + gh - mon.baseline_coverage / 100.0 * gh)
        for x in range(gx, gx + gw, 18):
            cv2.line(img, (x, by), (min(x + 10, gx + gw), by),
                     (0, 220, 255), 1)
        cv2.putText(img, "baseline", (gx + 4, max(by - 6, gy + 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)
    pts = list(mon.history)
    if len(pts) > 1:
        t_end = pts[-1][0]
        t_span = max(t_end - pts[0][0], 1.0)
        poly = []
        for tt, cc in pts:
            px = int(gx + (tt - pts[0][0]) / t_span * gw)
            py = int(gy + gh - min(max(cc, 0.0), 100.0) / 100.0 * gh)
            poly.append((px, py))
        cv2.polylines(img, [np.array(poly, dtype=np.int32)], False,
                      STATE_COLOURS[mon.state], 2)
    y = gy + gh + 30
    if mon.events:
        for et, text in mon.events[-3:]:
            cv2.putText(img, f"{et:5.1f}s {text}"[:36], (14, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (175, 175, 175), 1)
            y += 24
    return img


def draw_canvas(frame, mon, t, mode_label):
    shown = overlay(frame, mon)
    video = cv2.resize(shown, (VIDEO_W, VIDEO_H))
    canvas = np.zeros((CANVAS_H, WORK_W, 3), dtype=np.uint8)
    canvas[0:VIDEO_H, 0:VIDEO_W] = video
    canvas[VIDEO_H:CANVAS_H, 0:VIDEO_W] = draw_strip(mon)
    canvas[0:CANVAS_H, VIDEO_W:WORK_W] = draw_panel(
        mon, t, mode_label)
    return canvas


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Construction progress monitor -- visible "
                    "built-area change in a marked zone vs a "
                    "baseline, STABLE / STRUCTURE CHANGE events.")
    ap.add_argument("--source", default="pick",
                    help="video file, webcam index, or 'pick' "
                         "(default: pick = file-picker dialog)")
    ap.add_argument("--simulate", action="store_true",
                    help="run on the rendered growing-structure "
                         "scene instead of a video file "
                         "(internal logic check; use "
                         "--duration 40 for a full growth cycle)")
    ap.add_argument("--duration", "--max-seconds", type=float,
                    default=30.0, dest="duration",
                    help="stop after this many seconds of video "
                         "(default 30)")
    ap.add_argument("--loop", action="store_true",
                    help="loop the input video until --duration; "
                         "baseline is relearned at each wrap")
    ap.add_argument("--no-display", action="store_true",
                    help="do not open a display window")
    ap.add_argument("--out", default="output.mp4",
                    help="output video path (default output.mp4)")
    ap.add_argument("--zone", default=",".join(
                        str(v) for v in ZONE_DEFAULT),
                    help="marked zone x0,y0,x1,y1 in the "
                         "1280x720 frame (default %(default)s, "
                         "demo calibration)")
    ap.add_argument("--change-pts", type=float, default=CHANGE_PTS,
                    help="sustained coverage change in points "
                         "that logs STRUCTURE CHANGE "
                         "(default 2.5)")
    args = ap.parse_args()

    stem = os.path.splitext(args.out)[0]
    events_path = stem + "_events.log"
    summary_path = stem + "_summary.txt"

    sim = SiteSim() if args.simulate else None
    cap = None
    total_frames = None
    if sim is None:
        cap = open_source(args.source)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_frames = int(args.duration * FPS)

    writer = cv2.VideoWriter(args.out,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (WORK_W, CANVAS_H))
    if not writer.isOpened():
        print(f"Could not open video writer for {args.out!r}")
        sys.exit(1)

    mon = ProgressMonitor(zone=parse_zone(args.zone),
                          change_pts=args.change_pts)
    if not args.no_display:
        cv2.namedWindow("Construction progress monitor",
                        cv2.WINDOW_NORMAL)

    frame_no = 0
    t = 0.0
    started = time.time()
    mode_label = "SIMULATION" if args.simulate else "REAL MODE"
    loop_passes = 0

    while frame_no < max_frames:
        if sim is not None:
            raw = sim.frame()
        else:
            ok, raw = cap.read()
            if not ok:
                if args.loop and total_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loop_passes += 1
                    mon.on_loop(t)
                    continue
                break
        frame = cv2.resize(raw, (WORK_W, WORK_H))

        if frame_no % ANALYSE_EVERY == 0:
            mon.update(frame, t)

        canvas = draw_canvas(frame, mon, t, mode_label)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Construction progress monitor", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
        frame_no += 1
        t = frame_no / FPS

    writer.release()
    if cap is not None:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    summ = mon.summary(t, frame_no, loop_passes)
    with open(events_path, "w", encoding="utf-8") as fh:
        for et, text in mon.events:
            fh.write(f"{et:7.1f}s  {text}\n")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Construction progress monitor\n")
        fh.write(f"mode: {mode_label}\n")
        fh.write(f"marked zone (x0,y0,x1,y1): {mon.zone}\n")
        fh.write(f"duration: {summ['duration_s']} s "
                 f"({summ['frames']} frames)\n")
        fh.write(f"analysis rounds: {summ['rounds']}\n")
        fh.write(f"built-area coverage % of zone: mean "
                 f"{summ['coverage_mean']}, min "
                 f"{summ['coverage_min']}, peak "
                 f"{summ['coverage_peak']}, final "
                 f"{summ['coverage_final']}\n")
        fh.write(f"baseline coverage %: "
                 f"{summ['baseline_coverage']}; final change "
                 f"{summ['change_final']:+.1f} pts\n")
        fh.write(f"edge density % of zone: mean "
                 f"{summ['edge_mean']}, final "
                 f"{summ['edge_final']}, baseline "
                 f"{summ['baseline_edge']}, final change "
                 f"{summ['edge_change_final']:+.1f} pts\n")
        fh.write(f"change events: {summ['change_events']}; "
                 f"final state {summ['state_final']}\n")
        fh.write(f"time in state (s): {summ['state_seconds']}\n")
        fh.write("Coverage is visible built-area change inside "
                 "the marked zone, NOT surveyed completion; "
                 "fixed camera required.\n")
        fh.write(f"loop passes: {summ['loop_passes']} "
                 f"(baseline relearned at each wrap)\n")
        fh.write("events:\n")
        for et, text in mon.events:
            fh.write(f"  {et:7.1f}s  {text}\n")

    wall = time.time() - started
    print(f"Done: {frame_no} frames in {t:.1f} s of video "
          f"({wall:.0f} s wall time)")
    print(f"  rounds: {summ['rounds']} | coverage mean "
          f"{summ['coverage_mean']}% (min {summ['coverage_min']}, "
          f"peak {summ['coverage_peak']}, final "
          f"{summ['coverage_final']})")
    print(f"  baseline {summ['baseline_coverage']}% | final "
          f"change {summ['change_final']:+.1f} pts | edge mean "
          f"{summ['edge_mean']}% (baseline "
          f"{summ['baseline_edge']}%)")
    print(f"  change events: {summ['change_events']} | final "
          f"state {summ['state_final']} | time in state "
          f"{summ['state_seconds']} | loops {summ['loop_passes']}")
    print(f"  video: {args.out}")
    print(f"  events: {events_path}")
    print(f"  summary: {summary_path}")


if __name__ == "__main__":
    main()
