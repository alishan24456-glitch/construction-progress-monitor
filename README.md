# Construction Progress Monitor — visible built-area change in a marked zone vs a baseline

One fixed camera in, a live progress board out. Pure
OpenCV/NumPy pixels — no model file, nothing to download:

- **Structure mask** — pixels that are not open sky/background:
  grey level below 135 (concrete frame, formwork, crane steel
  and shadowed openings are far darker than pale sky) OR
  strong Canny(60, 160) edge pixels (dilated), then morphology
  (closing bridges slab/column gaps, opening drops specks).
  Thresholds were measured on the demo footage (grey<130 alone
  covers 62.0–63.3% of the marked zone; the full mask reads
  66.7–67.5%; sky/cloud sits well above grey 150; edge density
  4.3–5.2%).
- **Marked zone** — a configurable rectangle (`--zone
  x0,y0,x1,y1` in the 1280×720 working frame) drawn around the
  structure being built, including sky above the current
  roofline so growth has somewhere to register. **Built-area
  coverage %** is structure-mask pixels as a percentage of the
  zone; **edge density %** is Canny edge pixels in the zone
  (slab/column/formwork detail). The default `240,300,960,720`
  is calibrated for the demo clip; for your own site place the
  zone around the structure plus headroom for floors still to
  come.
- **Baseline** — the first ~1.5 s of a run (or of each loop
  pass) is averaged into a baseline coverage / edge density.
  **Change** is smoothed coverage minus baseline, in
  percentage points — today's fixed-camera frame compared
  against the baseline frame.
- **States**: **BASELINE** (learning), **STABLE** (change below
  threshold), **STRUCTURE CHANGE** (change sustained at or
  beyond ±2.5 points for 1.5 s, clearing below 1.5 points —
  a crane load crossing the zone for a moment logs nothing).
  Every state change goes to a timestamped event log written
  next to the output video as `<output>_events.log` /
  `<output>_summary.txt`.
- **Live board** — coverage %, baseline %, change points, edge
  density vs baseline, peak coverage, change-event count and
  a coverage history graph with the baseline marked.

## Honest framing

- **Coverage % is visible built-area change inside one marked
  zone of one camera view. It is NOT surveyed completion**, not
  a percentage of the whole building, and not a substitute for
  a quantity surveyor or site inspection. Interior work
  (fit-out, services, curing) is invisible to it.
- **The mask is brightness/edge based.** Bright sunlit concrete
  can approach sky brightness; dark storm cloud, shadow, dust,
  a crane or load parked in the zone, scaffolding nets and
  neighbouring buildings all count as "structure". Thresholds
  were measured on the demo footage; a different site, season
  or camera will need them checked and the zone re-placed.
- **The camera must be fixed** — that is the whole point of a
  progress camera. Panning, zooming or re-aiming between the
  baseline and later frames moves the building inside the zone
  and the change reading moves with it.
- **On a short clip a real building barely changes, so STABLE
  is the correct result.** Genuine growth is verified in
  simulation only (below).

## Demo (real footage)

`construction-progress-monitor-demo.mp4` — real free-licence
stock footage, **"Construction site and cranes working time
lapse"** (Mixkit video 31450, Mixkit Licence, downloaded fresh
for this project, never used by any earlier one). Fixed camera
on a concrete frame under construction with two tower cranes
working against a pale sky; the marked zone wraps the main
frame plus sky above its roofline. The working copy is the
full 15.8 s original (1280×720, 30 fps) looped to 30 s (loop
at 15.8 s, logged; baseline relearned). H.264 copy in
`../project-demos/linkedin-h264/` (codec-verified h264,
yuv420p, faststart).

Measured on the demo (see
`construction-progress-monitor-demo_summary.txt` for exact
counters): 900 frames, 300 analysis rounds, **built-area
coverage mean 67.1% of zone** (min 66.8, peak 67.3, final
67.3), **baseline 67.0%**, **final change +0.3 points**,
**edge density mean 4.8%** (baseline 4.2%, final 5.1%),
**0 STRUCTURE CHANGE events** — correctly quiet: in 30 s of
timelapse the cranes move loads but the frame itself does not
visibly grow, and the reading stays within ±0.3 points while
they work. Time in state: BASELINE 3.1 s / STABLE 26.8 s /
STRUCTURE CHANGE 0.0 s. Frames inspected at 5 s and 20 s:
amber mask covers the concrete frame inside the zone and stops
at the sky/roofline, cyan edges trace slabs and columns, board
and labels read correctly with no overflow. This demonstrates
stable built-area measurement on real footage; it does not
show a building growing — that is verified in simulation only.

## Simulation (internal logic check only — NOT the demo)

`--simulate` renders a site scene — pale sky, ground, a
neighbouring finished block, a swinging tower crane, and a
concrete frame growing floor by floor inside the same marked
zone, then holding (40 s cycle). The same mask, zone and state
logic judges it from rendered pixels only; it never reads the
simulation's ground truth. Verified 14 Dec 2026
(`--duration 40`): 1200 frames, 400 rounds, coverage mean
53.2% (min 33.8, peak 70.2, final 70.2), baseline 33.9%,
**final change +36.3 points**, edge density mean 2.3%
(baseline 1.4%), **exactly 1 STRUCTURE CHANGE event** at
11.5 s (built area grew +4.4 points vs baseline, coverage
38.4% vs 33.9%). Time in state: BASELINE 1.5 s / STABLE
10.0 s / STRUCTURE CHANGE 28.4 s. Growth detection is
therefore verified in simulation; on real footage only
BASELINE and STABLE occurred, which is the honest result for a
30 s clip.

## Run it (Windows CMD)

```cmd
pip install -r requirements.txt
python construction_progress_monitor.py
python construction_progress_monitor.py --source pick
python construction_progress_monitor.py --source 0
python construction_progress_monitor.py --source site.mp4 --loop --out demo.mp4
python construction_progress_monitor.py --source site.mp4 --zone 300,150,1000,720 --out demo.mp4
python construction_progress_monitor.py --simulate --duration 40 --out sim.mp4
```

Press **Q** to quit. Options: `--duration` (default 30 s),
`--loop`, `--no-display`, `--out` (default `output.mp4`),
`--zone` (default `240,300,960,720`), `--change-pts`
(default 2.5).

## Stack

Python, OpenCV (brightness/edge segmentation + morphology),
NumPy.

Author: Abdul Hanan
