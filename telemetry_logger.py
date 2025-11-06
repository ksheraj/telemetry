#!/usr/bin/env python3

"""
Telemetry Logger & Live Visualizer with OBS Overlay + Stage Detection
--------------------------------------------------------------------
Features
- Parse real-time telemetry (UDP or Serial). Accepts newline-delimited JSON *or* CSV.
  * JSON example: {"t": 12.34, "alt": 152.3, "vel": 87.1, "ax": 12.3, "ay": -0.2, "az": 9.8}
  * CSV  example: t,alt,vel,ax,ay,az  (header optional; columns must match order if no header)
- Live plots (altitude, velocity, vertical accel). One plot per figure.
- CSV logging with timestamp.
- OBS overlay updates: writes text files for easy "Text (GDI+)" sources.
- Automatic stage detection (Standby, Launch, Coast, Apogee, Descent, Staging, Landed).

Quick Start
1) Choose an input mode in CONFIG below. By default, UDP on 0.0.0.0:9000.
2) Start your telemetry sender (newline-delimited JSON/CSV).
3) Run:  python telemetry_logger.py
4) In OBS, add "Text (GDI+)" sources pointing at the files in ./overlay_out/ (altitude.txt, velocity.txt, state.txt, etc.).
   (On macOS/Linux, use the Text source that reads from file.)

Notes
- Plots use matplotlib (no seaborn). Each metric has its own window.
- CSV logs are in ./logs/telemetry_YYYYmmdd_HHMMSS.csv
- Overlay text files are in ./overlay_out/
- Stage detection is heuristic and tunable in CONFIG.
- If you need Serial input, install pyserial: pip install pyserial

Keyboard
- Close plots or Ctrl+C to stop. Clean shutdown flushes logs and overlay files.
"""

import argparse
import csv
import datetime as dt
import io
import json
import math
import os
import queue
import socket
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Optional, Deque, Tuple, List
from collections import deque

import matplotlib.pyplot as plt

# Optional serial support (only if available)
try:
    import serial  # type: ignore
    HAVE_SERIAL = True
except Exception:
    HAVE_SERIAL = False


# ------------------------------ CONFIG ---------------------------------

class CONFIG:
    # Input mode: "udp" or "serial"
    INPUT_MODE = os.environ.get("TL_INPUT_MODE", "udp")  # "udp" | "serial"

    # UDP settings
    UDP_HOST = os.environ.get("TL_UDP_HOST", "0.0.0.0")
    UDP_PORT = int(os.environ.get("TL_UDP_PORT", "9000"))

    # Serial settings
    SERIAL_PORT = os.environ.get("TL_SERIAL_PORT", "/dev/ttyUSB0")  # e.g., "COM5" on Windows
    SERIAL_BAUD = int(os.environ.get("TL_SERIAL_BAUD", "115200"))
    SERIAL_TIMEOUT = 0.1  # seconds

    # Parsing
    # "auto" tries JSON first, then CSV. Force "json" or "csv" if you know the format.
    PARSE_MODE = os.environ.get("TL_PARSE_MODE", "auto")  # "auto" | "json" | "csv"

    # Logging
    LOG_DIR = os.environ.get("TL_LOG_DIR", "./logs")
    OVERLAY_DIR = os.environ.get("TL_OVERLAY_DIR", "./overlay_out")
    MAX_POINTS = 3000  # number of recent points to retain for plotting

    # Stage detection thresholds (tune for your vehicle)
    LIFTOFF_VEL_MPS = 3.0         # velocity > this indicates launch
    LIFTOFF_ALT_M   = 2.0         # and altitude increase > this from baseline
    COAST_MIN_AX_MPS2 = -1.0      # vertical acceleration approx near -g to small positive after burnout (heuristic)
    APOGEE_VEL_CROSS = 0.0        # apogee when vertical velocity crosses from >0 to <=0
    DESCENT_VEL_MPS  = -1.0       # clearly descending
    STAGING_MIN_AX_STEP = 6.0     # sudden accel spike suggests staging event
    LANDED_VEL_MPS   = 0.5        # near zero velocity
    LANDED_ALT_WINDOW_S = 3.0     # seconds of low motion
    ALT_STILL_EPS_M  = 0.2        # altitude change tolerance in landed window

    # Which axis is "vertical acceleration"? If unsure, use az (common for many IMUs with Z up).
    VERT_AX_FIELD = "az"  # "ax" | "ay" | "az"

    # Overlay file templates
    OVERLAY_FILES = {
        "altitude": "altitude.txt",
        "velocity": "velocity.txt",
        "accel":    "accel.txt",
        "state":    "state.txt",
        "apogee":   "apogee.txt"
    }


# ----------------------------- DATA TYPES -------------------------------

@dataclass
class Telemetry:
    t: float
    alt: float
    vel: float
    ax: Optional[float] = None
    ay: Optional[float] = None
    az: Optional[float] = None


# --------------------------- STAGE DETECTOR -----------------------------

class StageDetector:
    """
    Simple heuristic state machine for rocket flight.
    States: Standby, Launch, Coast, Apogee, Descent, Staging, Landed
    """
    def __init__(self, cfg: CONFIG):
        self.cfg = cfg
        self.state = "Standby"
        self.baseline_alt: Optional[float] = None
        self.last_t: Optional[float] = None
        self.last_vel: Optional[float] = None
        self.last_alt: Optional[float] = None
        self.apogee_alt: Optional[float] = None
        self.recent_alt: Deque[Tuple[float, float]] = deque()  # (t, alt) for landed detection
        self.last_accel: Optional[float] = None

    def update(self, tm: Telemetry) -> str:
        vert_accel = getattr(tm, self.cfg.VERT_AX_FIELD) if hasattr(tm, self.cfg.VERT_AX_FIELD) else None

        # Initialize baseline
        if self.baseline_alt is None and tm.alt is not None:
            self.baseline_alt = tm.alt

        # Track apogee
        if self.apogee_alt is None or tm.alt > self.apogee_alt:
            self.apogee_alt = tm.alt

        # Landed window list maintenance
        self.recent_alt.append((tm.t, tm.alt))
        while self.recent_alt and (tm.t - self.recent_alt[0][0]) > self.cfg.LANDED_ALT_WINDOW_S:
            self.recent_alt.popleft()

        # Transitions
        if self.state == "Standby":
            if self.baseline_alt is not None:
                alt_gain = tm.alt - self.baseline_alt
                if tm.vel is not None and tm.vel > self.cfg.LIFTOFF_VEL_MPS and alt_gain > self.cfg.LIFTOFF_ALT_M:
                    self.state = "Launch"

        elif self.state == "Launch":
            # Detect transition to Coast (post-burnout) by drop in accel and still positive velocity
            if vert_accel is not None and tm.vel is not None:
                if vert_accel <= self.cfg.COAST_MIN_AX_MPS2 and tm.vel > 0:
                    self.state = "Coast"

            # Detect staging by sudden accel increase
            if self.last_accel is not None and vert_accel is not None:
                if (vert_accel - self.last_accel) >= self.cfg.STAGING_MIN_AX_STEP:
                    self.state = "Staging"

        elif self.state == "Staging":
            # After staging spike, often returns to powered flight then coast
            if vert_accel is not None and tm.vel is not None:
                if vert_accel <= self.cfg.COAST_MIN_AX_MPS2 and tm.vel > 0:
                    self.state = "Coast"

        elif self.state == "Coast":
            # Apogee when v crosses <= 0
            if self.last_vel is not None and tm.vel is not None:
                if self.last_vel > self.cfg.APOGEE_VEL_CROSS and tm.vel <= self.cfg.APOGEE_VEL_CROSS:
                    self.state = "Apogee"

        elif self.state == "Apogee":
            # Descent when clearly negative velocity
            if tm.vel is not None and tm.vel <= self.cfg.DESCENT_VEL_MPS:
                self.state = "Descent"

        elif self.state == "Descent":
            # Landed: small velocity and altitude stable over window
            if tm.vel is not None and abs(tm.vel) <= self.cfg.LANDED_VEL_MPS:
                if len(self.recent_alt) >= 2:
                    alt_span = max(a for _, a in self.recent_alt) - min(a for _, a in self.recent_alt)
                    if alt_span <= self.cfg.ALT_STILL_EPS_M:
                        self.state = "Landed"

        # Save history
        self.last_vel = tm.vel
        self.last_alt = tm.alt
        self.last_t = tm.t
        self.last_accel = vert_accel
        return self.state


# ------------------------------ INPUT -----------------------------------

class TelemetryReceiver(threading.Thread):
    def __init__(self, cfg: CONFIG, out_queue: queue.Queue):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.out_queue = out_queue
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def run(self):
        if self.cfg.INPUT_MODE == "udp":
            self._run_udp()
        elif self.cfg.INPUT_MODE == "serial":
            if not HAVE_SERIAL:
                print("pyserial not installed. Please: pip install pyserial", file=sys.stderr)
                return
            self._run_serial()
        else:
            print(f"Unknown INPUT_MODE={self.cfg.INPUT_MODE}", file=sys.stderr)

    def _run_udp(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((self.cfg.UDP_HOST, self.cfg.UDP_PORT))
        sock.settimeout(0.5)
        print(f"[UDP] Listening on {self.cfg.UDP_HOST}:{self.cfg.UDP_PORT}")
        buf = io.StringIO()
        while not self._stop.is_set():
            try:
                data, _ = sock.recvfrom(65535)
                text = data.decode("utf-8", errors="ignore")
                # Allow multiple lines per datagram
                lines = text.splitlines()
                for line in lines:
                    self._handle_line(line.strip())
            except socket.timeout:
                continue
            except Exception as e:
                print(f"[UDP] Error: {e}", file=sys.stderr)

    def _run_serial(self):
        print(f"[Serial] Opening {self.cfg.SERIAL_PORT} @ {self.cfg.SERIAL_BAUD}")
        try:
            ser = serial.Serial(self.cfg.SERIAL_PORT, self.cfg.SERIAL_BAUD, timeout=self.cfg.SERIAL_TIMEOUT)
        except Exception as e:
            print(f"[Serial] Failed: {e}", file=sys.stderr)
            return
        buf = io.StringIO()
        while not self._stop.is_set():
            try:
                b = ser.read(1)
                if not b:
                    continue
                ch = b.decode("utf-8", errors="ignore")
                if ch == "\n":
                    line = buf.getvalue().strip()
                    buf = io.StringIO()
                    if line:
                        self._handle_line(line)
                else:
                    buf.write(ch)
            except Exception as e:
                print(f"[Serial] Error: {e}", file=sys.stderr)

    def _handle_line(self, line: str):
        if not line:
            return
        mode = self.cfg.PARSE_MODE.lower()
        parsed = None
        if mode in ("json", "auto"):
            try:
                obj = json.loads(line)
                parsed = self._from_dict(obj)
            except Exception:
                parsed = None
        if parsed is None and mode in ("csv", "auto"):
            try:
                parsed = self._from_csv(line)
            except Exception:
                parsed = None
        if parsed is not None:
            self.out_queue.put(parsed)

    def _from_dict(self, d: dict) -> Optional[Telemetry]:
        # Accept alternate keys
        def pick(*names, default=None):
            for n in names:
                if n in d and d[n] is not None:
                    return float(d[n])
            return default

        t = pick("t", "time", default=None)
        alt = pick("alt", "altitude", default=None)
        vel = pick("vel", "vz", "velocity", default=None)
        ax = pick("ax", default=None)
        ay = pick("ay", default=None)
        az = pick("az", default=None)

        if t is None or alt is None or vel is None:
            return None
        return Telemetry(t=t, alt=alt, vel=vel, ax=ax, ay=ay, az=az)

    def _from_csv(self, line: str) -> Optional[Telemetry]:
        # If header, ignore; otherwise expect t,alt,vel,ax,ay,az (ax..az optional)
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            return None
        try:
            t = float(parts[0])
            alt = float(parts[1])
            vel = float(parts[2])
            ax = float(parts[3]) if len(parts) > 3 and parts[3] != "" else None
            ay = float(parts[4]) if len(parts) > 4 and parts[4] != "" else None
            az = float(parts[5]) if len(parts) > 5 and parts[5] != "" else None
            return Telemetry(t=t, alt=alt, vel=vel, ax=ax, ay=ay, az=az)
        except ValueError:
            # Possibly a header line
            return None


# --------------------------- CSV LOGGER ---------------------------------

class CsvLogger:
    def __init__(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(directory, f"telemetry_{ts}.csv")
        self._fh = open(self.path, "w", newline="")
        self._w = csv.writer(self._fh)
        self._w.writerow(["rtc", "t", "alt", "vel", "ax", "ay", "az", "state", "apogee"])
        self._fh.flush()

    def write(self, tm: Telemetry, state: str, apogee: Optional[float]):
        self._w.writerow([time.time(), tm.t, tm.alt, tm.vel, tm.ax, tm.ay, tm.az, state, apogee if apogee is not None else ""])
        self._fh.flush()

    def close(self):
        try:
            self._fh.close()
        except Exception:
            pass


# --------------------------- OBS OVERLAY --------------------------------

class OverlayWriter:
    def __init__(self, directory: str, files: dict):
        self.dir = directory
        self.files = files
        os.makedirs(self.dir, exist_ok=True)

    def write(self, alt: float, vel: float, accel: Optional[float], state: str, apogee: Optional[float]):
        def w(name: str, text: str):
            path = os.path.join(self.dir, self.files[name])
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)

        w("altitude", f"{alt:.1f} m")
        w("velocity", f"{vel:.1f} m/s")
        if accel is not None:
            w("accel", f"{accel:.2f} m/s²")
        else:
            w("accel", "—")
        w("state", state)
        w("apogee", f"{apogee:.1f} m" if apogee is not None else "—")


# ---------------------------- PLOTTING ----------------------------------

class LivePlots:
    def __init__(self, max_points: int):
        # Deques for rolling buffers
        self.t  = deque(maxlen=max_points)
        self.alt= deque(maxlen=max_points)
        self.vel= deque(maxlen=max_points)
        self.acc= deque(maxlen=max_points)

        # Create separate figures (no subplots)
        self.fig_alt = plt.figure("Altitude (m)")
        self.ax_alt = self.fig_alt.add_subplot(111)
        self.line_alt, = self.ax_alt.plot([], [])
        self.ax_alt.set_xlabel("t (s)")
        self.ax_alt.set_ylabel("Altitude (m)")
        self.ax_alt.grid(True)

        self.fig_vel = plt.figure("Velocity (m/s)")
        self.ax_vel = self.fig_vel.add_subplot(111)
        self.line_vel, = self.ax_vel.plot([], [])
        self.ax_vel.set_xlabel("t (s)")
        self.ax_vel.set_ylabel("Velocity (m/s)")
        self.ax_vel.grid(True)

        self.fig_acc = plt.figure("Vertical Accel (m/s²)")
        self.ax_acc = self.fig_acc.add_subplot(111)
        self.line_acc, = self.ax_acc.plot([], [])
        self.ax_acc.set_xlabel("t (s)")
        self.ax_acc.set_ylabel("a_vert (m/s²)")
        self.ax_acc.grid(True)

        # Thread-safe queue for data points to plot
        self.q: queue.Queue[Tuple[float, float, float, Optional[float]]] = queue.Queue()

        # Timer to refresh plots
        self._timer_alt = self.fig_alt.canvas.new_timer(interval=100)
        self._timer_alt.add_callback(self._refresh)

        self._timer_vel = self.fig_vel.canvas.new_timer(interval=100)
        self._timer_vel.add_callback(self._refresh)

        self._timer_acc = self.fig_acc.canvas.new_timer(interval=100)
        self._timer_acc.add_callback(self._refresh)

        self._timer_alt.start()
        self._timer_vel.start()
        self._timer_acc.start()

    def push(self, t: float, alt: float, vel: float, acc: Optional[float]):
        self.q.put((t, alt, vel, acc))

    def _refresh(self):
        # Drain queue
        while not self.q.empty():
            t, alt, vel, acc = self.q.get_nowait()
            self.t.append(t); self.alt.append(alt); self.vel.append(vel)
            self.acc.append(acc if acc is not None else float('nan'))

        # Update lines and axes limits
        if len(self.t) >= 2:
            self.line_alt.set_data(self.t, self.alt)
            self.ax_alt.relim(); self.ax_alt.autoscale_view()

            self.line_vel.set_data(self.t, self.vel)
            self.ax_vel.relim(); self.ax_vel.autoscale_view()

            self.line_acc.set_data(self.t, self.acc)
            self.ax_acc.relim(); self.ax_acc.autoscale_view()

        for fig in (self.fig_alt, self.fig_vel, self.fig_acc):
            fig.canvas.draw_idle()


# ------------------------------ MAIN ------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Real-time telemetry logger, visualizer, OBS overlay, stage detection")
    parser.add_argument("--input", choices=["udp", "serial"], default=CONFIG.INPUT_MODE, help="Input mode")
    parser.add_argument("--udp-host", default=CONFIG.UDP_HOST, help="UDP bind host")
    parser.add_argument("--udp-port", type=int, default=CONFIG.UDP_PORT, help="UDP bind port")
    parser.add_argument("--serial-port", default=CONFIG.SERIAL_PORT, help="Serial port (e.g., COM5 or /dev/ttyUSB0)")
    parser.add_argument("--serial-baud", type=int, default=CONFIG.SERIAL_BAUD, help="Serial baud rate")
    parser.add_argument("--parse", choices=["auto", "json", "csv"], default=CONFIG.PARSE_MODE, help="Parsing mode")
    parser.add_argument("--vert-ax", choices=["ax", "ay", "az"], default=CONFIG.VERT_AX_FIELD, help="Which IMU axis is vertical")
    args = parser.parse_args()

    # Apply overrides
    CONFIG.INPUT_MODE = args.input
    CONFIG.UDP_HOST = args.udp_host
    CONFIG.UDP_PORT = args.udp_port
    CONFIG.SERIAL_PORT = args.serial_port
    CONFIG.SERIAL_BAUD = args.serial_baud
    CONFIG.PARSE_MODE = args.parse
    CONFIG.VERT_AX_FIELD = args.vert_ax

    # Prepare directories
    os.makedirs(CONFIG.LOG_DIR, exist_ok=True)
    os.makedirs(CONFIG.OVERLAY_DIR, exist_ok=True)

    # Queues and helpers
    rx_q: queue.Queue[Telemetry] = queue.Queue()
    receiver = TelemetryReceiver(CONFIG, rx_q)
    receiver.start()

    logger = CsvLogger(CONFIG.LOG_DIR)
    overlay = OverlayWriter(CONFIG.OVERLAY_DIR, CONFIG.OVERLAY_FILES)
    stages = StageDetector(CONFIG)
    plots = LivePlots(CONFIG.MAX_POINTS)

    print("Running. Close plots or Ctrl+C to stop.")

    try:
        while True:
            tm: Telemetry = rx_q.get()
            # Stage detection
            state = stages.update(tm)
            # Determine vertical acceleration
            acc_val = getattr(tm, CONFIG.VERT_AX_FIELD) if hasattr(tm, CONFIG.VERT_AX_FIELD) else None

            # Logging + overlay + plotting
            logger.write(tm, state, stages.apogee_alt)
            overlay.write(tm.alt, tm.vel, acc_val, state, stages.apogee_alt)
            plots.push(tm.t, tm.alt, tm.vel, acc_val)

            # Cooperative yield to keep UI responsive
            plt.pause(0.001)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        receiver.stop()
        logger.close()
        # Allow receiver thread to exit
        time.sleep(0.2)


if __name__ == "__main__":
    main()
