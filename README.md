<div align="center">

# 🏎️ Forza Hand Controller (Forza Horizon & Motorsport)

**Low-Latency Python Computer Vision & Two-Hand Gesture Xbox 360 Controller with Real-Time OpenCV HUD and 120 Hz Spring Interpolation**

Built with **Python 3.15**, **OpenCV**, **MediaPipe HandLandmarker**, **NumPy**, and **vgamepad (ViGEmBus XInput)** — provides dual-thread async webcam capture and 3D hand tracking, adaptive One-Euro landmark filtering with 120 Hz C¹ critically-damped spring interpolation, progressive tilt steering and fist throttle/brake modulation, shifting, handbrake, camera, rewind, and menu gestures, an OpenCV telemetry HUD with Forza Horizon 4/5/6 & Motorsport profiles, automatic neutral failsafe, and distraction-free headless mode.

![Python](https://img.shields.io/badge/Python-3.10%2B-FF9900?style=for-the-badge&logo=python&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-OpenCV%20%2B%20MediaPipe-00A8E8?style=for-the-badge&logo=opencv&logoColor=white)
![Virtual X360](https://img.shields.io/badge/Virtual%20X360-ViGEmBus%20XInput-3B82F6?style=for-the-badge)
![Forza Support](https://img.shields.io/badge/Forza%20Support-FH4%20%2F%20FH5%20%2F%20FH6%20%2F%20FM-00B37E?style=for-the-badge)

Developed by [Sagar Sengupta](https://github.com/Sagarsen2003)

</div>

---

## 📸 Live HUD Demos

*Rendered directly through the live `tracker.py` → `gestures.py` → `hud.py` pipeline (`640×480`, `60 FPS` tracking + `120 Hz` control interpolation).*

| Driving: Throttle + Right Steer (`FH4`) | Driving: Brake + Left Steer (`FH6`) | Menu Navigation: Back (`B`) + `LB` Tab (`FH5`) |
| :---: | :---: | :---: |
| ![Driving Throttle HUD Demo](docs/images/driving_throttle_demo.png) | ![Driving Brake HUD Demo](docs/images/driving_brake_demo.png) | ![Menu Mode HUD Demo](docs/images/menu_hud_demo.png) |

---

## 📁 Project Structure

- [main.py](main.py) — Entry point running the `120 Hz` tick loop, game profile resolution, CLI flags (`--game`, `--debug`, `--headless`, `--camera`, `--config`, `--no-landmarks`), Windows window icon setup, and clean controller neutralization on exit
- [tracker.py](tracker.py) — Dual-thread async webcam capture (`CAP_DSHOW`, `MJPG`, single-frame buffer) and MediaPipe 3D hand landmark inference (`tasks.HandLandmarker` with automatic offline `hand_landmarker.task` download + legacy `mp.solutions.hands` fallback)
- [gestures.py](gestures.py) — Stateful `DRIVING` / `MENU` gesture interpreter (`GestureProcessor`), vectorized `OneEuroArrayFilter`, `120 Hz` `C¹` `CriticallyDampedSmoother` (`ControlInterpolator`), steering curve & deadzone shaping, trigger mapping, cooldowns, and failsafe logic
- [controller.py](controller.py) — Virtual Xbox 360 wrapper around `vgamepad.VX360Gamepad` (`XboxController`) translating normalized `ControlState` axes, triggers, D-Pad, and buttons into Windows XInput events with `--debug` dry runs and `ViGEmDriverError` diagnostics
- [hud.py](hud.py) — High-contrast OpenCV telemetry overlay rendering `21`-point Left/Right hand skeletons, top bar (`MODE`, `X360 LIVE`/`DEBUG`/`FAILSAFE`, game profile badge, `FPS`), semi-circular steering gauge, vertical `LT`/`RT` bars, center menu zone, hold progress banners, Forza emblem badge, and live button strip
- [config.json](config.json) — Tunable configuration for game profiles (`fh4`, `fh5`, `fh6`, `motorsport`), camera resolution & mirroring, smoothing filters, steering/trigger curves, pinch thresholds, menu deadzone box, and HUD options
- [requirements.txt](requirements.txt) — Python package requirements (`opencv-python`, `mediapipe`, `vgamepad`, `numpy`)
- [assets/](assets/) — Forza HUD overlay emblem ([forza_logo.png](assets/forza_logo.png)) and Windows taskbar/window icon ([forza_logo.ico](assets/forza_logo.ico))
- [docs/images/](docs/images/) — Captured live HUD demo screenshots across `FH4`, `FH5`, and `FH6`
- `models/` — Runtime folder where MediaPipe's offline `hand_landmarker.task` model is cached on first launch

---

## 🚀 Run on Your Own Machine

### Prerequisites

- **OS:** Windows 10 or Windows 11 *(required for kernel-mode ViGEmBus Xbox 360 emulation)*
- **Python:** Python 3.10+ *(tested on Python 3.15)*
- **Hardware:** Webcam capable of `640×480` at `30–60 FPS` framed on your upper torso and hands
- **Driver:** [ViGEmBus Driver](https://github.com/nefarius/ViGEmBus/releases) *(optional only when running with `--debug`)*

### 1. Install the ViGEmBus Driver (Windows)

`vgamepad` relies on the Windows **ViGEmBus** driver to emulate a native hardware Xbox 360 controller:

1. Download the latest stable installer (`ViGEmBus_1.22.0_x64_x86_arm64.exe` or newer) from [nefarius/ViGEmBus Releases](https://github.com/nefarius/ViGEmBus/releases).
2. Run the installer as **Administrator** and complete the setup wizard.
3. **Reboot Windows** if prompted so the kernel driver loads cleanly.
4. *(Optional)* Confirm in **Device Manager → System devices** that **Nefarius Virtual Gamepad Emulation Bus** is present and enabled.

> **Note:** If ViGEmBus is missing, `main.py` raises a clear diagnostic message and exits cleanly. You can still test webcam tracking, gesture recognition, and the live HUD at any time with `--debug`.

### 2. Clone & Install Dependencies

Open PowerShell in your preferred workspace folder:

```powershell
git clone https://github.com/Sagarsen2003/forza-hand-controller.git
cd forza-hand-controller

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(MediaPipe's `hand_landmarker.task` automatically downloads to `models/hand_landmarker.task` on first launch if absent.)*

### 3. Launch Modes & CLI Options

- **Debug Mode (Test Camera & Gestures Without ViGEmBus):**
  ```powershell
  .\.venv\Scripts\python.exe main.py --debug
  ```
  Displays the live OpenCV HUD with steering gauge, throttle/brake bars, active button triggers, and FPS without creating a virtual Xbox 360 controller. Press **`q`** to quit cleanly.

- **Calibrated Live Mode (With HUD Preview):**
  ```powershell
  .\.venv\Scripts\python.exe main.py
  ```

- **Headless Mode for Steam / Xbox App (Recommended While Playing):**
  Launch `--headless` with your target `--game` profile **before** starting Forza so Windows and Steam enumerate `VX360Gamepad()` cleanly and the preview window never steals game focus or triggers Steam Overlay conflicts:
  ```powershell
  # Forza Horizon 4 (default)
  .\.venv\Scripts\python.exe main.py --headless

  # Forza Horizon 5
  .\.venv\Scripts\python.exe main.py --game fh5 --headless

  # Forza Horizon 6
  .\.venv\Scripts\python.exe main.py --game fh6 --headless

  # Forza Motorsport
  .\.venv\Scripts\python.exe main.py --game motorsport --headless
  ```
  Press **`q`**, **`Esc`**, or **`Ctrl+C`** in the terminal to neutralize all controller outputs and exit cleanly.

#### CLI Flags

| Flag | Description |
| :--- | :--- |
| `--game {fh4,fh5,fh6,motorsport}` | Selects the game profile (`fh4` maps Change Camera to `BACK`; `fh5`, `fh6`, and `motorsport` map Change Camera to `RB`; `motorsport` uses crisper track spring tuning). |
| `--config <path>` | Loads a custom JSON configuration file (defaults to `./config.json`). |
| `--camera <index>` | Overrides `camera.index` when multiple webcams are connected. |
| `--debug` | Runs tracking, gesture state machine, and HUD without initializing `vgamepad`. |
| `--headless` | Disables the OpenCV window while printing compact console telemetry at `1 Hz` and on events. |
| `--no-landmarks` | Hides the `21`-point MediaPipe hand skeleton overlay in HUD preview mode. |

---

## 🎮 Controller Verification, Steam Input & In-Game Tuning

### Verify Inputs with Windows `joy.cpl`

1. Start the controller: `.\.venv\Scripts\python.exe main.py`.
2. Press **`Win + R`**, type **`joy.cpl`**, and press **Enter**.
3. Select **Controller (Xbox 360 For Windows)** and open **Properties → Test**.
4. Confirm:
   - Tilting both wrists left/right sweeps the **X Axis** crosshairs smoothly (`-45°` to `+45°`).
   - Closing your right fist drives the **Right Trigger**; closing your left fist drives the **Left Trigger**.
   - Pinches, shifting, camera hold, rewind, mode toggle, and menu navigation activate buttons **`1`–`8`** and the **Point of View Hat (D-Pad)**.

### Disable Steam Input (Steam Compatibility)

Steam Input can intercept or override virtual ViGEmBus Xbox 360 controllers in Steam builds of **Forza Horizon 4, 5, 6, and Forza Motorsport**:

1. Open **Steam → Library**.
2. Right-click your Forza title and choose **Properties...**
3. Select **Controller** in the left sidebar.
4. Change **Override for \<Game\>** from *Use default settings* to **Disable Steam Input**.
5. Launch order each session: run `.\.venv\Scripts\python.exe main.py --game <profile> --headless` first, wait for `[Controller] Virtual Xbox 360 controller active`, then launch Forza.

### Recommended In-Game Deadzones (`FH4` / `FH5` / `FH6` / `Motorsport`)

Because `gestures.py` already applies a `±5.0°` steering deadzone, power curve (`1.20`), and trigger filtering (`0.06`), keeping default in-game deadzones creates a sluggish double-deadzone. Configure **Settings → Controls → Controller → Advanced** *(or **Advanced Input** in Forza Motorsport)*:

| Setting | Recommended Value | Rationale |
| :--- | :---: | :--- |
| **Steering Linearity** | `50` | Keeps Forza linear so `gestures.py` handles the center curve cleanly. |
| **Steering Axis Deadzone Inside** | `0` – `3` | Avoids stacking on top of `config.json`'s `±5.0°` center deadzone. |
| **Steering Axis Deadzone Outside** | `100` | Delivers full steering lock cleanly at `±45°` wrist tilt. |
| **Acceleration Axis Deadzone Inside** | `0` – `5` | `config.json` already filters open-palm idle noise (`trigger_deadzone: 0.06`). |
| **Acceleration Axis Deadzone Outside** | `95` – `100` | Ensures `100%` throttle is easy to hold with a comfortable fist. |
| **Deceleration Axis Deadzone Inside** | `0` – `5` | Prevents brake drag while coasting. |
| **Deceleration Axis Deadzone Outside** | `95` – `100` | Reaches full braking cleanly without over-squeezing. |
| **Vibration** | `Off` | Webcam hands do not receive XInput rumble feedback. |
| **Difficulty → Shifting** | `Manual` *(optional)* | Enables the Shift Up (`B`) and Shift Down (`X`) index-flick gestures. |

---

## 🖐️ Gesture Controls Reference

### Mode Toggle *(Active in Both Modes)*

| Gesture | Action |
| :--- | :--- |
| **Cross both wrists** closely and hold for **`1.5s`** | Toggles `DRIVING ↔ MENU` and sends Xbox **Start / Menu** |

### `DRIVING` Mode

| Hand / Gesture | Xbox 360 Output | Forza Action |
| :--- | :--- | :--- |
| Tilt both wrists (`-45°` to `+45°`) | **Left Stick X** | Progressive Steering |
| Right-hand fist closure (`0.0` open palm → `1.0` fist) | **Right Trigger (`RT`)** | Progressive Throttle / Gas |
| Left-hand fist closure (`0.0` open palm → `1.0` fist) | **Left Trigger (`LT`)** | Progressive Brake / Reverse |
| Pinch Right Thumb + Right Middle tip | **`A`** | Handbrake |
| Quick Right Index flick / extend *(middle & ring curled)* | **`B`** *(300 ms cooldown)* | Shift Up |
| Quick Left Index flick / extend *(middle & ring curled)* | **`X`** *(300 ms cooldown)* | Shift Down *(instant brake guard)* |
| **Both hands** open + all 5 fingers spread wide | **`Y`** | Rewind *(isolated from single-hand braking)* |
| Right Peace Sign *(index + middle up)* held **`0.8s`** | **`BACK`** (`fh4`) / **`RB`** (`fh5`, `fh6`, `motorsport`) | Change Camera |

### `MENU` Mode

| Hand / Gesture | Xbox 360 Output | Forza Menu Action |
| :--- | :--- | :--- |
| Move Right Index tip outside the center box | **D-Pad Up / Down / Left / Right** | Menu Navigation *(with repeat delay)* |
| Pinch Right Thumb + Right Index tip | **`A`** | Select / Confirm |
| Pinch Right Thumb + Right Middle tip | **`B`** | Back / Cancel |
| Extend Left Index finger *(others curled)* | **`LB`** | Previous Tab |
| Extend Left Pinky finger *(others curled)* | **`RB`** | Next Tab |

> **Neutral Failsafe:** If both hands leave the webcam frame for `failsafe_grace_frames` (`3` frames), all analog axes, triggers, and buttons reset immediately to `0.0` / released.

---

## ⚙️ Signal Pipeline & `config.json` Calibration

The control pipeline smooths raw `30–60 FPS` webcam detections into continuous `120 Hz` XInput output through three stages:

1. **Adaptive Landmark Filtering (`OneEuroArrayFilter`)**: `landmark_min_cutoff: 1.4` and `landmark_beta: 7.5` stabilize steady straight-line holds while staying responsive during rapid steering or gear flicks.
2. **Deadzone, Power Curve & EMA**: Frames pass through aspect-ratio-corrected geometry, configurable deadzones (`center_deadzone_deg: 5.0`, `trigger_deadzone: 0.06`), nonlinear response exponents (`steering.curve_exponent: 1.2`, `triggers.curve_exponent: 0.85`), and `dt`-scaled EMA filters.
3. **Sub-Frame Spring Interpolation (`CriticallyDampedSmoother`)**: Runs `vgamepad` updates at `control_loop_hz: 120` with zero-overshoot `C¹` springs (`4.8 Hz` / `6.5 Hz` for Horizon; `5.4 Hz` / `7.0 Hz` for Motorsport).

### Key `config.json` Parameters

| Section & Key | Default | What It Controls |
| :--- | :---: | :--- |
| `camera.index` | `0` | Select webcam device index (`0`, `1`, `2`, ...). |
| `camera.mirror` / `swap_handedness` | `true` / `false` | Selfie-view flip and swapped physical Left/Right handedness override. |
| `smoothing.landmark_min_cutoff` / `landmark_beta` | `1.4` / `7.5` | Lower `min_cutoff` steadies highway driving; higher `beta` sharpens rapid movements. |
| `smoothing.steering_spring_hz` / `trigger_spring_hz` | `4.8` / `6.5` | Natural spring frequency (`Hz`) for `120 Hz` steering & pedal interpolation (`5.4` / `7.0` in Motorsport profile). |
| `steering.angle_max_deg` / `center_deadzone_deg` | `45.0` / `5.0` | Tilt angle for `100%` lock and center straightaway deadzone width. |
| `steering.curve_exponent` / `ema_alpha` | `1.2` / `0.65` | Mid-corner response curve and `60 Hz`-normalized steering EMA smoothing. |
| `triggers.fist_open_ratio` / `fist_closed_ratio` | `1.65` / `1.2` | Tune in `--debug` if open palms leak above `0%` or comfortable fists fail to hit `100%`. |
| `triggers.ema_alpha` / `curve_exponent` | `0.8` / `0.85` | Pedal responsiveness and partial-squeeze throttle/brake sensitivity. |
| `pinch_thresholds.thumb_index` / `thumb_middle` | `0.35` / `0.35` | Raise (`0.42`) if pinches miss; lower (`0.28`) to prevent accidental triggers. |
| `gestures.wrist_cross_palm_ratio` | `1.15` | Raise (`1.35`) if crossing wrists struggles to start the `1.5s` mode-toggle timer. |
| `menu.box_half_width` / `box_half_height` | `0.1` / `0.12` | Center deadzone box dimensions for right-index menu D-Pad navigation. |
