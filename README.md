# NAQVI SensorFusion-NavSim — Multi-Sensor Fusion Autonomous Robot Navigation Simulator

A desktop simulator for **2D autonomous mobile robot navigation** featuring multi-sensor obstacle detection, probabilistic sensor fusion, occupancy-grid mapping, A\* global path planning, Dynamic Window Approach (DWA) local obstacle avoidance, reproducible batch experimentation, SQLite persistence, a local rule-based command chatbot, and automated CSV/JSON/Excel/PDF reporting.

**Author:** BENSTONE101 (SYED ALI RAZA NAQVI)

---

## Core Capabilities

- **Multi-Sensor Suite (`sensors/`)**: Configurable LiDAR, ultrasonic, radar/range, and odometry sensor models with tunable noise, FOV, and dropout profiles.
- **Probabilistic Sensor Fusion (`core/`, `navigation/`)**: Real-time fusion into an occupancy grid paired with A\* global path planning and DWA local avoidance around static and dynamic obstacles.
- **Reproducible Experiment Framework (`experiments/`, `storage/`)**: Deterministic per-subsystem RNG seeding (`RandomSeedManager`), batch ablation trials, SQLite run persistence, and report exporters.
- **Interactive Desktop UI & Local Chatbot (`ui/`, `chatbot/`)**: PySide6 desktop interface with real-time visualization and natural-language simulation control.
- **Automated Test Suite (`tests/`)**: Pytest suite covering architecture, kinematics, fusion, planning, and storage.

## Quick Start

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
python main.py --check-setup
python main.py
```

Run tests:

```bash
pytest
```

## Project Structure

- `main.py` — Desktop application entry point
- `core/` — Simulation loop, config loader, deterministic RNG, kinematics
- `sensors/` — Multi-sensor simulation and noise models
- `navigation/` — Occupancy grid, A\* planner, DWA local controller
- `experiments/` — Batch experiment runner and metrics evaluation
- `chatbot/` — Local rule-based assistant for querying/controlling runs
- `storage/` — SQLite persistence and report exporters
- `ui/` — PySide6 GUI views and widgets
- `config/` — YAML arena, robot, and sensor presets
- `tests/` — Automated pytest suite

## License

MIT License — see [LICENSE](LICENSE).
