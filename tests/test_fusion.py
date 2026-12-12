"""Phase 6 tests: directional gating, inverse-variance fusion, and occupancy grid."""

from __future__ import annotations

import math

import pytest

from core.config_loader import load_config
from core.robot import Pose2D
from navigation.occupancy_grid import CELL_FREE, CELL_OCCUPIED, OccupancyGrid
from sensors.base_sensor import RangeMeasurement, SensorSuiteFrame
from sensors.sensor_fusion import SensorFusionEngine


def test_directional_gating_isolates_rear_from_forward() -> None:
    cfg = load_config()
    fusion = SensorFusionEngine(cfg.fusion, cfg.sensors)
    pose = Pose2D(3.0, 3.0, 0.0)
    fusion.reset(pose)

    rear_hit = RangeMeasurement("lidar", math.pi, 0.0, 0.0, 0.6, 0.6, 0.015, valid=True, hit=True)
    fwd_hit = RangeMeasurement("lidar", 0.0, 0.0, 0.0, 2.2, 2.2, 0.015, valid=True, hit=True)
    frame = SensorSuiteFrame(timestamp_s=0.1, lidar_readings=[rear_hit, fwd_hit])

    out = fusion.fuse(frame, pose, dt=0.05)
    assert len(out.detections) == 2
    assert len(out.forward_detections) == 1
    assert out.min_forward_range_m == pytest.approx(2.2, abs=1e-3)
    # Reviewer invariant: rear reading (0.6m) must NEVER affect forward decision_fused_m or nearest_lidar_m
    assert out.decision_fused_m == pytest.approx(2.2, abs=1e-3)
    assert out.nearest_lidar_m == pytest.approx(2.2, abs=1e-3)
    assert out.nearest_rear_m == pytest.approx(0.6, abs=1e-3)

    # Reviewer invariant: confidence threshold genuinely gates detections
    fusion.min_confidence_threshold = 0.99
    gated_out = fusion.fuse(frame, pose, dt=0.05)
    assert gated_out.filtered_low_confidence >= 1
    assert len(gated_out.detections) == 0


def test_inverse_variance_fusion_equation_matches_math() -> None:
    cfg = load_config()
    fusion = SensorFusionEngine(cfg.fusion, cfg.sensors)
    pose = Pose2D(2.0, 2.0, 0.0)
    fusion.reset(pose)

    # Two sensors measuring same forward obstacle at 0 deg with different variances
    m1 = RangeMeasurement("lidar", 0.0, 0.0, 0.0, 2.00, 2.00, 0.02, valid=True, hit=True)
    m2 = RangeMeasurement("depth_camera", 0.0, 0.0, 0.0, 2.10, 2.00, 0.04, valid=True, hit=True)
    frame = SensorSuiteFrame(timestamp_s=0.1, lidar_readings=[m1], depth_readings=[m2])

    out = fusion.fuse(frame, pose, dt=0.05)
    assert len(out.detections) == 1
    w1 = cfg.fusion["sensor_weights"]["lidar"]
    w2 = cfg.fusion["sensor_weights"]["depth_camera"]
    expected = (w1 * 2.00 / (0.02**2) + w2 * 2.10 / (0.04**2)) / (w1 / (0.02**2) + w2 / (0.04**2))
    assert out.detections[0].range_m == pytest.approx(expected, abs=1e-4)
    assert set(out.detections[0].contributing_sensors) == {"lidar", "depth_camera"}


def test_occupancy_grid_updates_and_stale_decay() -> None:
    cfg = load_config()
    grid = OccupancyGrid(8.0, 6.0, cfg.fusion["occupancy_grid"])
    fusion = SensorFusionEngine(cfg.fusion, cfg.sensors)
    pose = Pose2D(1.0, 3.0, 0.0)
    fusion.reset(pose)

    hit = RangeMeasurement("lidar", 0.0, 0.0, 0.0, 2.5, 2.5, 0.015, valid=True, hit=True)
    frame = SensorSuiteFrame(timestamp_s=0.1, lidar_readings=[hit])
    out = fusion.fuse(frame, pose, dt=0.05)

    for _ in range(3):
        grid.update_from_observations(pose, [hit], out.detections)

    states = grid.cell_states()
    hc, hr = grid.world_to_grid(3.5, 3.0)
    fc, fr = grid.world_to_grid(2.0, 3.0)
    assert states[hr, hc] == CELL_OCCUPIED
    assert states[fr, fc] == CELL_FREE

    # Verify stale positive occupancy decays over time
    before_lo = float(grid.log_odds[hr, hc])
    grid.decay_stale_cells(2.0)
    assert float(grid.log_odds[hr, hc]) < before_lo
