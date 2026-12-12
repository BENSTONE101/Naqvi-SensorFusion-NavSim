"""Three.js-inspired interactive 3D warehouse & AMR viewport rendered via QPainter.

Visual fidelity upgrades matching the reference screenshots:
- Directional ground-cast shadows for every 3D obstacle and the AMR chassis
- Dense 0.5m/2.0m dark warehouse grid with subtle perimeter arena walls
- Thick glowing hollow rings for BASE (emerald) and Targets A, B, C, D (cyan)
- Detailed 3D AMR robot: two-tier dark navy body, 3 glowing cyan front sensor eyes,
  left/right 3D cylindrical wheels, cyan top light bar, glossy black LiDAR dome
  with specular highlight, emerald heading wedge, and 5 sharp emerald ultrasonic cones
- Crisp cyan LiDAR rays terminating with glowing hit dots on obstacles
- 3D pitched amber/orange Depth Camera ray fan (multi-elevation rays)
- Glowing amber A* planned path with waypoint dots + floating 'Replanning...' badge
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from core.simulation_engine import ObstacleSnapshot, SimStatus, SimulationSnapshot

# Exact muted warehouse block colors from the reference screenshots
_OBSTACLE_PALETTE: tuple[QColor, ...] = (
    QColor(46, 54, 68, 250),   # dark slate blue
    QColor(38, 56, 62, 250),   # deep teal cylinder
    QColor(44, 58, 52, 250),   # muted olive/green box
    QColor(64, 48, 66, 250),   # dark plum box
    QColor(72, 52, 46, 250),   # dark rust/brown box
    QColor(52, 58, 72, 250),   # charcoal indigo
)


class SimulationCanvas3D(QWidget):
    """Real-time interactive 3D perspective renderer with cast shadows and sensor FX."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(600, 460)
        self.setMouseTracking(True)

        self._snapshot: SimulationSnapshot | None = None

        # Camera state: "free", "follow", "topdown", "orbit"
        self._camera_mode: str = "free"
        self._yaw_deg: float = -78.0
        self._pitch_deg: float = 44.0
        self._distance: float = 24.5
        self._target = np.array([12.0, 9.0, 0.2], dtype=np.float64)
        self._fov_deg: float = 44.0
        self._initialized_target: bool = False

        self._mouse_mode: str | None = None
        self._last_pos: QPointF | None = None

        # Layer toggles
        self.show_trajectory: bool = True
        self.show_planned_path: bool = True
        self.show_local_trajectory: bool = False
        self.show_sensor_rays: bool = True
        self.show_occupancy_grid: bool = False
        self.show_obstacle_labels: bool = False
        self.show_coordinates: bool = False
        self.speed_label: str = "1x"

        # Directional overhead-angled light (drives both Lambertian shading & cast floor shadows)
        light = np.array([0.48, -0.36, 0.80], dtype=np.float64)
        self._light_dir = light / np.linalg.norm(light)

    def set_snapshot(self, snapshot: SimulationSnapshot) -> None:
        self._snapshot = snapshot
        if not self._initialized_target:
            self._target = np.array([snapshot.arena_width_m * 0.5, snapshot.arena_height_m * 0.5, 0.15], dtype=np.float64)
            self._distance = max(snapshot.arena_width_m, snapshot.arena_height_m) * 0.86
            self._initialized_target = True

        if self._camera_mode == "follow":
            self._target = np.array([snapshot.true_pose.x, snapshot.true_pose.y, 0.25], dtype=np.float64)
        elif self._camera_mode == "orbit":
            self._yaw_deg = (self._yaw_deg + 0.35) % 360.0
        self.update()

    def set_camera_mode(self, mode: str) -> None:
        self._camera_mode = mode
        if self._snapshot is None:
            self.update()
            return
        aw, ah = self._snapshot.arena_width_m, self._snapshot.arena_height_m
        if mode == "follow":
            self._distance = 6.2
            self._pitch_deg = 32.0
            self._target = np.array([self._snapshot.true_pose.x, self._snapshot.true_pose.y, 0.25], dtype=np.float64)
        elif mode == "topdown":
            self._yaw_deg = -90.0
            self._pitch_deg = 87.0
            self._target = np.array([aw * 0.5, ah * 0.5, 0.0], dtype=np.float64)
            self._distance = max(aw, ah) * 1.18
        elif mode == "orbit":
            self._pitch_deg = 40.0
            self._target = np.array([aw * 0.5, ah * 0.5, 0.15], dtype=np.float64)
            self._distance = max(aw, ah) * 0.86
        else:  # "free"
            self._yaw_deg = -78.0
            self._pitch_deg = 44.0
            self._target = np.array([aw * 0.5, ah * 0.5, 0.15], dtype=np.float64)
            self._distance = max(aw, ah) * 0.86
        self.update()

    def set_chase_mode(self, enabled: bool) -> None:
        self.set_camera_mode("follow" if enabled else "free")

    def zoom_in(self) -> None:
        self._distance = max(2.8, self._distance * 0.85)
        self.update()

    def zoom_out(self) -> None:
        self._distance = min(55.0, self._distance * 1.18)
        self.update()

    def fit_to_arena(self) -> None:
        self.set_camera_mode("free")

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.angleDelta().y() > 0:
            self.zoom_in()
        elif event.angleDelta().y() < 0:
            self.zoom_out()
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._last_pos = event.position()
        if event.button() == Qt.MouseButton.LeftButton:
            self._mouse_mode = "orbit"
            if self._camera_mode == "orbit":
                self._camera_mode = "free"
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._mouse_mode = "pan"
            self._camera_mode = "free"
            self.setCursor(Qt.CursorShape.SizeAllCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._mouse_mode is None or self._last_pos is None:
            return
        pos = event.position()
        dx = pos.x() - self._last_pos.x()
        dy = pos.y() - self._last_pos.y()
        self._last_pos = pos

        if self._mouse_mode == "orbit":
            self._yaw_deg = (self._yaw_deg - dx * 0.45) % 360.0
            self._pitch_deg = max(12.0, min(88.0, self._pitch_deg + dy * 0.35))
        elif self._mouse_mode == "pan":
            yaw = math.radians(self._yaw_deg)
            scale = self._distance * 0.0018
            right = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
            fwd_xy = np.array([-math.cos(yaw), -math.sin(yaw), 0.0])
            self._target = self._target - right * (dx * scale) + fwd_xy * (dy * scale)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._mouse_mode = None
        self.setCursor(Qt.CursorShape.ArrowCursor)

    def _camera_basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        yaw = math.radians(self._yaw_deg)
        pitch = math.radians(self._pitch_deg)
        cam_offset = np.array(
            [
                self._distance * math.cos(pitch) * math.cos(yaw),
                self._distance * math.cos(pitch) * math.sin(yaw),
                self._distance * math.sin(pitch),
            ],
            dtype=np.float64,
        )
        cam_pos = self._target + cam_offset
        forward = self._target - cam_pos
        forward /= max(float(np.linalg.norm(forward)), 1e-9)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(forward, world_up)
        n_r = float(np.linalg.norm(right))
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64) if n_r < 1e-6 else right / n_r
        up = np.cross(right, forward)
        focal = (0.5 * min(self.width(), self.height())) / math.tan(math.radians(self._fov_deg * 0.5))
        return cam_pos, right, up, forward, focal

    def _project_points(
        self, pts: np.ndarray, cam_pos: np.ndarray, right: np.ndarray, up: np.ndarray, forward: np.ndarray, focal: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rel = pts - cam_pos
        cz = rel @ forward
        cx = rel @ right
        cy = rel @ up
        safe_z = np.where(cz > 0.15, cz, 0.15)
        sx = 0.5 * self.width() + (cx / safe_z) * focal
        sy = 0.5 * self.height() - (cy / safe_z) * focal
        return sx, sy, cz

    def _project_one(
        self, x: float, y: float, z: float, cam_pos: np.ndarray, right: np.ndarray, up: np.ndarray, forward: np.ndarray, focal: float
    ) -> tuple[QPointF, float] | None:
        rel = np.array([x - cam_pos[0], y - cam_pos[1], z - cam_pos[2]], dtype=np.float64)
        cz = float(np.dot(rel, forward))
        if cz <= 0.15:
            return None
        cx = float(np.dot(rel, right))
        cy = float(np.dot(rel, up))
        return QPointF(0.5 * self.width() + (cx / cz) * focal, 0.5 * self.height() - (cy / cz) * focal), cz

    def _shade_color(self, base: QColor, normal: np.ndarray, ambient: float = 0.34) -> QColor:
        n_len = float(np.linalg.norm(normal))
        ndotl = max(0.0, float(np.dot(normal / n_len, self._light_dir))) if n_len > 1e-9 else 0.5
        factor = min(1.30, ambient + (1.0 - ambient) * ndotl)
        return QColor(
            min(255, int(base.red() * factor)),
            min(255, int(base.green() * factor)),
            min(255, int(base.blue() * factor)),
            base.alpha(),
        )

    def _obstacle_footprint(self, obs: ObstacleSnapshot) -> list[tuple[float, float]]:
        if obs.shape == "circle":
            sides = 18
            return [
                (
                    obs.x + obs.radius_m * math.cos(2.0 * math.pi * k / sides),
                    obs.y + obs.radius_m * math.sin(2.0 * math.pi * k / sides),
                )
                for k in range(sides)
            ]
        return list(obs.world_vertices)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Deep space-navy backdrop matching Image 3
        painter.fillRect(self.rect(), QColor("#060a12"))

        snap = self._snapshot
        if snap is None:
            return

        cam_pos, right, up, forward, focal = self._camera_basis()
        proj = lambda x, y, z: self._project_one(x, y, z, cam_pos, right, up, forward, focal)
        aw, ah = snap.arena_width_m, snap.arena_height_m

        # 1. Matte dark warehouse floor slab
        corners = [proj(0.0, 0.0, 0.0), proj(aw, 0.0, 0.0), proj(aw, ah, 0.0), proj(0.0, ah, 0.0)]
        if all(p is not None for p in corners):
            painter.setBrush(QColor("#141b27"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPolygon(QPolygonF([p[0] for p in corners if p is not None]))

        # 2. Optional occupancy grid overlay
        if self.show_occupancy_grid and snap.occupancy_grid is not None:
            self._draw_occupancy_floor(painter, snap, cam_pos, right, up, forward, focal)

        # 3. Crisp 0.5m / 2.0m warehouse grid + subtle center crosshairs (matching Images 1 & 3)
        self._draw_floor_grid(painter, aw, ah, proj)

        # 4. Soft ground-cast shadows from all obstacles & robot (Three.js directional shadow feel!)
        self._draw_cast_shadows(painter, snap, proj)

        # 5. Thick dark perimeter arena walls
        self._draw_arena_walls(painter, aw, ah, cam_pos, proj)

        # 6. Glowing hollow torus rings for BASE (emerald) and Targets A, B, C, D (cyan)
        for name, tx, ty in snap.named_targets:
            if name.lower() == "base":
                self._draw_glow_ring(
                    painter, tx, ty, 0.58, 0.78, QColor("#10e898"), "BASE",
                    active=snap.destination_name.lower() == "base", stem=True, proj=proj
                )
            else:
                self._draw_glow_ring(
                    painter, tx, ty, 0.58, 0.76, QColor("#00d4ff"), name,
                    active=snap.destination_name.lower() == name.lower(), stem=False, proj=proj
                )

        # 7. Glowing amber A* planned path with glowing waypoint nodes
        if self.show_planned_path and len(snap.global_path) >= 2:
            # Outer soft amber glow
            self._draw_3d_polyline(painter, snap.global_path, 0.06, QColor(245, 158, 11, 75), 5.5, Qt.PenStyle.SolidLine, proj)
            self._draw_3d_polyline(painter, snap.global_path, 0.06, QColor("#f59e0b"), 2.2, Qt.PenStyle.SolidLine, proj)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#fbbf24"))
            for wx, wy in snap.global_path[::2]:
                p = proj(wx, wy, 0.07)
                if p:
                    painter.drawEllipse(p[0], 3.2, 3.2)

        if self.show_trajectory and len(snap.trajectory) >= 2:
            self._draw_3d_polyline(painter, snap.trajectory, 0.03, QColor(56, 189, 248, 135), 1.6, Qt.PenStyle.SolidLine, proj)

        # 8. 5 sharp glowing emerald Ultrasonic cones on the floor (when enabled)
        flags = dict(snap.sensor_flags)
        if self.show_sensor_rays and flags.get("ultrasonic", False):
            self._draw_ultrasonic_cones(painter, snap, proj)

        # 9. Depth-sorted 3D solids (obstacles + detailed AMR robot)
        drawables: list[tuple[float, str, object, int]] = []
        for idx, obs in enumerate(snap.obstacles):
            d = float(np.linalg.norm(np.array([obs.x, obs.y, 0.8]) - cam_pos))
            drawables.append((d, "obs", obs, idx))
        robot_d = float(np.linalg.norm(np.array([snap.true_pose.x, snap.true_pose.y, 0.25]) - cam_pos))
        drawables.append((robot_d, "robot", snap, -1))
        drawables.sort(key=lambda item: item[0], reverse=True)

        for _d, kind, obj, idx in drawables:
            if kind == "obs":
                self._draw_3d_obstacle(painter, obj, idx, cam_pos, proj)  # type: ignore[arg-type]
            else:
                self._draw_3d_robot(painter, obj, cam_pos, proj)  # type: ignore[arg-type]

        # 10. Crisp cyan LiDAR rays + 3D pitched amber Depth rays with glowing hit dots
        if self.show_sensor_rays and snap.sensor_rays:
            self._draw_3d_sensor_rays(painter, snap, proj)

        # 11. Translucent centered "Replanning..." pill (matching Image 3)
        if snap.is_replanning and snap.status == SimStatus.RUNNING:
            self._draw_replanning_pill(painter)

        # 12. Bottom-left telemetry pill & bottom-right legend (matching Image 3)
        self._draw_bottom_overlays(painter, snap)

    def _draw_floor_grid(self, painter: QPainter, aw: float, ah: float, proj) -> None:
        # Fine 0.5m grid lines
        painter.setPen(QPen(QColor(34, 46, 68, 110), 0.8))
        x = 0.5
        while x < aw:
            p1, p2 = proj(x, 0.0, 0.0), proj(x, ah, 0.0)
            if p1 and p2:
                painter.drawLine(p1[0], p2[0])
            x += 0.5
        y = 0.5
        while y < ah:
            p1, p2 = proj(0.0, y, 0.0), proj(aw, y, 0.0)
            if p1 and p2:
                painter.drawLine(p1[0], p2[0])
            y += 0.5

        # Subtle center axes through BASE (matching Image 3)
        painter.setPen(QPen(QColor(56, 74, 102, 160), 1.2))
        cx, cy = aw * 0.5, ah * 0.5
        a1, a2 = proj(cx, 0.0, 0.01), proj(cx, ah, 0.01)
        b1, b2 = proj(0.0, cy, 0.01), proj(aw, cy, 0.01)
        if a1 and a2:
            painter.drawLine(a1[0], a2[0])
        if b1 and b2:
            painter.drawLine(b1[0], b2[0])

    def _draw_cast_shadows(self, painter: QPainter, snap: SimulationSnapshot, proj) -> None:
        """Project soft directional shadows onto z=0.01 opposite the light vector."""
        sx_off = -self._light_dir[0] / max(self._light_dir[2], 0.35)
        sy_off = -self._light_dir[1] / max(self._light_dir[2], 0.35)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(4, 7, 13, 155))

        for obs in snap.obstacles:
            h = 1.25 if obs.is_dynamic else 1.65
            fp = self._obstacle_footprint(obs)
            dx, dy = sx_off * h, sy_off * h
            # Cast top shadow polygon + hull quads
            shadow_pts = [proj(vx + dx, vy + dy, 0.01) for vx, vy in fp]
            if all(p is not None for p in shadow_pts):
                painter.drawPolygon(QPolygonF([p[0] for p in shadow_pts if p is not None]))
            for i in range(len(fp)):
                ax, ay = fp[i]
                bx, by = fp[(i + 1) % len(fp)]
                q = [proj(ax, ay, 0.01), proj(bx, by, 0.01), proj(bx + dx, by + dy, 0.01), proj(ax + dx, ay + dy, 0.01)]
                if all(p is not None for p in q):
                    painter.drawPolygon(QPolygonF([p[0] for p in q if p is not None]))

        # Robot drop shadow
        p = snap.true_pose
        r_shad = [
            proj(p.x + sx_off * 0.28 + 0.38 * math.cos(2 * math.pi * k / 12), p.y + sy_off * 0.28 + 0.38 * math.sin(2 * math.pi * k / 12), 0.01)
            for k in range(12)
        ]
        if all(pt is not None for pt in r_shad):
            painter.drawPolygon(QPolygonF([pt[0] for pt in r_shad if pt is not None]))

    def _draw_occupancy_floor(
        self, painter: QPainter, snap: SimulationSnapshot, cam_pos, right, up, forward, focal
    ) -> None:
        grid = snap.occupancy_grid
        if grid is None:
            return
        res = snap.occupancy_resolution_m
        occ_r, occ_c = np.where(grid > 0.65)
        if occ_r.size > 0:
            pts = np.column_stack(((occ_c + 0.5) * res, (occ_r + 0.5) * res, np.full(occ_r.size, 0.02)))
            sx, sy, cz = self._project_points(pts, cam_pos, right, up, forward, focal)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(239, 68, 68, 125))
            for i in range(occ_r.size):
                if cz[i] > 0.2:
                    sz = max(2.2, min(7.0, (res * focal) / cz[i]))
                    painter.drawRect(QRectF(sx[i] - 0.5 * sz, sy[i] - 0.5 * sz, sz, sz))

    def _draw_arena_walls(self, painter: QPainter, aw: float, ah: float, cam_pos: np.ndarray, proj) -> None:
        wall_h = 1.05
        segs = [((0.0, 0.0), (aw, 0.0)), ((aw, 0.0), (aw, ah)), ((aw, ah), (0.0, ah)), ((0.0, ah), (0.0, 0.0))]
        segs.sort(
            key=lambda s: float(np.linalg.norm(np.array([0.5 * (s[0][0] + s[1][0]), 0.5 * (s[0][1] + s[1][1]), 0.5]) - cam_pos)),
            reverse=True,
        )
        for (x1, y1), (x2, y2) in segs:
            p1, p2, p3, p4 = proj(x1, y1, 0.0), proj(x2, y2, 0.0), proj(x2, y2, wall_h), proj(x1, y1, wall_h)
            if p1 and p2 and p3 and p4:
                painter.setBrush(QColor(13, 19, 30, 175))
                painter.setPen(QPen(QColor("#243044"), 1.6))
                painter.drawPolygon(QPolygonF([p1[0], p2[0], p3[0], p4[0]]))

    def _draw_glow_ring(
        self,
        painter: QPainter,
        x: float,
        y: float,
        r_in: float,
        r_out: float,
        color: QColor,
        label: str,
        *,
        active: bool,
        stem: bool,
        proj,
    ) -> None:
        """Draw a thick hollow glowing torus ribbon on the floor + floating label."""
        segs = 28
        outer = [proj(x + r_out * math.cos(2 * math.pi * k / segs), y + r_out * math.sin(2 * math.pi * k / segs), 0.03) for k in range(segs)]
        inner = [proj(x + r_in * math.cos(2 * math.pi * k / segs), y + r_in * math.sin(2 * math.pi * k / segs), 0.03) for k in range(segs)]
        if all(p is not None for p in outer) and all(p is not None for p in inner):
            path = QPainterPath()
            path.setFillRule(Qt.FillRule.OddEvenFill)
            path.addPolygon(QPolygonF([p[0] for p in outer if p is not None]))
            path.closeSubpath()
            path.addPolygon(QPolygonF([p[0] for p in inner if p is not None]))
            path.closeSubpath()
            # Soft outer glow
            painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 85), 5.0 if active else 3.0))
            painter.setBrush(QBrush(QColor(color.red(), color.green(), color.blue(), 225)))
            painter.drawPath(path)

        if stem:
            s0 = proj(x, y, 0.56)
            s1 = proj(x, y, 1.20)
            if s0 and s1:
                painter.setPen(QPen(QColor("#facc15"), 1.6))
                painter.drawLine(s0[0], s1[0])

        lbl_p = proj(x, y, 1.32 if stem else 0.95)
        if lbl_p:
            font_sz = 12 if stem else (11 if active else 10)
            painter.setFont(QFont("Segoe UI", font_sz, QFont.Weight.Bold))
            painter.setPen(color)
            offset_x = 22 if len(label) > 1 else 5
            painter.drawText(QPointF(lbl_p[0].x() - offset_x, lbl_p[0].y()), label)

    def _draw_ultrasonic_cones(self, painter: QPainter, snap: SimulationSnapshot, proj) -> None:
        """Draw 5 sharp translucent glowing emerald ultrasonic wedges (matching Images 1 & 2)."""
        pose = snap.true_pose
        cone_dirs = (0.0, math.radians(42), math.radians(-42), math.radians(92), math.radians(-92))
        cone_len = 2.65
        half_ang = math.radians(7.5)
        p0 = proj(pose.x, pose.y, 0.09)
        if not p0:
            return
        painter.setPen(Qt.PenStyle.NoPen)
        for d_ang in cone_dirs:
            a1 = pose.theta + d_ang - half_ang
            a2 = pose.theta + d_ang + half_ang
            p1 = proj(pose.x + cone_len * math.cos(a1), pose.y + cone_len * math.sin(a1), 0.07)
            p2 = proj(pose.x + cone_len * math.cos(a2), pose.y + cone_len * math.sin(a2), 0.07)
            if p1 and p2:
                tip = QPointF(0.5 * (p1[0].x() + p2[0].x()), 0.5 * (p1[0].y() + p2[0].y()))
                g = QLinearGradient(p0[0], tip)
                g.setColorAt(0.0, QColor(16, 232, 140, 125))
                g.setColorAt(0.65, QColor(16, 210, 120, 62))
                g.setColorAt(1.0, QColor(16, 185, 129, 12))
                painter.setBrush(QBrush(g))
                painter.drawPolygon(QPolygonF([p0[0], p1[0], p2[0]]))

    def _draw_3d_polyline(
        self, painter: QPainter, pts: tuple[tuple[float, float], ...], z: float, color: QColor, width: float, style: Qt.PenStyle, proj
    ) -> None:
        path = QPainterPath()
        started = False
        for px, py in pts:
            p = proj(px, py, z)
            if p is None:
                started = False
                continue
            if not started:
                path.moveTo(p[0])
                started = True
            else:
                path.lineTo(p[0])
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color, width, style))
        painter.drawPath(path)

    def _draw_3d_prism(
        self, painter: QPainter, footprint: list[tuple[float, float]], z0: float, z1: float, base_color: QColor, edge_color: QColor | None, cam_pos: np.ndarray, proj
    ) -> None:
        n = len(footprint)
        if n < 3:
            return
        faces: list[tuple[float, QPolygonF, QColor]] = []
        for i in range(n):
            ax, ay = footprint[i]
            bx, by = footprint[(i + 1) % n]
            p1, p2, p3, p4 = proj(ax, ay, z0), proj(bx, by, z0), proj(bx, by, z1), proj(ax, ay, z1)
            if not (p1 and p2 and p3 and p4):
                continue
            ex, ey = bx - ax, by - ay
            normal = np.array([ey, -ex, 0.0], dtype=np.float64)
            to_cam = cam_pos - np.array([0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (z0 + z1)])
            if float(np.dot(normal, to_cam)) < 0.0:
                normal = -normal
            faces.append((float(np.linalg.norm(to_cam)), QPolygonF([p1[0], p2[0], p3[0], p4[0]]), self._shade_color(base_color, normal)))

        faces.sort(key=lambda f: f[0], reverse=True)
        painter.setPen(QPen(edge_color, 0.7) if edge_color is not None else Qt.PenStyle.NoPen)
        for _d, poly, col in faces:
            painter.setBrush(QBrush(col))
            painter.drawPolygon(poly)

        top_pts = [proj(vx, vy, z1) for vx, vy in footprint]
        if all(p is not None for p in top_pts):
            painter.setBrush(QBrush(self._shade_color(base_color, np.array([0.0, 0.0, 1.0]), ambient=0.45)))
            painter.setPen(QPen(edge_color, 0.8) if edge_color is not None else Qt.PenStyle.NoPen)
            painter.drawPolygon(QPolygonF([p[0] for p in top_pts if p is not None]))

    def _draw_3d_obstacle(
        self, painter: QPainter, obs: ObstacleSnapshot, idx: int, cam_pos: np.ndarray, proj
    ) -> None:
        if obs.is_dynamic:
            base_col = QColor(156, 86, 30, 250)
            edge_col = None if obs.shape == "circle" else QColor(245, 158, 11, 90)
            height = 1.25
        else:
            base_col = _OBSTACLE_PALETTE[idx % len(_OBSTACLE_PALETTE)]
            edge_col = None if obs.shape == "circle" else QColor(90, 108, 132, 70)
            height = 1.65

        fp = self._obstacle_footprint(obs)
        self._draw_3d_prism(painter, fp, 0.0, height, base_col, edge_col, cam_pos, proj)

        if obs.is_dynamic and math.hypot(obs.vx, obs.vy) > 0.02:
            p0 = proj(obs.x, obs.y, height + 0.08)
            p1 = proj(obs.x + obs.vx * 1.4, obs.y + obs.vy * 1.4, height + 0.08)
            if p0 and p1:
                painter.setPen(QPen(QColor("#fbbf24"), 2.4))
                painter.drawLine(p0[0], p1[0])

        if self.show_obstacle_labels:
            lp = proj(obs.x, obs.y, height + 0.16)
            if lp:
                painter.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
                painter.setPen(QColor("#cbd5e1"))
                painter.drawText(QPointF(lp[0].x() - 18, lp[0].y()), obs.obstacle_id)

    def _draw_3d_robot(self, painter: QPainter, snap: SimulationSnapshot, cam_pos: np.ndarray, proj) -> None:
        """Detailed two-tier AMR robot matching Figure 2 (Perspective & Top views)."""
        pose = snap.true_pose
        c_th, s_th = math.cos(pose.theta), math.sin(pose.theta)
        flags = dict(snap.sensor_flags)

        def to_w(lx: float, ly: float) -> tuple[float, float]:
            return pose.x + lx * c_th - ly * s_th, pose.y + lx * s_th + ly * c_th

        hl, hw = 0.42, 0.34
        # 1. Left & right 3D side wheels
        for side in (-1.0, 1.0):
            wy = side * (hw + 0.055)
            wheel_fp = [to_w(-0.15, wy - 0.045), to_w(0.15, wy - 0.045), to_w(0.15, wy + 0.045), to_w(-0.15, wy + 0.045)]
            self._draw_3d_prism(painter, wheel_fp, 0.01, 0.24, QColor("#1f242c"), QColor("#374151"), cam_pos, proj)

        # 2. Lower dark navy chassis body
        body_col = QColor("#991b1b") if snap.status == SimStatus.COLLISION else QColor("#0d1a2c")
        lower_fp = [to_w(-hl, -hw), to_w(hl, -hw), to_w(hl, hw), to_w(-hl, hw)]
        self._draw_3d_prism(painter, lower_fp, 0.07, 0.27, body_col, QColor("#1e3a5f"), cam_pos, proj)

        # 3. Upper chamfered deck
        upper_fp = [to_w(-hl * 0.86, -hw * 0.86), to_w(hl * 0.86, -hw * 0.86), to_w(hl * 0.86, hw * 0.86), to_w(-hl * 0.86, hw * 0.86)]
        self._draw_3d_prism(painter, upper_fp, 0.27, 0.36, QColor("#102036"), QColor("#25466b"), cam_pos, proj)

        # 4. Three glowing cyan front ultrasonic/sensor eyes on front bumper (Image 2!)
        eye_col = QColor("#22d3ee") if (flags.get("ultrasonic") or flags.get("depth_camera")) else QColor("#334155")
        painter.setPen(QPen(QColor("#083344"), 0.8))
        painter.setBrush(eye_col)
        for ey in (-0.18, 0.0, 0.18):
            ex, ey_w = to_w(hl + 0.02, ey)
            ep = proj(ex, ey_w, 0.18)
            if ep:
                painter.drawEllipse(ep[0], 3.2, 3.2)

        # 5. Glowing cyan top front depth-camera light bar (Image 2!)
        bx1, by1 = to_w(hl * 0.65, -hw * 0.65)
        bx2, by2 = to_w(hl * 0.65, hw * 0.65)
        p_b1, p_b2 = proj(bx1, by1, 0.37), proj(bx2, by2, 0.37)
        if p_b1 and p_b2:
            bar_col = QColor("#22d3ee") if flags.get("depth_camera", False) else QColor("#334155")
            painter.setPen(QPen(bar_col, 3.6))
            painter.drawLine(p_b1[0], p_b2[0])

        # 6. Glowing emerald heading pointer wedge in front of dome (Image 2!)
        w_tip = proj(*to_w(hl * 0.56, 0.0), 0.38)
        w_l = proj(*to_w(hl * 0.14, 0.11), 0.38)
        w_r = proj(*to_w(hl * 0.14, -0.11), 0.38)
        if w_tip and w_l and w_r:
            painter.setBrush(QColor("#10e898"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPolygon(QPolygonF([w_tip[0], w_l[0], w_r[0]]))

        # 7. Glossy black LiDAR dome on top center (Image 2!)
        dome_c = proj(pose.x, pose.y, 0.48)
        if dome_c:
            # Estimate projected radius in pixels
            edge_p = proj(pose.x + 0.16, pose.y, 0.48)
            rad_px = max(5.5, min(20.0, math.hypot(edge_p[0].x() - dome_c[0].x(), edge_p[0].y() - dome_c[0].y()) if edge_p else 9.0))
            rg = QRadialGradient(QPointF(dome_c[0].x() - rad_px * 0.25, dome_c[0].y() - rad_px * 0.3), rad_px * 1.2)
            rg.setColorAt(0.0, QColor("#334155") if flags.get("lidar", False) else QColor("#1e293b"))
            rg.setColorAt(0.45, QColor("#090d14"))
            rg.setColorAt(1.0, QColor("#020408"))
            painter.setBrush(QBrush(rg))
            painter.setPen(QPen(QColor("#06b6d4") if flags.get("lidar", False) else QColor("#334155"), 1.0))
            painter.drawEllipse(dome_c[0], rad_px, rad_px * 0.92)

    def _draw_3d_sensor_rays(self, painter: QPainter, snap: SimulationSnapshot, proj) -> None:
        """Crisp cyan LiDAR rays + 3D multi-pitch amber Depth rays with glowing hit dots."""
        for x1, y1, x2, y2, kind in snap.sensor_rays:
            if kind == "lidar":
                p1, p2 = proj(x1, y1, 0.44), proj(x2, y2, 0.44)
                if p1 and p2:
                    painter.setPen(QPen(QColor(0, 212, 255, 115), 1.15))
                    painter.drawLine(p1[0], p2[0])
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor("#22d3ee"))
                    painter.drawEllipse(p2[0], 2.2, 2.2)
            elif kind == "depth":
                # Render 3D pitch-spread (3 elevation bands) matching paper's 5x3 depth ray grid!
                for z_end in (0.24, 0.46, 0.68):
                    p1, p2 = proj(x1, y1, 0.32), proj(x2, y2, z_end)
                    if p1 and p2:
                        painter.setPen(QPen(QColor(245, 158, 11, 130), 1.1))
                        painter.drawLine(p1[0], p2[0])
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.setBrush(QColor("#fb923c"))
                        painter.drawEllipse(p2[0], 2.0, 2.0)

    def _draw_replanning_pill(self, painter: QPainter) -> None:
        w, h = 154, 42
        rect = QRectF(0.5 * (self.width() - w), 0.5 * (self.height() - h) - 18, w, h)
        painter.setBrush(QColor(13, 25, 42, 232))
        painter.setPen(QPen(QColor("#0284c7"), 1.5))
        painter.drawRoundedRect(rect, 8, 8)
        painter.setPen(QColor("#38bdf8"))
        painter.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Replanning...")

    def _draw_bottom_overlays(self, painter: QPainter, snap: SimulationSnapshot) -> None:
        # Bottom-left mini telemetry strip (matching Image 3)
        h_box, w_box = 50, 308
        rect = QRectF(14, self.height() - h_box - 12, w_box, h_box)
        painter.setBrush(QColor(10, 16, 26, 225))
        painter.setPen(QPen(QColor("#1a2538"), 1.1))
        painter.drawRoundedRect(rect, 8, 8)

        items = [
            (str(snap.total_detections), "Detections"),
            (str(snap.replanning_count), "Replans"),
            (f"{snap.path_length_m:.1f}m", "Travelled"),
            (f"{snap.sim_time_s:.0f}s", "Time"),
            (str(snap.goals_reached_count), "Goals"),
        ]
        col_w = w_box / len(items)
        for i, (val, lbl) in enumerate(items):
            cx = rect.x() + i * col_w
            painter.setFont(QFont("Consolas", 11, QFont.Weight.Bold))
            painter.setPen(QColor("#38bdf8"))
            painter.drawText(QRectF(cx, rect.y() + 5, col_w, 22), Qt.AlignmentFlag.AlignCenter, val)
            painter.setFont(QFont("Segoe UI", 8))
            painter.setPen(QColor("#64748b"))
            painter.drawText(QRectF(cx, rect.y() + 27, col_w, 18), Qt.AlignmentFlag.AlignCenter, lbl)

        # Bottom-right compact legend (matching Image 3)
        lw, lh = 122, 68
        lrect = QRectF(self.width() - lw - 14, self.height() - lh - 12, lw, lh)
        painter.setBrush(QColor(10, 16, 26, 225))
        painter.setPen(QPen(QColor("#1a2538"), 1.1))
        painter.drawRoundedRect(lrect, 8, 8)

        legend = [
            (QColor("#10e898"), "Start / Base"),
            (QColor("#00d4ff"), "Goal A B C D"),
            (QColor("#ef4444"), "Obstacles"),
            (QColor("#f59e0b"), "Path"),
        ]
        painter.setFont(QFont("Segoe UI", 8))
        for i, (col, text) in enumerate(legend):
            y = lrect.y() + 14 + i * 14
            painter.setBrush(col)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(lrect.x() + 13, y - 3), 3.3, 3.3)
            painter.setPen(QColor("#cbd5e1"))
            painter.drawText(QPointF(lrect.x() + 23, y), text)
