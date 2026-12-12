"""High-FPS interactive QPainter 2D canvas for live simulation and environment editing."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QMouseEvent, QPainter, QPainterPath, QPen, QPolygonF, QWheelEvent
from PySide6.QtWidgets import QWidget

from core.simulation_engine import ObstacleSnapshot, SimStatus, SimulationSnapshot


class SimulationCanvas(QWidget):
    """Renders the 2D arena, obstacles, robot, trajectories, sensors, and occupancy grid."""

    obstacle_selected = Signal(str)
    obstacle_moved = Signal(str, float, float)
    point_clicked = Signal(float, float)

    def __init__(self, *, editor_mode: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.editor_mode = editor_mode
        self.setMinimumSize(520, 420)
        self.setMouseTracking(True)

        self._snapshot: SimulationSnapshot | None = None
        self._selected_obstacle_id: str | None = None
        self._click_tool: str = "select"  # "select", "set_start", "set_goal"

        # View transform (world meters -> screen pixels)
        self._zoom: float = 1.0
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0
        self._auto_fit: bool = True

        # Interaction state
        self._dragging_obstacle: bool = False
        self._panning: bool = False
        self._last_mouse_pos: QPointF | None = None
        self._drag_offset_world: tuple[float, float] = (0.0, 0.0)

        # Visualization layer toggles
        self.show_trajectory: bool = True
        self.show_planned_path: bool = True
        self.show_local_trajectory: bool = True
        self.show_sensor_rays: bool = True
        self.show_occupancy_grid: bool = True
        self.show_obstacle_labels: bool = True
        self.show_coordinates: bool = True
        self.speed_label: str = "1.0x"

    def set_snapshot(self, snapshot: SimulationSnapshot) -> None:
        self._snapshot = snapshot
        self.update()

    def set_selected_obstacle(self, obstacle_id: str | None) -> None:
        self._selected_obstacle_id = obstacle_id
        self.update()

    def set_click_tool(self, tool: str) -> None:
        self._click_tool = tool
        if tool in ("set_start", "set_goal"):
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def zoom_in(self) -> None:
        self._auto_fit = False
        self._zoom = min(6.0, self._zoom * 1.2)
        self.update()

    def zoom_out(self) -> None:
        self._auto_fit = False
        self._zoom = max(0.35, self._zoom / 1.2)
        self.update()

    def fit_to_arena(self) -> None:
        self._auto_fit = True
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self.update()

    def _compute_transform(self) -> tuple[float, float, float]:
        """Return (pixels_per_meter, origin_screen_x, origin_screen_y) with +Y pointing up."""
        if self._snapshot is None:
            return 50.0, 40.0, self.height() - 40.0
        pad = 42.0
        aw = max(self._snapshot.arena_width_m, 1.0)
        ah = max(self._snapshot.arena_height_m, 1.0)
        avail_w = max(self.width() - 2.0 * pad, 50.0)
        avail_h = max(self.height() - 2.0 * pad, 50.0)
        base_scale = min(avail_w / aw, avail_h / ah)
        ppm = base_scale * self._zoom
        arena_px_w = aw * ppm
        arena_px_h = ah * ppm
        ox = 0.5 * (self.width() - arena_px_w) + self._pan_x
        oy = 0.5 * (self.height() + arena_px_h) + self._pan_y
        return ppm, ox, oy

    def world_to_screen(self, wx: float, wy: float) -> QPointF:
        ppm, ox, oy = self._compute_transform()
        return QPointF(ox + wx * ppm, oy - wy * ppm)

    def screen_to_world(self, sx: float, sy: float) -> tuple[float, float]:
        ppm, ox, oy = self._compute_transform()
        return (sx - ox) / ppm, (oy - sy) / ppm

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta > 0:
            self.zoom_in()
        elif delta < 0:
            self.zoom_out()
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._snapshot is None:
            return
        pos = event.position()
        wx, wy = self.screen_to_world(pos.x(), pos.y())

        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._panning = True
            self._auto_fit = False
            self._last_mouse_pos = pos
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if event.button() == Qt.MouseButton.LeftButton:
            if self.editor_mode:
                if self._click_tool in ("set_start", "set_goal"):
                    self.point_clicked.emit(wx, wy)
                    return
                picked = self._pick_obstacle_snapshot(wx, wy)
                if picked is not None:
                    self._selected_obstacle_id = picked.obstacle_id
                    self._dragging_obstacle = True
                    self._drag_offset_world = (picked.x - wx, picked.y - wy)
                    self.obstacle_selected.emit(picked.obstacle_id)
                    self.update()
                    return
                self._selected_obstacle_id = None
                self.obstacle_selected.emit("")
                self.update()
            else:
                self._panning = True
                self._auto_fit = False
                self._last_mouse_pos = pos
                self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._snapshot is None:
            return
        pos = event.position()
        if self._panning and self._last_mouse_pos is not None:
            delta = pos - self._last_mouse_pos
            self._pan_x += delta.x()
            self._pan_y += delta.y()
            self._last_mouse_pos = pos
            self.update()
            return

        if self._dragging_obstacle and self._selected_obstacle_id:
            wx, wy = self.screen_to_world(pos.x(), pos.y())
            nx = max(0.2, min(self._snapshot.arena_width_m - 0.2, wx + self._drag_offset_world[0]))
            ny = max(0.2, min(self._snapshot.arena_height_m - 0.2, wy + self._drag_offset_world[1]))
            self.obstacle_moved.emit(self._selected_obstacle_id, nx, ny)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging_obstacle = False
        if self._panning:
            self._panning = False
            self.setCursor(
                Qt.CursorShape.CrossCursor
                if self._click_tool in ("set_start", "set_goal")
                else Qt.CursorShape.ArrowCursor
            )

    def _pick_obstacle_snapshot(self, wx: float, wy: float) -> ObstacleSnapshot | None:
        if self._snapshot is None:
            return None
        for obs in reversed(self._snapshot.obstacles):
            if obs.shape == "circle":
                if math.hypot(wx - obs.x, wy - obs.y) <= obs.radius_m:
                    return obs
            else:
                verts = obs.world_vertices
                if verts:
                    poly = QPolygonF([QPointF(vx, vy) for vx, vy in verts])
                    if poly.containsPoint(QPointF(wx, wy), Qt.FillRule.OddEvenFill):
                        return obs
        return None

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#0a0f17"))

        snap = self._snapshot
        if snap is None:
            painter.setPen(QColor("#64748b"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No simulation loaded")
            return

        ppm, ox, oy = self._compute_transform()
        aw, ah = snap.arena_width_m, snap.arena_height_m

        # Arena interior background
        top_left = self.world_to_screen(0.0, ah)
        bottom_right = self.world_to_screen(aw, 0.0)
        arena_rect = QRectF(top_left, bottom_right)
        painter.fillRect(arena_rect, QColor("#111927"))

        # 1. Occupancy grid (Phase 6+)
        if self.show_occupancy_grid and snap.occupancy_grid is not None:
            self._draw_occupancy_grid(painter, snap, ppm)

        # 2. Engineering coordinate grid (1 m spacing)
        self._draw_grid(painter, aw, ah, ppm)

        # 3. Arena wall border
        painter.setPen(QPen(QColor("#475569"), 2.4))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(arena_rect)

        # 4. Sensor rays (Phase 5+)
        if self.show_sensor_rays and snap.sensor_rays:
            self._draw_sensor_rays(painter, snap)

        # 5. Obstacles (static & dynamic)
        for obs in snap.obstacles:
            self._draw_obstacle(painter, obs, ppm)

        # 6. Start & Goal markers
        self._draw_start_and_goal(painter, snap, ppm)

        # 7. Global & local planned paths (Phase 7+)
        if self.show_planned_path and len(snap.global_path) >= 2:
            self._draw_polyline(painter, snap.global_path, QColor("#a855f7"), 2.2, Qt.PenStyle.DashLine)
        if self.show_local_trajectory and len(snap.local_trajectory) >= 2:
            self._draw_polyline(painter, snap.local_trajectory, QColor("#facc15"), 2.4, Qt.PenStyle.SolidLine)

        # 8. Robot trajectory history
        if self.show_trajectory and len(snap.trajectory) >= 2:
            self._draw_polyline(painter, snap.trajectory, QColor("#38bdf8"), 2.2, Qt.PenStyle.SolidLine)

        # 9. Detected obstacle points (Phase 5-6+)
        if snap.detected_points:
            painter.setPen(Qt.PenStyle.NoPen)
            for px, py, conf in snap.detected_points:
                alpha = int(max(60, min(255, conf * 255)))
                painter.setBrush(QColor(244, 63, 94, alpha))
                pt = self.world_to_screen(px, py)
                painter.drawEllipse(pt, 3.0, 3.0)

        # 10. Robot body, wheels, heading & collision alert
        self._draw_robot(painter, snap, ppm)

        # 11. Canvas HUD overlay
        self._draw_hud(painter, snap)

    def _draw_grid(self, painter: QPainter, aw: float, ah: float, ppm: float) -> None:
        minor_pen = QPen(QColor("#1a2638"), 1.0)
        painter.setPen(minor_pen)
        for ix in range(1, int(math.ceil(aw))):
            p1 = self.world_to_screen(float(ix), 0.0)
            p2 = self.world_to_screen(float(ix), ah)
            painter.drawLine(p1, p2)
        for iy in range(1, int(math.ceil(ah))):
            p1 = self.world_to_screen(0.0, float(iy))
            p2 = self.world_to_screen(aw, float(iy))
            painter.drawLine(p1, p2)

        if self.show_coordinates:
            painter.setPen(QColor("#64748b"))
            painter.setFont(QFont("Consolas", 8))
            step = 2 if aw > 14 else 1
            for ix in range(0, int(math.floor(aw)) + 1, step):
                pt = self.world_to_screen(float(ix), 0.0)
                painter.drawText(QPointF(pt.x() - 8, pt.y() + 14), f"{ix}m")
            for iy in range(0, int(math.floor(ah)) + 1, step):
                pt = self.world_to_screen(0.0, float(iy))
                painter.drawText(QPointF(pt.x() - 28, pt.y() + 4), f"{iy}m")

    def _draw_occupancy_grid(self, painter: QPainter, snap: SimulationSnapshot, ppm: float) -> None:
        grid = snap.occupancy_grid
        if grid is None:
            return
        res = snap.occupancy_resolution_m
        cell_px = res * ppm
        rows, cols = grid.shape
        painter.setPen(Qt.PenStyle.NoPen)
        for r in range(rows):
            for c in range(cols):
                val = float(grid[r, c])
                if val > 0.65:
                    painter.setBrush(QColor(239, 68, 68, 105))
                elif val < 0.35:
                    painter.setBrush(QColor(16, 185, 129, 32))
                else:
                    continue
                tl = self.world_to_screen(c * res, (r + 1) * res)
                painter.drawRect(QRectF(tl.x(), tl.y(), cell_px + 0.5, cell_px + 0.5))

    def _draw_sensor_rays(self, painter: QPainter, snap: SimulationSnapshot) -> None:
        color_map = {
            "lidar": QColor(56, 189, 248, 65),
            "depth": QColor(168, 85, 247, 85),
            "ultrasonic": QColor(250, 204, 21, 95),
        }
        for x1, y1, x2, y2, kind in snap.sensor_rays:
            painter.setPen(QPen(color_map.get(kind, QColor(56, 189, 248, 60)), 1.0))
            painter.drawLine(self.world_to_screen(x1, y1), self.world_to_screen(x2, y2))

    def _draw_obstacle(self, painter: QPainter, obs: ObstacleSnapshot, ppm: float) -> None:
        is_sel = obs.obstacle_id == self._selected_obstacle_id
        if obs.is_dynamic:
            fill = QColor(217, 119, 6, 175)
            border = QColor("#fbbf24") if not is_sel else QColor("#ffffff")
        else:
            fill = QColor(51, 65, 85, 215)
            border = QColor("#64748b") if not is_sel else QColor("#38bdf8")

        painter.setBrush(QBrush(fill))
        painter.setPen(QPen(border, 2.5 if is_sel else 1.6))

        center = self.world_to_screen(obs.x, obs.y)
        if obs.shape == "circle":
            r_px = obs.radius_m * ppm
            painter.drawEllipse(center, r_px, r_px)
        else:
            poly = QPolygonF([self.world_to_screen(vx, vy) for vx, vy in obs.world_vertices])
            painter.drawPolygon(poly)

        # Draw dynamic motion hints (velocity arrow / orbit / waypoints)
        if obs.is_dynamic:
            if obs.movement_mode == "circular" and obs.orbit_center is not None:
                oc = self.world_to_screen(obs.orbit_center[0], obs.orbit_center[1])
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor(251, 191, 36, 90), 1.0, Qt.PenStyle.DotLine))
                painter.drawEllipse(oc, obs.orbit_radius_m * ppm, obs.orbit_radius_m * ppm)
            elif obs.movement_mode == "waypoint" and len(obs.waypoints) >= 2:
                self._draw_polyline(painter, obs.waypoints, QColor(251, 191, 36, 110), 1.2, Qt.PenStyle.DashLine)
            speed = math.hypot(obs.vx, obs.vy)
            if speed > 0.02:
                tip = self.world_to_screen(obs.x + obs.vx * 0.9, obs.y + obs.vy * 0.9)
                painter.setPen(QPen(QColor("#fde68a"), 2.0))
                painter.drawLine(center, tip)

        if self.show_obstacle_labels:
            painter.setPen(QColor("#f8fafc"))
            painter.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
            painter.drawText(QPointF(center.x() - 20, center.y() + 4), obs.obstacle_id)

    def _draw_start_and_goal(self, painter: QPainter, snap: SimulationSnapshot, ppm: float) -> None:
        # Start
        sp = self.world_to_screen(snap.start_xy[0], snap.start_xy[1])
        painter.setBrush(QColor(14, 165, 233, 45))
        painter.setPen(QPen(QColor("#38bdf8"), 2.0))
        painter.drawEllipse(sp, 10.0, 10.0)
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        painter.drawText(QPointF(sp.x() - 4, sp.y() + 4), "S")

        # Goal + tolerance zone
        gp = self.world_to_screen(snap.goal_xy[0], snap.goal_xy[1])
        tol_px = snap.goal_tolerance_m * ppm
        painter.setBrush(QColor(16, 185, 129, 35))
        painter.setPen(QPen(QColor("#10b981"), 1.5, Qt.PenStyle.DashLine))
        painter.drawEllipse(gp, tol_px, tol_px)

        painter.setBrush(QColor("#10b981"))
        painter.setPen(QPen(QColor("#d1fae5"), 1.6))
        painter.drawEllipse(gp, 8.0, 8.0)
        painter.setPen(QColor("#052e16"))
        painter.drawText(QPointF(gp.x() - 4, gp.y() + 4), "G")

    def _draw_polyline(
        self,
        painter: QPainter,
        points: tuple[tuple[float, float], ...],
        color: QColor,
        width: float,
        style: Qt.PenStyle,
    ) -> None:
        path = QPainterPath()
        first = self.world_to_screen(points[0][0], points[0][1])
        path.moveTo(first)
        for px, py in points[1:]:
            path.lineTo(self.world_to_screen(px, py))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color, width, style))
        painter.drawPath(path)

    def _draw_robot(self, painter: QPainter, snap: SimulationSnapshot, ppm: float) -> None:
        pose = snap.true_pose
        center = self.world_to_screen(pose.x, pose.y)
        r_px = max(8.0, snap.robot_radius_m * ppm)

        # Collision or proximity warning halo
        if snap.status == SimStatus.COLLISION:
            painter.setBrush(QColor(239, 68, 68, 75))
            painter.setPen(QPen(QColor("#ef4444"), 2.5))
            painter.drawEllipse(center, r_px * 1.45, r_px * 1.45)
        elif snap.min_clearance_m < 0.20:
            painter.setBrush(QColor(245, 158, 11, 45))
            painter.setPen(QPen(QColor("#f59e0b"), 1.5, Qt.PenStyle.DashLine))
            painter.drawEllipse(center, r_px * 1.3, r_px * 1.3)

        # Robot chassis
        body_color = QColor("#ef4444") if snap.status == SimStatus.COLLISION else QColor("#0284c7")
        painter.setBrush(body_color)
        painter.setPen(QPen(QColor("#e0f2fe"), 2.0))
        painter.drawEllipse(center, r_px, r_px)

        # Heading indicator arrow
        hx = pose.x + snap.robot_radius_m * 1.25 * math.cos(pose.theta)
        hy = pose.y + snap.robot_radius_m * 1.25 * math.sin(pose.theta)
        tip = self.world_to_screen(hx, hy)
        painter.setPen(QPen(QColor("#f8fafc"), 2.6))
        painter.drawLine(center, tip)

        # Velocity vector
        if abs(snap.v_mps) > 0.02:
            vx = pose.x + snap.v_mps * 0.75 * math.cos(pose.theta)
            vy = pose.y + snap.v_mps * 0.75 * math.sin(pose.theta)
            painter.setPen(QPen(QColor("#34d399"), 2.0))
            painter.drawLine(tip, self.world_to_screen(vx, vy))

    def _draw_hud(self, painter: QPainter, snap: SimulationSnapshot) -> None:
        hud_rect = QRectF(12, 10, 325, 48)
        painter.setBrush(QColor(15, 23, 42, 210))
        painter.setPen(QPen(QColor("#334155"), 1.0))
        painter.drawRoundedRect(hud_rect, 6, 6)

        painter.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
        painter.setPen(QColor("#38bdf8"))
        mode_tag = "EDITOR" if self.editor_mode else f"LIVE {self.speed_label}"
        painter.drawText(QPointF(22, 28), f"[{mode_tag}]  t={snap.sim_time_s:6.2f}s  |  {snap.config_id}")
        painter.setPen(QColor("#cbd5e1"))
        painter.setFont(QFont("Consolas", 8))
        painter.drawText(QPointF(22, 46), f"State: {snap.nav_state}   Obstacles: {len(snap.obstacles)}")
