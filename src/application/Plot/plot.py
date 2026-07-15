from __future__ import annotations

import json
from pathlib import Path

import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.application.Attitude import Attitude
from src.application.Orbit import cal_RO


PLANE_DEFINITIONS = (
    ("xy", 0, 1, "Radial [m]", "Along-track [m]"),
    ("yz", 1, 2, "Along-track [m]", "Cross-track [m]"),
    ("zx", 2, 0, "Cross-track [m]", "Radial [m]"),
)

# 表示範囲の強制固定をしないため _calculate_axis_limits は削除しています


def plot_relative_orbit(output_path: Path) -> list[Path]:
    """Save LVLH relative orbit plots for all child satellites."""
    saved_paths: list[Path] = []

    for child_satellite, relative_data in cal_RO.RELATIVE_ORBIT_DATA.items():
        position = relative_data["position"]

        # --- 3D Plot ---
        fig = plt.figure(figsize=(8, 8))  # グラフを1:1に近づけるため正方形に
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(position[:, 0], position[:, 1], position[:, 2], linewidth=1.0)
        ax.set_title(f"{child_satellite} Relative Orbit in LVLH")
        ax.set_xlabel("Radial [m]")
        ax.set_ylabel("Along-track [m]")
        ax.set_zlabel("Cross-track [m]")
        
        # 3Dグラフの枠自体の比率を 1:1:1 にする
        ax.set_box_aspect((1, 1, 1))
        ax.grid(True)

        # 拡張子を .svg に変更（dpi設定は不要なため削除）
        file_path = output_path / f"{child_satellite}_relative_orbit_lvlh.svg"
        fig.tight_layout()
        fig.savefig(file_path)
        plt.close(fig)
        saved_paths.append(file_path)

        # --- 2D Plots ---
        for plane_name, x_index, y_index, x_label, y_label in PLANE_DEFINITIONS:
            fig, ax = plt.subplots(figsize=(6, 6)) # グラフを1:1に近づけるため正方形に
            ax.plot(position[:, x_index], position[:, y_index], linewidth=1.0)
            ax.set_title(f"{child_satellite} Relative Orbit in LVLH ({plane_name.upper()} plane)")
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            
            # グラフ枠の形を 1:1 (正方形) にする
            ax.set_box_aspect(1)
            ax.grid(True)

            # 拡張子を .svg に変更
            plane_file_path = output_path / f"{child_satellite}_relative_orbit_lvlh_{plane_name}.svg"
            fig.tight_layout()
            fig.savefig(plane_file_path)
            plt.close(fig)
            saved_paths.append(plane_file_path)

    return saved_paths

def plot_y_drift(output_path: Path) -> list[Path]:
    """Save y-direction drift (ellipse center offset) plots."""
    saved_paths: list[Path] = []

    for child_satellite, relative_data in cal_RO.RELATIVE_ORBIT_DATA.items():
        time = relative_data["time"]
        y_drift = relative_data["y_drift"]

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(time, y_drift, linewidth=1.5, color="tab:red")
        
        ax.set_title(f"{child_satellite} Along-track Drift (Ellipse Center)")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Drift Amount [m]")
        ax.grid(True)
        ax.set_box_aspect(0.5)

        # SVGとして保存
        file_path = output_path / f"{child_satellite}_y_drift.svg"
        fig.tight_layout()
        fig.savefig(file_path)
        plt.close(fig)
        saved_paths.append(file_path)

    return saved_paths


def _select_time_step_indices(time: np.ndarray, target_step_seconds: float = 1.0) -> np.ndarray:
    """Keep samples close to a target time spacing while preserving the last frame."""
    if time.ndim != 1:
        raise ValueError("Time history must be a one-dimensional array.")

    if time.size == 0:
        return np.array([], dtype=int)

    if time.size == 1 or target_step_seconds <= 0.0:
        return np.arange(time.size, dtype=int)

    selected_indices = [0]
    next_time_threshold = time[0] + target_step_seconds
    tolerance = target_step_seconds * 1.0e-6

    for index in range(1, time.size):
        if time[index] + tolerance < next_time_threshold:
            continue

        selected_indices.append(index)
        next_time_threshold = time[index] + target_step_seconds

    if selected_indices[-1] != time.size - 1:
        selected_indices.append(time.size - 1)

    return np.array(selected_indices, dtype=int)


def _build_attitude_html(
    satellite_name: str,
    time: np.ndarray,
    body_vertices_eci: np.ndarray,
    body_axes_eci: np.ndarray,
    axis_extent: float,
) -> str:
    frames = body_vertices_eci.tolist()
    axes = body_axes_eci.tolist()
    edges = [list(edge) for edge in Attitude.BODY_MODEL_EDGES]
    times = time.tolist()

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{satellite_name} Attitude in ECI</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 0; padding: 20px; background: #f4f7fb; color: #1b1f24; }}
    h1 {{ margin: 0 0 12px; font-size: 22px; }}
    .panel {{ max-width: 980px; margin: 0 auto; background: #ffffff; border-radius: 12px; padding: 16px; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.08); }}
    .meta {{ margin-bottom: 12px; font-size: 14px; }}
    canvas {{ width: 100%; max-width: 940px; height: 640px; border: 1px solid #d0d7de; border-radius: 8px; background: linear-gradient(180deg, #ffffff 0%, #eef3f8 100%); }}
    .controls {{ display: flex; gap: 12px; align-items: center; margin-top: 16px; }}
    input[type=range] {{ flex: 1; }}
    button, select {{ border: 1px solid #d0d7de; background: #ffffff; border-radius: 6px; padding: 6px 10px; font-size: 14px; }}
    .legend {{ display: flex; gap: 16px; margin-top: 12px; font-size: 13px; }}
    .legend span::before {{ content: ""; display: inline-block; width: 12px; height: 12px; margin-right: 6px; vertical-align: -1px; border-radius: 2px; }}
    .x::before {{ background: #d73a49; }}
    .y::before {{ background: #2da44e; }}
    .z::before {{ background: #0969da; }}
    .body::before {{ background: #24292f; }}
  </style>
</head>
<body>
  <div class="panel">
    <h1>{satellite_name} Attitude in ECI</h1>
    <div class="meta">Time: <strong id="timeLabel"></strong> s</div>
    <canvas id="view" width="940" height="640"></canvas>
    <div class="controls">
      <label for="timeSlider">Frame</label>
      <input id="timeSlider" type="range" min="0" max="{len(times) - 1}" value="0" step="1">
      <span id="frameLabel">1 / {len(times)}</span>
    </div>
    <div class="controls">
      <button id="playButton" type="button">Play</button>
      <label for="speedSelect">Speed</label>
      <select id="speedSelect">
        <option value="0.25">0.25x</option>
        <option value="0.5">0.5x</option>
        <option value="1" selected>1x</option>
        <option value="2">2x</option>
        <option value="4">4x</option>
      </select>
    </div>
    <div class="legend">
      <span class="x">ECI X</span>
      <span class="y">ECI Y</span>
      <span class="z">ECI Z</span>
      <span class="body">Spacecraft</span>
    </div>
  </div>
  <script>
    const frames = {json.dumps(frames)};
    const bodyAxes = {json.dumps(axes)};
    const edges = {json.dumps(edges)};
    const times = {json.dumps(times)};
    const axisExtent = {axis_extent:.8f};
    const canvas = document.getElementById("view");
    const ctx = canvas.getContext("2d");
    const slider = document.getElementById("timeSlider");
    const timeLabel = document.getElementById("timeLabel");
    const frameLabel = document.getElementById("frameLabel");
    const playButton = document.getElementById("playButton");
    const speedSelect = document.getElementById("speedSelect");
    const viewAzimuth = Math.PI / 4.0;
    const viewElevation = Math.PI / 6.0;
    const cosAz = Math.cos(viewAzimuth);
    const sinAz = Math.sin(viewAzimuth);
    const cosEl = Math.cos(viewElevation);
    const sinEl = Math.sin(viewElevation);
    let currentFrame = 0;
    let isPlaying = false;
    let lastAnimationTimestamp = null;
    let accumulatedSimTime = 0.0;

    function rotateView(point) {{
      const x1 = cosAz * point[0] - sinAz * point[1];
      const y1 = sinAz * point[0] + cosAz * point[1];
      const z1 = point[2];
      return [x1, cosEl * y1 - sinEl * z1, sinEl * y1 + cosEl * z1];
    }}

    function project(point) {{
      const rotated = rotateView(point);
      const scale = Math.min(canvas.width, canvas.height) * 0.28 / axisExtent;
      return {{
        x: canvas.width * 0.5 + rotated[0] * scale,
        y: canvas.height * 0.52 - rotated[1] * scale,
        depth: rotated[2],
      }};
    }}

    function drawLine3D(a, b, color, width) {{
      const pa = project(a);
      const pb = project(b);
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      ctx.stroke();
    }}

    function renderFrame(frameIndex) {{
      currentFrame = frameIndex;
      slider.value = String(frameIndex);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const vertices = frames[frameIndex];
      const axes = bodyAxes[frameIndex];

      drawLine3D([0, 0, 0], [axisExtent, 0, 0], "#d73a49", 2);
      drawLine3D([0, 0, 0], [0, axisExtent, 0], "#2da44e", 2);
      drawLine3D([0, 0, 0], [0, 0, axisExtent], "#0969da", 2);
      drawLine3D([0, 0, 0], [-axisExtent, 0, 0], "#f1aeb5", 1);
      drawLine3D([0, 0, 0], [0, -axisExtent, 0], "#98d3a4", 1);
      drawLine3D([0, 0, 0], [0, 0, -axisExtent], "#8cb4ff", 1);

      for (const edge of edges) {{
        drawLine3D(vertices[edge[0]], vertices[edge[1]], "#24292f", 2);
      }}

      drawLine3D([0, 0, 0], axes[0], "#b42318", 3);
      drawLine3D([0, 0, 0], axes[1], "#1a7f37", 3);
      drawLine3D([0, 0, 0], axes[2], "#0550ae", 3);

      timeLabel.textContent = times[frameIndex].toFixed(2);
      frameLabel.textContent = `${{frameIndex + 1}} / ${{times.length}}`;
    }}

    function getPlaybackSpeed() {{
      return Number(speedSelect.value);
    }}

    function stopPlayback() {{
      isPlaying = false;
      lastAnimationTimestamp = null;
      accumulatedSimTime = 0.0;
      playButton.textContent = "Play";
    }}

    function stepPlayback(timestamp) {{
      if (!isPlaying) {{
        return;
      }}

      if (lastAnimationTimestamp === null) {{
        lastAnimationTimestamp = timestamp;
        requestAnimationFrame(stepPlayback);
        return;
      }}

      const realDeltaSeconds = (timestamp - lastAnimationTimestamp) / 1000.0;
      lastAnimationTimestamp = timestamp;
      accumulatedSimTime += realDeltaSeconds * getPlaybackSpeed();

      while (currentFrame < times.length - 1) {{
        const frameDelta = times[currentFrame + 1] - times[currentFrame];
        if (accumulatedSimTime < frameDelta) {{
          break;
        }}

        accumulatedSimTime -= frameDelta;
        renderFrame(currentFrame + 1);
      }}

      if (currentFrame >= times.length - 1) {{
        stopPlayback();
        return;
      }}

      requestAnimationFrame(stepPlayback);
    }}

    playButton.addEventListener("click", () => {{
      if (isPlaying) {{
        stopPlayback();
        return;
      }}

      if (currentFrame >= times.length - 1) {{
        renderFrame(0);
      }}

      isPlaying = true;
      lastAnimationTimestamp = null;
      accumulatedSimTime = 0.0;
      playButton.textContent = "Pause";
      requestAnimationFrame(stepPlayback);
    }});

    slider.addEventListener("input", () => {{
      stopPlayback();
      renderFrame(Number(slider.value));
    }});

    renderFrame(0);
  </script>
</body>
</html>
"""


def plot_attitude_eci(output_path: Path, target_step_seconds: float = 1.0) -> list[Path]:
    """Save an interactive HTML view of spacecraft attitude in ECI."""
    saved_paths: list[Path] = []

    for satellite_name, attitude_data in Attitude.ATTITUDE_ECI_DATA.items():
        indices = _select_time_step_indices(attitude_data["time"], target_step_seconds=target_step_seconds)
        time = attitude_data["time"][indices]
        body_vertices_eci = attitude_data["body_vertices_eci"][indices]
        body_axes_eci = attitude_data["body_axes_eci"][indices]

        vertex_extent = np.max(np.linalg.norm(body_vertices_eci.reshape(-1, 3), axis=1))
        axis_extent = max(1.5, float(vertex_extent * 1.8))
        file_path = output_path / f"{satellite_name}_attitude_eci.html"
        file_path.write_text(
            _build_attitude_html(
                satellite_name=satellite_name,
                time=time,
                body_vertices_eci=body_vertices_eci,
                body_axes_eci=body_axes_eci,
                axis_extent=axis_extent,
            ),
            encoding="utf-8",
        )
        saved_paths.append(file_path)

    return saved_paths
