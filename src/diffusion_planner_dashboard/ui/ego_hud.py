"""Game-like head-up display of the current ego speed and steering on a scene plot."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from diffusion_planner.data.dimensions import EGO_STEERING_INDEX, EGO_VELOCITY_INDEX

# Session state key of the HUD checkbox in the plot layer options.
EGO_HUD_KEY = "scene-ego-hud"

# Steering tire angle at which the steering bar is full.
MAX_STEERING_DEG = 30.0

_PANEL_COLOR = "rgba(17, 24, 39, 0.82)"
_PANEL_BORDER_COLOR = "rgba(148, 163, 184, 0.9)"
_SPEED_COLOR = "#4ade80"
_STEERING_COLOR = "#38bdf8"
_TRACK_COLOR = "rgba(148, 163, 184, 0.35)"
_LABEL_COLOR = "#cbd5e1"
_DIGIT_FONT = "Courier New, monospace"

# Panel layout in paper coordinates, at the top center of the plot area.
_X0, _X1 = 0.34, 0.66
_Y0, _Y1 = 0.885, 0.995
_X_SPLIT = 0.5
_BAR_Y0, _BAR_Y1 = 0.905, 0.920
_BAR_X0, _BAR_X1 = 0.52, 0.64


def _paper_rect(x0: float, y0: float, x1: float, y1: float, **kwargs) -> dict:
    return {
        "type": "rect",
        "xref": "paper",
        "yref": "paper",
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "layer": "above",
        **kwargs,
    }


def _paper_text(x: float, y: float, text: str, size: int, color: str) -> dict:
    return {
        "xref": "paper",
        "yref": "paper",
        "x": x,
        "y": y,
        "text": text,
        "showarrow": False,
        "xanchor": "center",
        "yanchor": "middle",
        "font": {"family": _DIGIT_FONT, "size": size, "color": color},
    }


def ego_hud_enabled() -> bool:
    """Whether the HUD layer is switched on. A chart key must include it: a keyed
    Streamlit Plotly chart keeps its first figure until its key changes."""
    return bool(st.session_state.get(EGO_HUD_KEY, True))


def add_ego_hud(figure: go.Figure, frame_data: Mapping[str, Any]) -> None:
    """Draw the current ego speed [km/h] and steering tire angle [deg] at the top
    of a scene plot, unless the HUD layer is switched off. Positive steering turns
    left, so the bar fills to the left."""
    if not ego_hud_enabled():
        return
    if "ego_agent_past" not in frame_data:
        return
    past = np.asarray(frame_data["ego_agent_past"])
    if past.ndim == 3:  # Batched frame.
        past = past[0]
    if past.ndim != 2 or past.shape[-1] <= EGO_STEERING_INDEX:
        return
    state = past[-1]
    speed_kmh = float(state[EGO_VELOCITY_INDEX]) * 3.6
    steering_deg = math.degrees(float(state[EGO_STEERING_INDEX]))
    if not (np.isfinite(speed_kmh) and np.isfinite(steering_deg)):
        return

    if abs(steering_deg) < 0.05:
        steering_text = "0.0°"
    elif steering_deg > 0:
        steering_text = f"◀ L {steering_deg:.1f}°"
    else:
        steering_text = f"{-steering_deg:.1f}° R ▶"
    bar_center = 0.5 * (_BAR_X0 + _BAR_X1)
    bar_half = 0.5 * (_BAR_X1 - _BAR_X0)
    fill = -np.clip(steering_deg / MAX_STEERING_DEG, -1.0, 1.0) * bar_half

    shapes = [
        _paper_rect(
            _X0,
            _Y0,
            _X1,
            _Y1,
            fillcolor=_PANEL_COLOR,
            line={"color": _PANEL_BORDER_COLOR, "width": 1.5},
        ),
        {
            "type": "line",
            "xref": "paper",
            "yref": "paper",
            "x0": _X_SPLIT,
            "x1": _X_SPLIT,
            "y0": _Y0 + 0.012,
            "y1": _Y1 - 0.012,
            "layer": "above",
            "line": {"color": _PANEL_BORDER_COLOR, "width": 1},
        },
        _paper_rect(
            _BAR_X0,
            _BAR_Y0,
            _BAR_X1,
            _BAR_Y1,
            fillcolor=_TRACK_COLOR,
            line={"width": 0},
        ),
        _paper_rect(
            min(bar_center, bar_center + fill),
            _BAR_Y0,
            max(bar_center, bar_center + fill),
            _BAR_Y1,
            fillcolor=_STEERING_COLOR,
            line={"width": 0},
        ),
        {
            "type": "line",
            "xref": "paper",
            "yref": "paper",
            "x0": bar_center,
            "x1": bar_center,
            "y0": _BAR_Y0 - 0.006,
            "y1": _BAR_Y1 + 0.006,
            "layer": "above",
            "line": {"color": "#ffffff", "width": 2},
        },
    ]
    speed_x = 0.5 * (_X0 + _X_SPLIT)
    steering_x = 0.5 * (_X_SPLIT + _X1)
    annotations = [
        _paper_text(speed_x, 0.955, f"<b>{speed_kmh:.1f}</b>", 30, _SPEED_COLOR),
        _paper_text(speed_x, 0.903, "km/h", 12, _LABEL_COLOR),
        _paper_text(steering_x, 0.975, "STEER", 10, _LABEL_COLOR),
        _paper_text(steering_x, 0.945, f"<b>{steering_text}</b>", 18, _STEERING_COLOR),
    ]
    for shape in shapes:
        figure.add_shape(shape)
    for annotation in annotations:
        figure.add_annotation(annotation)
