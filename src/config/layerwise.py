"""Defaults for layerwise two_point analysis and DP bit/order allocation."""

from __future__ import annotations

DEFAULT_METRICS = ("two_point", "loss_damage")
DEFAULT_METRICS_STR = "two_point,loss_damage"
ALLOWED_METRICS = frozenset({"two_point", "loss_damage"})

DEFAULT_SCORE = "two_point"
SCORE_CHOICES = ("auto", "two_point", "two_point_omega", "loss_damage", "score")

DEFAULT_BIT_SET = (2, 3, 4, 6, 8)
DEFAULT_BITS_STR = "2,3,4,6,8"
DEFAULT_TARGET_AVG_BITS = 4.0
DEFAULT_QAT_ORDER = "omega_desc"
QAT_ORDER_CHOICES = ("omega_desc", "omega_asc")

DEFAULT_NUM_BATCHES = 2
DEFAULT_ANALYSIS_BATCH_SIZE = 2

# Phase 1 drift tracking during QAT (log only; 0 = disabled).
DEFAULT_LAYERWISE_TRACK_INTERVAL = 0
DEFAULT_LAYERWISE_TRACK_BATCHES = DEFAULT_NUM_BATCHES
