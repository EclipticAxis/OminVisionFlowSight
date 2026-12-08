"""Lightweight VisionCore cutover policy shared by runtime and GUI.

This module intentionally has no application, Qt, model, or pipeline imports,
so settings UI and the inference worker can share one threshold without
creating a heavy or circular dependency.
"""

PIPELINE_FAILURE_THRESHOLD = 3
