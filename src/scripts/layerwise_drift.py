"""Backward-compatible shim; prefer `python src/runners/layerwise_drift.py`."""

from runners.layerwise_drift import main

if __name__ == "__main__":
    main()
