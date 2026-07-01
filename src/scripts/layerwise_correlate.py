"""Backward-compatible shim; prefer `python src/runners/layerwise_correlate.py`."""

from runners.layerwise_correlate import main

if __name__ == "__main__":
    main()
