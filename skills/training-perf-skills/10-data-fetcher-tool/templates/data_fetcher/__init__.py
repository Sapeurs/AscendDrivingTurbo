"""Portable edge-fetch data fetcher.

Public API is a drop-in subset of the production ``data_fetcher`` package:

.. code-block:: python

    from data_fetcher import data_fetcher_creator
    fetcher = data_fetcher_creator("configs/data_fetcher.yaml", "OBS")
    payloads, = fetcher.fetch_frame_data(
        dat_name, frame_id, [(pack_key, ["cam_front", "label"])]
    )

The backend (local directory vs. OBS byte ranges) is selected by config, so the
dataset code never changes between demo, CI and cluster.
"""
from .config import ConfigError, describe, load_config
from .factory import data_fetcher_creator
from .fetcher import PackDataFetcher
from .pack import FramePackReader, FramePackWriter, PackFormatError

__all__ = [
    "data_fetcher_creator",
    "PackDataFetcher",
    "FramePackReader",
    "FramePackWriter",
    "PackFormatError",
    "ConfigError",
    "load_config",
    "describe",
]
__version__ = "1.0.0"
