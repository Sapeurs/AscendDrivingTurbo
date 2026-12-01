"""Factory mirroring the production ``data_fetcher.data_fetcher_creator`` entry point."""
from __future__ import annotations

from .config import ConfigError
from .fetcher import PackDataFetcher

SUPPORTED = ("pack", "obs_pack", "local_pack")


def data_fetcher_creator(
    data_fetcher_config: str,
    cloud_identifier: str,
    data_source: str = "pack",
    logger=None,
    allow_default_config: bool = True,
    **kwargs,
):
    """Create a fetcher for ``data_source``.

    Supported here: ``pack`` / ``obs_pack`` / ``local_pack`` (the portable
    FramePack backend).  The production names (``s3_lance``, ``lmdb``,
    ``s3_video_lance``) raise a clear error instead of silently falling back, so
    a misconfigured production job fails at startup rather than after hours.
    """
    if data_source in SUPPORTED:
        return PackDataFetcher(
            data_fetcher_config,
            cloud_identifier,
            data_source=data_source,
            logger=logger,
            allow_default_config=allow_default_config,
            fault=kwargs.get("fault"),
        )
    if data_source in ("s3_lance", "lmdb", "s3_video_lance"):
        raise ConfigError(
            f"data_source={data_source!r} needs the production SDK "
            "(remote_lance / lmdb_client), which is not part of this portable package. "
            "Install the production data_fetcher in that environment, or use "
            "'pack' here."
        )
    raise ValueError(f"unsupported data_source: {data_source!r}")
