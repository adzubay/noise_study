"""fetch-sta: download station metadata (StationXML)."""

import logging
from pathlib import Path

from .utils import get_client

log = logging.getLogger(__name__)


def staxml_path(cfg) -> Path:
    """Where StationXML is written/read: ``staxml``, else <outdir>/stations.xml."""
    return Path(cfg.staxml) if cfg.staxml else Path(cfg.outdir) / "stations.xml"


def station_positions(inv) -> dict:
    """{(net, sta): (lat, lon)} for every station in an inventory."""
    out = {}
    for net in inv:
        for sta in net:
            if sta.latitude is not None and sta.longitude is not None:
                out.setdefault((net.code, sta.code), (sta.latitude, sta.longitude))
    return out


def channel_codes(inv) -> list:
    """Sorted unique NET.STA.LOC.CHA codes (NET.STA if the inventory has no channels)."""
    codes = set()
    for net in inv:
        for sta in net:
            if not sta.channels:
                codes.add(f"{net.code}.{sta.code}")
            for cha in sta:
                codes.add(f"{net.code}.{sta.code}.{cha.location_code}.{cha.code}")
    return sorted(codes)


def _query(client, cfg, **overrides):
    """get_stations() with the config's selectors, box and times; None if nothing matched."""
    from obspy.clients.fdsn.header import FDSNNoDataException

    kwargs = dict(level=cfg.level, **cfg.selectors(), **cfg.box(), **cfg.time_kwargs())
    kwargs.update(overrides)
    log.info("Requesting stations: %s", kwargs)
    try:
        return client.get_stations(**kwargs)
    except FDSNNoDataException:
        return None


def _write_inventory(inv, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    inv.write(str(out), format="STATIONXML")
    contents = inv.get_contents()
    log.info(
        "Wrote %s (%d networks, %d stations, %d channels)",
        out,
        len(contents["networks"]),
        len(contents["stations"]),
        len(contents["channels"]),
    )


def fetch_stations(cfg) -> int:
    inv = _query(get_client(cfg), cfg)
    if inv is None:
        log.warning("No stations matched the request; nothing written.")
        return 0
    _write_inventory(inv, staxml_path(cfg))
    return 0
