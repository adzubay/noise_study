"""Shared catalog helpers: chunked event requests and StationXML station codes."""

import logging
import time

from obspy import read_inventory

from .stations import staxml_path

log = logging.getLogger(__name__)

MIN_SPAN = 3600.0  # s; a window that still times out at this length is an error


def short_id(rid) -> str:
    """Last component of a QuakeML resource id (after the last '=' or '/')."""
    rid = str(getattr(rid, "id", rid) or "")
    if "=" in rid:
        rid = rid.rsplit("=", 1)[1]
    return rid.rstrip("/").rsplit("/", 1)[-1]


def preferred_origin(ev):
    return ev.preferred_origin() or (ev.origins[0] if ev.origins else None)


def preferred_magnitude(ev):
    return ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)


def load_station_codes(cfg):
    """(inventory, {(net, sta)}) from the local StationXML; errors if it is missing or empty."""
    path = staxml_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(f"StationXML not found: {path} (run fetch-sta first)")
    inv = read_inventory(str(path))
    keep = {(net.code, sta.code) for net in inv for sta in net}
    if not keep:
        raise ValueError(f"no stations in {path}")
    log.info("Using picks from %d stations in %s", len(keep), path)
    return inv, keep


def event_kwargs(cfg) -> dict:
    """get_events() keyword arguments for the config's box and magnitudes, with picks."""
    kwargs = dict(cfg.box(), includearrivals=True)
    if cfg.minmag is not None:
        kwargs["minmagnitude"] = cfg.minmag
    if cfg.maxmag is not None:
        kwargs["maxmagnitude"] = cfg.maxmag
    return kwargs


def _request(client, kwargs, retries: int = 4):
    """get_events() with retries for transient server errors; timeouts are re-raised."""
    from obspy.clients.fdsn.header import (FDSNBadRequestException, FDSNNoDataException,
                                           FDSNTimeoutException, FDSNUnauthorizedException)

    for attempt in range(1, retries + 1):
        try:
            return client.get_events(orderby="time-asc", **kwargs)
        except FDSNNoDataException:
            return None
        except (FDSNTimeoutException, FDSNBadRequestException, FDSNUnauthorizedException):
            raise
        except Exception as exc:
            if "timed out" in str(exc).lower():
                raise FDSNTimeoutException(str(exc)) from exc
            if attempt == retries:
                raise
            wait = 10 * attempt
            log.warning("Event request failed (%s); retrying in %ds",
                        str(exc).strip().splitlines()[0], wait)
            time.sleep(wait)


def _fetch_window(client, kwargs, t0, t1, handle, seen) -> None:
    """Request the events in [t0, t1] and pass the new ones to ``handle(t0, t1, events)``;
    halve the window on timeout. The catalog section is dropped once ``handle`` returns."""
    from obspy.clients.fdsn.header import FDSNTimeoutException

    try:
        part = _request(client, dict(kwargs, starttime=t0, endtime=t1))
    except FDSNTimeoutException:
        if t1 - t0 <= MIN_SPAN:
            raise RuntimeError(f"event request for {t0} - {t1} timed out even at "
                               f"{MIN_SPAN / 3600:g} h; narrow the region or raise minmag")
        mid = t0 + (t1 - t0) / 2
        log.warning("Timed out on %s - %s; splitting into two halves", t0, t1)
        _fetch_window(client, kwargs, t0, mid, handle, seen)
        _fetch_window(client, kwargs, mid, t1, handle, seen)
        return
    events = []
    for ev in part or []:
        rid = str(ev.resource_id)
        if rid not in seen:  # an event exactly on a window boundary comes back twice
            seen.add(rid)
            events.append(ev)
    del part
    handle(t0, t1, events)


def fetch_in_pieces(cfg, client, kwargs, handle) -> None:
    """Request starttime-endtime in ``request_len``-day pieces, one at a time, calling
    ``handle(t0, t1, events)`` for each piece (events already seen are left out)."""
    cfg.require("starttime", "endtime")
    log.info("Requesting events: %s, %s - %s in %g-day requests",
             kwargs, cfg.starttime, cfg.endtime, cfg.request_len)
    seen = set()
    step = cfg.request_len * 86400.0
    t = cfg.starttime
    while t < cfg.endtime:
        t_next = min(t + step, cfg.endtime)
        _fetch_window(client, kwargs, t, t_next, handle, seen)
        t = t_next
