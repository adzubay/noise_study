"""find-extent: recommend a bounding box that holds every event with picks at the stations."""

import logging
import math
from pathlib import Path

from .catalog import (event_kwargs, fetch_in_pieces, load_station_codes, preferred_magnitude,
                      preferred_origin, short_id)
from .config import ConfigError
from .stations import station_positions
from .utils import get_client

log = logging.getLogger(__name__)

KM_PER_DEG = 111.195
SIDES = ("minlat", "maxlat", "minlon", "maxlon")
COLUMNS = ["event_id", "ev_time", "ev_lat", "ev_lon", "ev_dep_km", "ev_mag", "n_stations",
           "n_picks"]


def _event_row(ev, keep):
    """Location and station-pick counts of one event; None if it has no located origin."""
    org = preferred_origin(ev)
    if org is None or org.latitude is None or org.longitude is None:
        return None
    mag = preferred_magnitude(ev)
    stations, n_picks = set(), 0
    for pick in ev.picks:
        wid = pick.waveform_id
        if wid is not None and (wid.network_code, wid.station_code) in keep:
            stations.add((wid.network_code, wid.station_code))
            n_picks += 1
    return {
        "event_id": short_id(ev.resource_id),
        "ev_time": org.time.isoformat() if org.time else None,
        "ev_lat": org.latitude,
        "ev_lon": org.longitude,
        "ev_dep_km": org.depth / 1000.0 if org.depth is not None else None,
        "ev_mag": mag.mag if mag else None,
        "n_stations": len(stations),
        "n_picks": n_picks,
    }


def _round_out(box: dict, step: float = 0.01) -> dict:
    """Round each side outward to a multiple of ``step`` degrees."""
    def down(x):
        return math.floor(round(x / step, 6)) * step

    def up(x):
        return math.ceil(round(x / step, 6)) * step

    return {"minlat": round(max(down(box["minlat"]), -90.0), 4),
            "maxlat": round(min(up(box["maxlat"]), 90.0), 4),
            "minlon": round(max(down(box["minlon"]), -180.0), 4),
            "maxlon": round(min(up(box["maxlon"]), 180.0), 4)}


def recommend_box(lats, lons, pad_km: float) -> dict:
    """Smallest box around the points, padded by ``pad_km`` and rounded outward to 0.01 deg."""
    lat_lo, lat_hi, lon_lo, lon_hi = min(lats), max(lats), min(lons), max(lons)
    dlat = pad_km / KM_PER_DEG
    cos = max(math.cos(math.radians((lat_lo + lat_hi) / 2.0)), 0.01)
    dlon = pad_km / (KM_PER_DEG * cos)
    return _round_out({"minlat": lat_lo - dlat, "maxlat": lat_hi + dlat,
                       "minlon": lon_lo - dlon, "maxlon": lon_hi + dlon})


def trim_points(lats, lons, keep: float):
    """Boolean mask of at least ``ceil(keep * n)`` points whose bounding box is small.

    Greedy peeling: while more points remain than must be kept, drop whichever of the
    current northern-, southern-, eastern- or westernmost points shrinks the box's area
    the most (ties: the first side checked). ``keep`` = 1 keeps every point.
    """
    import numpy as np

    lats, lons = np.asarray(lats, float), np.asarray(lons, float)
    n = len(lats)
    mask = np.ones(n, bool)
    n_keep = min(n, max(1, math.ceil(round(keep * n, 9))))
    cos = max(math.cos(math.radians(float(np.mean(lats)))), 0.01)
    for _ in range(n - n_keep):
        idx = np.flatnonzero(mask)
        la, lo = lats[idx], lons[idx]
        best, best_area = None, None
        for vals, pick in ((la, np.argmin), (la, np.argmax), (lo, np.argmin), (lo, np.argmax)):
            j = pick(vals)
            rest = np.ones(len(idx), bool)
            rest[j] = False
            area = np.ptp(la[rest]) * np.ptp(lo[rest]) * cos
            if best_area is None or area < best_area:
                best, best_area = idx[j], area
        mask[best] = False
    return mask


def open_sides(search: dict, lats, lons, pad_km: float) -> list:
    """Sides of the search box that picked events come within ``pad_km`` of.

    Events with station picks may lie beyond those sides too, so the search box should be
    widened there and the command re-run.
    """
    dlat = pad_km / KM_PER_DEG
    cos = max(math.cos(math.radians((search["minlat"] + search["maxlat"]) / 2.0)), 0.01)
    dlon = pad_km / (KM_PER_DEG * cos)
    out = []
    if min(lats) - search["minlat"] < dlat:
        out.append("south (minlat)")
    if search["maxlat"] - max(lats) < dlat:
        out.append("north (maxlat)")
    if min(lons) - search["minlon"] < dlon:
        out.append("west (minlon)")
    if search["maxlon"] - max(lons) < dlon:
        out.append("east (maxlon)")
    return out


def _in_box(df, box):
    return ((df.ev_lat >= box["minlat"]) & (df.ev_lat <= box["maxlat"])
            & (df.ev_lon >= box["minlon"]) & (df.ev_lon <= box["maxlon"]))


def _plot(df, inv, search, rec, png: Path) -> None:
    from matplotlib.patches import Rectangle

    from . import plotting
    from .plotting import plt

    def rect(box, **kw):
        return Rectangle((box["minlon"], box["minlat"]), box["maxlon"] - box["minlon"],
                         box["maxlat"] - box["minlat"], fill=False, zorder=4, **kw)

    west, east = min(search["minlon"], rec["minlon"]), max(search["maxlon"], rec["maxlon"])
    south, north = min(search["minlat"], rec["minlat"]), max(search["maxlat"], rec["maxlat"])
    px, py = 0.05 * (east - west), 0.05 * (north - south)
    extent = (west - px, east + px, south - py, north + py)

    fig, ax = plt.subplots(figsize=(9, 8))
    plotting.style_map_axes(ax, extent)
    none = df[df.n_stations == 0]
    hit = df[df.n_stations > 0]
    ax.scatter(none.ev_lon, none.ev_lat, s=4, color="0.7", linewidth=0, zorder=1,
               label=f"no station picks ({len(none)})")
    sc = ax.scatter(hit.ev_lon, hit.ev_lat, s=8, c=hit.n_stations, cmap="viridis",
                    linewidth=0, zorder=2, label=f"station picks ({len(hit)})")
    from matplotlib.ticker import MaxNLocator

    cbar = fig.colorbar(sc, ax=ax, shrink=0.7, label="stations with picks")
    cbar.locator = MaxNLocator(integer=True)
    cbar.update_ticks()
    stations = station_positions(inv)
    plotting.plot_stations(ax, stations, labels=len(stations) <= 30, by_network=False)
    ax.add_patch(rect(search, edgecolor="k", linestyle="--", linewidth=1.2, label="search box"))
    ax.add_patch(rect(rec, edgecolor="tab:red", linewidth=1.8, label="recommended box"))
    ax.legend(fontsize=8, loc="best")
    ax.set_title(f"{len(df)} events, {len(hit)} with picks at {len(stations)} stations")
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def find_extent(cfg) -> int:
    import pandas as pd

    missing = [s for s in SIDES if getattr(cfg, s) is None]
    if missing:
        raise ConfigError("find-extent needs a full search box; missing: " + ", ".join(missing))
    search = {s: getattr(cfg, s) for s in SIDES}
    inv, keep = load_station_codes(cfg)
    client = get_client(cfg)

    rows = []
    stats = {"picks": 0, "unlocated": 0}

    def handle(t0, t1, events):
        n_hit = 0
        for ev in events:
            stats["picks"] += len(ev.picks)
            row = _event_row(ev, keep)
            if row is None:
                stats["unlocated"] += 1
                continue
            rows.append(row)
            n_hit += row["n_stations"] > 0
        log.info("%s - %s: %d events, %d with station picks", t0, t1, len(events), n_hit)

    fetch_in_pieces(cfg, client, event_kwargs(cfg), handle)

    if stats["unlocated"]:
        log.info("Skipped %d events without a located origin", stats["unlocated"])
    if not rows:
        log.warning("No events in the search box; nothing to recommend.")
        return 0
    if not stats["picks"]:
        log.warning("The data centre returned no picks (it may not support includearrivals)")

    df = pd.DataFrame(rows, columns=COLUMNS).sort_values("ev_time")
    outdir = Path(cfg.outdir) / "extent"
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "extent_events.csv", index=False)

    hit = df[df.n_stations > 0]
    if hit.empty:
        log.warning("None of the %d events has a pick at the StationXML stations; "
                    "nothing to recommend (events listed in %s).", len(df), outdir)
        return 0

    kept = hit[trim_points(hit.ev_lat, hit.ev_lon, cfg.extent_keep)]
    rec = recommend_box(kept.ev_lat, kept.ev_lon, cfg.extent_pad)
    in_rec = df[_in_box(df, rec)]
    n_hit = len(hit)
    n_hit_rec = int((in_rec.n_stations > 0).sum())  # padding can bring back trimmed events

    def share(n, total):
        return f"{n}/{total} = {100.0 * n / total:.0f}%" if total else "n/a"

    def area_km2(box):
        mid = math.radians((box["minlat"] + box["maxlat"]) / 2.0)
        return ((box["maxlat"] - box["minlat"]) * KM_PER_DEG
                * (box["maxlon"] - box["minlon"]) * KM_PER_DEG * math.cos(mid))

    yml = (f"# find-extent: {n_hit} events with picks at {len(keep)} stations, "
           f"{cfg.starttime.date} - {cfg.endtime.date}, pad {cfg.extent_pad:g} km, "
           f"keep {cfg.extent_keep:g} ({n_hit_rec} inside)\n"
           + "".join(f"{s}: {rec[s]:.2f}\n" for s in SIDES))
    (outdir / "extent.yml").write_text(yml)

    _plot(df, inv, search, rec, outdir / "extent_map.png")

    log.info("Search box:      %s  %6.0f km2  events with station picks %s",
             search, area_km2(search), share(n_hit, len(df)))
    log.info("Recommended box: %s  %6.0f km2  events with station picks %s",
             rec, area_km2(rec), share(n_hit_rec, len(in_rec)))
    log.info("It keeps %s of the events with station picks (extent_keep %g) and drops %d of "
             "the %d events without them", share(n_hit_rec, n_hit), cfg.extent_keep,
             len(df) - n_hit - (len(in_rec) - n_hit_rec), len(df) - n_hit)
    sides = open_sides(search, kept.ev_lat, kept.ev_lon, cfg.extent_pad)
    if sides:
        log.warning("Events with station picks reach within %g km of the search box's %s "
                    "side(s); there may be more beyond it. Widen the search box there and "
                    "re-run.", cfg.extent_pad, ", ".join(sides))
    log.info("Wrote %s, %s and %s", outdir / "extent.yml", outdir / "extent_events.csv",
             outdir / "extent_map.png")
    print("\nRecommended bounding box:\n" + "".join(f"  {s}: {rec[s]:.2f}\n" for s in SIDES))
    return 0
