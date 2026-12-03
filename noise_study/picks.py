"""fetch-picks: per-station pick tables (with event information) from chunked catalog requests."""

import logging
from pathlib import Path

from .catalog import (event_kwargs, fetch_in_pieces, load_station_codes, preferred_magnitude,
                      preferred_origin, short_id)
from .utils import get_client

log = logging.getLogger(__name__)

EVENT_COLUMNS = ["event_id", "ev_time", "ev_lat", "ev_lon", "ev_dep_km", "ev_mag", "ev_mag_type",
                 "ev_rms", "ev_nsta"]
PICK_COLUMNS = ["pick_id", "network", "station", "location", "channel", "pick_time", "phase",
                "evaluation_mode", "time_uncertainty", "azimuth", "dist_deg", "time_residual",
                "time_weight"]
COLUMNS = PICK_COLUMNS + EVENT_COLUMNS


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------
def _phase(pick, arrival):
    """'P' or 'S' from the pick's phase hint (else the arrival's phase); None for anything else."""
    hint = (pick.phase_hint or (arrival.phase if arrival else None) or "").strip().upper()
    return hint[0] if hint[:1] in ("P", "S") else None


def event_info(ev) -> dict:
    """The event columns (EVENT_COLUMNS) from the preferred origin and magnitude."""
    org = preferred_origin(ev)
    mag = preferred_magnitude(ev)
    quality = org.quality if org else None
    return {
        "event_id": short_id(ev.resource_id),
        "ev_time": org.time.isoformat() if org and org.time else None,
        "ev_lat": org.latitude if org else None,
        "ev_lon": org.longitude if org else None,
        "ev_dep_km": org.depth / 1000.0 if org and org.depth is not None else None,
        "ev_mag": mag.mag if mag else None,
        "ev_mag_type": mag.magnitude_type if mag else None,
        "ev_rms": quality.standard_error if quality else None,
        "ev_nsta": quality.used_station_count if quality else None,
    }


def event_rows(ev, keep) -> tuple:
    """One dict per P/S pick of ``ev`` at a station in ``keep`` (a set of (net, sta)).

    Returns (rows, number of matching-station picks skipped for their phase).
    """
    org = preferred_origin(ev)
    event = event_info(ev)
    arrivals = {str(a.pick_id): a for a in (org.arrivals if org else []) if a.pick_id}

    rows, bad_phase = [], 0
    for pick in ev.picks:
        wid = pick.waveform_id
        if wid is None or (wid.network_code, wid.station_code) not in keep:
            continue
        arr = arrivals.get(str(pick.resource_id))
        phase = _phase(pick, arr)
        if phase is None:
            bad_phase += 1
            continue
        rows.append({
            "pick_id": short_id(pick.resource_id),
            "network": wid.network_code,
            "station": wid.station_code,
            "location": wid.location_code or "",
            "channel": wid.channel_code or "",
            "pick_time": pick.time.isoformat() if pick.time else None,
            "phase": phase,
            "evaluation_mode": pick.evaluation_mode,
            "time_uncertainty": pick.time_errors.uncertainty if pick.time_errors else None,
            "azimuth": arr.azimuth if arr else None,
            "dist_deg": arr.distance if arr else None,
            "time_residual": arr.time_residual if arr else None,
            "time_weight": arr.time_weight if arr else None,
            **event,
        })
    return rows, bad_phase


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------
CATALOG_COLUMNS = EVENT_COLUMNS + ["n_station_picks", "picked_at"]


def _catalog_map(cfg, catalog, inv, png) -> None:
    """Every event: red if it has a P/S pick at a StationXML station, black otherwise."""
    from . import plotting
    from .plotting import plt
    from .stations import station_positions

    located = catalog.dropna(subset=["ev_lat", "ev_lon"])
    hit = located[located["n_station_picks"] > 0]
    other = located[located["n_station_picks"] == 0]
    stations = station_positions(inv)
    lons = list(located["ev_lon"]) + [lon for _, lon in stations.values()]
    lats = list(located["ev_lat"]) + [lat for lat, _ in stations.values()]
    fig, ax = plt.subplots(figsize=(9, 8))
    plotting.style_map_axes(ax, plotting.compute_extent(cfg, lons, lats))
    unpicked = ax.scatter(other["ev_lon"], other["ev_lat"], s=2, color="k", alpha=0.6, linewidth=0,
                         zorder=1, label=f"no station picks ({len(other)})")
    picked = ax.scatter(hit["ev_lon"], hit["ev_lat"], s=5, facecolor="tab:red", edgecolor="k",
                        linewidth=0.2, zorder=2, label=f"picked at a station ({len(hit)})")
    extent = plotting.compute_extent(cfg, lons, lats)
    plotting.plot_stations(ax, stations, labels=False, by_network=False)
    if len(stations) <= 30:  # labels kept clear of each other and of the other stations
        from .pickers import _label_stations

        _label_stations(ax, {f"{n}.{s}": pos for (n, s), pos in stations.items()}, extent)
    box = cfg.box()
    if len(box) == 4:
        from matplotlib.patches import Rectangle

        ax.add_patch(Rectangle((box["minlongitude"], box["minlatitude"]),
                               box["maxlongitude"] - box["minlongitude"],
                               box["maxlatitude"] - box["minlatitude"], fill=False,
                               edgecolor="0.4", linestyle="--", linewidth=1.0, zorder=3,
                               label="search box"))
    ax.legend(handles=[unpicked, picked], fontsize=8, loc="best")  # events only
    ax.set_title(f"{len(located)} events, {cfg.starttime.strftime('%Y-%m-%d')} to "
                 f"{cfg.endtime.strftime('%Y-%m-%d')}: {len(hit)} with P/S picks at "
                 f"{len(stations)} stations")
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fetch_picks(cfg) -> int:
    import pandas as pd

    inv, keep = load_station_codes(cfg)
    client = get_client(cfg)
    kwargs = event_kwargs(cfg)

    frames, catalog = [], []
    stats = {"events": 0, "kept": 0, "picks": 0, "bad_phase": 0}

    def handle(t0, t1, events):
        n_ev = n_kept = n_rows = 0
        rows = []
        for ev in events:
            n_ev += 1
            stats["picks"] += len(ev.picks)
            ev_rows, bad = event_rows(ev, keep)
            stats["bad_phase"] += bad
            catalog.append({**event_info(ev), "n_station_picks": len(ev_rows),
                            "picked_at": ";".join(sorted({f"{r['network']}.{r['station']}"
                                                          for r in ev_rows}))})
            if ev_rows:
                n_kept += 1
                rows.extend(ev_rows)
        n_rows = len(rows)
        if rows:
            frames.append(pd.DataFrame(rows, columns=COLUMNS))
        stats["events"] += n_ev
        stats["kept"] += n_kept
        log.info("%s - %s: %d events, %d with station picks, %d picks kept",
                 t0, t1, n_ev, n_kept, n_rows)

    fetch_in_pieces(cfg, client, kwargs, handle)

    if stats["events"] and not stats["picks"]:
        log.warning("The data centre returned no picks (it may not support includearrivals)")
    if stats["bad_phase"]:
        log.info("Skipped %d picks with a phase other than P or S", stats["bad_phase"])
    if catalog:  # every event fetched, with or without station picks
        cat_dir = Path(cfg.outdir) / "catalog"
        cat_dir.mkdir(parents=True, exist_ok=True)
        cat = pd.DataFrame(catalog, columns=CATALOG_COLUMNS).sort_values("ev_time")
        cat.to_csv(cat_dir / "catalog.csv", index=False)
        reports = Path(cfg.outdir) / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        _catalog_map(cfg, cat, inv, reports / "catalog_map.png")
        log.info("Wrote %s (%d events) and %s", cat_dir / "catalog.csv", len(cat),
                 reports / "catalog_map.png")
        del catalog
    if not frames:
        log.warning("No picks from the StationXML stations; nothing written.")
        return 0

    df = pd.concat(frames, ignore_index=True)
    del frames
    df = df.sort_values("pick_time")
    outdir = Path(cfg.outdir) / "picks"
    outdir.mkdir(parents=True, exist_ok=True)
    for (net, sta), group in df.groupby(["network", "station"], sort=True):
        group.to_csv(outdir / f"{net}.{sta}.csv", index=False)
    n_sta = df.groupby(["network", "station"]).ngroups
    log.info("Done: %d events, %d with station picks; wrote %d picks for %d of %d stations to %s",
             stats["events"], stats["kept"], len(df), n_sta, len(keep), outdir)
    return 0


# ---------------------------------------------------------------------------
# report-cat-picks
# ---------------------------------------------------------------------------
WEEKLY_AFTER = 180  # days; longer timeframes plot weekly means instead of daily counts


def _daily_counts(df, start, end):
    """Picks per UTC day (columns P, S, total) from ``start`` to ``end``, zero-filled."""
    import pandas as pd

    days = pd.date_range(start.floor("D"), (end - pd.Timedelta("1ns")).floor("D"), freq="D")
    counts = (df.groupby([df.pick_time.dt.floor("D"), df.phase]).size()
              .unstack(fill_value=0).reindex(index=days, columns=["P", "S"], fill_value=0))
    counts["total"] = counts.P + counts.S
    return counts


def _style_time_axis(ax, label, log_scale=True):
    import matplotlib.dates as mdates

    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    if log_scale:
        ax.set_yscale("log")
        ax.set_ylabel(label + " (log)")
    else:
        ax.set_ylim(bottom=0)
        ax.set_ylabel(label)
    ax.grid(which="both", linestyle=":", alpha=0.5)


def report_cat_picks(cfg) -> int:
    """Plot the fetch-picks picks per day at each station over the timeframe, on a log and on
    a linear scale."""
    import pandas as pd

    cfg.require("starttime", "endtime")
    src = Path(cfg.outdir) / "picks"
    files = sorted(src.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no pick CSVs in {src} (run fetch-picks first)")
    start = pd.Timestamp(cfg.starttime.datetime, tz="UTC")
    end = pd.Timestamp(cfg.endtime.datetime, tz="UTC")
    out = Path(cfg.outdir) / "reports"
    out.mkdir(parents=True, exist_ok=True)

    daily = {}
    for path in files:
        df = pd.read_csv(path, usecols=["pick_time", "phase"])
        df["pick_time"] = pd.to_datetime(df.pick_time, utc=True, format="ISO8601")
        df = df[(df.pick_time >= start) & (df.pick_time < end)]
        daily[path.stem] = _daily_counts(df, start, end)
    if not any(d.total.sum() for d in daily.values()):
        log.warning("No picks between %s and %s in %s", cfg.starttime, cfg.endtime, src)

    weekly = len(next(iter(daily.values()))) > WEEKLY_AFTER
    label = "picks / day (weekly mean)" if weekly else "picks / day"
    span = f"{start:%Y-%m-%d} to {end:%Y-%m-%d}"

    for log_scale, suffix in ((True, ""), (False, "_linear")):
        _cat_picks_figures(daily, weekly, label, span, start, end, out, log_scale, suffix)
    _replot_catalog_map(cfg, out)
    totals = ", ".join(f"{c} {int(d.total.sum())}" for c, d in daily.items())
    log.info("Wrote %s/cat_picks[_linear][_NET.STA].png (%d stations, log and linear); "
             "picks: %s", out, len(daily), totals)
    return 0


def _replot_catalog_map(cfg, out) -> None:
    """Redraw catalog_map.png from the catalog fetch-picks saved (no refetch)."""
    import pandas as pd

    path = Path(cfg.outdir) / "catalog" / "catalog.csv"
    if not path.is_file():
        log.warning("No %s (run fetch-picks again to save it); catalog map not redrawn", path)
        return
    cat = pd.read_csv(path)
    inv, _ = load_station_codes(cfg)
    _catalog_map(cfg, cat, inv, out / "catalog_map.png")
    log.info("Wrote %s from %s (%d events)", out / "catalog_map.png", path, len(cat))


def _cat_picks_figures(daily, weekly, label, span, start, end, out, log_scale, suffix):
    """Per-station figures (P, S, total) and the overview, on a log or linear y-axis."""
    from .plotting import plt

    def series(counts):
        data = counts.resample("7D").mean() if weekly else counts
        return data.where(data > 0) if log_scale else data  # log: days without picks blank

    # One figure per station: P, S and total.
    for code, counts in daily.items():
        data = series(counts)
        fig, ax = plt.subplots(figsize=(11, 4))
        for col, color, lw in (("total", "k", 1.4), ("P", "tab:blue", 1.0), ("S", "tab:red", 1.0)):
            ax.plot(data.index, data[col], color=color, linewidth=lw, marker=".", markersize=3,
                    label=f"{col} ({int(counts[col].sum())})")
        _style_time_axis(ax, label, log_scale)
        ax.set_xlim(start, end)
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
        ax.set_title(f"{code}: catalog picks, {span} ({int(counts.total.sum())} picks)")
        fig.savefig(out / f"cat_picks{suffix}_{code}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # Overview: total picks per day, one line per station.
    fig, ax = plt.subplots(figsize=(11, 5))
    cmap = plt.get_cmap("tab10" if len(daily) <= 10 else "tab20")
    for i, (code, counts) in enumerate(daily.items()):
        data = series(counts)
        ax.plot(data.index, data.total, color=cmap(i % cmap.N), linewidth=1.2,
                marker=".", markersize=3, label=f"{code} ({int(counts.total.sum())})")
    _style_time_axis(ax, label, log_scale)
    ax.set_xlim(start, end)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title(f"Catalog picks per station, {span}")
    fig.savefig(out / f"cat_picks{suffix}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
