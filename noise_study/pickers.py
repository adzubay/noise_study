"""find-pickers: which stations pick the events in the search box, and how often."""

import dataclasses
import logging
from pathlib import Path

import matplotlib.patheffects as pe

from .catalog import event_kwargs, fetch_in_pieces, load_station_codes
from .stations import station_positions
from .utils import get_client

log = logging.getLogger(__name__)

NBEST = 6             # default number of busiest stations shown with the StationXML stations
WEEKLY_AFTER = 180    # days; longer timeframes plot weekly means instead of daily counts
LOOKUP_CHUNK = 50     # stations per station-service request


def _phase(hint) -> str:
    """'P' or 'S' for P/S-type phase hints (Pg, Pn, Sg, ...); otherwise the hint as is."""
    hint = (hint or "").strip()
    return hint[0].upper() if hint[:1].upper() in ("P", "S") else hint


# ---------------------------------------------------------------------------
# Station locations
# ---------------------------------------------------------------------------
def _query_positions(client, cfg, codes) -> dict:
    """{"NET.STA": (lat, lon)} from a station service, for as many of ``codes`` as it knows."""
    from obspy.clients.fdsn.header import FDSNNoDataException

    by_net = {}
    for code in sorted(codes):
        net, sta = code.split(".", 1)
        by_net.setdefault(net, []).append(sta)
    out = {}
    for net, stas in by_net.items():
        for i in range(0, len(stas), LOOKUP_CHUNK):
            chunk = stas[i:i + LOOKUP_CHUNK]
            try:
                inv = client.get_stations(network=net, station=",".join(chunk), level="station",
                                          **cfg.time_kwargs())
            except FDSNNoDataException:
                continue
            except Exception as exc:
                log.warning("Station lookup for %s.%s failed: %s", net, ",".join(chunk),
                            str(exc).strip().splitlines()[0])
                continue
            for (n, s), pos in station_positions(inv).items():
                if f"{n}.{s}" in codes:
                    out.setdefault(f"{n}.{s}", pos)
    return out


def locate_stations(cfg, client, codes, known: dict) -> dict:
    """Positions for ``codes``: ``known`` first, then the config's data centre, then EarthScope."""
    pos = {c: known[c] for c in codes if c in known}
    missing = set(codes) - set(pos)
    if missing:
        log.info("Looking up %d station locations at %s", len(missing), cfg.client)
        pos.update(_query_positions(client, cfg, missing))
        missing -= set(pos)
    if missing and cfg.client.upper() not in ("IRIS", "EARTHSCOPE"):
        log.info("Looking up %d station locations at EarthScope", len(missing))
        es = get_client(dataclasses.replace(cfg, client="IRIS"))
        pos.update(_query_positions(es, cfg, missing))
        missing -= set(pos)
    if missing:
        log.warning("No location for %d stations (left off the map): %s", len(missing),
                    ", ".join(sorted(missing)[:20]) + (" ..." if len(missing) > 20 else ""))
    return pos


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _bar_chart(summary, shown, n_top, staxml, png) -> None:
    from .plotting import plt

    rows = summary.loc[shown]
    colors = ["tab:orange" if c in staxml else "tab:blue" for c in shown]
    fig, ax = plt.subplots(figsize=(max(6.0, 0.45 * len(shown) + 2), 4.5))
    ax.bar(range(len(shown)), rows.picks_per_day, color=colors, edgecolor="k", linewidth=0.5)
    ax.set_xticks(range(len(shown)))
    ax.set_xticklabels(shown, rotation=60, ha="right", fontsize=8)
    if n_top < len(shown):  # top stations first, then the remaining StationXML stations
        ax.axvline(n_top - 0.5, color="0.4", linestyle=":", linewidth=1)
    ax.set_ylabel("picks / day")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="tab:blue", label=f"top {n_top} stations"),
                       Patch(color="tab:orange", label="StationXML stations")], fontsize=8)
    ax.set_title(f"Picks per day: top {n_top} stations and the StationXML stations")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _line_plot(daily, shown, n_top, staxml, png) -> None:
    import matplotlib.dates as mdates

    from .plotting import plt

    data, label = daily, "picks / day"
    if len(daily) > WEEKLY_AFTER:
        data, label = daily.resample("7D").mean(), "picks / day (weekly mean)"
    fig, ax = plt.subplots(figsize=(11, 5))
    cmap = plt.get_cmap("tab20")
    for i, code in enumerate(shown):
        ax.plot(data.index, data[code].values, color=cmap(i % 20), linewidth=1.2,
                linestyle="-" if code in staxml else "--",
                label=code + (" *" if code in staxml else ""))
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_ylabel(label)
    ax.grid(linestyle=":", alpha=0.6)
    ax.legend(fontsize=7, ncol=1, loc="upper left", bbox_to_anchor=(1.01, 1),
              title="* StationXML", title_fontsize=7)
    ax.set_title(f"Picks per day: top {n_top} stations (dashed) and StationXML stations (solid)")
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _label_stations(ax, positions: dict, extent) -> None:
    """Label stations; a label that would overlap one already placed, or another station's
    marker, moves until free, with a leader line back to its station."""
    west, east, south, north = extent
    w, h = 0.10 * (east - west), 0.022 * (north - south)  # about one label's size
    gap = 0.018 * (east - west)  # clears the triangle marker
    placed = []  # lower-left corners of labels already drawn
    for code, (lat, lon) in sorted(positions.items(), key=lambda kv: (-kv[1][0], kv[1][1])):
        def free(x, y):
            if any(abs(x - px) < w and abs(y - py) < h for px, py in placed):
                return False
            # no other station's marker under the label (x..x+w, y +- h/2, plus a margin)
            return not any(c != code and x - gap / 2 <= slon <= x + w + gap / 2
                           and abs(slat - y) <= h
                           for c, (slat, slon) in positions.items())

        # Right of the station, then left, above, below; failing those, stack downward.
        right, left = lon + gap, lon - gap - w
        spots = [(right, lat), (left, lat), (right, lat + h), (left, lat + h),
                 (right, lat - h), (left, lat - h)]
        x, y = next(((sx, sy) for sx, sy in spots if free(sx, sy)), spots[0])
        while not free(x, y):
            y -= h
        placed.append((x, y))
        moved = (x, y) != spots[0]
        ax.annotate(code, (lon, lat), xytext=(x, y), textcoords="data", fontsize=7, zorder=5,
                    va="center", clip_on=True,
                    path_effects=[pe.withStroke(linewidth=2, foreground="w")],
                    arrowprops=dict(arrowstyle="-", color="w", linewidth=0.5,
                                    shrinkA=0, shrinkB=4) if moved else None)


def _map(summary, shown, positions, staxml, cfg, png) -> None:
    """The plotted stations (``shown``), coloured by picks/day; stations without picks hollow."""
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle

    from . import plotting
    from .plotting import plt

    rows = summary.loc[[c for c in shown if c in positions]]
    rows = rows.sort_values("picks_per_day")  # busiest drawn on top
    if not (rows.n_picks > 0).any():
        log.warning("None of the plotted stations has both a location and picks; map not drawn")
        return
    lats = [positions[c][0] for c in rows.index]
    lons = [positions[c][1] for c in rows.index]
    box = cfg.box()
    if len(box) == 4:
        lats += [cfg.minlat, cfg.maxlat]
        lons += [cfg.minlon, cfg.maxlon]
    extent = plotting.compute_extent(cfg, lons, lats, use_cfg=False)

    fig, ax = plt.subplots(figsize=(10, 8))
    plotting.style_map_axes(ax, extent)
    plotting.add_satellite_basemap(ax)
    vals = rows.picks_per_day[rows.n_picks > 0].values
    norm = LogNorm(vmin=vals.min(), vmax=max(vals.max(), vals.min() * 1.01))
    in_xml = rows.index.isin(staxml)
    picked = (rows.n_picks > 0).values
    sc = None
    for mask, size, lw in ((~in_xml, 80, 0.6), (in_xml, 120, 1.8)):
        for has, sub in ((True, rows[mask & picked]), (False, rows[mask & ~picked])):
            if sub.empty:
                continue
            xs = [positions[c][1] for c in sub.index]
            ys = [positions[c][0] for c in sub.index]
            if has:
                sc = ax.scatter(xs, ys, c=sub.picks_per_day, cmap="viridis", norm=norm,
                                marker="^", s=size, edgecolor="k", linewidth=lw, zorder=4)
            else:
                ax.scatter(xs, ys, facecolor="white", marker="^", s=size, edgecolor="k",
                           linewidth=lw, zorder=4)
    _label_stations(ax, {c: positions[c] for c in rows.index}, extent)
    fig.colorbar(sc, ax=ax, shrink=0.7, label="picks / day")
    if len(box) == 4:
        ax.add_patch(Rectangle((cfg.minlon, cfg.minlat), cfg.maxlon - cfg.minlon,
                               cfg.maxlat - cfg.minlat, fill=False, edgecolor="w",
                               linestyle="--", linewidth=1.2, zorder=2))
    from matplotlib.lines import Line2D

    # Plain markers: a colour in the legend would read as a picks/day value.
    handles = [Line2D([], [], marker="^", linestyle="", markersize=7, markerfacecolor="white",
                      markeredgecolor="k", markeredgewidth=0.6, label="top stations"),
               Line2D([], [], marker="^", linestyle="", markersize=10, markerfacecolor="white",
                      markeredgecolor="k", markeredgewidth=1.8, label="StationXML stations")]
    if len(box) == 4:
        handles.append(Rectangle((0, 0), 1, 1, fill=False, edgecolor="0.4", linestyle="--",
                                 label="search box"))
    if not picked.all():
        handles.append(Line2D([], [], marker="^", linestyle="", markersize=7,
                              markerfacecolor="white", markeredgecolor="0.5",
                              label="hollow: no picks"))
    ax.legend(handles=handles, fontsize=8, loc="best")
    ax.set_title(f"Picks per day at the {len(rows)} plotted stations "
                 "(StationXML stations outlined)")
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------
def _networks(values) -> set:
    """Upper-case network codes from --exclude values (repeatable, each comma-separated)."""
    return {code.strip().upper() for v in values or () for code in v.split(",") if code.strip()}


def find_pickers(cfg, nbest: int = NBEST, exclude=None) -> int:
    """``nbest``: how many of the busiest stations to plot alongside the StationXML stations.
    ``exclude``: network codes whose stations are left out of everything (picks, counts, plots).
    """
    import pandas as pd

    if nbest < 0:
        raise ValueError(f"--nbest must not be negative, got {nbest}")
    excluded = _networks(exclude)
    inv, keep = load_station_codes(cfg)
    staxml = {f"{n}.{s}" for n, s in keep if n.upper() not in excluded}
    if excluded:
        log.info("Excluding networks: %s", ", ".join(sorted(excluded)))
        dropped = len(keep) - len(staxml)
        if dropped:
            log.info("Left out %d StationXML stations in excluded networks", dropped)
    client = get_client(cfg)

    frames = []
    stats = {"events": 0, "picked": 0, "excluded": 0}

    def handle(t0, t1, events):
        rows = []
        for ev in events:
            stats["events"] += 1
            n0 = len(rows)
            for pick in ev.picks:
                wid = pick.waveform_id
                if wid is None or not wid.station_code or pick.time is None:
                    continue
                if (wid.network_code or "").upper() in excluded:
                    stats["excluded"] += 1
                    continue
                rows.append((f"{wid.network_code}.{wid.station_code}", pick.time.datetime,
                             _phase(pick.phase_hint)))
            stats["picked"] += len(rows) > n0
        if rows:
            frames.append(pd.DataFrame(rows, columns=["station", "pick_time", "phase"]))
        log.info("%s - %s: %d events, %d picks", t0, t1, len(events), len(rows))

    fetch_in_pieces(cfg, client, event_kwargs(cfg), handle)
    if excluded:
        log.info("Left out %d picks from excluded networks", stats["excluded"])

    if not frames:
        log.warning("No picks in the %d events returned (the data centre may not support "
                    "includearrivals); nothing written.", stats["events"])
        return 0
    df = pd.concat(frames, ignore_index=True)
    del frames
    df["station"] = df.station.astype("category")
    df = df.sort_values("pick_time", ignore_index=True)

    n_days = (cfg.endtime - cfg.starttime) / 86400.0
    counts = df.groupby("station", observed=True).size()
    phases = df.groupby(["station", "phase"], observed=True).size().unstack(fill_value=0)
    summary = pd.DataFrame({"n_picks": counts})
    for ph in ("P", "S"):
        summary[f"n_{ph}"] = phases[ph] if ph in phases else 0
    summary = summary.reindex(sorted(set(summary.index) | staxml), fill_value=0)
    summary["picks_per_day"] = summary.n_picks / n_days
    summary["in_staxml"] = summary.index.isin(staxml)
    summary = summary.sort_values("n_picks", ascending=False)

    top = list(summary[summary.n_picks > 0].index[:nbest])
    shown = top + [c for c in summary[summary.in_staxml].index if c not in top]

    # Only the plotted stations are located (the map shows no others).
    positions = {f"{n}.{s}": p for (n, s), p in station_positions(inv).items()}
    positions = locate_stations(cfg, client, shown, positions)
    summary["latitude"] = [positions.get(c, (None, None))[0] for c in summary.index]
    summary["longitude"] = [positions.get(c, (None, None))[1] for c in summary.index]

    days = pd.date_range(pd.Timestamp(cfg.starttime.datetime).floor("D"),
                         pd.Timestamp(cfg.endtime.datetime - pd.Timedelta("1us")).floor("D"),
                         freq="D")
    sub = df[df.station.isin(shown)]
    daily = (sub.groupby([sub.pick_time.dt.floor("D"), sub.station.astype(str)])
             .size().unstack(fill_value=0).reindex(days, fill_value=0))
    daily = daily.reindex(columns=shown, fill_value=0)

    outdir = Path(cfg.outdir) / "pickers"
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "picks.csv", index=False)
    summary.to_csv(outdir / "station_picks.csv", index_label="station")
    daily.to_csv(outdir / "daily_picks.csv", index_label="date")

    reports = Path(cfg.outdir) / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    _bar_chart(summary, shown, len(top), staxml, reports / "pickers_bar.png")
    _line_plot(daily, shown, len(top), staxml, reports / "pickers_daily.png")
    _map(summary, shown, positions, staxml, cfg, reports / "pickers_map.png")

    on_xml = summary[summary.in_staxml]
    log.info("%d events (%d with picks), %d picks at %d stations over %.1f days",
             stats["events"], stats["picked"], len(df), int((summary.n_picks > 0).sum()), n_days)
    log.info("Top %d: %s", len(top), ", ".join(f"{c} ({summary.at[c, 'picks_per_day']:.1f}/day)"
                                            for c in top))
    log.info("StationXML stations: %d picks (%.1f/day), %d of %d stations with picks",
             int(on_xml.n_picks.sum()), on_xml.picks_per_day.sum(),
             int((on_xml.n_picks > 0).sum()), len(on_xml))
    log.info("Wrote %s/{picks,station_picks,daily_picks}.csv and %s/pickers_{bar,daily,map}.png",
             outdir, reports)
    return 0
