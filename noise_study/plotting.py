"""Matplotlib helpers shared by the report commands."""

import sys

import matplotlib

# The commands only write files, so use the non-interactive Agg backend. Inside a
# Jupyter/IPython session keep the notebook's backend so inline figures still work.
if "IPython" not in sys.modules:
    matplotlib.use("Agg")

import logging  # noqa: E402

import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

__all__ = ["plt", "compute_extent", "style_map_axes", "add_satellite_basemap",
           "plot_stations"]

log = logging.getLogger(__name__)


def _pad(lo: float, hi: float, min_span: float = 0.5, pad: float = 0.08):
    span = max(hi - lo, min_span)
    mid = (lo + hi) / 2.0
    half = span * (0.5 + pad)  # ``pad`` fraction of the span added on each side
    return mid - half, mid + half


def compute_extent(cfg, lons, lats, use_cfg: bool = True, pad: float = 0.08):
    """Return (west, east, south, north) covering the data.

    With ``use_cfg`` any minlon/maxlon/minlat/maxlat set in the config
    override the data-derived bounds.
    """
    lons, lats = list(lons), list(lats)
    if lons and lats:
        west, east = _pad(min(lons), max(lons), pad=pad)
        south, north = _pad(min(lats), max(lats), pad=pad)
    else:
        west, east, south, north = -180.0, 180.0, -90.0, 90.0

    if use_cfg:
        w = cfg.minlon if cfg.minlon is not None else west
        e = cfg.maxlon if cfg.maxlon is not None else east
        s = cfg.minlat if cfg.minlat is not None else south
        n = cfg.maxlat if cfg.maxlat is not None else north
        if w < e and s < n:  # ignore overrides that would invert the axes
            west, east, south, north = w, e, s, n

    return max(west, -180.0), min(east, 180.0), max(south, -90.0), min(north, 90.0)


def style_map_axes(ax, extent) -> None:
    """Plain lat/lon axes with a latitude-corrected aspect ratio."""
    west, east, south, north = extent
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    mid_cos = float(np.clip(np.cos(np.radians((south + north) / 2.0)), 0.1, 1.0))
    ax.set_aspect(1.0 / mid_cos, adjustable="box")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.7)
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")


# USGS National Map imagery is public domain with a one-line credit, but only
# covers the US; elsewhere fall back to Esri World Imagery with a short credit.
_US_BOXES = ((-125.0, -66.0, 24.0, 50.0),    # CONUS (lon_min, lon_max, lat_min, lat_max)
             (-170.0, -129.0, 51.0, 72.0),   # Alaska
             (-161.0, -154.0, 18.5, 22.5),   # Hawaii
             (-67.5, -65.0, 17.5, 18.7))     # Puerto Rico


def _in_us(xlim, ylim) -> bool:
    return any(x0 <= min(xlim) and max(xlim) <= x1 and y0 <= min(ylim) and max(ylim) <= y1
               for x0, x1, y0, y1 in _US_BOXES)


def add_satellite_basemap(ax, zoom="auto") -> bool:
    """Draw satellite imagery under the current axes limits (lon/lat, EPSG:4326).

    Uses USGS imagery when the view lies within the US, Esri World Imagery otherwise.
    Call after ``style_map_axes``. Tiles are fetched (and cached) by contextily;
    if that fails (e.g. offline) a warning is logged and the plot is left plain.
    """
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    try:
        import contextily as cx

        if _in_us(xlim, ylim):
            source, credit = cx.providers.USGS.USImagery, "Imagery: USGS"
        else:
            source, credit = cx.providers.Esri.WorldImagery, "Imagery © Esri"
        cx.add_basemap(ax, crs="EPSG:4326", source=source, zoom=zoom,
                       attribution=credit, attribution_size=5, zorder=0)
    except Exception as exc:  # network / tile errors should not kill the report
        log.warning("Satellite basemap unavailable (%s); plotting without it", exc)
        return False
    finally:
        # add_basemap can widen the limits to the tile bounds; keep the requested view.
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
    return True


def plot_stations(ax, stations: dict, labels: bool = True, by_network: bool = True,
                  size: float = 45, label_size: float = 7) -> None:
    """Draw stations ({(net, sta): (lat, lon)}) as triangles, optionally labelled."""
    if not stations:
        return
    if by_network:
        nets = sorted({net for net, _ in stations})
        cmap = plt.get_cmap("tab10")
        for i, net in enumerate(nets):
            pts = [(lon, lat) for (n, _), (lat, lon) in stations.items() if n == net]
            xs, ys = zip(*pts)
            ax.scatter(xs, ys, marker="^", s=size, color=cmap(i % 10),
                       edgecolor="k", linewidth=0.6, label=net, zorder=3)
        if len(nets) > 1:
            ax.legend(title="Network", fontsize=7, title_fontsize=8, loc="best")
    else:
        xs = [lon for lat, lon in stations.values()]
        ys = [lat for lat, lon in stations.values()]
        ax.scatter(xs, ys, marker="^", s=size, color="tab:blue", edgecolor="k",
                   linewidth=0.6, label="Stations", zorder=3)

    if labels:
        for (net, sta), (lat, lon) in stations.items():
            ax.annotate(f"{net}.{sta}", (lon, lat), xytext=(4, 4),
                        textcoords="offset points", fontsize=label_size, zorder=4,
                        clip_on=True,
                        path_effects=[pe.withStroke(linewidth=2, foreground="w")])
