"""report-sta. All outputs go to ``<outdir>/reports/``."""

import logging
from pathlib import Path

from obspy import read_inventory

from . import plotting
from .plotting import plt
from .stations import channel_codes, station_positions, staxml_path

log = logging.getLogger(__name__)


def _reports_dir(cfg) -> Path:
    path = Path(cfg.outdir) / "reports"
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# report-sta
# ---------------------------------------------------------------------------
def report_stations(cfg) -> int:
    path = staxml_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(f"StationXML not found: {path} (run fetch-sta first)")
    inv = read_inventory(str(path))
    stations = station_positions(inv)
    if not stations:
        raise ValueError(f"no stations in {path} (was it downloaded with level: network?)")

    out = _reports_dir(cfg)
    codes = channel_codes(inv)
    codes_path = out / "station_codes.txt"
    codes_path.write_text("\n".join(codes) + "\n")

    lats = [lat for lat, _ in stations.values()]
    lons = [lon for _, lon in stations.values()]
    fig, ax = plt.subplots(figsize=(9, 8))
    plotting.style_map_axes(ax, plotting.compute_extent(cfg, lons, lats, use_cfg=False,
                                                         pad=0.3))
    plotting.add_satellite_basemap(ax)
    plotting.plot_stations(ax, stations, labels=True, by_network=True,
                           label_size=9)
    ax.set_title(f"{len(stations)} stations, {len(codes)} codes ({path.name})")

    png = out / "stations_map.png"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Wrote %s and %s (%d codes)", png, codes_path, len(codes))
    return 0
