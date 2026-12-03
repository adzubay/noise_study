"""generate-psds and report-psd: 30-minute PSDs (obspy PPSD) from the fetch-wf files.

The PSD settings follow SeismoRMS's ``SeismoSocialDistancing`` notebook (Lecocq, Massin,
Satriano): 30-minute windows with 50 % overlap and fine period bins, so the PSDs are
"nervous" rather than as smooth as the PQLX defaults. SeismoRMS itself computes them with
``obspy.signal.PPSD``, which is used directly here.
"""

import logging
import re
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from obspy import Stream, UTCDateTime, read, read_inventory

from .stations import staxml_path
from .waveforms import _match, file_ext, is_vertical

log = logging.getLogger(__name__)

# SeismoRMS PPSD parameters (as in notebooks/NoiseRMS.ipynb), plus skip_on_gaps: obspy's
# default (False) re-merges the traces and fills every gap with zeros, so windows over a gap
# come out as zero power (about -3000 dB) or far too low when partly in one.
PPSD_KW = dict(ppsd_length=1800, overlap=0.5, skip_on_gaps=True,
               period_smoothing_width_octaves=0.025,
               period_step_octaves=0.0125,
               period_limits=(0.008, 50),
               db_bins=(-200, 20, 0.25))
STEP = PPSD_KW["ppsd_length"] * (1 - PPSD_KW["overlap"])  # s between window starts
SLACK = 1.0  # s of extra data read so a window starting a few ms after the hour still fits
FLAT_DB = -250.0  # windows with a median PSD below this are flat-lined data (zero power); dropped

_WF_NAME = r"^(?P<id>[^.]+\.[^.]+\.[^.]*\.[^.]+)__(?P<t0>\d{8}T\d{6})__(?P<t1>\d{8}T\d{6})\.%s$"
PSD_NAME = re.compile(r"^(?P<id>[^.]+\.[^.]+\.[^.]*\.[^.]+)__(?P<day>\d{8})\.npz$")


def psd_dir(cfg) -> Path:
    return Path(cfg.outdir) / "psd"


def _psd_file(cfg, sid: str, day: UTCDateTime) -> Path:
    net, sta = sid.split(".")[:2]
    return psd_dir(cfg) / net / sta / f"{sid}__{day.strftime('%Y%m%d')}.npz"


def _selected(sid: str, cfg) -> bool:
    net, sta, loc, cha = sid.split(".")
    return (_match(net, cfg.net) and _match(sta, cfg.sta) and _match(loc, cfg.loc)
            and _match(cha, cfg.chan))


def _days(t0: UTCDateTime, t1: UTCDateTime):
    """UTC days overlapping [t0, t1) as (day, start, end), start/end clipped to [t0, t1)."""
    day = UTCDateTime(t0.date)
    while day < t1:
        yield day, max(day, t0), min(day + 86400, t1)
        day += 86400


# ---------------------------------------------------------------------------
# generate-psds
# ---------------------------------------------------------------------------
def _index_waveforms(cfg) -> dict:
    """{SEED id: [(start, end, path)]} for the fetch-wf files the config selects."""
    wf_dir = Path(cfg.outdir) / "waveforms"
    ext = file_ext(cfg.format)
    name = re.compile(_WF_NAME % re.escape(ext))
    files = defaultdict(list)
    for path in sorted(wf_dir.glob(f"*/*/*.{ext}")):
        m = name.match(path.name)
        if not m or not _selected(m["id"], cfg):
            continue
        a, b = UTCDateTime(m["t0"]), UTCDateTime(m["t1"])
        if b > cfg.starttime and a < cfg.endtime:
            files[m["id"]].append((a, b, path))
    return dict(sorted(files.items()))


def _channel_meta(inv, sid: str):
    """The inventory reduced to one channel (faster response lookups), or None if absent."""
    net, sta, loc, cha = sid.split(".")
    sub = inv.select(network=net, station=sta, location=loc, channel=cha)
    return sub if len(sub) else None


_INV = None  # StationXML, read once per worker process


def _init_worker(staxml: str) -> None:
    global _INV
    _INV = read_inventory(staxml)
    logging.getLogger("obspy").setLevel(logging.ERROR)


def _compute_day(sid: str, paths, d0: UTCDateTime, d1: UTCDateTime, read_end: UTCDateTime,
                 out: str, inv=None):
    """Compute one channel-day of PPSD windows starting in [d0, d1) and save them to ``out``.

    Returns (sid, day start, n windows, error message or None).
    """
    from obspy.signal import PPSD

    inv = inv if inv is not None else _INV
    try:
        st = Stream()
        for path in paths:
            st += read(str(path), starttime=d0, endtime=read_end)
        st = st.select(id=sid)
        if not st:
            return sid, d0, 0, None
        st.merge(method=1)
        st = st.split()  # gaps -> separate traces
        meta = _channel_meta(inv, sid)
        if meta is None:
            return sid, d0, 0, "channel not in the StationXML"
        ppsd = PPSD(st[0].stats, metadata=meta, **PPSD_KW)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ppsd.add(st)
        # Windows starting at or after d1 belong to the next day's file. Windows of constant
        # (flat-lined) data have zero power after detrending and are dropped too.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            keep = [i for i, (t, psd) in enumerate(zip(ppsd._times_processed, ppsd._binned_psds))
                    if t < d1.ns and not np.nanmedian(psd) < FLAT_DB]
        if len(keep) < len(ppsd._times_processed):
            ppsd._times_processed = [ppsd._times_processed[i] for i in keep]
            ppsd._binned_psds = [ppsd._binned_psds[i] for i in keep]
        if not ppsd._times_processed:
            return sid, d0, 0, None
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        ppsd.save_npz(out)
        return sid, d0, len(ppsd._times_processed), None
    except Exception as exc:
        return sid, d0, 0, str(exc).strip().splitlines()[0] if str(exc).strip() else repr(exc)


def _tasks(cfg, files: dict, force: bool):
    """(sid, paths, d0, d1, read_end, out) for every channel-day still to compute."""
    todo, present = [], 0
    length = PPSD_KW["ppsd_length"]
    for sid, flist in files.items():
        for day, d0, d1 in _days(cfg.starttime, cfg.endtime):
            out = _psd_file(cfg, sid, day)
            if out.exists() and not force:
                present += 1
                continue
            # The last window of the day starts just before d1, so read up to its end;
            # never past endtime, so every window lies inside the timeframe.
            read_end = min(d1 - STEP + length, cfg.endtime) + SLACK
            paths = [p for a, b, p in flist if a < read_end and b > d0]
            if paths:
                todo.append((sid, paths, d0, d1, read_end, str(out)))
    return todo, present


def generate_psds(cfg, z_only: bool = False, force: bool = False, jobs: int = 1) -> int:
    cfg.require("starttime", "endtime")
    staxml = staxml_path(cfg)
    if not staxml.is_file():
        raise FileNotFoundError(f"StationXML not found: {staxml} (run fetch-sta with "
                                "level: response first)")
    inv = read_inventory(str(staxml))
    files = _index_waveforms(cfg)
    if z_only:
        files = {sid: f for sid, f in files.items()
                 if (m := _channel_meta(inv, sid)) is not None
                 and is_vertical(m[0][0][0])}
    if not files:
        log.warning("No %swaveform files in %s match the config between %s and %s",
                    "vertical " if z_only else "", Path(cfg.outdir) / "waveforms",
                    cfg.starttime, cfg.endtime)
        return 0
    for sid in files:
        meta = _channel_meta(inv, sid)
        if meta is None or meta[0][0][0].response is None:
            log.warning("%s: no instrument response in %s (fetch-sta with level: response); "
                        "its PSDs will fail", sid, staxml)

    stations = {sid.rsplit(".", 2)[0] for sid in files}
    todo, present = _tasks(cfg, files, force)
    log.info("%d channels at %d stations; %d channel-days to compute, %d already present "
             "(%s)", len(files), len(stations), len(todo), present, psd_dir(cfg))
    if not todo:
        return 0

    written = windows = empty = 0
    problems = []

    def record(result, i):
        nonlocal written, windows, empty
        sid, d0, n, err = result
        if err:
            problems.append((sid, d0, err))
            log.warning("%s %s: %s", sid, d0.date, err)
        elif n:
            written += 1
            windows += n
        else:
            empty += 1
        if i % 50 == 0 or i == len(todo):
            log.info("%d/%d channel-days done (last: %s %s, %d windows)",
                     i, len(todo), sid, d0.date, n)

    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs, initializer=_init_worker,
                                 initargs=(str(staxml),)) as pool:
            futures = [pool.submit(_compute_day, *t) for t in todo]
            for i, fut in enumerate(as_completed(futures), 1):
                record(fut.result(), i)
    else:
        logging.getLogger("obspy").setLevel(logging.ERROR)
        for i, t in enumerate(todo, 1):
            record(_compute_day(*t, inv=inv), i)

    log.info("Done: %d files written (%d PSD windows), %d channel-days with no usable data, "
             "%d failed", written, windows, empty, len(problems))
    return 1 if problems else 0


# ---------------------------------------------------------------------------
# report-psd
# ---------------------------------------------------------------------------
# Categorical slots 1-3 (blue, orange, aqua) of the validated default palette, then 4-6.
CHANNEL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"

# Probabilistic PSD page, PQLX style (as in notebooks/NoiseRMS.ipynb).
PPSD_DB_LIM = (-200, -50)        # dB range
PPSD_FREQ_LIM = (None, 50)       # Hz shown; None = where the data start (the PSD period limit)
PPSD_DB_BIN = 1.0                # dB per histogram cell (the PSDs are stored in 0.25 dB bins)
PPSD_MAX_PERCENTAGE = 20         # colour-scale top (% of windows per cell)
PPSD_SMOOTH_OCTAVES = 1.0        # display smoothing over period (obspy/PQLX default); None = none
PPSD_VLINES = [0.05, 0.1, 0.2, 1, 10, 20, 30, 40]   # Hz, dashed guide lines


def _index_psds(cfg) -> dict:
    """{(net, sta): {sid: [npz paths]}} for PSD files whose day overlaps the timeframe."""
    first_day = UTCDateTime(cfg.starttime.date)
    out = defaultdict(lambda: defaultdict(list))
    for path in sorted(psd_dir(cfg).glob("*/*/*.npz")):
        m = PSD_NAME.match(path.name)
        if not m or not _selected(m["id"], cfg):
            continue
        day = UTCDateTime(m["day"])
        if first_day <= day < cfg.endtime:
            out[tuple(m["id"].split(".")[:2])][m["id"]].append(path)
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}


def _load_channel(sid: str, paths):
    """One PPSD holding every file for a channel (files that do not fit are skipped)."""
    from obspy.signal import PPSD

    ppsd = None
    for path in paths:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if ppsd is None:
                    ppsd = PPSD.load_npz(str(path))
                else:
                    ppsd.add_npz(str(path))
        except Exception as exc:  # e.g. a change of sampling rate or of PPSD settings
            log.warning("%s: not added (%s)", path.name, exc)
    return ppsd


def _in_window(ppsd, cfg):
    """(times as UTCDateTime, psd array [n, nperiods]) for windows starting in the timeframe.

    For plotting, two artefacts of the fine SeismoRMS period bins are removed: bins at
    long periods narrower than the FFT resolution are empty (NaN) and are interpolated
    from their neighbours (in log period), and periods shorter than 2.5 samples, where
    the anti-alias filter roll-off makes the response-corrected PSD blow up, are NaN.
    """
    t0, t1 = cfg.starttime.ns, cfg.endtime.ns
    return _clean_psds(ppsd, [i for i, t in enumerate(ppsd._times_processed) if t0 <= t < t1])


def _clean_psds(ppsd, idx):
    """(times, psd array) of the windows ``idx``, cleaned for plotting as in _in_window."""
    times = [UTCDateTime(ns=ppsd._times_processed[i]) for i in idx]
    if not idx:
        return times, np.empty((0, len(ppsd.period_bin_centers)), dtype=np.float32)
    psds = np.array([ppsd._binned_psds[i] for i in idx], dtype=np.float32)
    logp = np.log(np.asarray(ppsd.period_bin_centers))
    for row in psds:
        ok = np.isfinite(row)
        if ok.sum() >= 2:
            inside = (logp >= logp[ok][0]) & (logp <= logp[ok][-1])
            row[inside] = np.interp(logp[inside], logp[ok], row[ok])
    psds[:, np.asarray(ppsd.period_bin_centers) < 2.5 / ppsd.sampling_rate] = np.nan
    return times, psds


def _chan_label(sid: str) -> str:
    """LOC.CHA, or CHA alone for an empty location code."""
    loc, cha = sid.split(".")[2:]
    return f"{loc}.{cha}" if loc else cha


def _style(ax) -> None:
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.grid(True, which="minor", color=GRID, linewidth=0.3, alpha=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, which="both")


def _summary_page(plt, station, channels, cfg):
    """Median PSD (10-90 % band) per channel against NLNM/NHNM, and when data exists."""
    import matplotlib.dates as mdates
    from obspy.signal.spectral_estimation import get_nhnm, get_nlnm

    fig, (ax, cov) = plt.subplots(2, 1, figsize=(11, 8.5),
                                  gridspec_kw=dict(height_ratios=[4, 1], hspace=0.35))
    for (p_lo, nlnm), name in ((get_nlnm(), "NLNM"), (get_nhnm(), "NHNM")):
        ax.plot(1.0 / p_lo, nlnm, color=MUTED, lw=1.2, ls="--", zorder=1)
        order = np.argsort(p_lo)
        at = 1.0  # 1 s = 1 Hz
        ax.annotate(name, (at, np.interp(at, p_lo[order], nlnm[order])), color=MUTED,
                    fontsize=8, xytext=(0, 4), textcoords="offset points", ha="center")

    expected = (cfg.endtime - cfg.starttime) / STEP
    for k, (sid, (periods, times, psds)) in enumerate(channels.items()):
        color = CHANNEL_COLORS[k % len(CHANNEL_COLORS)]
        cha = _chan_label(sid)
        if len(times):
            with warnings.catch_warnings():  # period bins below Nyquist are all NaN
                warnings.simplefilter("ignore", RuntimeWarning)
                lo, med, hi = np.nanpercentile(psds, [10, 50, 90], axis=0)
            ax.fill_between(1.0 / periods, lo, hi, color=color, alpha=0.15, lw=0, zorder=2)
            ax.plot(1.0 / periods, med, color=color, lw=2, zorder=3,
                    label=f"{cha}  ({len(times)} windows, {100 * len(times) / expected:.0f}%)")
            # Coverage: one bar per channel, a segment per window.
            cov.broken_barh([(mdates.date2num(t.datetime), PPSD_KW["ppsd_length"] / 86400)
                             for t in times], (k - 0.35, 0.7), facecolors=color, lw=0)
    lo, hi = PPSD_FREQ_LIM
    if lo is None:  # where the first channel's data start
        lo = min((_data_freq_range(p, x)[0] for p, t, x in channels.values() if len(t)),
                 default=0.01)
    _freq_axis(ax, (lo, hi))
    ax.set_ylim(-200, -40)
    ax.set_ylabel("Power (dB rel. 1 (m/s²)²/Hz)", color=INK)
    ax.set_title(f"{station}: median PSD with 10–90 % range\n"
                 f"{cfg.starttime.strftime('%Y-%m-%d %H:%M')} – "
                 f"{cfg.endtime.strftime('%Y-%m-%d %H:%M')} UTC, 30-min windows",
                 color=INK, loc="left", fontsize=12)
    ax.legend(loc="upper right", frameon=False, labelcolor=INK, fontsize=9)
    _style(ax)

    names = [_chan_label(sid) for sid in channels]
    cov.set_yticks(range(len(names)), names)
    cov.set_ylim(len(names) - 0.5, -0.5)
    cov.set_xlim(mdates.date2num(cfg.starttime.datetime), mdates.date2num(cfg.endtime.datetime))
    locator = mdates.AutoDateLocator()
    cov.xaxis.set_major_locator(locator)
    cov.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    cov.set_title("PSD windows available", color=INK, loc="left", fontsize=10)
    _style(cov)
    cov.grid(False, axis="y")
    return fig


def _noise_models(ax, **style) -> None:
    """NLNM and NHNM against frequency."""
    from obspy.signal.spectral_estimation import get_nhnm, get_nlnm

    for periods, model in (get_nlnm(), get_nhnm()):
        ax.plot(1.0 / periods, model, **style)


def _log_edges(x):
    """Cell edges around log-spaced centres ``x`` (either order)."""
    lx = np.log(x)
    return np.exp(np.concatenate([[1.5 * lx[0] - 0.5 * lx[1]], (lx[:-1] + lx[1:]) / 2,
                                  [1.5 * lx[-1] - 0.5 * lx[-2]]]))


def _smooth_psds(periods, psds, width_oct, step_oct=0.125):
    """Mean (in dB) of the PSD bins within ``width_oct`` octaves of each new period centre."""
    logp = np.log2(periods)
    centres = np.arange(np.nanmin(logp), np.nanmax(logp) + step_oct / 2, step_oct)
    out = np.full((len(psds), len(centres)), np.nan, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices
        for j, c in enumerate(centres):
            near = np.abs(logp - c) <= width_oct / 2
            if near.any():
                out[:, j] = np.nanmean(psds[:, near], axis=1)
    return 2.0 ** centres, out


def _data_freq_range(periods, psds):
    """(lowest, highest) frequency with any finite PSD value."""
    has = np.isfinite(psds).any(axis=0) if len(psds) else np.zeros(len(periods), bool)
    if not has.any():
        return 1.0 / np.max(periods), 1.0 / np.min(periods)
    return 1.0 / np.max(periods[has]), 1.0 / np.min(periods[has])


def _freq_lim(lim, periods, psds):
    """``lim`` with None ends replaced by the data's frequency range."""
    data = _data_freq_range(periods, psds)
    return tuple(d if v is None else v for v, d in zip(lim, data))


def _freq_axis(ax, lim, axis: str = "x") -> None:
    """Log frequency axis labelled 0.01, 0.1, 1, 10 rather than 10^-2 ..."""
    import matplotlib.ticker as ticker

    getattr(ax, f"set_{axis}scale")("log")
    getattr(ax, f"set_{axis}lim")(*lim)
    getattr(ax, f"{axis}axis").set_major_formatter(ticker.FuncFormatter(lambda v, pos: f"{v:g}"))
    getattr(ax, f"set_{axis}label")("Frequency (Hz)", color=INK)


def _density_page(plt, sid, periods, times, psds):
    """Probabilistic PSD in PQLX style: % of windows per (frequency, dB) cell."""
    from obspy.imaging.cm import pqlx

    if PPSD_SMOOTH_OCTAVES:
        periods, psds = _smooth_psds(periods, psds, PPSD_SMOOTH_OCTAVES)
    freqs = 1.0 / periods
    edges_db = np.arange(PPSD_DB_LIM[0], PPSD_DB_LIM[1] + PPSD_DB_BIN / 2, PPSD_DB_BIN)
    hist = np.zeros((len(freqs), len(edges_db) - 1))
    cols = np.broadcast_to(np.arange(len(freqs)), psds.shape)
    rows = np.digitize(psds, edges_db) - 1
    ok = np.isfinite(psds) & (rows >= 0) & (rows < len(edges_db) - 1)
    np.add.at(hist, (cols[ok], rows[ok]), 1)
    hist *= 100.0 / max(len(times), 1)
    hist[hist == 0] = np.nan  # empty cells stay white

    fig, ax = plt.subplots(figsize=(11, 8.5))
    mesh = ax.pcolormesh(_log_edges(freqs), edges_db, hist.T, cmap=pqlx, vmin=0,
                         vmax=PPSD_MAX_PERCENTAGE, shading="flat", rasterized=True)
    _noise_models(ax, color="0.4", lw=2, zorder=4)
    for f in PPSD_VLINES:
        ax.axvline(f, color="k", ls="--", lw=1, zorder=5)
    _freq_axis(ax, _freq_lim(PPSD_FREQ_LIM, periods, psds))
    ax.set_ylim(*PPSD_DB_LIM)
    ax.set_ylabel("Amplitude (dB rel. 1 (m/s²)²/Hz)", color=INK)
    smooth = f", {PPSD_SMOOTH_OCTAVES:g}-octave smoothing" if PPSD_SMOOTH_OCTAVES else ""
    ax.set_title(f"{sid}: probabilistic PSD, {len(times)} windows{smooth} (grey: NLNM/NHNM)",
                 color=INK, loc="left", fontsize=12)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label(f"% of windows per {PPSD_DB_BIN:g} dB", color=INK)
    cbar.outline.set_visible(False)
    ax.tick_params(colors=MUTED, labelcolor=INK, which="both")
    return fig


def _spectrogram_page(plt, sid, periods, times, psds, cfg, max_columns: int = 2000):
    """PSD against time; long timeframes are averaged into at most ``max_columns`` columns."""
    import matplotlib.dates as mdates

    t0 = cfg.starttime.timestamp
    n_slots = int(np.ceil((cfg.endtime - cfg.starttime) / STEP))
    per_col = max(1, int(np.ceil(n_slots / max_columns)))
    n_cols = int(np.ceil(n_slots / per_col))
    total = np.zeros((n_cols, psds.shape[1]), dtype=np.float64)
    count = np.zeros(n_cols, dtype=np.int64)
    cols = np.clip(((np.array([t.timestamp for t in times]) - t0) // (STEP * per_col)).astype(int),
                   0, n_cols - 1)
    np.add.at(total, cols, psds)
    np.add.at(count, cols, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        grid = np.where(count[:, None] > 0, total / count[:, None], np.nan)

    edges_t = mdates.date2num([(cfg.starttime + i * STEP * per_col).datetime
                               for i in range(n_cols + 1)])
    edges_f = _log_edges(1.0 / periods)
    finite = grid[np.isfinite(grid)]
    vmin, vmax = (np.percentile(finite, [1, 99]) if finite.size else (-200, -40))

    fig, ax = plt.subplots(figsize=(11, 8.5))
    mesh = ax.pcolormesh(edges_t, edges_f, grid.T, cmap="viridis", vmin=vmin, vmax=vmax,
                         shading="flat", rasterized=True)
    _freq_axis(ax, _data_freq_range(periods, psds), axis="y")  # the full range of the data
    ax.set_xlim(edges_t[0], edges_t[-1])
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    step = (f"{per_col * STEP / 3600:g} h" if per_col * STEP >= 3600
            else f"{per_col * STEP / 60:g} min")
    ax.set_title(f"{sid}: PSD through time (mean per {step} column; white = no data)",
                 color=INK, loc="left", fontsize=12)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label("Power (dB rel. 1 (m/s²)²/Hz)", color=INK)
    cbar.outline.set_visible(False)
    ax.tick_params(colors=MUTED, labelcolor=INK, which="both")
    return fig


def report_psds(cfg) -> int:
    from matplotlib.backends.backend_pdf import PdfPages

    from .plotting import plt

    cfg.require("starttime", "endtime")
    stations = _index_psds(cfg)
    if not stations:
        log.warning("No PSD files in %s match the config between %s and %s (run "
                    "generate-psds first)", psd_dir(cfg), cfg.starttime, cfg.endtime)
        return 0
    out_dir = Path(cfg.outdir) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{cfg.starttime.strftime('%Y%m%d')}_{cfg.endtime.strftime('%Y%m%d')}"

    for (net, sta), chans in stations.items():
        station = f"{net}.{sta}"
        loaded = {}
        for sid, paths in chans.items():
            ppsd = _load_channel(sid, paths)
            if ppsd is None:
                continue
            times, psds = _in_window(ppsd, cfg)
            if not times:
                continue
            loaded[sid] = (np.asarray(ppsd.period_bin_centers), times, psds)
        if not loaded:
            log.warning("%s: no PSD windows between %s and %s", station, cfg.starttime,
                        cfg.endtime)
            continue

        pdf_path = out_dir / f"psd_{station}_{tag}.pdf"
        with PdfPages(pdf_path) as pdf:
            fig = _summary_page(plt, station, loaded, cfg)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            for sid, data in loaded.items():
                for fig in (_density_page(plt, sid, *data),
                            _spectrogram_page(plt, sid, *data, cfg)):
                    pdf.savefig(fig, bbox_inches="tight")
                    plt.close(fig)
            info = pdf.infodict()
            info["Title"] = f"{station} PSDs {cfg.starttime.date} to {cfg.endtime.date}"
        log.info("Wrote %s (%d channels: %s)", pdf_path, len(loaded),
                 ", ".join(f"{_chan_label(sid)} {len(t)} windows"
                           for sid, (_, t, _) in loaded.items()))
    return 0


# ---------------------------------------------------------------------------
# plot-psd
# ---------------------------------------------------------------------------
def _npz_paths(inputs):
    """.npz paths from .npz files and list files (one path per line; # comments and blank
    lines skipped; relative paths taken from the working directory, else the list's folder)."""
    out = []
    for item in inputs:
        item = Path(item).expanduser()
        if item.suffix == ".npz":
            out.append(item)
            continue
        if not item.is_file():
            raise FileNotFoundError(f"not found: {item}")
        for line in item.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            path = Path(line).expanduser()
            if not path.is_absolute() and not path.exists():
                path = item.parent / path
            out.append(path)
    return out


def _psd_figure(plt, path: Path):
    """Each window's PSD, the median and 10-90 % range, NLNM/NHNM; None if no windows."""
    from obspy.signal import PPSD

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ppsd = PPSD.load_npz(str(path))
    times, psds = _clean_psds(ppsd, list(range(len(ppsd._times_processed))))
    if not len(times):
        return None
    periods = np.asarray(ppsd.period_bin_centers)
    freqs = 1.0 / periods
    fig, ax = plt.subplots(figsize=(9, 6))
    with warnings.catch_warnings():  # period bins below Nyquist are all NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, med, hi = np.nanpercentile(psds, [10, 50, 90], axis=0)
    ax.plot(freqs, psds.T, color=CHANNEL_COLORS[0], lw=0.4, alpha=min(0.5, 8 / len(times)),
            zorder=1)
    ax.fill_between(freqs, lo, hi, color=CHANNEL_COLORS[0], alpha=0.2, lw=0, zorder=2,
                    label="10-90 %")
    ax.plot(freqs, med, color=INK, lw=2, zorder=3, label="median")
    _noise_models(ax, color=MUTED, lw=1.2, ls="--", zorder=4)
    _freq_axis(ax, _freq_lim(PPSD_FREQ_LIM, periods, psds))
    ax.set_ylim(-200, -40)
    ax.set_ylabel("Power (dB rel. 1 (m/s²)²/Hz)", color=INK)
    span = (f"{min(times).strftime('%Y-%m-%d %H:%M')} – "
            f"{(max(times) + PPSD_KW['ppsd_length']).strftime('%Y-%m-%d %H:%M')} UTC")
    ax.set_title(f"{ppsd.id}: {len(times)} PSD windows of {PPSD_KW['ppsd_length'] / 60:g} min\n"
                 f"{span} (dashed: NLNM/NHNM)", color=INK, loc="left", fontsize=11)
    ax.legend(loc="upper right", frameon=False, labelcolor=INK, fontsize=9)
    _style(ax)
    return fig


OBSPY_STEP_OCTAVES = 0.125   # plot-psd --obspy: period bin step (ObsPy's default)


def _smooth_for_obspy(ppsd, width_oct=PPSD_SMOOTH_OCTAVES or 1.0,
                      step_oct=OBSPY_STEP_OCTAVES, db_bin=PPSD_DB_BIN) -> None:
    """Re-bin a loaded PPSD in memory to ObsPy's default look: the PSDs cleaned as in
    _clean_psds, averaged (in dB) over ``width_oct``-octave period bins every ``step_oct``
    octaves, counted in ``db_bin`` dB bins. Sets PPSD internals (ObsPy 1.4-1.5 layout); the
    .npz file is not changed."""
    _, psds = _clean_psds(ppsd, list(range(len(ppsd._times_processed))))
    old = np.asarray(ppsd.period_bin_centers)
    has = np.isfinite(psds).any(axis=0)
    ppsd._setup_period_binning(width_oct, step_oct, (old[has].min(), old[has].max()))
    left, right = ppsd._period_binning[0], ppsd._period_binning[4]
    out = np.full((len(psds), len(left)), np.nan, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices
        for j, (a, b) in enumerate(zip(left, right)):
            near = (old >= a) & (old <= b)
            if near.any():
                out[:, j] = np.nanmean(psds[:, near], axis=1)
    # ObsPy's histogram counts NaN in the top dB bin, so fill every gap from its neighbours.
    logp = np.log(ppsd._period_binning[2])
    for row in out:
        ok = np.isfinite(row)
        row[~ok] = np.interp(logp[~ok], logp[ok], row[ok]) if ok.any() else PPSD_DB_LIM[0]
    ppsd._binned_psds = [row.astype(np.float32) for row in out]
    edges = ppsd.db_bin_edges
    ppsd._db_bin_edges = np.arange(edges[0], edges[-1] + db_bin / 2, db_bin)
    ppsd._PPSD__invalidate_histogram()


def _obspy_plot(path: Path, png: Path) -> bool:
    """ObsPy's own PPSD.plot (probabilistic PSD with coverage, PQLX colours), after
    re-binning to ObsPy's default smoothing (_smooth_for_obspy), to ``png``; False if empty."""
    from obspy.imaging.cm import pqlx
    from obspy.signal import PPSD

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ppsd = PPSD.load_npz(str(path))
        if not len(ppsd._times_processed):
            return False
        _smooth_for_obspy(ppsd)
        # Frequency axis, as in the other PSD plots; ObsPy then reads period_lim as Hz.
        centres = np.asarray(ppsd.period_bin_centers)
        lo, hi = PPSD_FREQ_LIM
        lim = (lo if lo is not None else 1.0 / centres.max(),
               min(hi, 1.0 / centres.min()) if hi is not None else 1.0 / centres.min())
        ppsd.plot(filename=str(png), show=False, cmap=pqlx, xaxis_frequency=True,
                  period_lim=lim)
    return True


def plot_psds(inputs, obspy: bool = False) -> int:
    """A PSD plot for each .npz (given directly or listed in a file), saved beside it as .png.
    obspy=True uses ObsPy's PPSD.plot instead of the simple plot."""
    from .plotting import plt

    paths = _npz_paths(inputs)
    if not paths:
        raise ValueError("no .npz files given")
    written = failed = 0
    for path in paths:
        png = path.with_suffix(".png")
        try:
            if obspy:
                fig, ok = None, _obspy_plot(path, png)
            else:
                fig = _psd_figure(plt, path)
                ok = fig is not None
        except Exception as exc:
            log.error("%s: %s", path, exc)
            plt.close("all")
            failed += 1
            continue
        if not ok:
            log.warning("%s: no PSD windows; no plot", path)
            failed += 1
            continue
        if fig is not None:
            fig.savefig(png, dpi=150, bbox_inches="tight", facecolor="w")
            plt.close(fig)
        log.info("Wrote %s", png)
        written += 1
    log.info("Done: %d plots written, %d failed", written, failed)
    return 1 if failed else 0
