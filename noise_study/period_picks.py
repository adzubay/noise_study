"""pick-periods and report-picks: phase picking on the original and denoised noise periods.

pick-periods runs three pickers on every low- and high-noise period (the notebook's CSVs, as
in denoise-periods), on three versions of each period's 3-component data:

  original      the fetch-wf waveforms, prepared exactly as denoise-periods prepares the
                denoisers' input (the stretches where all 3 components have data, demeaned
                and band-passed to `denoise_prefilter`, default 1-45 Hz), so the only difference
                from the next two is the denoising;
  wavedenoiser  the WaveDenoiser output of denoise-periods;
  deepdenoiser  the DeepDenoiser output of denoise-periods.

Pickers:

  phasenet  PhaseNet (Zhu & Beroza, 2019) via SeisBench, pretrained weights `pick_weights`
            (default scedc: trained on Southern California data);
  eqt       EQTransformer (Mousavi et al., 2020) via SeisBench, same weights name;
  stalta    recursive STA/LTA (obspy) on the vertical component, band-passed `stalta_band`
            (default 2-20 Hz), STA/LTA `stalta_windows` (1 s / 30 s), trigger on/off
            `stalta_trigger` (4 / 1.5); each trigger onset is one pick (phase "trigger").

PhaseNet and EQTransformer use one probability threshold for P and S (and EQTransformer's
detection), `pick_threshold` (default 0.3), so the two are comparable. (SeisBench's own defaults
for the scedc weights are tuned for benchmark evaluation; EQTransformer's, 0.014, gives
thousands of picks per day on continuous noise.)
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import Stream, Trace, read

from .denoise import (FS, METHODS, WaveDenoiser, _common_segments, _component_groups,
                      _period_files, _read_group, _read_periods, _stamp, denoise_dir,
                      torch_device)

log = logging.getLogger(__name__)

SOURCES = {"original": "Original", **METHODS}
PICKERS = {"phasenet": "PhaseNet", "eqt": "EQTransformer", "stalta": "STA/LTA"}


def picks_dir(cfg) -> Path:
    return Path(cfg.outdir) / "period_picks"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _seisbench_names(st: Stream) -> Stream:
    """Rename 1/2 components to N/E (SeisBench reads the orientation from the last letter)."""
    for tr in st:
        cha = tr.stats.channel
        tr.stats.channel = cha[:2] + {"1": "N", "2": "E"}.get(cha[-1], cha[-1])
    return st


def _original(group, chans, net, sta, loc, t0, t1, pre_sos) -> Stream:
    """The denoisers' input: 3-component stretches, demeaned, band-passed."""
    from scipy.signal import sosfiltfilt

    segs = _common_segments(_read_group(group, t0, t1), list(group), WaveDenoiser.length / FS)
    st = Stream()
    for start, _, arrays in segs:
        data = np.vstack(arrays)
        data -= data.mean(axis=1, keepdims=True)
        if pre_sos is not None:
            data = sosfiltfilt(pre_sos, data, axis=1)
        for k, cha in enumerate(chans):
            tr = Trace(data=data[k].astype(np.float32))
            tr.stats.update(dict(network=net, station=sta, location=loc, channel=cha,
                                 sampling_rate=FS, starttime=start))
            st += tr
    return st


def _denoised(cfg, method, net, sta, loc, chans, t0, t1):
    """The denoise-periods output for the period, or None if it was not denoised."""
    d = denoise_dir(cfg) / method / net / sta
    paths = [d / f"{net}.{sta}.{loc}.{cha}__{_stamp(t0)}__{_stamp(t1)}.mseed" for cha in chans]
    if not all(p.is_file() for p in paths):
        return None
    st = Stream()
    for p in paths:
        st += read(str(p))
    return st


# ---------------------------------------------------------------------------
# Pickers
# ---------------------------------------------------------------------------
class SeisBenchPicker:
    def __init__(self, name, weights, threshold, device):
        try:
            import seisbench.models as sbm
        except ImportError as exc:
            raise ImportError("pick-periods needs SeisBench: pip install seisbench "
                              "(or pip install -e '.[denoise]')") from exc
        cls = {"phasenet": sbm.PhaseNet, "eqt": sbm.EQTransformer}[name]
        self.model = cls.from_pretrained(weights).to(device)
        self.kwargs = dict(P_threshold=threshold, S_threshold=threshold)
        if name == "eqt":
            self.kwargs["detection_threshold"] = threshold

    def __call__(self, st):
        out = self.model.classify(_seisbench_names(st.copy()), **self.kwargs)
        return [(p.phase, p.peak_time, float(p.peak_value)) for p in out.picks]


class StaLtaPicker:
    def __init__(self, band, windows, trigger):
        self.band, (self.sta, self.lta), (self.on, self.off) = band, windows, trigger

    def __call__(self, st):
        from obspy.signal.trigger import recursive_sta_lta, trigger_onset

        picks = []
        for tr in st:
            if tr.stats.channel[-1] != "Z":
                continue
            tr = tr.copy()
            tr.data = tr.data.astype(np.float64)
            tr.detrend("demean")
            tr.filter("bandpass", freqmin=self.band[0], freqmax=self.band[1], zerophase=True)
            sr = tr.stats.sampling_rate
            cft = recursive_sta_lta(tr.data, int(self.sta * sr), int(self.lta * sr))
            warmup = int(self.lta * sr)  # the recursive LTA needs one LTA length to settle
            for i0, i1 in trigger_onset(cft, self.on, self.off):
                if i0 >= warmup:
                    picks.append(("trigger", tr.stats.starttime + i0 / sr,
                                  float(cft[i0:i1 + 1].max())))
        return picks


# ---------------------------------------------------------------------------
# pick-periods
# ---------------------------------------------------------------------------
def pick_periods(cfg, force: bool = False) -> int:
    """Settings come from the config: noise_periods, max_periods, pick_sources, pickers,
    pick_weights, pick_threshold, stalta_band, stalta_windows, stalta_trigger,
    denoise_prefilter (for the original data), device."""
    from scipy.signal import butter

    periods, max_periods = cfg.noise_periods, cfg.max_periods
    sources, pickers = cfg.pick_sources, cfg.pickers
    weights, threshold = cfg.pick_weights, cfg.pick_threshold
    stalta_band, stalta_windows = cfg.stalta_band, cfg.stalta_windows
    stalta_trigger, prefilter, device = cfg.stalta_trigger, cfg.denoise_prefilter, cfg.device
    pre_sos = butter(4, prefilter, btype="bandpass", fs=FS, output="sos") if prefilter else None

    dev = torch_device(device) if set(pickers) & {"phasenet", "eqt"} else "cpu"
    models = {}
    for name in pickers:
        if name == "stalta":
            models[name] = StaLtaPicker(stalta_band, stalta_windows, stalta_trigger)
        else:
            models[name] = SeisBenchPicker(name, weights, threshold, dev)
    log.info("Pickers: %s", "; ".join(
        f"{PICKERS[p]} ({weights} weights, threshold {threshold:g}, on {dev})"
        if p != "stalta" else
        f"STA/LTA ({stalta_windows[0]:g}/{stalta_windows[1]:g} s, {stalta_band[0]:g}-"
        f"{stalta_band[1]:g} Hz, on/off {stalta_trigger[0]:g}/{stalta_trigger[1]:g})"
        for p in pickers))

    root = picks_dir(cfg)
    done = skipped = missing = failed = 0
    for station, csv in _period_files(cfg, periods).items():
        net, sta = station.split(".")
        table = _read_periods(csv, max_periods)
        groups = _component_groups(cfg, net, sta)
        if not groups:
            log.warning("%s: no 3-component fetch-wf waveforms; skipped", station)
            continue
        log.info("%s: %d periods (%d low, %d high) from %s", station, len(table),
                 (table["level"] == "low").sum(), (table["level"] == "high").sum(), csv.name)
        for _, row in table.iterrows():
            t0, t1 = row["start"], row["end"]
            for (loc, bi), group in groups.items():
                chans = [bi + c for c in group]
                tag = f"{loc}.{bi}" if loc else bi
                label = f"{station} {tag} {row['level']} {t0.strftime('%Y-%m-%d %H:%M')}"
                for src in sources:
                    out = root / net / sta / f"{src}__{tag}__{_stamp(t0)}"
                    counts_path = out.with_name(out.name + ".counts.csv")
                    if counts_path.exists() and not force:
                        skipped += 1
                        continue
                    try:
                        st = (_original(group, chans, net, sta, loc, t0, t1, pre_sos)
                              if src == "original" else
                              _denoised(cfg, src, net, sta, loc, chans, t0, t1))
                    except Exception as exc:
                        log.error("%s %s: could not read the waveforms: %s", label, src, exc)
                        failed += 1
                        continue
                    if st is None or not len(st):
                        log.warning("%s: no %s waveforms (run denoise-periods with the same "
                                    "config first); skipped", label,
                                    SOURCES[src])
                        missing += 1
                        continue
                    hours = sum(tr.stats.npts for tr in st if tr.stats.channel[-1] == "Z") / FS / 3600
                    rows, counts = [], []
                    try:
                        for name in pickers:
                            picks = models[name](st)
                            rows += [dict(picker=name, phase=ph, time=str(t), value=v)
                                     for ph, t, v in picks]
                            n_p = sum(ph == "P" for ph, _, _ in picks)
                            n_s = sum(ph == "S" for ph, _, _ in picks)
                            counts.append(dict(station=station, group=tag, level=row["level"],
                                               period_start=str(t0), period_end=str(t1),
                                               source=src, picker=name, n_picks=len(picks),
                                               n_P=n_p, n_S=n_s, hours=round(hours, 3)))
                    except Exception as exc:
                        log.error("%s %s: picking failed: %s", label, SOURCES[src], exc,
                                  exc_info=log.isEnabledFor(logging.DEBUG))
                        failed += 1
                        continue
                    out.parent.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(rows, columns=["picker", "phase", "time", "value"]).to_csv(
                        out.with_name(out.name + ".picks.csv"), index=False)
                    pd.DataFrame(counts).to_csv(counts_path, index=False)
                    log.info("%s %s (%.1f h): %s", label, SOURCES[src], hours,
                             ", ".join(f"{PICKERS[c['picker']]} {c['n_picks']}" for c in counts))
                    done += 1

    log.info("Done: %d period-source runs written, %d already done, %d without denoised data, "
             "%d failed (%s)", done, skipped, missing, failed, root)
    return 1 if failed else 0


# ---------------------------------------------------------------------------
# report-picks
# ---------------------------------------------------------------------------
SOURCE_COLORS = {"original": "#1f1f1e", "wavedenoiser": "#2a78d6", "deepdenoiser": "#eb6834"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


CURVE_PAD = 1.2  # x-axis room past the largest count, so fitted tails show


def _fit_curve(ax, x, edges, color, label) -> None:
    """A Gaussian-KDE line fitted to the histogram of x, scaled to periods per bin (so it
    reads on the same axis the bars would); a step outline if x has no spread."""
    width = edges[1] - edges[0]
    if len(x) > 1 and np.ptp(x) > 0:
        from scipy.stats import gaussian_kde

        grid = np.linspace(0, CURVE_PAD * edges[-1], 400)
        ax.plot(grid, gaussian_kde(x)(grid) * len(x) * width, color=color, lw=1.8,
                label=label)
    else:
        ax.stairs(np.histogram(x, bins=edges)[0], edges, color=color, lw=1.8, label=label)


def _picks_figure(d, title, path, bins, curves=False) -> None:
    """A row per picker, a column per period type; each panel: picks per period on the
    original and denoised data, side by side (or, with curves, a fitted line per version),
    with medians."""
    from .plotting import plt

    pickers = [p for p in PICKERS if p in set(d["picker"])]
    levels = [lv for lv in ("low", "high") if lv in set(d["level"])]
    fig, axes = plt.subplots(len(pickers), len(levels), squeeze=False,
                             figsize=(6.5 * len(levels), 3.4 * len(pickers)))
    for i, pk in enumerate(pickers):
        dp = d[d["picker"] == pk]
        edges = np.histogram_bin_edges(dp["n_picks"], bins=bins,
                                       range=(0, max(1, dp["n_picks"].max())))
        for j, lv in enumerate(levels):
            ax = axes[i, j]
            data, colors, labels = [], [], []
            for src in SOURCES:
                x = dp.loc[(dp["level"] == lv) & (dp["source"] == src), "n_picks"]
                if not len(x):
                    continue
                data.append(x.to_numpy())
                colors.append(SOURCE_COLORS[src])
                labels.append(f"{SOURCES[src]}: median {np.median(x):g} "
                              f"({len(x)} period{'s' * (len(x) != 1)})")
                ax.axvline(np.median(x), color=SOURCE_COLORS[src], ls=":", lw=1.2)
                if curves:
                    _fit_curve(ax, data[-1], edges, colors[-1], labels[-1])
            if data and curves:
                ax.set_xlim(0, CURVE_PAD * edges[-1])
                ax.set_ylim(bottom=0)
            elif data:  # side-by-side bars per bin, so no source hides another
                ax.hist(data, bins=edges, color=colors, label=labels, rwidth=0.9)
            ax.set_title(f"{PICKERS[pk]}, {lv}-noise periods", color=INK, loc="left",
                         fontsize=11)
            ax.set_xlabel(f"{'Triggers' if pk == 'stalta' else 'Picks (P + S)'} per period",
                          color=INK)
            ax.set_ylabel("Number of periods" + (" per bin (fitted)" if curves else ""),
                          color=INK)
            if not curves:
                ax.yaxis.get_major_locator().set_params(integer=True)
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False, fontsize=8)
    length = (pd.to_datetime(d["period_end"]) - pd.to_datetime(d["period_start"])).median()
    fig.suptitle(f"{title}: picks per {length.total_seconds() / 3600:g}-h period, "
                 "original vs denoised, low- vs high-noise periods",
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="w")
    plt.close(fig)
    med = d.groupby(["picker", "level", "source"])["n_picks"].median()
    log.info("Wrote %s (median picks per period: %s)", path, "; ".join(
        f"{PICKERS[pk]} {lv}: " + ", ".join(
            f"{SOURCES[s]} {med[(pk, lv, s)]:g}" for s in SOURCES if (pk, lv, s) in med)
        for pk in pickers for lv in levels))


def _medians_figure(d, title, path) -> None:
    """Median picks per period: low- (left) and high-noise (right) periods, a line per data
    version, a tick per picker."""
    from .plotting import plt

    pickers = [p for p in PICKERS if p in set(d["picker"])]
    levels = [lv for lv in ("low", "high") if lv in set(d["level"])]
    med = d.groupby(["level", "source", "picker"])["n_picks"].median()
    fig, axes = plt.subplots(1, len(levels), figsize=(5.5 * len(levels), 4.2), sharey=True,
                             squeeze=False)
    x = np.arange(len(pickers))
    for ax, lv in zip(axes[0], levels):
        for src in SOURCES:
            y = [med.get((lv, src, pk), np.nan) for pk in pickers]
            if np.all(np.isnan(y)):
                continue
            ax.plot(x, y, color=SOURCE_COLORS[src], marker="o", ms=5, lw=1.6,
                    label=SOURCES[src])
            for xi, yi in zip(x, y):
                if np.isfinite(yi):
                    ax.annotate(f"{yi:g}", (xi, yi), xytext=(6, 0), textcoords="offset points",
                                fontsize=7, color=SOURCE_COLORS[src], va="center")
        ax.set_xticks(x, [PICKERS[pk] for pk in pickers])
        ax.set_xlim(-0.4, len(pickers) - 0.4)
        n = d.loc[d["level"] == lv].drop_duplicates(["station", "period_start"]).shape[0]
        ax.set_title(f"{lv.capitalize()}-noise periods ({n})", color=INK, loc="left",
                     fontsize=11)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Median picks per period\n(STA/LTA: triggers)", color=INK)
    axes[0, 0].set_ylim(bottom=0)
    axes[0, -1].legend(frameon=False, fontsize=8, loc="best")
    length = (pd.to_datetime(d["period_end"]) - pd.to_datetime(d["period_start"])).median()
    fig.suptitle(f"{title}: median picks per {length.total_seconds() / 3600:g}-h period, "
                 "original vs denoised", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="w")
    plt.close(fig)
    log.info("Wrote %s", path)


def report_picks(cfg) -> int:
    bins = cfg.picks_bins
    files = sorted(picks_dir(cfg).glob("*/*/*.counts.csv"))
    if not files:
        log.warning("No pick counts in %s (run pick-periods first)", picks_dir(cfg))
        return 0
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    out_dir = Path(cfg.outdir) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    for (station, group), d in df.groupby(["station", "group"]):
        several = df.loc[df["station"] == station, "group"].nunique() > 1
        _picks_figure(d, f"{station} {group}", out_dir /
                      f"picks_{station}{'_' + group if several else ''}.png", bins)
    if df["station"].nunique() > 1:  # every station's periods pooled
        title = f"All stations ({df['station'].nunique()})"
        _picks_figure(df, title, out_dir / "picks_all.png", bins, curves=True)
        _medians_figure(df, title, out_dir / "picks_all_medians.png")
    _catalog_period_figures(cfg, df, out_dir)
    return 0


def _catalog_period_counts(cfg, df) -> pd.DataFrame:
    """Catalog picks (fetch-picks) in each picked period: station, level, period, n_catalog
    (P + S), n_P, n_S."""
    from obspy import UTCDateTime

    from .compare_picks import _catalog

    periods = df.drop_duplicates(["station", "level", "period_start"])
    rows = []
    for station, d in periods.groupby("station"):
        if not (Path(cfg.outdir) / "picks" / f"{station}.csv").is_file():
            log.warning("%s: no fetch-picks catalog picks (%s); no catalog histogram", station,
                        Path(cfg.outdir) / "picks" / f"{station}.csv")
            continue
        cat = _catalog(cfg, station)
        times = {ph: np.sort(cat.loc[cat["phase"] == ph, "t"].to_numpy()) for ph in ("P", "S")}
        for _, p in d.iterrows():
            t0 = UTCDateTime(p["period_start"]).timestamp
            t1 = UTCDateTime(p["period_end"]).timestamp
            n = {ph: int(np.searchsorted(t, t1) - np.searchsorted(t, t0))
                 for ph, t in times.items()}
            rows.append(dict(station=station, level=p["level"], period_start=p["period_start"],
                             period_end=p["period_end"], n_catalog=n["P"] + n["S"],
                             n_P=n["P"], n_S=n["S"]))
    return pd.DataFrame(rows)


CATALOG_PHASES = {"n_catalog": ("P + S", ""), "n_P": ("P", "_P"), "n_S": ("S", "_S")}


def _catalog_histogram(counts, title, path, bins, col="n_catalog"):
    """Overlaid, shaded histograms of catalog picks per period, low vs high noise."""
    from .denoise import LEVEL_COLORS
    from .plotting import plt

    top = int(counts[col].max())
    edges = (np.arange(-0.5, top + 1.5) if top < 3 * bins else
             np.histogram_bin_edges(counts[col], bins=bins, range=(0, top)))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for level in ("low", "high"):
        x = counts.loc[counts["level"] == level, col]
        if not len(x):
            continue
        color = LEVEL_COLORS[level]
        label = f"{level}-noise: median {np.median(x):g}, mean {x.mean():.1f} ({len(x)} periods)"
        ax.hist(x, bins=edges, color=color, alpha=0.45, label=label)
        ax.hist(x, bins=edges, color=color, histtype="step", lw=1.4)
        ax.axvline(np.median(x), color=color, ls=":", lw=1.4)
    ax.set_xlabel(f"Catalog {CATALOG_PHASES[col][0]} picks per period", color=INK)
    ax.set_ylabel("Number of periods", color=INK)
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="w")
    plt.close(fig)


def _catalog_period_figures(cfg, df, out_dir) -> None:
    counts = _catalog_period_counts(cfg, df)
    if not len(counts):
        return
    length = (pd.to_datetime(counts["period_end"])
              - pd.to_datetime(counts["period_start"])).median().total_seconds() / 3600
    several = counts["station"].nunique() > 1
    for col, (phases, suffix) in CATALOG_PHASES.items():
        for station, d in counts.groupby("station"):
            path = out_dir / f"picks_catalog{suffix}_{station}.png"
            _catalog_histogram(d, f"{station}: catalog {phases} picks per {length:g}-h period, "
                                  "low- vs high-noise periods", path, cfg.picks_bins, col)
            med = d.groupby("level")[col].median()
            log.info("Wrote %s (median catalog %s picks per period: %s)", path, phases,
                     ", ".join(f"{lv} {med[lv]:g}" for lv in ("low", "high") if lv in med))
        if several:
            path = out_dir / f"picks_catalog{suffix}_all.png"
            _catalog_histogram(counts, f"All stations ({counts['station'].nunique()}): "
                                       f"catalog {phases} picks per {length:g}-h period", path,
                               cfg.picks_bins, col)
            log.info("Wrote %s", path)
