"""compare-picks: the pick-periods picks and waveforms against the fetch-picks catalog picks.

Inputs
  catalog   <outdir>/picks/NET.STA.csv (fetch-picks): one P or S pick per event and station
            (duplicates of an event's phase on other channels are dropped).
  runs      <outdir>/period_picks/NET/STA/<source>__<group>__<start>.{counts,picks}.csv
            (pick-periods): which periods were picked on which source, and the picks.
  waveforms the same three versions of each period that pick-periods picked: original
            (fetch-wf data, 3-component stretches, demeaned, band-passed to denoise_prefilter)
            and the WaveDenoiser / DeepDenoiser outputs of denoise-periods.

Catalog picks count for a source only where its waveforms cover the SNR windows around the pick,
so picks in data gaps are neither hits nor misses.

SNR       20 log10(RMS signal / RMS noise), noise SNR_NOISE and signal SNR_SIGNAL seconds
          relative to the catalog pick; the vertical for P, the vector RMS of the two horizontals
          for S (whose noise window therefore holds the P coda). Computed on the whole period's
          waveforms, as the pickers saw them, so the windows are free of filter edge effects.
recall    A catalog pick is found by a picker if it made a pick of the same phase within --tol
          seconds (STA/LTA triggers have no phase: any trigger counts for P or S).
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import UTCDateTime

from .denoise import FS, LEVEL_COLORS, METHODS, _component_groups, _stamp
from .period_picks import (GRID, INK, MUTED, PICKERS, SOURCE_COLORS, SOURCES, _denoised,
                           _original, picks_dir)

log = logging.getLogger(__name__)

SNR_NOISE = (-5.5, -0.5)   # s relative to the catalog pick
SNR_SIGNAL = (0.0, 2.0)    # s relative to the catalog pick
LOAD_PAD = 30.0            # s of extra waveform read on each side of an example window
LEVELS = ("low", "high")
PHASES = ("P", "S")
PICKER_STYLE = {"phasenet": ("#2e9e44", "v", "PN"), "eqt": ("#8a4fbf", "v", "EQT"),
                "stalta": ("#a0612c", "v", "STA/LTA")}
HORIZONTAL = ("E", "N", "1", "2")
PHASE_LS = {"P": "-", "S": "--", "trigger": "-."}
TRACE_GAIN = 0.6           # trace half-height in units of the spacing between components
LABEL_ROWS = {"phasenet": 0.98, "eqt": 0.88, "stalta": 0.78}  # label heights (axes fraction)


def compare_dir(cfg) -> Path:
    return Path(cfg.outdir) / "compare_picks"


def _epoch(values) -> np.ndarray:
    t = pd.to_datetime(pd.Series(values), utc=True, format="ISO8601")
    return ((t - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(1, "s")).to_numpy(float)


def _split_tag(tag: str):
    """'00.HH' -> ('00', 'HH'); 'HH' -> ('', 'HH')."""
    return tuple(tag.split(".")) if "." in tag else ("", tag)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def _runs(cfg) -> pd.DataFrame:
    """One row per pick-periods run: station, group, level, period, source, picks path."""
    rows = []
    for path in sorted(picks_dir(cfg).glob("*/*/*.counts.csv")):
        c = pd.read_csv(path, nrows=1, dtype={"group": str}).iloc[0]
        rows.append(dict(station=c["station"], group=str(c["group"]), level=c["level"],
                         period_start=c["period_start"], period_end=c["period_end"],
                         source=c["source"],
                         picks=path.with_name(path.name.replace(".counts.csv", ".picks.csv"))))
    if not rows:
        raise FileNotFoundError(f"no pick-periods results in {picks_dir(cfg)} "
                                "(run pick-periods first)")
    return pd.DataFrame(rows)


def _catalog(cfg, station: str) -> pd.DataFrame:
    path = Path(cfg.outdir) / "picks" / f"{station}.csv"
    if not path.is_file():
        return pd.DataFrame(columns=["pick_id", "event_id", "phase", "t", "ev_mag", "dist_deg"])
    df = pd.read_csv(path, dtype={"pick_id": str, "event_id": str})
    df = df[df["phase"].isin(PHASES) & df["pick_time"].notna()]
    df = df.drop_duplicates(["event_id", "phase"]).copy()
    df["t"] = _epoch(df["pick_time"])
    return df[["pick_id", "event_id", "phase", "t", "ev_mag", "dist_deg"]].sort_values("t")


def _picks(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["t"] = _epoch(df["time"]) if len(df) else np.array([], float)
    return df


def _load(cfg, src, station, tag, groups, t0, t1, pre_sos, period):
    """The ``src`` waveforms of a station group between t0 and t1 (obspy Stream or None);
    ``period`` = (start, end) of the noise period, which names the denoised files."""
    net, sta = station.split(".")
    loc, bi = _split_tag(tag)
    group = groups.get((loc, bi))
    if group is None:
        return None
    chans = [bi + c for c in group]
    if src == "original":
        return _original(group, chans, net, sta, loc, t0, t1, pre_sos)
    st = _denoised(cfg, src, net, sta, loc, chans, *period)
    return st.slice(t0, t1) if st is not None else None


def _snr(st, t: float, phase: str) -> float:
    """SNR (dB) of the catalog pick at epoch ``t``; NaN if the windows are not covered."""
    comps = ("Z",) if phase == "P" else HORIZONTAL
    a, b = t + SNR_NOISE[0], t + SNR_SIGNAL[1]
    noise = signal = 0.0
    used = set()
    for tr in st:
        c = tr.stats.channel[-1]
        if c not in comps or c in used:
            continue
        s0 = tr.stats.starttime.timestamp
        i0, i1 = int(round((a - s0) * FS)), int(round((b - s0) * FS))
        if i0 < 0 or i1 > tr.stats.npts:
            continue
        x = np.asarray(tr.data[i0:i1], dtype=np.float64)
        x = x - x.mean()
        n0, n1 = (int(round((v - SNR_NOISE[0]) * FS)) for v in SNR_NOISE)
        g0, g1 = (int(round((v - SNR_NOISE[0]) * FS)) for v in SNR_SIGNAL)
        noise += np.mean(x[n0:n1] ** 2)
        signal += np.mean(x[g0:g1] ** 2)
        used.add(c)
    need = 1 if phase == "P" else 2
    if len(used) < need or noise <= 0 or signal <= 0:
        return np.nan
    return float(10 * np.log10(signal / noise))


# ---------------------------------------------------------------------------
# Catalog picks in the periods, with their SNR in each source
# ---------------------------------------------------------------------------
def _period_tables(cfg, runs, force, skip_snr=False, use_cache=False) -> pd.DataFrame:
    """One row per catalog pick in a picked period: pick info, snr_<source> (NaN where that
    source's waveforms do not cover it) and cov_<source> (the source covers the pick).
    Cached per period under compare_picks/. skip_snr: no waveforms read and no SNR (all
    NaN); a pick counts as covered by every source picked in its period. use_cache: take a
    period's cached table even if its inputs are newer (computed only where none exists)."""
    from scipy.signal import butter

    prefilter = cfg.denoise_prefilter
    pre_sos = butter(4, prefilter, btype="bandpass", fs=FS, output="sos") if prefilter else None
    tables, catalogs, all_groups = [], {}, {}
    keys = ["station", "group", "level", "period_start", "period_end"]
    periods = runs.groupby(keys)["source"].apply(list).reset_index()
    for i, p in periods.iterrows():
        station, tag = p["station"], p["group"]
        net, sta = station.split(".")
        t0, t1 = UTCDateTime(p["period_start"]), UTCDateTime(p["period_end"])
        cache = compare_dir(cfg) / net / sta / f"{tag}__{_stamp(t0)}.snr.csv"
        cat_path = Path(cfg.outdir) / "picks" / f"{station}.csv"
        inputs = [cat_path] + list(runs.loc[(runs["station"] == station) & (runs["group"] == tag)
                                            & (runs["period_start"] == p["period_start"]),
                                            "picks"])
        newest = max((q.stat().st_mtime for q in inputs if q.is_file()), default=0)
        if skip_snr:
            if station not in catalogs:
                catalogs[station] = _catalog(cfg, station)
            cat = catalogs[station]
            df = cat[(cat["t"] >= t0.timestamp) & (cat["t"] < t1.timestamp)].copy()
            for src in SOURCES:
                df[f"snr_{src}"] = np.nan
                df[f"cov_{src}"] = src in p["source"]
        elif cache.is_file() and not force and (use_cache or cache.stat().st_mtime >= newest):
            df = pd.read_csv(cache, dtype={"pick_id": str, "event_id": str})
        else:
            if station not in catalogs:
                catalogs[station] = _catalog(cfg, station)
                all_groups[station] = _component_groups(cfg, net, sta)
            cat = catalogs[station]
            df = cat[(cat["t"] >= t0.timestamp) & (cat["t"] < t1.timestamp)].copy()
            for src in SOURCES:
                df[f"snr_{src}"] = np.nan
                if src not in p["source"] or not len(df):
                    continue
                try:
                    st = _load(cfg, src, station, tag, all_groups[station], t0, t1, pre_sos,
                               (t0, t1))
                except Exception as exc:
                    log.error("%s %s %s: could not read the waveforms: %s", station, tag,
                              p["period_start"], exc)
                    st = None
                if st is not None:
                    df[f"snr_{src}"] = [_snr(st, t, ph) for t, ph in zip(df["t"], df["phase"])]
            if cat_path.is_file():  # no cache before fetch-picks has run for the station
                cache.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(cache, index=False)
            if (i + 1) % 25 == 0 or i + 1 == len(periods):
                log.info("SNR of catalog picks: %d of %d periods", i + 1, len(periods))
        for k in keys:
            df[k] = p[k]
        tables.append(df)
    tables = [t for t in tables if len(t)]
    out = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    if not len(out):
        raise ValueError("no catalog picks in the picked periods (run fetch-picks for the same "
                         "stations and timeframe)")
    for col in ["t", "ev_mag", "dist_deg"] + [f"snr_{src}" for src in SOURCES]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for src in SOURCES:
        out[f"cov_{src}"] = (out[f"cov_{src}"].fillna(False).astype(bool) if skip_snr
                             else np.isfinite(out[f"snr_{src}"]))
    return out


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------
def _nearest(times: np.ndarray, t: np.ndarray):
    """Index into the sorted ``times`` of the nearest one to each of ``t`` (-1 if none)."""
    if not len(times):
        return np.full(len(t), -1), np.full(len(t), np.inf)
    j = np.clip(np.searchsorted(times, t), 1, len(times)) - 1
    j2 = np.clip(j + 1, 0, len(times) - 1)
    better = np.abs(times[j2] - t) < np.abs(times[j] - t)
    j = np.where(better, j2, j)
    return j, np.abs(times[j] - t)


def _picker_picks(picks: pd.DataFrame, picker: str, phase: str) -> pd.DataFrame:
    d = picks[picks["picker"] == picker]
    d = d[d["phase"] == "trigger"] if picker == "stalta" else d[d["phase"] == phase]
    return d.sort_values("t")


def _match(runs, cat, tol) -> pd.DataFrame:
    """One row per (catalog pick, source, picker) with the pick covered by that source."""
    rows = []
    keys = ["station", "group", "period_start"]
    by_period = {k: d for k, d in cat.groupby(keys)}
    for _, run in runs.iterrows():
        c = by_period.get((run["station"], run["group"], run["period_start"]))
        if c is None:
            continue
        c = c[c[f"cov_{run['source']}"]]
        if not len(c):
            continue
        picks = _picks(run["picks"])
        for picker in PICKERS:
            if picker not in _ran(run["picks"]):
                continue
            for phase in PHASES:
                cp = c[c["phase"] == phase]
                if not len(cp):
                    continue
                pp = _picker_picks(picks, picker, phase)
                pt, pv = pp["t"].to_numpy(), pp["value"].to_numpy()
                j, dt = _nearest(pt, cp["t"].to_numpy())
                hit = dt <= tol
                residual = np.where(hit, pt[j] - cp["t"].to_numpy(), np.nan) if len(pt) else \
                    np.full(len(cp), np.nan)
                value = np.where(hit, pv[j], np.nan) if len(pt) else np.full(len(cp), np.nan)
                rows.append(pd.DataFrame(dict(
                    station=run["station"], group=run["group"], level=run["level"],
                    period_start=run["period_start"], pick_id=cp["pick_id"].to_numpy(),
                    event_id=cp["event_id"].to_numpy(), phase=phase, source=run["source"],
                    picker=picker, hit=hit, residual=residual, value=value,
                    snr=cp[f"snr_{run['source']}"].to_numpy())))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


_RAN = {}


def _ran(picks_path) -> set:
    """Pickers that ran for this pick-periods run (from its counts file)."""
    key = str(picks_path)
    if key not in _RAN:
        counts = Path(key.replace(".picks.csv", ".counts.csv"))
        _RAN[key] = set(pd.read_csv(counts)["picker"]) if counts.is_file() else set()
    return _RAN[key]


def _prob_changes(runs, cat, tol) -> pd.DataFrame:
    """PhaseNet/EQTransformer picks made on all three sources: their probability in each."""
    rows = []
    keys = ["station", "group", "level", "period_start"]
    cat_by = {k: d for k, d in cat.groupby(["station", "group", "period_start"])}
    for key, r in runs.groupby(keys):
        paths = dict(zip(r["source"], r["picks"]))
        if not set(SOURCES) <= set(paths):
            continue
        picks = {s: _picks(paths[s]) for s in SOURCES}
        c = cat_by.get((key[0], key[1], key[3]))
        for picker in ("phasenet", "eqt"):
            for phase in PHASES:
                pp = {s: _picker_picks(picks[s], picker, phase) for s in SOURCES}
                orig = pp["original"]
                if not len(orig):
                    continue
                t = orig["t"].to_numpy()
                keep = np.ones(len(t), bool)
                vals = {"original": orig["value"].to_numpy()}
                for s in METHODS:
                    j, dt = _nearest(pp[s]["t"].to_numpy(), t)
                    keep &= dt <= tol
                    vals[s] = pp[s]["value"].to_numpy()[np.maximum(j, 0)] if len(pp[s]) else \
                        np.full(len(t), np.nan)
                if not keep.any():
                    continue
                in_cat = np.zeros(len(t), bool)
                if c is not None:
                    ct = c.loc[c["phase"] == phase, "t"].sort_values().to_numpy()
                    in_cat = _nearest(ct, t)[1] <= tol
                rows.append(pd.DataFrame(dict(
                    station=key[0], group=key[1], level=key[2], period_start=key[3],
                    picker=picker, phase=phase, time=t[keep], catalog=in_cat[keep],
                    **{f"p_{s}": v[keep] for s, v in vals.items()})))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _time_shifts(runs, tol) -> pd.DataFrame:
    """Each picker's picks on a denoised version matched (same phase, nearest within tol) to
    its own picks on the original: shift = t_denoised - t_original. Each denoiser on its own."""
    rows = []
    for key, r in runs.groupby(["station", "group", "level", "period_start"]):
        paths = dict(zip(r["source"], r["picks"]))
        if "original" not in paths:
            continue
        orig = _picks(paths["original"])
        for s in METHODS:
            if s not in paths:
                continue
            den = _picks(paths[s])
            ran = _ran(paths["original"]) & _ran(paths[s])
            for picker in PICKERS:
                if picker not in ran:
                    continue
                for phase in (("trigger",) if picker == "stalta" else PHASES):
                    o = orig[(orig["picker"] == picker) & (orig["phase"] == phase)]
                    d = den[(den["picker"] == picker) & (den["phase"] == phase)].sort_values("t")
                    if not len(o) or not len(d):
                        continue
                    t = o["t"].to_numpy()
                    j, dt = _nearest(d["t"].to_numpy(), t)
                    hit = dt <= tol
                    if not hit.any():
                        continue
                    rows.append(pd.DataFrame(dict(
                        station=key[0], group=key[1], level=key[2], period_start=key[3],
                        picker=picker, phase=phase, source=s, t_original=t[hit],
                        shift=d["t"].to_numpy()[j[hit]] - t[hit],
                        value_original=o["value"].to_numpy()[hit],
                        value_denoised=d["value"].to_numpy()[j[hit]])))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def _save(fig, path):
    from .plotting import plt

    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="w")
    plt.close(fig)


def _recall_figure(m, title, path):
    from .plotting import plt

    pickers = [p for p in PICKERS if p in set(m["picker"])]
    sources = [s for s in SOURCES if s in set(m["source"])]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), squeeze=False, sharey=True)
    width = 0.8 / len(sources)
    for i, phase in enumerate(PHASES):
        for j, level in enumerate(LEVELS):
            ax = axes[i, j]
            d = m[(m["phase"] == phase) & (m["level"] == level)]
            n_cat = d.loc[d["source"] == "original", "pick_id"].nunique() if len(d) else 0
            for k, src in enumerate(sources):
                for x, pk in enumerate(pickers):
                    h = d.loc[(d["source"] == src) & (d["picker"] == pk), "hit"]
                    if not len(h):
                        continue
                    r = h.mean()
                    xx = x - 0.4 + width * (k + 0.5)
                    ax.bar(xx, r, width * 0.92, color=SOURCE_COLORS[src],
                           label=SOURCES[src] if x == 0 else None)
                    ax.text(xx, r + 0.02, f"{r:.2f}", ha="center", va="bottom", fontsize=7,
                            color=INK)
            ax.set_xticks(range(len(pickers)))
            ax.set_xticklabels([PICKERS[p] + ("*" if p == "stalta" else "") for p in pickers])
            ax.set_ylim(0, 1.12)
            ax.set_title(f"{phase} picks, {level}-noise periods ({n_cat} catalog picks)",
                         color=INK, loc="left", fontsize=11)
            if j == 0:
                ax.set_ylabel("Recall of catalog picks", color=INK)
            _style(ax)
    fig.suptitle(title, color=INK, x=0.01, ha="left", y=1.03)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, fontsize=9, ncol=3,
               loc="upper right", bbox_to_anchor=(0.99, 1.035))
    fig.text(0.01, -0.01, "Bars: share of catalog picks with a picker pick of the same phase "
             "within the tolerance. *STA/LTA triggers have no phase: any trigger counts.", color=MUTED, fontsize=8)
    fig.tight_layout()
    _save(fig, path)


def _hist_panels(rows, data_fn, xlabel, title, path, bins, rng=None, note=None):
    """rows: [(label, frame)]; each panel overlays the denoisers' values from data_fn."""
    from .plotting import plt

    fig, axes = plt.subplots(len(rows), 2, figsize=(12, 3.3 * len(rows)), squeeze=False)
    for i, (label, d) in enumerate(rows):
        for j, level in enumerate(LEVELS):
            ax = axes[i, j]
            dl = d[d["level"] == level]
            values = {s: data_fn(dl, s) for s in METHODS}
            values = {s: v[np.isfinite(v)] for s, v in values.items()}
            allv = np.concatenate([v for v in values.values()] + [np.array([0.0])])
            lim = rng or (np.percentile(allv, 1), np.percentile(allv, 99))
            edges = np.histogram_bin_edges(allv, bins=bins, range=lim)
            data, colors, labels = [], [], []
            for s, v in values.items():
                if not len(v):
                    continue
                data.append(np.clip(v, edges[0], edges[-1]))
                colors.append(SOURCE_COLORS[s])
                labels.append(f"{METHODS[s]}: median {np.median(v):+.2f} (n={len(v)})")
                ax.axvline(np.median(v), color=SOURCE_COLORS[s], ls=":", lw=1.2)
            if data:
                ax.hist(data, bins=edges, color=colors, label=labels, rwidth=0.9)
                ax.legend(frameon=False, fontsize=8)
            else:
                ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", color=MUTED)
            ax.axvline(0, color=INK, lw=0.8)
            ax.set_title(f"{label}, {level}-noise periods", color=INK, loc="left", fontsize=11)
            ax.set_xlabel(xlabel, color=INK)
            ax.set_ylabel("Count", color=INK)
            _style(ax)
    fig.suptitle(title, color=INK, x=0.01, ha="left", y=1.01)
    if note:
        fig.text(0.01, -0.01, note, color=MUTED, fontsize=8)
    fig.tight_layout()
    _save(fig, path)


def _snr_figure(cat, title, path, bins):
    rows = [(f"{ph} catalog picks", cat[cat["phase"] == ph]) for ph in PHASES]
    _hist_panels(rows, lambda d, s: (d[f"snr_{s}"] - d["snr_original"]).to_numpy(float),
                 "SNR change (dB): denoised - original", title, path, bins,
                 note=f"SNR = signal RMS {SNR_SIGNAL[0]:g} to {SNR_SIGNAL[1]:g} s over noise RMS "
                      f"{SNR_NOISE[0]:g} to {SNR_NOISE[1]:g} s around the catalog pick; vertical "
                      "for P, horizontals for S. Values clipped to the axis range.")


def _prob_figure(pr, title, path, bins):
    rows = [(f"{PICKERS[pk]} {ph}", pr[(pr["picker"] == pk) & (pr["phase"] == ph)])
            for pk in ("phasenet", "eqt") for ph in PHASES
            if ((pr["picker"] == pk) & (pr["phase"] == ph)).any()]
    if not rows:
        return False
    _hist_panels(rows, lambda d, s: (d[f"p_{s}"] - d["p_original"]).to_numpy(float),
                 "Pick probability change: denoised - original", title, path, bins,
                 rng=(-1, 1),
                 note="Picks of a catalog pick (same phase within the tolerance) made on the "
                      "original and both denoised versions (same picker and phase within the "
                      "tolerance).")
    return True


def _level_grid(rows, cols, title, path, edges, xlabel, note):
    """rows: [(label, frame)], cols: [(label, column value, frame column)]; each panel overlays
    the low- and high-noise distributions of frame['x']."""
    from .plotting import plt

    fig, axes = plt.subplots(len(rows), len(cols), figsize=(5.2 * len(cols), 2.9 * len(rows)),
                             squeeze=False, sharex=True)
    for i, (rlabel, d) in enumerate(rows):
        for j, (clabel, value, column) in enumerate(cols):
            ax = axes[i, j]
            dc = d[d[column] == value]
            shown = False
            for level in LEVELS:
                x = dc.loc[dc["level"] == level, "x"].dropna().to_numpy()
                if not len(x):
                    continue
                color = LEVEL_COLORS[level]
                label = (f"{level}: median {1000 * np.median(x):+.0f} ms, "
                         f"sd {1000 * np.std(x):.0f} ms (n={len(x)})")
                x = np.clip(x, edges[0], edges[-1])
                ax.hist(x, bins=edges, color=color, alpha=0.45, label=label)
                ax.hist(x, bins=edges, color=color, histtype="step", lw=1.2)
                ax.axvline(np.median(x), color=color, ls=":", lw=1.3)
                shown = True
            if shown:
                ax.legend(frameon=False, fontsize=7, loc="upper left")
            else:
                ax.text(0.5, 0.5, "no matched picks", transform=ax.transAxes, ha="center",
                        color=MUTED)
            ax.axvline(0, color=INK, lw=0.8)
            ax.set_title(f"{rlabel}, {clabel}", color=INK, loc="left", fontsize=10)
            if i == len(rows) - 1:
                ax.set_xlabel(xlabel, color=INK)
            if j == 0:
                ax.set_ylabel("Count", color=INK)
            _style(ax)
    fig.suptitle(title, color=INK, x=0.01, ha="left", y=1.01)
    fig.text(0.01, -0.01, note, color=MUTED, fontsize=8)
    fig.tight_layout()
    _save(fig, path)


def _timing_figure(m, title, path, tol, phase=None):
    """Picker - catalog time at catalog picks found, per picker/phase and version (phase:
    that phase's rows only)."""
    hits = m[m["hit"]].assign(x=lambda d: d["residual"])
    rows = [(PICKERS[pk] + ("" if phase else f" {ph}"),
             hits[(hits["picker"] == pk) & (hits["phase"] == ph)])
            for pk in PICKERS for ph in ([phase] if phase else PHASES)
            if ((hits["picker"] == pk) & (hits["phase"] == ph)).any()]
    if not rows:
        return
    cols = [(SOURCES[s], s, "source") for s in SOURCES if s in set(m["source"])]
    _level_grid(rows, cols, title, path, np.linspace(-tol, tol, 41),
                "Pick time - catalog time (s)",
                f"Picks within {tol:g} s of a catalog pick of the same phase (STA/LTA: any "
                "trigger), low- vs high-noise periods; dotted: medians. sd = standard "
                "deviation.")


def _shift_figure(sh, title, path, tol, phase=None):
    """Denoised - original time of each picker's own matched picks, per picker/phase (phase:
    that phase's rows, plus the phaseless STA/LTA triggers)."""
    sh = sh.assign(x=sh["shift"])

    def label(pk, ph):
        if ph == "trigger":
            return PICKERS[pk] + (" (triggers)" if phase else "")
        return PICKERS[pk] + ("" if phase else f" {ph}")
    rows = [(label(pk, ph), sh[(sh["picker"] == pk) & (sh["phase"] == ph)])
            for pk in PICKERS
            for ph in (("trigger",) if pk == "stalta" else ([phase] if phase else PHASES))
            if ((sh["picker"] == pk) & (sh["phase"] == ph)).any()]
    if not rows:
        return
    cols = [(METHODS[s], s, "source") for s in METHODS if s in set(sh["source"])]
    _level_grid(rows, cols, title, path, np.linspace(-tol, tol, 41),
                "Pick time on denoised - on original (s)",
                f"Each picker's picks on the denoised version matched to its own picks on the "
                f"original (same phase, nearest within {tol:g} s; the original is the "
                "reference), low- vs high-noise periods; dotted: medians.")


# ---------------------------------------------------------------------------
# Example windows
# ---------------------------------------------------------------------------
def _candidates(cat, win_len, sources):
    """Candidate windows, one per event, at each station group and period, whose catalog
    picks are covered by every source."""
    ok = cat[cat[[f"cov_{s}" for s in sources]].all(axis=1)]
    rows = []
    for (station, group, level, p0, p1), d in ok.groupby(["station", "group", "level",
                                                           "period_start", "period_end"]):
        times = np.sort(d["t"].to_numpy())
        for ev, e in d.groupby("event_id"):
            tp = e.loc[e["phase"] == "P", "t"]
            ts = e.loc[e["phase"] == "S", "t"]
            both = len(tp) and len(ts) and 0 < ts.iloc[0] - tp.iloc[0] <= win_len - 2.0
            if both:
                w0 = (tp.iloc[0] + ts.iloc[0]) / 2 - win_len / 2
            else:
                w0 = e["t"].min() - 0.3 * win_len
            n = int(((times >= w0) & (times < w0 + win_len)).sum())
            tier = 0 if both else (1 if n > 1 else 2)
            rows.append(dict(station=station, group=group, level=level, period_start=p0,
                             period_end=p1, event_id=ev, w0=w0, n_picks=n, tier=tier))
    return pd.DataFrame(rows)


def _preference(cand, seed):
    """{level: candidates in the order to try}: P+S windows first, then windows with several
    catalog picks, then the rest; random within each tier."""
    rng = np.random.default_rng(seed)
    cand = cand.assign(r=rng.random(len(cand))).sort_values(["tier", "r"])
    return {lv: cand[cand["level"] == lv].drop(columns="r") for lv in LEVELS}


def _gain_candidates(runs, win_len, top_per_period=20):
    """Windows (on a grid of win_len / 2 steps) where a denoised version has more picks, all
    pickers together, than the original: gain = max over the denoisers of n_denoised -
    n_original. Per period, only the best non-overlapping windows with a gain of 2 or more."""
    rows = []
    keys = ["station", "group", "level", "period_start", "period_end"]
    for key, r in runs.groupby(keys):
        paths = dict(zip(r["source"], r["picks"]))
        denoisers = [s for s in METHODS if s in paths]
        if "original" not in paths or not denoisers:
            continue
        p0, p1 = UTCDateTime(key[3]).timestamp, UTCDateTime(key[4]).timestamp
        starts = np.arange(p0, p1 - win_len + 1e-6, win_len / 2)
        counts = {}
        for s in ["original"] + denoisers:
            t = np.sort(_picks(paths[s])["t"].to_numpy())
            counts[s] = np.searchsorted(t, starts + win_len) - np.searchsorted(t, starts)
        gains = np.vstack([counts[s] - counts["original"] for s in denoisers])
        gain = gains.max(axis=0)
        ratio = gain / (counts["original"] + 1)
        taken = []
        for i in np.lexsort((-ratio, -gain)):  # by gain, then relative gain
            if gain[i] < 2 or len(taken) >= top_per_period:
                break
            if any(abs(starts[i] - starts[j]) < win_len for j in taken):
                continue
            taken.append(i)
            rows.append(dict(zip(keys, key), w0=starts[i], gain=int(gain[i]),
                             rel_gain=float(ratio[i]), best=denoisers[int(gains[:, i].argmax())],
                             **{f"n_{s}": int(counts[s][i]) for s in counts}))
    return pd.DataFrame(rows)


def _gain_preference(cand, seed):
    """{level: windows in the order to try}: largest gain first (random among ties)."""
    rng = np.random.default_rng(seed)
    cand = cand.assign(r=rng.random(len(cand))).sort_values(["gain", "rel_gain", "r"],
                                                           ascending=[False, False, True])
    return {lv: cand[cand["level"] == lv].drop(columns="r") for lv in LEVELS}


def _draw_examples(order, n, render, what):
    """Render up to n windows, half from low- and half from high-noise periods (filling up from
    the other level if one runs short); render(window, level, number) -> file name or None."""
    rows, have, tried = [], {lv: 0 for lv in LEVELS}, set()
    want = {"low": (n + 1) // 2, "high": n // 2}

    def draw(level, limit):
        for idx, w in order[level].iterrows():
            if have[level] >= limit or len(rows) >= n:
                return
            if idx in tried:
                continue
            tried.add(idx)
            try:
                name = render(w, level, len(rows) + 1)
            except Exception as exc:
                log.warning("%s window %s at %s failed: %s", what, w["station"],
                            UTCDateTime(w["w0"]), exc, exc_info=log.isEnabledFor(logging.DEBUG))
                name = None
            if name:
                have[level] += 1
                rows.append({**w.to_dict(), "file": name})

    for level in LEVELS:
        draw(level, want[level])
    if len(rows) < n:
        log.warning("%s windows: only %d low- and %d high-noise for %d + %d; filling up from "
                    "the other level", what, have["low"], have["high"], want["low"], want["high"])
        for level in LEVELS:
            draw(level, n)
    return pd.DataFrame(rows), have


def _example_figure(cfg, w, cat, runs, groups, pre_sos, win_len, path, gain=False):
    """The three versions of a window with catalog and picker picks. gain=True: a window chosen
    for its increase in picks after denoising (titles lead with the pick counts)."""
    from .plotting import plt

    station, tag = w["station"], w["group"]
    w0, w1 = w["w0"], w["w0"] + win_len
    t0, t1 = UTCDateTime(w0 - LOAD_PAD), UTCDateTime(w1 + LOAD_PAD)
    r = runs[(runs["station"] == station) & (runs["group"] == tag)
             & (runs["period_start"] == w["period_start"])]
    paths = dict(zip(r["source"], r["picks"]))
    sources = [s for s in SOURCES if s in paths]
    period = (UTCDateTime(w["period_start"]), UTCDateTime(w["period_end"]))
    streams = {}
    for s in sources:
        st = _load(cfg, s, station, tag, groups, t0, t1, pre_sos, period)
        st = st.slice(UTCDateTime(w0), UTCDateTime(w1)) if st is not None else None
        covered = st is not None and len({tr.stats.channel[-1] for tr in st
                                          if tr.stats.npts >= 0.95 * win_len * FS}) >= 3
        if not covered:
            return False
        streams[s] = st
    c = cat[(cat["station"] == station) & (cat["group"] == tag)
            & (cat["period_start"] == w["period_start"]) & (cat["t"] >= w0) & (cat["t"] < w1)]

    comps = []
    for tr in streams["original"]:
        if tr.stats.channel[-1] not in comps:
            comps.append(tr.stats.channel[-1])
    comps = sorted(comps, key=lambda x: {"Z": 0, "N": 1, "1": 1}.get(x, 2))  # Z on top
    peak = {s: {cmp: max([float(np.abs(tr.data).max()) for tr in streams[s]
                          if tr.stats.channel[-1] == cmp and tr.stats.npts] or [0.0]) or 1.0
                for cmp in comps} for s in sources}
    # Catalog windows share the original's scale (shows what denoising removed); gain windows
    # scale each version by its own peak (shows what the pickers picked on).
    scale = {s: peak[s if gain else "original"] for s in sources}
    rel = {s: max(peak[s].values()) / max(peak["original"].values()) for s in sources}

    import matplotlib.transforms as mtransforms
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(len(sources), 1, figsize=(12, 2.7 * len(sources)), sharex=True,
                             squeeze=False)
    counts = {}
    for ax, s in zip(axes[:, 0], sources):
        top_edge = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
        for k, cmp in enumerate(comps):
            y0 = len(comps) - 1 - k
            for tr in streams[s]:
                if tr.stats.channel[-1] != cmp:
                    continue
                x = tr.stats.starttime.timestamp - w0 + np.arange(tr.stats.npts) / FS
                ax.plot(x, y0 + TRACE_GAIN * tr.data / scale[s][cmp], color=SOURCE_COLORS[s],
                        lw=0.6, zorder=3)
            ax.text(-0.005, y0, cmp, transform=ax.get_yaxis_transform(), ha="right",
                    va="center", color=INK)
        # Picks: full-height lines behind the traces; each picker's values on its own row near
        # the top (so labels of different pickers never overlap), catalog phases at the bottom.
        for _, p in c.iterrows():
            x = p["t"] - w0
            ax.axvline(x, color=INK, lw=1.8, ls=PHASE_LS[p["phase"]], zorder=2)
            ax.text(x + 0.03, 0.02, p["phase"], transform=top_edge, color=INK, fontsize=8,
                    fontweight="bold", va="bottom", zorder=5)
        picks = _picks(paths[s])
        picks = picks[(picks["t"] >= w0) & (picks["t"] < w1)]
        for _, p in picks.iterrows():
            color = PICKER_STYLE[p["picker"]][0]
            x = p["t"] - w0
            ax.axvline(x, color=color, lw=1.1, ls=PHASE_LS.get(p["phase"], "-."), alpha=0.85,
                       zorder=1)
            val = f"{p['value']:.1f}" if p["picker"] == "stalta" else f"{p['value']:.2f}"
            ax.text(x + 0.03, LABEL_ROWS[p["picker"]], val, transform=top_edge, color=color,
                    fontsize=7.5, va="top", zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.5, pad=0.4))
        counts[s] = len(picks)
        snr = [f"{len(picks)} picks" + (f" ({len(picks) - counts['original']:+d})"
                                        if s != "original" else "")]
        if s != "original":
            snr.append(f"peak {rel[s]:.2g}x original")
        for _, p in c.sort_values("t").iterrows():
            v = p[f"snr_{s}"]
            if not np.isfinite(v):  # --skip_snr
                continue
            if s == "original":
                snr.append(f"SNR {p['phase']} {v:.1f} dB")
            else:
                snr.append(f"SNR {p['phase']} {v:.1f} dB ({v - p['snr_original']:+.1f})")
        ax.set_title(f"{SOURCES[s]}: " + ", ".join(snr), color=SOURCE_COLORS[s], loc="left",
                     fontsize=10, pad=6)
        ax.set_ylim(-0.75, len(comps) - 0.25)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(True, axis="x", color=GRID, lw=0.6, zorder=0)
    # Colour key, in line with the first panel's title.
    axes[0, 0].legend([Line2D([], [], color=PICKER_STYLE[pk][0], lw=1.6) for pk in PICKERS]
                      + [Line2D([], [], color=INK, lw=1.8)],
                      [PICKERS[pk] for pk in PICKERS] + ["Catalog"], loc="lower right",
                      bbox_to_anchor=(1.0, 1.0), ncol=len(PICKERS) + 1, fontsize=7,
                      frameon=False, handlelength=1.6, columnspacing=1.0, borderaxespad=0.2)
    axes[-1, 0].set_xlim(0, win_len)
    axes[-1, 0].set_xlabel(f"Seconds after {UTCDateTime(w0).strftime('%Y-%m-%d %H:%M:%S.%f')[:-4]}",
                           color=INK)
    ev = c.drop_duplicates("event_id")
    evs = "; ".join(f"event {e['event_id']} M{e['ev_mag']:.1f}, {e['dist_deg'] * 111.19:.0f} km"
                    if pd.notna(e["ev_mag"]) and pd.notna(e["dist_deg"]) else f"event {e['event_id']}"
                    for _, e in ev.iterrows())
    if gain:
        head = (f"{w['gain']:+d} picks after denoising ("
                + ", ".join(f"{SOURCES[s]} {counts[s]}" for s in sources) + ")")
        head += f"; catalog: {evs}" if len(c) else "; no catalog picks in the window"
    else:
        head = evs
    fig.suptitle(f"{station} {tag}, {w['level']}-noise period: {head}", color=INK, x=0.01,
                 ha="left")
    scaling = ("Each version and component scaled by its own peak in the window" if gain else
               "Each component scaled by the original's peak in the window (shared by all "
               "three rows)")
    fig.text(0.01, -0.01, f"{scaling}. Lines: solid P, dashed S, dash-dot STA/LTA trigger; "
             "numbers: pick probability (STA/LTA: peak ratio). Changes vs the original in "
             "brackets.", color=MUTED, fontsize=8)
    fig.tight_layout(h_pad=0.4)
    _save(fig, path)
    return True


# ---------------------------------------------------------------------------
# compare-picks
# ---------------------------------------------------------------------------
def _per_station(df, fn, name, out_dir, all_by_phase=False):
    """Run fn(frame, title, path) per station group and for all stations. all_by_phase: the
    all-station figure is split into one per phase, fn(frame, title, path, phase=...)."""
    several = df.groupby("station")["group"].nunique()
    for (station, group), d in df.groupby(["station", "group"]):
        suffix = f"_{group}" if several[station] > 1 else ""
        fn(d, f"{station} {group}", out_dir / f"{name}_{station}{suffix}.png")
    title = f"All stations ({df['station'].nunique()})"
    if not all_by_phase:
        fn(df, title, out_dir / f"{name}_all.png")
        return
    (out_dir / f"{name}_all.png").unlink(missing_ok=True)  # replaced by the per-phase ones
    for ph in PHASES:
        fn(df, f"{title}, {ph} picks", out_dir / f"{name}_all_{ph}.png", phase=ph)


def compare_picks(cfg, n: int = 10, n_gain: int = 10, win_len: float = 10.0, tol: float = 0.5,
                  seed: int = 0, force: bool = False, skip_snr: bool = False,
                  use_cache: bool = False) -> int:
    from scipy.signal import butter

    if use_cache and (force or skip_snr):
        raise ValueError("--use_cache cannot be combined with --force or --skip_snr")
    if win_len <= 2:
        raise ValueError("--win_len must be more than 2 s")
    runs = _runs(cfg)
    cat = _period_tables(cfg, runs, force, skip_snr, use_cache)
    if skip_snr:
        log.info("--skip_snr: no SNR; catalog picks count as covered by every version picked "
                 "in their period")
    out = compare_dir(cfg)
    reports = Path(cfg.outdir) / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    bins = cfg.picks_bins * 2

    # 1. Recall
    m = _match(runs, cat, tol)
    if len(m):
        m.to_csv(out / "matches.csv", index=False)
        _per_station(m, lambda d, t, p: _recall_figure(
            d, f"{t}: recall of catalog picks (tolerance {tol:g} s)", p), "compare_recall",
            reports)
        summary = m.groupby(["level", "phase", "picker", "source"])["hit"].agg(["mean", "size"])
        log.info("Recall, all stations:\n%s", summary.unstack("source")["mean"].round(3)
                 .to_string())
    else:
        log.warning("No catalog picks covered by the picked waveforms; no recall figures")

    # 2. SNR change
    if not skip_snr:
        _per_station(cat, lambda d, t, p: _snr_figure(
            d, f"{t}: SNR change of catalog picks after denoising", p, bins), "compare_snr",
            reports)
    for s in ([] if skip_snr else METHODS):
        dv = (cat[f"snr_{s}"] - cat["snr_original"]).dropna()
        if len(dv):
            log.info("SNR change, %s: median %+.1f dB (%d catalog picks)", METHODS[s],
                     dv.median(), len(dv))

    # 3. Probability change
    pr = _prob_changes(runs, cat, tol)
    if len(pr):
        pr.to_csv(out / "prob_changes.csv", index=False)  # all, with the catalog flag
    pr = pr[pr["catalog"].astype(bool)] if len(pr) else pr
    if len(pr):  # figures: catalog picks only
        _per_station(pr, lambda d, t, p: _prob_figure(
            d, f"{t}: probability change of catalog-pick picks made on all three versions", p, bins),
            "compare_prob", reports)
    else:
        log.warning("No PhaseNet/EQTransformer picks of a catalog pick made on all three "
                    "versions (were both denoisers run, and both pickers?); no probability "
                    "figures")

    # 4. Pick timing: against the catalog, and against each picker's picks on the original
    if len(m):
        _per_station(m, lambda d, t, p, phase=None: _timing_figure(
            d, f"{t}: pick time error against the catalog", p, tol, phase), "compare_timing",
            reports, all_by_phase=True)
    sh = _time_shifts(runs, tol)
    if len(sh):
        sh.to_csv(out / "time_shifts.csv", index=False)
        _per_station(sh, lambda d, t, p, phase=None: _shift_figure(
            d, f"{t}: pick time shift after denoising (original picks as reference)", p, tol,
            phase), "compare_shift", reports, all_by_phase=True)
        for s in METHODS:
            x = sh.loc[sh["source"] == s, "shift"]
            if len(x):
                log.info("Time shift, %s vs original: median %+.0f ms, sd %.0f ms (%d picks)",
                         METHODS[s], 1000 * x.median(), 1000 * x.std(), len(x))
    else:
        log.warning("No picks on a denoised version matched to the original; no shift figures")

    # 5. Example windows: with catalog picks (-n), with more picks after denoising (--n_gain)
    prefilter = cfg.denoise_prefilter
    pre_sos = butter(4, prefilter, btype="bandpass", fs=FS, output="sos") if prefilter else None
    groups = {}

    def renderer(ex_dir, prefix, gain):
        ex_dir.mkdir(exist_ok=True)

        def render(w, level, number):
            station = w["station"]
            if station not in groups:
                groups[station] = _component_groups(cfg, *station.split("."))
            name = (f"{prefix}_{number:02d}_{level}_{station}_"
                    f"{UTCDateTime(w['w0']).strftime('%Y%m%dT%H%M%S')}.png")
            ok = _example_figure(cfg, w, cat, runs, groups[station], pre_sos, win_len,
                                 ex_dir / name, gain=gain)
            return name if ok else None
        return render

    if n > 0:
        cand = _candidates(cat, win_len, [s for s in SOURCES if s in set(runs["source"])])
        if not len(cand):
            log.warning("No catalog picks covered by all three versions; no example figures")
        else:
            ex_dir = reports / "compare_examples"
            rows, have = _draw_examples(_preference(cand, seed), n,
                                        renderer(ex_dir, "example", False), "Catalog-pick")
            rows.to_csv(out / "examples.csv", index=False)
            log.info("Wrote %d catalog-pick windows (%d low, %d high) to %s", len(rows),
                     have["low"], have["high"], ex_dir)
    if n_gain > 0:
        cand = _gain_candidates(runs, win_len)
        if not len(cand):
            log.warning("No %g-s window with 2 or more extra picks after denoising; no gain "
                        "figures", win_len)
        else:
            ex_dir = reports / "compare_gain_examples"
            rows, have = _draw_examples(_gain_preference(cand, seed), n_gain,
                                        renderer(ex_dir, "gain", True), "Pick-gain")
            rows.to_csv(out / "gain_examples.csv", index=False)
            log.info("Wrote %d pick-gain windows (%d low, %d high; gains %s) to %s", len(rows),
                     have["low"], have["high"],
                     ", ".join(str(g) for g in rows.get("gain", [])), ex_dir)
    log.info("Wrote the compare_{recall,snr,prob,timing,shift}_*.png figures to %s and tables "
             "to %s",
             reports, out)
    return 0
