"""denoise-periods and report-denoise: deep-learning denoising of the low/high-noise periods.

denoise-periods reads the low- and high-noise periods that notebooks/NoiseRMS.ipynb writes
(<outdir>/rms/noise_periods/*.csv), denoises each period's 3-component fetch-wf waveforms with

  WaveDenoiser  (Chai et al., 2026; https://github.com/ORNL/wave-denoiser): a time-domain
                U-Net on 57 s, 100 Hz, 3-component (E, N, Z) windows, PyTorch;
  DeepDenoiser  (Zhu, Mousavi & Beroza, 2019; https://github.com/AI4EPS/DeepDenoiser): a
                U-Net predicting a signal mask on the STFT of 30 s, 100 Hz single-channel
                segments, TensorFlow (tf.compat.v1 graph, restored from the repository's
                checkpoint, so it needs a clone: `deepdenoiser_dir`).

Both models were trained to keep earthquake signals and remove the noise around them, so on
records of ambient noise they mostly remove what is there; the change in noise level measures
how much of each period's noise each model takes out.

Before denoising, each stretch is band-passed to `denoise_prefilter` (default 1-45 Hz, the band
WaveDenoiser's training data, STEAD, were filtered to). This removes the digitizer offset, its
drift and the microseism, which otherwise set each window's normalisation and make the models
add energy at quiet times. Both models get the same input, and the "before" noise level is
measured on it.

Long records are cut into 50 %-overlapping model windows and the outputs are recombined with
Hann weights (which sum to one at 50 % overlap), so there are no seams at window edges. Each
contiguous stretch of data (gaps split it) is processed separately.

For every `denoise_window`-second slice of a period (default 30 min) the 3-component vector RMS of
the band-passed velocity is measured before and after denoising (the band is the one in the
CSV name, e.g. 4.0-14.0Hz). report-denoise plots the change, 20 log10(after / before) dB.
"""

import glob
import logging
import math
import os
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import Stream, UTCDateTime, read, read_inventory

from .stations import staxml_path
from .waveforms import file_ext

log = logging.getLogger(__name__)

METHODS = {"wavedenoiser": "WaveDenoiser", "deepdenoiser": "DeepDenoiser"}
FS = 100.0  # both models work on 100 Hz data
_WF_NAME = re.compile(r"^(?P<net>[^.]+)\.(?P<sta>[^.]+)\.(?P<loc>[^.]*)\.(?P<cha>[^.]+)"
                      r"__(?P<t0>\d{8}T\d{6})__(?P<t1>\d{8}T\d{6})\.")
_CSV_BAND = re.compile(r"_(?P<lo>\d+(?:\.\d+)?)-(?P<hi>\d+(?:\.\d+)?)Hz_")


def denoise_dir(cfg) -> Path:
    return Path(cfg.outdir) / "denoised"


def _stamp(t: UTCDateTime) -> str:
    return t.strftime("%Y%m%dT%H%M%S")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def _period_files(cfg, pattern):
    """{NET.STA: csv path}; one CSV per station."""
    pattern = pattern or str(Path(cfg.outdir) / "rms" / "noise_periods" / "*.csv")
    paths = sorted(Path(p) for p in glob.glob(str(Path(pattern).expanduser())))
    by_station = defaultdict(list)
    for p in paths:
        by_station[p.name.split("_")[0]].append(p)
    if not by_station:
        raise FileNotFoundError(f"no noise-period CSVs match {pattern} (run the low/high-noise "
                                "section of notebooks/NoiseRMS.ipynb with SAVE_CSV = True)")
    many = {s: ps for s, ps in by_station.items() if len(ps) > 1}
    if many:
        lines = "\n".join(f"  {s}: {', '.join(p.name for p in ps)}" for s, ps in many.items())
        raise ValueError("several noise-period CSVs for a station; choose one set with "
                         f"noise_periods in the config (a path or glob):\n{lines}")
    return {s: ps[0] for s, ps in sorted(by_station.items())}


def _band_from_name(path: Path):
    m = _CSV_BAND.search(path.name)
    if not m:
        raise ValueError(f"{path.name}: no frequency band (e.g. _4.0-14.0Hz_) in the file name")
    return float(m["lo"]), float(m["hi"])


def _read_periods(path: Path, max_periods):
    df = pd.read_csv(path)
    df = df[df["level"].isin(["low", "high"])].copy()
    df["start"] = df["start_utc"].map(UTCDateTime)
    df["end"] = df["end_utc"].map(UTCDateTime)
    noise_col = next((c for c in df.columns if "_noise" in c), None)
    if max_periods and noise_col:
        # the most extreme periods: the quietest low ones and the noisiest high ones
        low = df[df["level"] == "low"].nsmallest(max_periods, noise_col)
        high = df[df["level"] == "high"].nlargest(max_periods, noise_col)
        df = pd.concat([low, high])
    return df.sort_values("start").reset_index(drop=True)


def _component_groups(cfg, net, sta):
    """{(loc, band+instrument code): {component: [(t0, t1, path)]}} with 3 components."""
    wf_dir = Path(cfg.outdir) / "waveforms" / net / sta
    groups = defaultdict(lambda: defaultdict(list))
    for path in sorted(wf_dir.glob(f"*.{file_ext(cfg.format)}")):
        m = _WF_NAME.match(path.name)
        if not m:
            continue
        groups[(m["loc"], m["cha"][:2])][m["cha"][2]].append(
            (UTCDateTime(m["t0"]), UTCDateTime(m["t1"]), path))
    out = {}
    for key, comps in groups.items():
        order = _order(comps)
        if order:
            out[key] = {c: comps[c] for c in order}
    return out


def _order(comps):
    """Components in WaveDenoiser's E, N, Z order (2/1 stand in for E/N), or None."""
    for e, n in (("E", "N"), ("2", "1")):
        if {e, n, "Z"} <= set(comps):
            return [e, n, "Z"]
    return None


def _read_group(group, t0, t1):
    """3-component Stream (E, N, Z order) for [t0, t1); gaps kept as separate traces."""
    st = Stream()
    for comp, files in group.items():
        for a, b, path in files:
            if a < t1 and b > t0:
                st += read(str(path), starttime=t0, endtime=t1)
    for tr in st:
        if tr.stats.sampling_rate != FS:
            tr.resample(FS)
    st.merge(method=1)
    return st.split()


def _common_segments(st, comps, min_len):
    """[(start, npts, [3 arrays])] for stretches where all 3 components have data."""
    by_comp = {c: [tr for tr in st if tr.stats.channel[-1] == c] for c in comps}
    spans = None
    for c in comps:
        s = [(tr.stats.starttime, tr.stats.endtime) for tr in by_comp[c]]
        spans = s if spans is None else [
            (max(a0, b0), min(a1, b1)) for a0, a1 in spans for b0, b1 in s
            if max(a0, b0) < min(a1, b1)]
    segments = []
    for a, b in sorted(spans or []):
        if b - a < min_len:
            continue
        arrays, start = [], None
        for c in comps:
            tr = next(t for t in by_comp[c]
                      if t.stats.starttime <= a + 1e-3 and t.stats.endtime >= b - 1e-3)
            i0 = int(round((a - tr.stats.starttime) * FS))
            start = start or tr.stats.starttime + i0 / FS  # first component's sample times
            arrays.append(np.asarray(tr.data[i0:i0 + int(round((b - a) * FS)) + 1],
                                     dtype=np.float64))
        n = min(len(x) for x in arrays)
        segments.append((start, n, [x[:n] for x in arrays]))
    return segments


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def overlap_add(x, length, fn, batch=64):
    """Apply ``fn`` ((B, nch, length) -> same) over ``x`` (nch, n) in 50 %-overlapping
    windows, recombined with periodic-Hann weights (they sum to 1 at 50 % overlap)."""
    from scipy.signal.windows import hann

    hop = length // 2
    nch, n = x.shape
    nwin = math.ceil((hop + n + hop - length) / hop) + 1
    pad_r = (nwin - 1) * hop + length - hop - n
    xp = np.pad(x, ((0, 0), (hop, pad_r)), mode="reflect")
    w = hann(length, sym=False)
    out = np.zeros_like(xp)
    wsum = np.zeros(xp.shape[1])
    starts = np.arange(nwin) * hop
    for b in range(0, nwin, batch):
        idx = starts[b:b + batch]
        y = fn(np.stack([xp[:, s:s + length] for s in idx]))
        for s, yi in zip(idx, y):
            out[:, s:s + length] += yi * w
            wsum[s:s + length] += w
    return out[:, hop:hop + n] / wsum[hop:hop + n]


def torch_device(name: str = "auto") -> str:
    """'auto' -> cuda if available, else mps (Apple GPU), else cpu."""
    import torch

    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device: cuda, but no CUDA GPU is available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("device: mps, but the Apple GPU (MPS) is not available")
    return name


class WaveDenoiser:
    """ORNL WaveDenoiser on 57 s (5700-sample) 3-component windows."""

    length = 5700

    def __init__(self, device: str = "auto"):
        try:
            import torch
            from wavedenoiser.wavedenoiser import Denoiser
        except ImportError as exc:
            raise ImportError("WaveDenoiser is not installed: pip install torch==2.7.0 "
                              "wavedenoiser (or pip install -e '.[denoise]')") from exc
        self._torch = torch
        self.device = torch_device(device)
        self.net = Denoiser().model.to(self.device)  # the PNet, in eval mode

    def _fn(self, x, eps=1e-10):
        # Denoiser.predict on self.device: scale each window by its peak, denoise, scale back
        x = x.astype(np.float32)
        scale = np.abs(x).max(axis=(1, 2), keepdims=True) + eps
        with self._torch.inference_mode():
            y = self.net(self._torch.from_numpy(x / scale).to(self.device))
            return y.cpu().numpy() * scale

    def __call__(self, data):  # data: (3, n), E/N/Z
        return overlap_add(data, self.length, self._fn, batch=256)


def _normalize_batch(data, window=200):
    """DeepDenoiser's STFT normalisation (deepdenoiser/app.py): divide by the std in sliding
    windows along time, interpolated. data: (batch, nf, nt, 2)."""
    from scipy.interpolate import interp1d

    shift = window // 2
    nbt, nf, nt, nimg = data.shape
    data_pad = np.pad(data, ((0, 0), (0, 0), (shift, shift), (0, 0)), mode="reflect")
    t = np.arange(0, nt + shift - 1, shift, dtype="int")
    std = np.zeros([nbt, len(t)])
    mean = np.zeros([nbt, len(t)])
    for i in range(len(t)):
        std[:, i] = np.std(data_pad[:, :, i * shift:i * shift + window, :], axis=(1, 2, 3))
        mean[:, i] = np.mean(data_pad[:, :, i * shift:i * shift + window, :], axis=(1, 2, 3))
    std[:, -1], mean[:, -1] = std[:, -2], mean[:, -2]
    std[:, 0], mean[:, 0] = std[:, 1], mean[:, 1]
    t_interp = np.arange(nt, dtype="int")
    std_interp = interp1d(t, std, kind="slinear")(t_interp)
    std_interp[std_interp == 0] = 1.0
    mean_interp = interp1d(t, mean, kind="slinear")(t_interp)
    data = (data - mean_interp[:, None, :, None]) / std_interp[:, None, :, None]
    if len(t) > 3:
        data /= 2.0
    return data


class DeepDenoiser:
    """AI4EPS DeepDenoiser on 30 s (3000-sample) single-channel segments (STFT mask)."""

    length = 3000
    nperseg, nfft = 30, 60

    def __init__(self, repo):
        repo = Path(repo).expanduser()
        code, ckpt = repo / "deepdenoiser", repo / "model" / "190614-104802"
        if not (code / "model.py").is_file() or not ckpt.is_dir():
            raise FileNotFoundError(
                f"DeepDenoiser not found at {repo} (set deepdenoiser_dir, or: git clone "
                f"https://github.com/AI4EPS/DeepDenoiser.git {repo})")
        # tf.compat.v1.layers needs the legacy Keras 2 (tf_keras) on TensorFlow >= 2.16.
        os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise ImportError("DeepDenoiser needs TensorFlow: pip install tensorflow tf_keras "
                              "(or pip install -e '.[denoise]')") from exc
        tf.compat.v1.disable_eager_execution()
        tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
        sys.path.insert(0, str(code))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from model import UNet  # DeepDenoiser's deepdenoiser/model.py
                self.graph = tf.Graph()
                with self.graph.as_default():
                    self.model = UNet(mode="pred")
                    self.sess = tf.compat.v1.Session(graph=self.graph)
                    saver = tf.compat.v1.train.Saver(tf.compat.v1.global_variables())
                    saver.restore(self.sess, tf.train.latest_checkpoint(str(ckpt)))
        finally:
            sys.path.remove(str(code))

    def _fn(self, x):  # (B, nch, 3000)
        from scipy.signal import istft, stft

        b, nch, n = x.shape
        flat = x.reshape(b * nch, n)
        _, _, z = stft(flat, fs=FS, nperseg=self.nperseg, nfft=self.nfft, boundary="zeros")
        noisy = np.stack([z.real, z.imag], axis=-1)
        noisy[~np.isfinite(noisy)] = 0
        preds = self.sess.run(self.model.preds, feed_dict={
            self.model.X: _normalize_batch(noisy), self.model.drop_rate: 0,
            self.model.is_training: False})
        _, y = istft((noisy[..., 0] + 1j * noisy[..., 1]) * preds[..., 0], fs=FS,
                     nperseg=self.nperseg, nfft=self.nfft, boundary="zeros")
        return y[:, :n].reshape(b, nch, n)

    def __call__(self, data):  # data: (nch, n)
        return overlap_add(data, self.length, self._fn)


# ---------------------------------------------------------------------------
# denoise-periods
# ---------------------------------------------------------------------------
def _sensitivities(inv, net, sta, loc, chans, t):
    """Counts per (m/s) for each channel, or None if the StationXML lacks it."""
    out = []
    for cha in chans:
        try:
            resp = inv.get_response(f"{net}.{sta}.{loc}.{cha}", t)
            out.append(float(resp.instrument_sensitivity.value))
        except Exception:
            return None
    return out


def _band_rms(seg, band, windows, s0):
    """Vector RMS of the band-passed 3-component ``seg`` (3, n) in each (i0, i1) window."""
    from scipy.signal import butter, sosfiltfilt

    sos = butter(4, band, btype="bandpass", fs=FS, output="sos")
    f = sosfiltfilt(sos, seg - seg.mean(axis=1, keepdims=True), axis=1)
    return [float(np.sqrt(np.mean(f[:, i0:i1] ** 2, axis=1).sum())) for i0, i1 in windows]


def _write(out_dir, net, sta, loc, chans, pieces, t0, t1):
    """One miniSEED file per channel for the period; ``pieces`` = [(start, (3, n))]."""
    from obspy import Trace

    out_dir.mkdir(parents=True, exist_ok=True)
    for k, cha in enumerate(chans):
        st = Stream()
        for start, data in pieces:
            tr = Trace(data=data[k].astype(np.float32))
            tr.stats.update(dict(network=net, station=sta, location=loc, channel=cha,
                                 sampling_rate=FS, starttime=start))
            st += tr
        st.write(str(out_dir / f"{net}.{sta}.{loc}.{cha}__{_stamp(t0)}__{_stamp(t1)}.mseed"),
                 format="MSEED", encoding="FLOAT32")


def denoise_periods(cfg, force: bool = False) -> int:
    """Settings come from the config: noise_periods, max_periods, denoise_methods,
    denoise_window, denoise_prefilter, device, deepdenoiser_dir."""
    from scipy.signal import butter, sosfiltfilt

    periods, methods, max_periods = cfg.noise_periods, cfg.denoise_methods, cfg.max_periods
    window, prefilter, device = cfg.denoise_window, cfg.denoise_prefilter, cfg.device
    pre_sos = butter(4, prefilter, btype="bandpass", fs=FS, output="sos") if prefilter else None
    log.info("Input filter: %s", f"{prefilter[0]:g}-{prefilter[1]:g} Hz band-pass"
             if prefilter else "none (demeaned only)")
    csvs = _period_files(cfg, periods)
    staxml = staxml_path(cfg)
    inv = read_inventory(str(staxml)) if staxml.is_file() else None
    if inv is None:
        log.warning("No StationXML at %s: noise levels will be in counts, not velocity", staxml)

    models = {}
    for m in methods:
        if m == "wavedenoiser":
            models[m] = WaveDenoiser(device)
            log.info("Loaded WaveDenoiser (PyTorch, on %s)", models[m].device)
        else:
            models[m] = DeepDenoiser(cfg.deepdenoiser_dir)
            log.info("Loaded DeepDenoiser (TensorFlow, on cpu)")

    root = denoise_dir(cfg)
    failed = done = skipped = 0
    for station, csv in csvs.items():
        net, sta = station.split(".")
        band = _band_from_name(csv)
        table = _read_periods(csv, max_periods)
        groups = _component_groups(cfg, net, sta)
        if not groups:
            log.warning("%s: no 3-component fetch-wf waveforms in %s; skipped", station,
                        Path(cfg.outdir) / "waveforms" / net / sta)
            continue
        log.info("%s: %d periods (%d low, %d high) from %s; band %g-%g Hz; channels %s",
                 station, len(table), (table["level"] == "low").sum(),
                 (table["level"] == "high").sum(), csv.name, *band,
                 ", ".join(f"{loc + '.' if loc else ''}{bi}{''.join(g)}"
                           for (loc, bi), g in groups.items()))

        for p, row in table.iterrows():
            t0, t1 = row["start"], row["end"]
            for (loc, bi), group in groups.items():
                chans = [bi + c for c in group]
                tag = f"{loc}.{bi}" if loc else bi
                todo = [m for m in methods if force or not (
                    root / "metrics" / net / sta / f"{m}__{tag}__{_stamp(t0)}.csv").exists()]
                if not todo:
                    skipped += 1
                    continue
                label = f"{station} {tag} {row['level']} {t0.strftime('%Y-%m-%d %H:%M')}"
                try:
                    st = _read_group(group, t0, t1)
                    segs = _common_segments(st, list(group), WaveDenoiser.length / FS)
                except Exception as exc:
                    log.error("%s: could not read the waveforms: %s", label, exc)
                    failed += 1
                    continue
                if not segs:
                    log.warning("%s: no stretch with all 3 components; skipped", label)
                    continue
                sens = _sensitivities(inv, net, sta, loc, chans, t0) if inv else None
                scale = np.array(sens)[:, None] if sens else 1.0  # counts -> m/s
                unit = "nm/s" if sens else "counts"
                factor = 1e9 if sens else 1.0
                # metric windows on a grid from the period start, inside one segment
                wins = []
                n_grid = int((t1 - t0) // window)
                for k in range(n_grid):
                    w0, w1 = t0 + k * window, t0 + (k + 1) * window
                    for si, (s0, n, _) in enumerate(segs):
                        i0, i1 = int(round((w0 - s0) * FS)), int(round((w1 - s0) * FS))
                        if i0 >= 0 and i1 <= n:
                            wins.append((si, w0, w1, i0, i1))
                            break
                for m in todo:
                    log.info("%s: %s on %d segment(s), %.1f h", label, METHODS[m], len(segs),
                             sum(n for _, n, _ in segs) / FS / 3600)
                    pieces, rows = [], []
                    try:
                        for si, (s0, n, arrays) in enumerate(segs):
                            data = np.vstack(arrays)
                            data -= data.mean(axis=1, keepdims=True)
                            if pre_sos is not None:
                                data = sosfiltfilt(pre_sos, data, axis=1)
                            den = models[m](data)
                            pieces.append((s0, den))
                            mine = [w for w in wins if w[0] == si]
                            if not mine:
                                continue
                            idx = [(w[3], w[4]) for w in mine]
                            before = _band_rms(data / scale, band, idx, s0)
                            after = _band_rms(den / scale, band, idx, s0)
                            for (_, w0, w1, _, _), b, a in zip(mine, before, after):
                                rows.append(dict(
                                    station=station, group=tag, level=row["level"],
                                    period_start=str(t0), period_end=str(t1),
                                    window_start=str(w0), window_end=str(w1), method=m,
                                    band=f"{band[0]:g}-{band[1]:g}", unit=unit,
                                    rms_before=b * factor, rms_after=a * factor,
                                    change_db=20 * np.log10(a / b) if a > 0 and b > 0 else np.nan))
                        _write(root / m / net / sta, net, sta, loc, chans, pieces, t0, t1)
                        out = root / "metrics" / net / sta / f"{m}__{tag}__{_stamp(t0)}.csv"
                        out.parent.mkdir(parents=True, exist_ok=True)
                        pd.DataFrame(rows).to_csv(out, index=False)
                        if rows:
                            med = np.nanmedian([r["change_db"] for r in rows])
                            log.info("%s: %s median change %.1f dB over %d windows", label,
                                     METHODS[m], med, len(rows))
                        done += 1
                    except Exception as exc:
                        log.error("%s: %s failed: %s", label, METHODS[m], exc,
                                  exc_info=log.isEnabledFor(logging.DEBUG))
                        failed += 1

    log.info("Done: %d period-denoiser runs written, %d periods already done, %d failed "
             "(%s)", done, skipped, failed, root)
    return 1 if failed else 0


# ---------------------------------------------------------------------------
# report-denoise
# ---------------------------------------------------------------------------
LEVEL_COLORS = {"low": "#2a78d6", "high": "#eb6834"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


XLABEL = "Change in noise level after denoising (dB, 20 log10 after/before)"
# X range of the histograms: covers every station's (per-denoiser figures) or every denoiser's
# (per-station figures) AXIS_PERCENTILES range, so only each one's own extremes are cut; windows
# outside are not drawn. The axis always reaches 0 dB.
AXIS_PERCENTILES = (0.5, 99.5)


def _axis_edges(groups, bins):
    """(bin edges, n outside) for an axis covering every group's AXIS_PERCENTILES range of
    change_db (each group's own extremes are cut, no group's bulk is), ending at 0 dB at
    least. ``groups``: frames, e.g. one per station or one per denoiser."""
    groups = [g["change_db"].to_numpy() for g in groups if len(g)]
    pct = [np.percentile(x, AXIS_PERCENTILES) for x in groups]
    lo, hi = min(p[0] for p in pct), max(p[1] for p in pct)
    hi = max(hi, 0.0)  # always show the no-change line at 0 dB
    if hi <= lo:
        lo, hi = lo - 0.5, hi + 0.5
    allx = np.concatenate(groups)
    return np.linspace(lo, hi, bins + 1), int(((allx < lo) | (allx > hi)).sum())


def _axis_note(fig, outside, total, over) -> None:
    fig.text(0.01, -0.01, f"Axis: covers each {over}'s {AXIS_PERCENTILES[0]:g}th to "
             f"{AXIS_PERCENTILES[1]:g}th percentile; {outside} of {total} windows outside it are "
             "not drawn (medians and counts include them).", color=MUTED, fontsize=8)


def _denoise_panel(ax, dm, edges, title) -> None:
    """Low- and high-noise histograms of change_db in ``dm`` (one method), with medians."""
    for level in ("low", "high"):
        x = dm.loc[dm["level"] == level, "change_db"]
        if not len(x):
            continue
        n_periods = dm.loc[dm["level"] == level, "period_start"].nunique()
        med = float(np.median(x))
        ax.hist(x, bins=edges, color=LEVEL_COLORS[level], alpha=0.55,
                edgecolor="white", linewidth=0.4,
                label=f"{level}-noise: {n_periods} period{'s' * (n_periods != 1)}, "
                      f"{len(x)} windows, "
                      f"median {med:.1f} dB")
        ax.axvline(med, color=LEVEL_COLORS[level], ls="--", lw=1.4)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_title(title if len(dm) else f"{title} (no results)", color=INK, loc="left")
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if len(dm):
        ax.legend(frameon=False, fontsize=8, loc="upper left")


def _method_figures(df, out_dir, bins) -> None:
    """One figure per denoiser, a pane per station (group), x range and bins from that
    denoiser's results alone: wide enough for each station's AXIS_PERCENTILES range, so
    extreme outliers do not stretch the axis (they are left out of the bars, not of the medians
    or counts)."""
    from .plotting import plt

    keys = list(df.groupby(["station", "group"]).groups)
    multi = {st for st, _ in keys if sum(k[0] == st for k in keys) > 1}
    ncols = 1 if len(keys) == 1 else 2 if len(keys) <= 4 else 3
    nrows = -(-len(keys) // ncols)
    band, unit = df["band"].iloc[0], df["unit"].iloc[0]
    for m, name in METHODS.items():
        dm = df[df["method"] == m]
        if not len(dm):
            continue
        edges, outside = _axis_edges([d for _, d in dm.groupby(["station", "group"])], bins)
        fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 4.2 * nrows),
                                 sharex=True, squeeze=False)
        for ax, (station, group) in zip(axes.ravel(), keys):
            d = dm[(dm["station"] == station) & (dm["group"] == group)]
            _denoise_panel(ax, d, edges, f"{station} {group}" if station in multi else station)
            ax.set_ylabel(f"Number of {_window_label(dm)} windows", color=INK)
        for ax in axes.ravel()[len(keys):]:
            ax.set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel(XLABEL, color=INK)
            ax.xaxis.set_tick_params(labelbottom=True)
        if nrows > 1:  # a hidden pane leaves the column above it without x labels
            for ax in axes[-2, len(keys) % ncols:] if len(keys) % ncols else []:
                ax.set_xlabel(XLABEL, color=INK)
                ax.xaxis.set_tick_params(labelbottom=True)
        ax0 = axes[0, 0]
        ax0.set_xlim(edges[0], edges[-1])
        fig.suptitle(f"{name}: change in the 3-component {band} Hz RMS "
                     f"({'velocity' if unit == 'nm/s' else unit}) after denoising, per station, "
                     "low- vs high-noise periods", color=INK, x=0.01, ha="left")
        _axis_note(fig, outside, len(dm), "station")
        fig.tight_layout()
        path = out_dir / f"denoise_{m}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="w")
        plt.close(fig)
        log.info("Wrote %s (%d stations, axis %.1f to %.1f dB, %d of %d windows outside)",
                 path, len(keys), edges[0], edges[-1], outside, len(dm))


def report_denoise(cfg) -> int:
    from .plotting import plt

    bins = cfg.denoise_bins
    metrics = sorted((denoise_dir(cfg) / "metrics").glob("*/*/*.csv"))
    if not metrics:
        log.warning("No denoising results in %s (run denoise-periods first)",
                    denoise_dir(cfg) / "metrics")
        return 0
    df = pd.concat([pd.read_csv(p) for p in metrics if p.stat().st_size > 1], ignore_index=True)
    df = df[np.isfinite(df["change_db"])]
    out_dir = Path(cfg.outdir) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    for (station, group), d in df.groupby(["station", "group"]):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True, sharey=True)
        # shared by both panes: covers each denoiser's percentile range at this station
        edges, outside = _axis_edges([d[d["method"] == m] for m in METHODS], bins)
        for ax, (m, name) in zip(axes, METHODS.items()):
            _denoise_panel(ax, d[d["method"] == m], edges, name)
            ax.set_xlabel(XLABEL, color=INK)
        axes[0].set_ylabel(f"Number of {_window_label(d)} windows", color=INK)
        band, unit = d["band"].iloc[0], d["unit"].iloc[0]
        fig.suptitle(f"{station} {group}: change in the 3-component {band} Hz RMS "
                     f"({'velocity' if unit == 'nm/s' else unit}) after denoising, "
                     "low- vs high-noise periods", color=INK, x=0.01, ha="left")
        axes[0].set_xlim(edges[0], edges[-1])
        _axis_note(fig, outside, len(d), "denoiser")
        fig.tight_layout()
        several = df.loc[df["station"] == station, "group"].nunique() > 1
        path = out_dir / f"denoise_{station}{'_' + group if several else ''}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="w")
        plt.close(fig)
        summary = ", ".join(
            f"{METHODS[m]} {lvl} {np.median(d[(d.method == m) & (d.level == lvl)].change_db):.1f} dB"
            for m in METHODS for lvl in ("low", "high")
            if len(d[(d.method == m) & (d.level == lvl)]))
        log.info("Wrote %s (median change: %s)", path, summary)
    _method_figures(df, out_dir, bins)
    return 0


def _window_label(d) -> str:
    """'30-min' etc. from the window columns."""
    sec = (pd.to_datetime(d["window_end"].iloc[0]) - pd.to_datetime(d["window_start"].iloc[0])
           ).total_seconds()
    return f"{sec / 3600:g}-h" if sec >= 3600 else f"{sec / 60:g}-min"
