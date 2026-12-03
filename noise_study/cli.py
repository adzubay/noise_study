"""Command-line entry points: ``noise-study`` plus one command per task."""

import argparse
import importlib
import logging
import shutil
import sys
import textwrap

from .config import ConfigError, load_config
from .utils import setup_logging

log = logging.getLogger(__name__)


def _run(prog: str, description: str, target: str, argv=None, epilog: str = None,
         options=()) -> int:
    parser = argparse.ArgumentParser(prog=prog, description=description, epilog=epilog,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="path to a YAML config file")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    for flags, kwargs in options:
        parser.add_argument(*flags, **kwargs)
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    # Command-specific options are passed to the command function as keyword arguments.
    extra = {k: v for k, v in vars(args).items() if k not in ("config", "verbose")}

    try:
        cfg = load_config(args.config)
        # Import lazily so --help and config errors stay fast.
        module_name, func_name = target.split(":")
        module = importlib.import_module(f".{module_name}", __package__)
        return getattr(module, func_name)(cfg, **extra)
    except ConfigError as exc:
        print(f"{prog}: config error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(f"\n{prog}: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        log.error("%s", exc, exc_info=args.verbose)
        return 1


# name -> (one-line description, "module:function"). Order is the order shown by ``noise-study -h``.
COMMANDS = {
    "fetch-sta": ("Download station metadata described by a YAML config.",
                  "stations:fetch_stations"),
    "fetch-wf": ("Download waveform data described by a YAML config.",
                 "waveforms:fetch_waveforms"),
    "fetch-picks": ("Fetch the catalog in request_len-day pieces and write the P/S picks (with "
                    "arrival and event information) at each StationXML station to one CSV per "
                    "station.",
                    "picks:fetch_picks"),
    "report-cat-picks": ("Plot the fetch-picks picks per day at each station (log scale) over "
                         "the timeframe.",
                         "picks:report_cat_picks"),
    "find-extent": ("Fetch the catalog for the search box in request_len-day pieces and "
                    "recommend the smallest box that holds every event with picks at the "
                    "StationXML stations.",
                    "extent:find_extent"),
    "find-pickers": ("Fetch the catalog for the search box in request_len-day pieces, record "
                     "every pick (station, time, phase) and plot which stations pick most.",
                     "pickers:find_pickers"),
    "report-sta": ("Map the downloaded stations and list their codes.",
                   "reports:report_stations"),
    "generate-psds": ("Compute 30-minute PSDs (obspy PPSD with the SeismoRMS settings) from the "
                      "fetch-wf files over the timeframe, one .npz per channel and day.",
                      "psds:generate_psds"),
    "report-psd": ("Plot the PSDs available for the timeframe to one PDF per station.",
                   "psds:report_psds"),
    "plot-psd": ("Plot each generate-psds .npz file (given directly or listed in a text file) "
                 "to a .png of the same name; no config needed.",
                 "psds:plot_psds"),
    "denoise-periods": ("Denoise the 3-component waveforms of the low/high-noise periods "
                        "(notebook CSVs) with WaveDenoiser and DeepDenoiser, and measure the "
                        "change in noise level.",
                        "denoise:denoise_periods"),
    "report-denoise": ("Plot, per station, histograms of the change in noise level after "
                       "denoising for the low- and high-noise periods (one pane per denoiser).",
                       "denoise:report_denoise"),
    "pick-periods": ("Pick phases with PhaseNet, EQTransformer (SeisBench) and STA/LTA on the "
                     "original and denoised low/high-noise periods.",
                     "period_picks:pick_periods"),
    "report-picks": ("Plot, per station, histograms of picks per period for each picker, "
                     "original vs denoised, low- vs high-noise periods.",
                     "period_picks:report_picks"),
    "compare-picks": ("Compare the pick-periods picks with the fetch-picks catalog: recall, SNR "
                      "change and pick probability change after denoising, and example "
                      "windows.",
                      "compare_picks:compare_picks"),
}

FETCH_PICKS_EPILOG = """\
stations  NET.STA codes in the StationXML (`staxml`, default <outdir>/stations.xml).
requests  Events in the lat/lon box (and minmag/maxmag, if set) between starttime and
          endtime, with picks and arrivals (includearrivals; SCEDC supports it, the
          USGS event service does not). Sent in `request_len`-day pieces (default
          30); a piece that times out is split in half and retried. Each piece is
          dropped once its events are read.
rows      One per P or S pick (phase hint, else arrival phase; Pg/Pn -> P, Sg -> S)
          at a StationXML station. Events without such a pick are not kept.
          Arrival values come from the preferred origin (else the first); they are
          empty if that origin has no arrival for the pick.
columns   pick_id (last part of the QuakeML pick id), network, station, location,
          channel, pick_time, phase, evaluation_mode, time_uncertainty (s), azimuth,
          dist_deg, time_residual (s), time_weight, event_id, ev_time, ev_lat,
          ev_lon, ev_dep_km, ev_mag, ev_mag_type, ev_rms (origin standard error, s),
          ev_nsta (stations used in the origin).
output    <outdir>/picks/<NET>.<STA>.csv, sorted by pick time, overwritten. Stations
          without picks get no file.
          <outdir>/catalog/catalog.csv: every event fetched (with or without station
          picks): the ev_* columns above, n_station_picks (P/S picks at StationXML
          stations) and picked_at (those stations, ;-separated).
          <outdir>/reports/catalog_map.png: the events, red if picked at a StationXML
          station, black otherwise, with the stations and the search box.

required config keys: starttime, endtime
"""

FIND_EXTENT_EPILOG = """\
search    The full lat/lon box (minlat, maxlat, minlon, maxlon) and minmag/maxmag, if
          set, between starttime and endtime, requested with picks (includearrivals)
          in `request_len`-day pieces, one at a time, as in fetch-picks. Only each
          event's location and pick counts are kept.
stations  NET.STA codes in the StationXML (`staxml`, default <outdir>/stations.xml).
          An event counts if it has a pick of any phase at one of them.
box       The tightest lat/lon box around those events, widened by `extent_pad` km
          (default 5) on every side and rounded outward to 0.01 deg. With
          `extent_keep` < 1 (default 1), outlying events are dropped first, at most a
          fraction 1 - extent_keep of them: one at a time, the north-, south-, east-
          or westernmost event whose removal shrinks the box most.
check     If events with station picks lie within extent_pad of a side of the search
          box, there may be more beyond it: the side is named in a warning, and the
          search box should be widened there and the command re-run.
output    <outdir>/extent/
            extent.yml         the recommended minlat/maxlat/minlon/maxlon
            extent_events.csv  every event: id, time, location, depth, magnitude,
                               n_stations / n_picks at the StationXML stations
            extent_map.png     events (with/without station picks), stations, and
                               the search and recommended boxes
          The log compares the two boxes: area and share of events with station picks.

required config keys: starttime, endtime, minlat, maxlat, minlon, maxlon
"""

FIND_PICKERS_EPILOG = """\
search    Events in the lat/lon box (and minmag/maxmag, if set) between starttime and
          endtime, with picks (includearrivals), in `request_len`-day pieces, one at
          a time, as in find-extent. For each piece only NET.STA, pick time and phase
          (P/S for P- and S-type hints, else the hint) of every pick are kept.
stations  Every station with a pick, plus the StationXML stations (`staxml`, default
          <outdir>/stations.xml) even without picks. picks/day = picks / days from
          starttime to endtime. Stations of networks given with --exclude are left
          out entirely. Plotted (bar, line and map): the --nbest (default 6)
          stations with the most picks and all StationXML stations. Their locations
          come from the StationXML, then the data centre's station service, then
          EarthScope.
output    <outdir>/pickers/
            picks.csv          station, pick_time, phase of every pick
            station_picks.csv  per station: n_picks, n_P, n_S, picks_per_day,
                               in_staxml, latitude, longitude (plotted
                               stations only)
            daily_picks.csv    picks per day for the plotted stations
          <outdir>/reports/
            pickers_bar.png    picks/day, top --nbest then the StationXML stations
            pickers_daily.png  picks/day through time, one line per plotted station
                               (weekly means if the timeframe is over 180 days)
            pickers_map.png    the plotted stations, coloured by picks/day (log
                               scale; hollow if none), StationXML stations outlined

required config keys: starttime, endtime
"""

DENOISE_PERIODS_EPILOG = """\
config    noise_periods      CSV path or glob (default
                             <outdir>/rms/noise_periods/*.csv)
          max_periods        per station, only the N quietest low and N noisiest
                             high periods (default: all)
          denoise_methods    [wavedenoiser, deepdenoiser]
          denoise_prefilter  [1, 45] Hz band-pass of the input, or none
          denoise_window     1800 s per noise-level slice
          device             auto | cpu | mps | cuda (WaveDenoiser)
          deepdenoiser_dir   external/DeepDenoiser (clone of AI4EPS/DeepDenoiser)
periods   The low/high-noise periods from notebooks/NoiseRMS.ipynb:
          <outdir>/rms/noise_periods/NET.STA_<qty>_<band>Hz_<len>_p<lo>-p<hi>.csv (one per
          station). The band in the name is the band the noise level is measured in.
input     The fetch-wf files <outdir>/waveforms/NET/STA/ of each 3-component group
          (same location and band/instrument code, components E/N/Z or 1/2/Z). Each
          stretch where all three have data is denoised on its own; data not at
          100 Hz are resampled to 100 Hz. Each stretch is demeaned and band-passed to
          denoise_prefilter (default 1-45 Hz, as WaveDenoiser's STEAD training data).
methods   wavedenoiser  ORNL WaveDenoiser (PyTorch): 57 s 3-component windows, on
                        the GPU (CUDA or Apple MPS) when available (device).
          deepdenoiser  AI4EPS DeepDenoiser (TensorFlow, CPU): 30 s single-channel STFT
                        masks; needs a clone at `deepdenoiser_dir` (default
                        external/DeepDenoiser).
          Windows overlap by 50 % and are recombined with Hann weights.
metric    For each denoise_window-second slice of a period (on a grid from its start, only
          slices without gaps), the 3-component vector RMS of the band-passed
          velocity (counts / StationXML sensitivity) of the model input and output.
output    <outdir>/denoised/<method>/NET/STA/NET.STA.LOC.CHA__start__end.mseed
            the denoised waveforms (counts, FLOAT32), one file per channel and period
          <outdir>/denoised/metrics/NET/STA/<method>__<group>__<start>.csv
            per slice: level, period and slice times, rms_before, rms_after (nm/s),
            change_db = 20 log10(after/before)
          Periods already done are skipped (--force redoes them).

install   pip install -e '.[denoise]'   (torch 2.7, wavedenoiser, tensorflow, tf_keras)
          git clone https://github.com/AI4EPS/DeepDenoiser.git external/DeepDenoiser
"""

REPORT_DENOISE_EPILOG = """\
config    denoise_bins  histogram bins (default 40)
input     The denoise-periods results <outdir>/denoised/metrics/NET/STA/*.csv.
output    <outdir>/reports/denoise_NET.STA.png, one figure per station (and per
          3-component group if a station has several): left pane WaveDenoiser, right
          pane DeepDenoiser, each overlaying histograms of the change in noise level
          (dB) of the low- and the high-noise periods' slices, with their medians;
          shared x range wide enough for each denoiser's 0.5th to 99.5th percentile
          (and 0 dB), the few windows outside not drawn.
          <outdir>/reports/denoise_wavedenoiser.png, denoise_deepdenoiser.png: the
          same histograms, one figure per denoiser with a pane per station (group),
          bins and x range from that denoiser's results alone (wide enough for each
          station's 0.5th to 99.5th percentile and 0 dB; the few windows outside are
          not drawn).
"""

PICK_PERIODS_EPILOG = """\
config    noise_periods, max_periods, denoise_prefilter, device  shared with
                             denoise-periods (so both use the same periods and input)
          pick_sources       [original, wavedenoiser, deepdenoiser]
          pickers            [phasenet, eqt, stalta]
          pick_weights       scedc (SeisBench pretrained weights)
          pick_threshold     0.3 (P/S and EQTransformer detection probability)
          stalta_band        [2, 20] Hz
          stalta_windows     [1, 30] s (STA, LTA)
          stalta_trigger     [4, 1.5] (on, off)
sources   original      the fetch-wf waveforms, prepared as the denoisers' input:
                        the stretches with all 3 components, demeaned, band-passed
                        to denoise_prefilter (default 1-45 Hz)
          wavedenoiser  denoise-periods output <outdir>/denoised/wavedenoiser/
          deepdenoiser  denoise-periods output <outdir>/denoised/deepdenoiser/
pickers   phasenet  PhaseNet (SeisBench), pretrained pick_weights
          eqt       EQTransformer (SeisBench), pretrained pick_weights
          stalta    recursive STA/LTA on the vertical (stalta_* keys)
          PhaseNet and EQTransformer pick at probability pick_threshold (P and S,
          and EQTransformer's detection), on the GPU when available (device).
          Weights are downloaded by SeisBench on first use
          (~/.seisbench).
output    <outdir>/period_picks/NET/STA/<source>__<group>__<start>.picks.csv
            every pick: picker, phase (P, S, or trigger), time, value (probability
            or STA/LTA peak)
          <outdir>/period_picks/NET/STA/<source>__<group>__<start>.counts.csv
            per picker: n_picks, n_P, n_S, hours of data
          Period-source pairs already done are skipped (--force redoes them).
"""

REPORT_PICKS_EPILOG = """\
config    picks_bins  histogram bins (default 15)
input     The pick-periods counts <outdir>/period_picks/NET/STA/*.counts.csv, and the
          fetch-picks catalog <outdir>/picks/NET.STA.csv for the catalog histograms.
output    <outdir>/reports/picks_NET.STA.png, one figure per station (and per
          3-component group if a station has several): a row per picker, a column
          per period type (low, high); each panel overlays the histograms of picks
          per period of the original and denoised data, with their medians.
          <outdir>/reports/picks_all.png: the same for every station's periods pooled
          (when there are several stations), drawn as a fitted line (Gaussian KDE)
          per version instead of bars, and picks_all_medians.png: only the
          medians of picks_all.png, low- (left) and high-noise (right) periods, a line
          per version and a tick per picker.
          <outdir>/reports/picks_catalog[_P|_S]_NET.STA.png (and _all for all
          stations): shaded histograms of the fetch-picks catalog picks per period
          (P + S; _P: P only; _S: S only), low- vs high-noise periods, with their
          medians (needs fetch-picks).
"""

REPORT_CAT_PICKS_EPILOG = """\
input     The fetch-picks CSVs <outdir>/picks/NET.STA.csv; only picks between
          starttime and endtime are counted.
output    <outdir>/reports/, each on a log and (_linear) on a linear y-axis:
            cat_picks[_linear]_NET.STA.png  picks per UTC day through the timeframe
                                   (P, S and total), one per station
            cat_picks[_linear].png          total picks per day, one line per station
          On the log scale days without picks are left blank; on the linear scale
          they are 0. Timeframes over 180 days plot weekly means of picks/day.
            catalog_map.png                 redrawn from <outdir>/catalog/catalog.csv
                                   (saved by fetch-picks) and the StationXML: events
                                   red if picked at a station, black otherwise

required config keys: starttime, endtime
"""

COMPARE_PICKS_EPILOG = """\
input     catalog    fetch-picks <outdir>/picks/NET.STA.csv (P/S; one per event and
                     phase at a station)
          picks      pick-periods <outdir>/period_picks/NET/STA/*.{counts,picks}.csv
          waveforms  the three versions pick-periods picked: original (fetch-wf data
                     prepared as the denoisers' input) and the denoise-periods outputs
          A catalog pick counts for a version only where its waveforms cover the SNR
          windows, so picks in data gaps are neither hits nor misses. With --skip_snr
          no SNR is computed: a pick counts for every version picked in its period,
          there are no compare_snr figures and the examples show no SNR.
snr       20 log10(RMS 0 to 2 s after / RMS 5.5 to 0.5 s before the catalog pick):
          vertical for P, both horizontals for S. Computed on the whole period, as
          the pickers saw it, and cached per period. A cache is recomputed when the
          catalog or that period's picks are newer; --use_cache keeps it anyway,
          --force always recomputes.
recall    A catalog pick is found if the picker made a pick of the same phase within
          --tol s (STA/LTA triggers have no phase: any trigger counts).
output    <outdir>/compare_picks/
            NET/STA/<group>__<start>.snr.csv  catalog picks in the period, SNR per version
            matches.csv       catalog pick x version x picker: hit, residual, value
            prob_changes.csv  PhaseNet/EQT picks made on all three versions: probabilities,
                              and whether a catalog pick is within --tol (catalog)
            time_shifts.csv   picks on a denoised version matched to the original: shift
            examples.csv      the example windows drawn
          <outdir>/reports/   (_NET.STA per station group, _all for all stations)
            compare_recall_*.png  recall per picker and version; P/S rows, low/high columns
            compare_snr_*.png     SNR change (denoised - original) of the catalog picks
            compare_prob_*.png    probability change of picks made on all three versions,
                                  only those within --tol of a catalog pick (same phase)
            compare_timing_*.png  pick time - catalog time of the catalog picks found,
                                  a row per picker and phase, a column per version,
                                  low- vs high-noise periods overlaid; for all
                                  stations one figure per phase (_all_P, _all_S)
            compare_shift_*.png   pick time on each denoised version - the same
                                  picker's matched pick on the original (the
                                  reference; same phase, within --tol), a column per
                                  denoiser, low- vs high-noise periods overlaid; for
                                  all stations _all_P and _all_S (each with the
                                  phaseless STA/LTA triggers)
            compare_examples/example_NN_<level>_NET.STA_<time>.png  -n windows of
                     --win_len s with catalog picks (P and S if possible, else several
                     picks), half from low- and half from high-noise periods: the three
                     versions with catalog picks, picker picks and probabilities, and
                     each version's SNR (change)
            compare_gain_examples/gain_NN_<level>_NET.STA_<time>.png  --n_gain windows
                     of --win_len s (on a grid of win_len/2 steps, not overlapping) where
                     a denoised version has the most extra picks (all pickers together)
                     over the original, half from low- and half from high-noise periods;
                     largest gain first, at least 2. Same layout, but each version is
                     scaled by its own peak (relative peak in the panel title) and the
                     titles lead with the pick counts. Listed in
                     compare_picks/gain_examples.csv.
"""

GENERATE_PSDS_EPILOG = """\
input     The fetch-wf files <outdir>/waveforms/NET/STA/NET.STA.LOC.CHA__start__end.<ext>
          that match net/sta/loc/chan and overlap starttime-endtime (any `chunk`), and
          the StationXML (`staxml`, default <outdir>/stations.xml), which must hold
          the instrument responses (fetch-sta with level: response).
psds      obspy PPSD with the SeismoRMS settings: 1800 s windows, 50 % overlap (a
          window starts every 15 min), period_limits 0.008-50 s, period_step_octaves
          0.0125, period_smoothing_width_octaves 0.025, db_bins -200..20 dB by 0.25.
          Acceleration PSDs in dB rel. 1 (m/s^2)^2/Hz. Each UTC day holds the windows
          that start in it (reading into the next day so they tile without gaps);
          no window extends past endtime. Windows with gaps are skipped by PPSD.
output    <outdir>/psd/NET/STA/NET.STA.LOC.CHA__YYYYMMDD.npz (PPSD.save_npz; load with
          PPSD.load_npz / add_npz). Days already present are skipped unless --force;
          days without usable data get no file.

required config keys: starttime, endtime
"""

REPORT_PSD_EPILOG = """\
input     The generate-psds files in <outdir>/psd/ that match net/sta/loc/chan. Only the
          windows that start between starttime and endtime are used, so the timeframe
          can be narrower than the one the PSDs were generated for.
output    <outdir>/reports/psd_NET.STA_<start>_<end>.pdf, one per station:
            page 1      median PSD per channel with the 10-90 % range, NLNM/NHNM, and
                        a timeline of the windows available per channel
            per channel probabilistic PSD (% of windows per period and 1 dB, with the
                        10/50/90th percentiles) and PSD through time (averaged into at
                        most 2000 columns)
plots     Empty long-period bins (the SeismoRMS bins are finer than the FFT there)
          are interpolated, and periods under 2.5 samples (anti-alias roll-off) are
          left out; the .npz files are not changed.

required config keys: starttime, endtime
"""

# Command-specific command-line options: name -> [(flags, argparse kwargs), ...].
OPTIONS = {
    "fetch-wf": [(("--z_only", "--z-only"), dict(action="store_true", dest="z_only",
                                                 help="request only the vertical channels "
                                                      "(orientation Z, or 1/2/3 with dip +-90) "
                                                      "of those the config selects")),
                 (("-j", "--jobs"), dict(type=int, default=8, metavar="N",
                                         help="files downloaded in parallel from the SCEDC/"
                                              "NCEDC S3 archive (default 8; ignored for FDSN)"))],
    "find-pickers": [(("--nbest",), dict(type=int, default=6, metavar="N",
                                          help="number of stations with the most picks to plot "
                                               "with the StationXML stations (default 6)")),
                     (("--exclude",), dict(action="append", metavar="NET",
                                           help="leave out every station of network NET (its "
                                                "picks, counts and StationXML stations); "
                                                "repeat or comma-separate for several, e.g. "
                                                "--exclude PB,AZ"))],
    "denoise-periods": [(("--force",), dict(action="store_true",
                                            help="redo periods already denoised"))],
    "pick-periods": [(("--force",), dict(action="store_true",
                                         help="redo period-source pairs already picked"))],
    "plot-psd": [(("--obspy",), dict(action="store_true",
                                     help="use ObsPy's own PPSD.plot (probabilistic PSD with "
                                          "coverage) instead of the simple plot"))],
    "compare-picks": [(("-n",), dict(type=int, default=10, metavar="N",
                                     help="catalog-pick example windows to plot (default 10; 0 "
                                          "for none)")),
                      (("--n_gain", "--n-gain"), dict(type=int, default=10, metavar="N",
                                                      dest="n_gain",
                                                      help="example windows with the largest "
                                                           "increase in picks after denoising "
                                                           "(default 10; 0 for none)")),
                      (("--win_len", "--win-len"), dict(type=float, default=10.0, metavar="S",
                                                        dest="win_len",
                                                        help="example window length in s "
                                                             "(default 10)")),
                      (("--tol",), dict(type=float, default=0.5, metavar="S",
                                        help="max time between a picker pick and a catalog "
                                             "pick, or between picks on two versions, to "
                                             "match (default 0.5 s)")),
                      (("--seed",), dict(type=int, default=0,
                                         help="random seed for the example windows (default 0)")),
                      (("--force",), dict(action="store_true",
                                          help="recompute the cached catalog-pick SNRs")),
                      (("--skip_snr", "--skip-snr"), dict(action="store_true", dest="skip_snr",
                                                          help="no catalog-pick SNRs (no "
                                                               "waveforms read for them) and "
                                                               "no compare_snr figures")),
                      (("--use_cache", "--use-cache"), dict(action="store_true",
                                                            dest="use_cache",
                                                            help="use the cached catalog-pick "
                                                                 "SNRs even if the picks or "
                                                                 "catalog are newer (computed "
                                                                 "only for periods with no "
                                                                 "cache)"))],
    "generate-psds": [(("--z_only", "--z-only"), dict(action="store_true", dest="z_only",
                                                      help="vertical channels only (as in "
                                                           "fetch-wf)")),
                      (("--force",), dict(action="store_true",
                                          help="recompute days whose .npz already exists")),
                      (("-j", "--jobs"), dict(type=int, default=1, metavar="N",
                                              help="channel-days computed in parallel "
                                                   "(processes; default 1)"))],
}

EPILOGS = {"fetch-picks": FETCH_PICKS_EPILOG, "report-cat-picks": REPORT_CAT_PICKS_EPILOG,
           "find-extent": FIND_EXTENT_EPILOG,
           "find-pickers": FIND_PICKERS_EPILOG, "generate-psds": GENERATE_PSDS_EPILOG,
           "report-psd": REPORT_PSD_EPILOG, "denoise-periods": DENOISE_PERIODS_EPILOG,
           "report-denoise": REPORT_DENOISE_EPILOG, "pick-periods": PICK_PERIODS_EPILOG,
           "report-picks": REPORT_PICKS_EPILOG, "compare-picks": COMPARE_PICKS_EPILOG}


PLOT_PSD_EPILOG = """\
input     .npz files from generate-psds, and/or text files listing them (one path per
          line; blank lines and # comments skipped; relative paths are taken from the
          working directory, else from the list file's folder).
output    NAME.png next to each NAME.npz (overwritten): every window's PSD (thin), the
          median and 10-90 % range, and NLNM/NHNM. As in report-psd, empty long-period
          bins are interpolated and periods under 2.5 samples left out.
          --obspy: ObsPy's PPSD.plot instead (probabilistic PSD against frequency,
          NLNM/NHNM, data coverage below, PQLX colours). The fine SeismoRMS bins
          are first re-binned in memory to ObsPy's defaults (after the clean-up
          above): 1-octave smoothing every 1/8 octave, 1 dB bins. The .npz files
          are not changed.
example   plot-psd output/psd/CI/EML/CI.EML..HHZ__20250101.npz
          ls output/psd/CI/EML/*HHZ*.npz > hhz.txt && plot-psd hhz.txt --obspy
"""

EPILOGS["plot-psd"] = PLOT_PSD_EPILOG

# Commands that take files instead of a config: name -> (positional help).
FILE_COMMANDS = {"plot-psd": ".npz file(s) and/or text file(s) listing .npz paths"}


def _run_files(prog: str, description: str, target: str, argv=None, epilog: str = None,
               inputs_help: str = "", options=()) -> int:
    parser = argparse.ArgumentParser(prog=prog, description=description, epilog=epilog,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help=inputs_help)
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    for flags, kwargs in options:
        parser.add_argument(*flags, **kwargs)
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    extra = {k: v for k, v in vars(args).items() if k not in ("inputs", "verbose")}
    try:
        module_name, func_name = target.split(":")
        module = importlib.import_module(f".{module_name}", __package__)
        return getattr(module, func_name)(args.inputs, **extra)
    except KeyboardInterrupt:
        print(f"\n{prog}: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        log.error("%s", exc, exc_info=args.verbose)
        return 1


def _command(name: str, argv=None) -> int:
    description, target = COMMANDS[name]
    if name in FILE_COMMANDS:
        return _run_files(name, description, target, argv, epilog=EPILOGS.get(name),
                          inputs_help=FILE_COMMANDS[name], options=OPTIONS.get(name, ()))
    return _run(name, description, target, argv, epilog=EPILOGS.get(name),
                options=OPTIONS.get(name, ()))


def main(argv=None) -> int:
    """``noise-study -h`` lists every command; ``noise-study <command> config.yml`` runs one."""
    argv = sys.argv[1:] if argv is None else list(argv)
    width = max(map(len, COMMANDS)) + 2
    cols = max(60, min(shutil.get_terminal_size().columns, 100))
    listing = "\n".join(
        textwrap.fill(d, cols, initial_indent=f"  {n:<{width}}", subsequent_indent=" " * (width + 2))
        for n, (d, _) in COMMANDS.items()
    )
    usage = (
        "usage: noise-study <command> config.yml [-v]\n\n"
        "Seismic data download and reporting tools for the noise study.\n\n"
        f"commands:\n{listing}\n\n"
        "Each command is also installed on its own (e.g. `fetch-sta config.yml`).\n"
        "Run `noise-study <command> -h` for that command's options."
    )
    if not argv or argv[0] in ("-h", "--help"):
        print(usage)
        return 0 if argv else 2
    name = argv[0].replace("_", "-")
    if name not in COMMANDS:
        print(f"noise-study: unknown command {argv[0]!r}\n\n{usage}", file=sys.stderr)
        return 2
    return _command(name, argv[1:])


def fetch_sta(argv=None) -> int:
    return _command("fetch-sta", argv)


def fetch_wf(argv=None) -> int:
    return _command("fetch-wf", argv)


def report_sta(argv=None) -> int:
    return _command("report-sta", argv)


def fetch_picks(argv=None) -> int:
    return _command("fetch-picks", argv)


def report_cat_picks(argv=None) -> int:
    return _command("report-cat-picks", argv)


def find_extent(argv=None) -> int:
    return _command("find-extent", argv)


def find_pickers(argv=None) -> int:
    return _command("find-pickers", argv)


def generate_psds(argv=None) -> int:
    return _command("generate-psds", argv)


def report_psd(argv=None) -> int:
    return _command("report-psd", argv)


def denoise_periods(argv=None) -> int:
    return _command("denoise-periods", argv)


def report_denoise(argv=None) -> int:
    return _command("report-denoise", argv)


def pick_periods(argv=None) -> int:
    return _command("pick-periods", argv)


def report_picks(argv=None) -> int:
    return _command("report-picks", argv)


def compare_picks(argv=None) -> int:
    return _command("compare-picks", argv)


def plot_psd(argv=None) -> int:
    return _command("plot-psd", argv)
