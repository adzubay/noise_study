# noise_study

Command-line tools for studying seismic noise at a set of stations. They download station metadata,
waveforms and catalog picks from FDSN data centres, or from SCEDC/NCEDC's public AWS archives. They
compute PSDs and noise levels, denoise quiet and noisy periods with WaveDenoiser and DeepDenoiser, and
measure how denoising changes what PhaseNet, EQTransformer and STA/LTA pick. Every command is driven
by one YAML config (`config.yml` is a working example for four SCEDC stations in southern California).

## Installation

Requires Python 3.9 or later. Python 3.12 is the tested version, and the denoising extras (PyTorch,
TensorFlow) don't support versions newer than 3.12 yet.

### 1. Clone and create an environment

```bash
git clone https://github.com/adzubay/noise_study.git
cd noise_study

# conda (recommended: ObsPy and rasterio, used for the maps, install cleanly)
conda create -n noise python=3.12
conda activate noise

# or venv
python3.12 -m venv .venv && source .venv/bin/activate
```

### 2. Install the package

Pick the extras you need:

| Install | Gives you |
| --- | --- |
| `pip install -e .` | Data download, catalogs, PSDs and reports (`fetch-*`, `find-*`, `generate-psds`, `report-sta`, `report-psd`, `plot-psd`) |
| `pip install -e '.[notebooks]'` | Adds JupyterLab and tqdm for the notebooks in `notebooks/` |
| `pip install -e '.[denoise]'` | Adds PyTorch, WaveDenoiser, TensorFlow and SeisBench for `denoise-periods`, `pick-periods` and `compare-picks` |
| `pip install -e '.[denoise,notebooks]'` | Everything |

The quotes around `'.[...]'` are needed in zsh. `-e` (editable) means changes to the source take
effect without reinstalling.

### 3. Optional setup

**DeepDenoiser**: it isn't pip-installable, so `denoise-periods` loads it from a clone.

```bash
git clone https://github.com/AI4EPS/DeepDenoiser.git external/DeepDenoiser
```

To keep the clone somewhere else, set `deepdenoiser_dir` in the config.

**EarthScope (IRIS) login**: only needed for `client: IRIS`, so that requests count against your
account quota instead of the anonymous one (see below). The `es` command is installed with the package.

```bash
es login
```

**GPU**: WaveDenoiser, PhaseNet and EQTransformer use CUDA or Apple-silicon MPS when available
(`device: auto` in the config). They also run on the CPU, just more slowly. DeepDenoiser runs on the
CPU through TensorFlow.

### 4. Check the install

```bash
noise-study -h            # lists every command
fetch-sta config.yml      # downloads the example stations' StationXML to output/stations.xml
```

Everything the commands write goes under `outdir` (`output/` by default), which git ignores.

### Typical workflow

```bash
fetch-sta config.yml                  # station metadata (with responses)
fetch-wf config.yml -j 8              # continuous waveforms
generate-psds config.yml -j 4         # 30-min PSDs
report-psd config.yml                 # PSD PDFs per station
# run notebooks/NoiseRMS.ipynb        # noise levels; writes the low/high-noise periods
denoise-periods config.yml && report-denoise config.yml
pick-periods config.yml && report-picks config.yml
fetch-picks config.yml && compare-picks config.yml
```

## Commands

All commands take one YAML config (see `config.yml`). `noise-study -h` lists them; `fetch-sta config.yml`
and `noise-study fetch-sta config.yml` are the same.

```bash
fetch-sta      config.yml   # station metadata -> StationXML (`staxml`, default <outdir>/stations.xml)
fetch-wf       config.yml [--z_only] [-j N]  # waveforms (--z_only: vertical channels only) -> <outdir>/waveforms/NET/STA/NET.STA.LOC.CHA__start__end.mseed
fetch-picks    config.yml   # P/S picks + event info at StationXML stations -> <outdir>/picks/NET.STA.csv; all events -> <outdir>/catalog/catalog.csv + reports/catalog_map.png
report-cat-picks config.yml # fetch-picks picks/day per station through the timeframe (log scale) -> <outdir>/reports/cat_picks*.png
find-extent    config.yml   # recommended bounding box for events with picks at the stations -> <outdir>/extent/
find-pickers   config.yml [--nbest N] [--exclude NET]  # which stations pick the events, picks/day plots + map -> <outdir>/pickers/, reports/
report-sta     config.yml   # station map + station_codes.txt -> <outdir>/reports/
generate-psds  config.yml [--z_only] [--force] [-j N]  # 30-min PSDs from the fetch-wf files -> <outdir>/psd/NET/STA/NET.STA.LOC.CHA__YYYYMMDD.npz
report-psd     config.yml   # PSD plots for the timeframe, one PDF per station -> <outdir>/reports/psd_NET.STA_<start>_<end>.pdf
plot-psd       FILE.npz|LIST.txt ... [--obspy]  # simple PSD plot (--obspy: ObsPy PPSD.plot) for each .npz (no config) -> FILE.png beside it
denoise-periods config.yml [--force]  # WaveDenoiser + DeepDenoiser on the notebook's low/high-noise periods -> <outdir>/denoised/
report-denoise config.yml   # per station: change in noise level after denoising, WaveDenoiser | DeepDenoiser panes -> <outdir>/reports/denoise_NET.STA.png
pick-periods   config.yml [--force]  # PhaseNet, EQTransformer, STA/LTA on original + denoised periods -> <outdir>/period_picks/
report-picks   config.yml   # per station: histograms of picks per period, picker x period type, original vs denoised -> <outdir>/reports/picks_NET.STA.png
compare-picks  config.yml [-n 10] [--n_gain 10] [--win_len 10] [--tol 0.5] [--seed 0] [--force] [--skip_snr] [--use_cache]  # recall, SNR change, probability change vs the fetch-picks catalog + example windows (catalog picks; largest pick gain after denoising) -> <outdir>/compare_picks/, reports/compare_*
```

`notebooks/NoiseRMS.ipynb` loads the `generate-psds` files, computes the velocity RMS (or displacement/acceleration: `RMS_OUTPUT`) and plots it
against time, weekday and hour (after SeismoRMS's `SeismoSocialDistancing` notebook). Its last section
finds each station's low- and high-noise periods: the timeframe is cut into periods (`PERIOD_LENGTH`,
e.g. one local day), and periods at or below the `LOW_PERCENTILE`th or at or above the
`HIGH_PERCENTILE`th percentile of the period noise levels are selected. It plots a histogram of the
period levels and the noise level through time, and writes one CSV of the selected periods per
station to `<outdir>/rms/noise_periods/`. Set `CONFIG` in its settings cell to the config used for
`generate-psds`; each plotting cell has a `SAVE` switch.

`generate-psds` computes power spectral densities with `obspy.signal.PPSD`, using the settings of
[SeismoRMS](https://github.com/ThomasLecocq/SeismoRMS)'s `SeismoSocialDistancing` notebook. It uses
30-minute windows with 50 % overlap and fine period bins. It reads the `fetch-wf` files for the
stations and channels the config selects, and the StationXML, which must hold responses
(`level: "response"`). It writes one `.npz` per channel and UTC day; the windows tile `starttime`–`endtime`.
Days already computed are skipped (`--force` recomputes them), and `-j N` runs N processes.
SeismoRMS isn't a dependency: it has no install files, and its module doesn't import on
Python 3.12, so the commands call obspy directly, as SeismoRMS does.
`report-psd` loads the `.npz` files for the timeframe and writes one PDF per station. Its first page
shows each channel's median PSD and 10–90 % range against NLNM/NHNM, plus a timeline of the windows
available. Each channel then gets a probabilistic PSD page and a PSD-through-time page.

`fetch-wf` reads stations from the local StationXML if it exists (else queries the station service),
splits `starttime`–`endtime` into `chunk`-second requests, and skips files already present.
For `client: SCEDC` or `NCEDC` it instead (with `wf_source: auto`, the default, or `s3`) downloads
the data centre's public AWS archive of day-long miniSEED files directly, `-j` files at a time
(default 8), trimmed to each UTC day — much faster than dataselect for long timeframes. Set
`wf_source: fdsn` to force dataselect. Station metadata still comes from the StationXML/FDSN.

Requests to EarthScope (`client: IRIS`) send your EarthScope token if you have run `es login`, so they
count against your account quota. Set `earthscope_auth: true` to require it, or `false` to never send it.

`fetch-picks` requests the catalog (with picks; the data centre must support `includearrivals`, e.g.
SCEDC) in `request_len`-day pieces. For each event with a P or S pick at a StationXML station it keeps
one row per such pick: pick id, time, phase, evaluation mode, uncertainty, and the arrival's azimuth,
distance, residual and weight, plus the event's location, magnitude, RMS and station count. Run
`fetch-picks -h` for the columns.

`find-extent` requests the catalog for the search box the same way and finds the events with a pick
at any StationXML station. It recommends the tightest box around them, widened by `extent_pad` km, and
writes it to `<outdir>/extent/extent.yml`, with a map and an event list. `extent_keep` (default 1)
is the fraction of those events the box must hold; e.g. 0.95 lets it leave out the 5% most outlying
events for a smaller box. It warns when the events it keeps reach the edge of the search box, since more may lie outside it: widen the box on that side and run it again.
Copy the recommended box into the config for `fetch-picks` to avoid fetching events these stations
never picked.

`find-pickers` requests the catalog the same way and records the station, time and phase of every
pick, at any station. It writes per-station pick counts and three figures to `<outdir>/reports/`: a
bar chart of picks/day for the busiest stations and the StationXML stations, picks/day through time
for the same stations, and a map of them coloured by picks/day. `--nbest N` sets how many of the
busiest stations are plotted (default 6), e.g. `find-pickers config.yml --nbest 10`, and `--exclude NET` (repeatable or comma-separated,
e.g. `--exclude PB,AZ`) leaves out every station of those networks. Use it to see
which stations pick this region best. Run `find-pickers -h` for the outputs.

### Denoising the low/high-noise periods

`denoise-periods` reads the low- and high-noise periods the notebook writes
(`<outdir>/rms/noise_periods/*.csv`), denoises each period's 3-component waveforms with
[WaveDenoiser](https://github.com/ORNL/wave-denoiser) (PyTorch) and
[DeepDenoiser](https://github.com/AI4EPS/DeepDenoiser) (TensorFlow), saves the denoised waveforms to
`<outdir>/denoised/<method>/NET/STA/`, and measures the 3-component velocity RMS, in the band named
in the CSV, of every 30-minute slice before and after. `report-denoise` plots the change (dB) as
histograms, low- vs high-noise periods, one pane per denoiser. Input is band-passed to 1-45 Hz first
(`denoise_prefilter`), as WaveDenoiser's STEAD training data were. All the settings of these four
commands are config keys (the denoise-periods / pick-periods block of `config.yml`). Each station-day takes about 15 s
on a laptop (WaveDenoiser on the GPU, DeepDenoiser on the CPU); `max_periods: N` keeps only the N most
extreme periods of each kind per station. `noise-study denoise-periods -h` has the details.

`pick-periods` then picks the same periods (it shares `noise_periods`/`max_periods`) with PhaseNet
and EQTransformer ([SeisBench](https://github.com/seisbench/seisbench), `scedc` weights, probability
threshold 0.3) and a recursive STA/LTA on the vertical, on the original data (prepared as the
denoisers' input: band-passed 1-45 Hz) and on both denoised versions; `report-picks` plots
histograms of picks per period. About 2 s per station-day for all three pickers and sources on the
GPU. Note that many picks on continuous noise are not earthquakes: on a test day at CI.EML, 4-6 % of
the PhaseNet/EQTransformer picks on the original data were within 1 s of an SCEDC catalog pick
(83-100 % of catalog picks were found), and DeepDenoiser output roughly quadrupled the picks while
finding the same catalog picks (so the extra ones are spurious).

These commands need the `denoise` extras and a DeepDenoiser clone (see [Installation](#installation)).
