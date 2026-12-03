"""YAML configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import List, Optional

import yaml
from obspy import UTCDateTime

LEVELS = ("network", "station", "channel", "response")


class ConfigError(ValueError):
    """Raised for a missing, malformed or inconsistent config file."""


# ---------------------------------------------------------------------------
# YAML loader
# ---------------------------------------------------------------------------
# Plain YAML 1.1 is hostile to SEED codes: the Norwegian network "NO" becomes
# False, a location code of 00 becomes the integer 0, and timestamps become
# datetime objects. We therefore drop the bool/int/float/timestamp implicit
# resolvers so every scalar stays a string, and convert explicitly below.
_DROP_TAGS = {
    "tag:yaml.org,2002:bool",
    "tag:yaml.org,2002:int",
    "tag:yaml.org,2002:float",
    "tag:yaml.org,2002:timestamp",
}


class _StringLoader(yaml.SafeLoader):
    pass


_StringLoader.yaml_implicit_resolvers = {
    first: [(tag, rx) for tag, rx in resolvers if tag not in _DROP_TAGS]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}


# ---------------------------------------------------------------------------
# Converters
# ---------------------------------------------------------------------------
def _str(value, name: str) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        raise ConfigError(f"'{name}' must be a single value")
    value = str(value).strip()
    return value or None


def _float(value, name: str) -> Optional[float]:
    value = _str(value, name)
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        raise ConfigError(f"'{name}' must be a number, got {value!r}") from None


def _time(value, name: str) -> Optional[UTCDateTime]:
    value = _str(value, name)
    if value is None:
        return None
    try:
        return UTCDateTime(value)
    except Exception:
        raise ConfigError(f"'{name}' is not a valid time: {value!r}") from None


def _int(value, name: str) -> Optional[int]:
    v = _float(value, name)
    if v is None:
        return None
    if v != int(v):
        raise ConfigError(f"'{name}' must be a whole number, got {value!r}")
    return int(v)


def _list(value, name: str) -> Optional[List[str]]:
    """A list or a comma-separated string -> list of lower-case strings."""
    if value is None:
        return None
    items = value if isinstance(value, list) else str(value).split(",")
    out = [str(i).strip().lower() for i in items if i is not None and str(i).strip()]
    return out or None


def _pair(value, name: str, allow_none: bool = False):
    """[a, b] or "a,b" -> (float, float); "none"/null -> None if allowed."""
    if value is None or (isinstance(value, str) and value.strip().lower() in ("none", "")):
        if allow_none:
            return None
        raise ConfigError(f"'{name}' must be two numbers, e.g. [1, 45]")
    items = value if isinstance(value, list) else str(value).split(",")
    if len(items) != 2:
        raise ConfigError(f"'{name}' must be two numbers, e.g. [1, 45], got {value!r}")
    return tuple(_float(i, name) for i in items)


_BOOLISH = {"yes": "true", "on": "true", "1": "true", "no": "false", "off": "false", "0": "false"}


def _codes(value, name: str) -> List[str]:
    """Normalise a net/sta/chan/loc entry to a list of upper-case patterns.

    Accepts a string ("IU,II"), a list (["IU", "II"]) or nothing (-> "*").
    For ``loc``, an empty string means "empty location code" and becomes "--".
    """
    if value is None:
        return ["*"]
    items = value if isinstance(value, list) else str(value).split(",")
    out = []
    for item in items:
        item = "" if item is None else str(item).strip().upper()
        if item == "" and name == "loc":
            item = "--"
        if item:
            out.append(item)
    return out or ["*"]


# ---------------------------------------------------------------------------
# Config object
# ---------------------------------------------------------------------------
@dataclass
class Config:
    client: str = "IRIS"
    minlat: Optional[float] = None
    maxlat: Optional[float] = None
    minlon: Optional[float] = None
    maxlon: Optional[float] = None
    starttime: Optional[UTCDateTime] = None
    endtime: Optional[UTCDateTime] = None
    staxml: Optional[str] = None
    net: List[str] = field(default_factory=lambda: ["*"])
    sta: List[str] = field(default_factory=lambda: ["*"])
    chan: List[str] = field(default_factory=lambda: ["*"])
    loc: List[str] = field(default_factory=lambda: ["*"])
    level: str = "channel"
    outdir: str = "."
    format: str = "MSEED"
    chunk: int = 86400  # seconds per waveform request window
    wf_source: str = "auto"  # fetch-wf: auto (S3 for SCEDC/NCEDC), fdsn or s3
    # --- denoise-periods / pick-periods (shared) ------------------------------
    noise_periods: Optional[str] = None   # CSV path/glob; None = <outdir>/rms/noise_periods/*.csv
    max_periods: Optional[int] = None     # per station: N quietest low + N noisiest high; None = all
    denoise_prefilter: Optional[tuple] = (1.0, 45.0)  # Hz band-pass of the input; None = demean only
    device: str = "auto"                  # auto, cpu, mps or cuda (PyTorch models)
    # --- denoise-periods / report-denoise -------------------------------------
    deepdenoiser_dir: str = "external/DeepDenoiser"  # clone of AI4EPS/DeepDenoiser
    denoise_methods: List[str] = field(default_factory=lambda: ["wavedenoiser", "deepdenoiser"])
    denoise_window: float = 1800.0        # s per noise-level slice
    denoise_bins: int = 40                # report-denoise histogram bins
    # --- pick-periods / report-picks --------------------------------------------
    pick_sources: List[str] = field(default_factory=lambda: ["original", "wavedenoiser",
                                                             "deepdenoiser"])
    pickers: List[str] = field(default_factory=lambda: ["phasenet", "eqt", "stalta"])
    pick_weights: str = "scedc"           # SeisBench pretrained weights (PhaseNet, EQTransformer)
    pick_threshold: float = 0.3           # P/S (and EQT detection) probability threshold
    stalta_band: tuple = (2.0, 20.0)      # Hz
    stalta_windows: tuple = (1.0, 30.0)   # STA, LTA in s
    stalta_trigger: tuple = (4.0, 1.5)    # trigger on, off
    picks_bins: int = 15                  # report-picks histogram bins
    earthscope_auth: str = "auto"  # send EarthScope bearer token: auto, true or false
    # --- fetch-picks -------------------------------------------------------
    minmag: Optional[float] = None
    maxmag: Optional[float] = None
    request_len: float = 30.0       # days per catalog request (halved on timeout)
    # --- find-extent -------------------------------------------------------
    extent_pad: float = 5.0         # km added around the events with station picks
    extent_keep: float = 1.0        # fraction of events with station picks the box must hold

    # -- helpers used by the fetchers ---------------------------------------
    def box(self) -> dict:
        """Lat/lon bounds as FDSN keyword arguments (only those set)."""
        pairs = {
            "minlatitude": self.minlat,
            "maxlatitude": self.maxlat,
            "minlongitude": self.minlon,
            "maxlongitude": self.maxlon,
        }
        return {k: v for k, v in pairs.items() if v is not None}

    def selectors(self) -> dict:
        """net/sta/loc/chan as comma-joined FDSN keyword arguments."""
        return {
            "network": ",".join(self.net),
            "station": ",".join(self.sta),
            "location": ",".join(self.loc),
            "channel": ",".join(self.chan),
        }

    def time_kwargs(self) -> dict:
        out = {}
        if self.starttime is not None:
            out["starttime"] = self.starttime
        if self.endtime is not None:
            out["endtime"] = self.endtime
        return out

    def require(self, *names: str) -> None:
        missing = [n for n in names if getattr(self, n) is None]
        if missing:
            raise ConfigError("missing required option(s): " + ", ".join(missing))

    def validate(self) -> None:
        for name, lo, hi in (
            ("minlat", -90, 90),
            ("maxlat", -90, 90),
            ("minlon", -180, 180),
            ("maxlon", -180, 180),
        ):
            v = getattr(self, name)
            if v is not None and not lo <= v <= hi:
                raise ConfigError(f"'{name}' must be between {lo} and {hi}")
        for lo_name, hi_name in (("minlat", "maxlat"), ("minlon", "maxlon"), ("minmag", "maxmag")):
            lo_v, hi_v = getattr(self, lo_name), getattr(self, hi_name)
            if lo_v is not None and hi_v is not None and lo_v > hi_v:
                raise ConfigError(f"'{lo_name}' must not exceed '{hi_name}'")
        if self.starttime and self.endtime and self.starttime >= self.endtime:
            raise ConfigError("'starttime' must be before 'endtime'")
        if self.level not in LEVELS:
            raise ConfigError(f"'level' must be one of {', '.join(LEVELS)}")
        if self.chunk <= 0:
            raise ConfigError("'chunk' must be a positive number of seconds")
        if self.request_len <= 0:
            raise ConfigError("'request_len' must be a positive number of days")
        if not 0 < self.extent_keep <= 1:
            raise ConfigError("'extent_keep' must be in (0, 1]")
        if self.extent_pad < 0:
            raise ConfigError("'extent_pad' must not be negative")
        valid = {"denoise_methods": ("wavedenoiser", "deepdenoiser"),
                 "pick_sources": ("original", "wavedenoiser", "deepdenoiser"),
                 "pickers": ("phasenet", "eqt", "stalta")}
        for name, allowed in valid.items():
            bad = [v for v in getattr(self, name) if v not in allowed]
            if bad:
                raise ConfigError(f"'{name}': unknown {', '.join(bad)} (choose from "
                                  f"{', '.join(allowed)})")
        for name in ("denoise_prefilter", "stalta_band"):
            band = getattr(self, name)
            if band is not None and not 0 < band[0] < band[1]:
                raise ConfigError(f"'{name}' must be [low, high] Hz with 0 < low < high")
        if not 0 < self.stalta_windows[0] < self.stalta_windows[1]:
            raise ConfigError("'stalta_windows' must be [sta, lta] seconds with sta < lta")
        if not self.stalta_trigger[0] > self.stalta_trigger[1] > 0:
            raise ConfigError("'stalta_trigger' must be [on, off] with on > off > 0")
        if not 0 < self.pick_threshold < 1:
            raise ConfigError("'pick_threshold' must be between 0 and 1")
        if self.max_periods is not None and self.max_periods < 1:
            raise ConfigError("'max_periods' must be at least 1 (or left out for all)")
        if self.denoise_window <= 0:
            raise ConfigError("'denoise_window' must be a positive number of seconds")
        if self.device not in ("auto", "cpu", "mps", "cuda"):
            raise ConfigError("'device' must be auto, cpu, mps or cuda")
        if self.wf_source not in ("auto", "fdsn", "s3"):
            raise ConfigError("'wf_source' must be auto, fdsn or s3")
        if self.earthscope_auth not in ("auto", "true", "false"):
            raise ConfigError("'earthscope_auth' must be auto, true or false")


def load_config(path) -> Config:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        raw = yaml.load(path.read_text(), Loader=_StringLoader)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc

    raw = raw or {}
    if not isinstance(raw, dict):
        raise ConfigError("config file must contain a mapping of option: value")

    known = {f.name for f in fields(Config)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ConfigError(
            f"unknown option(s): {', '.join(unknown)} "
            f"(valid: {', '.join(sorted(known))})"
        )

    chunk = _float(raw.get("chunk"), "chunk")
    request_len = _float(raw.get("request_len"), "request_len")
    extent_pad = _float(raw.get("extent_pad"), "extent_pad")
    extent_keep = _float(raw.get("extent_keep"), "extent_keep")
    auth = (_str(raw.get("earthscope_auth"), "earthscope_auth") or "auto").lower()

    cfg = Config(
        client=_str(raw.get("client"), "client") or "IRIS",
        minlat=_float(raw.get("minlat"), "minlat"),
        maxlat=_float(raw.get("maxlat"), "maxlat"),
        minlon=_float(raw.get("minlon"), "minlon"),
        maxlon=_float(raw.get("maxlon"), "maxlon"),
        starttime=_time(raw.get("starttime"), "starttime"),
        endtime=_time(raw.get("endtime"), "endtime"),
        staxml=_str(raw.get("staxml"), "staxml"),
        net=_codes(raw.get("net"), "net"),
        sta=_codes(raw.get("sta"), "sta"),
        chan=_codes(raw.get("chan"), "chan"),
        loc=_codes(raw.get("loc"), "loc"),
        level=(_str(raw.get("level"), "level") or "channel").lower(),
        outdir=_str(raw.get("outdir"), "outdir") or ".",
        format=(_str(raw.get("format"), "format") or "MSEED").upper(),
        chunk=int(chunk) if chunk is not None else 86400,
        wf_source=(_str(raw.get("wf_source"), "wf_source") or "auto").lower(),
        deepdenoiser_dir=_str(raw.get("deepdenoiser_dir"), "deepdenoiser_dir")
        or "external/DeepDenoiser",
        noise_periods=_str(raw.get("noise_periods"), "noise_periods"),
        max_periods=_int(raw.get("max_periods"), "max_periods"),
        denoise_prefilter=(_pair(raw["denoise_prefilter"], "denoise_prefilter", allow_none=True)
                           if "denoise_prefilter" in raw else (1.0, 45.0)),
        device=(_str(raw.get("device"), "device") or "auto").lower(),
        denoise_methods=_list(raw.get("denoise_methods"), "denoise_methods")
        or ["wavedenoiser", "deepdenoiser"],
        denoise_window=_float(raw.get("denoise_window"), "denoise_window") or 1800.0,
        denoise_bins=_int(raw.get("denoise_bins"), "denoise_bins") or 40,
        pick_sources=_list(raw.get("pick_sources"), "pick_sources")
        or ["original", "wavedenoiser", "deepdenoiser"],
        pickers=_list(raw.get("pickers"), "pickers") or ["phasenet", "eqt", "stalta"],
        pick_weights=_str(raw.get("pick_weights"), "pick_weights") or "scedc",
        pick_threshold=_float(raw.get("pick_threshold"), "pick_threshold") or 0.3,
        stalta_band=(_pair(raw["stalta_band"], "stalta_band")
                     if raw.get("stalta_band") is not None else (2.0, 20.0)),
        stalta_windows=(_pair(raw["stalta_windows"], "stalta_windows")
                        if raw.get("stalta_windows") is not None else (1.0, 30.0)),
        stalta_trigger=(_pair(raw["stalta_trigger"], "stalta_trigger")
                        if raw.get("stalta_trigger") is not None else (4.0, 1.5)),
        picks_bins=_int(raw.get("picks_bins"), "picks_bins") or 15,
        earthscope_auth=_BOOLISH.get(auth, auth),
        minmag=_float(raw.get("minmag"), "minmag"),
        maxmag=_float(raw.get("maxmag"), "maxmag"),
        request_len=request_len if request_len is not None else 30.0,
        extent_pad=extent_pad if extent_pad is not None else 5.0,
        extent_keep=extent_keep if extent_keep is not None else 1.0,
    )
    cfg.validate()
    return cfg
