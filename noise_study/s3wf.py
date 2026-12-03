"""fetch-wf from the SCEDC / NCEDC public AWS archives.

Both data centres mirror their continuous archive to a public S3 bucket as one
miniSEED file per channel per day, so a day of data is a single anonymous HTTP
GET: no FDSN service, no rate limits, no account. The key of every file follows
from (net, sta, loc, cha, day), so nothing has to be listed first.

  SCEDC  continuous_waveforms/2025/2025_001/CIEML__HHZ___2025001.ms
         (net padded to 2, sta to 5, loc to 3 with "_")
  NCEDC  continuous_waveforms/BK/2025/2025.001/BRK.BK.HHZ.00.D.2025.001
"""

import logging
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO

from obspy import UTCDateTime, read

log = logging.getLogger(__name__)

BUCKETS = {
    "SCEDC": "https://scedc-pds.s3.amazonaws.com",
    "NCEDC": "https://ncedc-pds.s3.amazonaws.com",
}
DAY = 86400


def archive_for(client: str):
    """'SCEDC' / 'NCEDC' if the client (a name or a base URL) has a public S3 archive, else None."""
    low = client.lower()
    for name in BUCKETS:
        if name.lower() in low:
            return name
    return None


def s3_key(archive: str, net: str, sta: str, loc: str, cha: str, day: UTCDateTime) -> str:
    y, j = day.year, day.julday
    if archive == "SCEDC":
        name = f"{net:_<2}{sta:_<5}{cha:_<3}{loc:_<3}{y:04d}{j:03d}.ms"
        return f"continuous_waveforms/{y:04d}/{y:04d}_{j:03d}/{name}"
    return (f"continuous_waveforms/{net}/{y:04d}/{y:04d}.{j:03d}/"
            f"{sta}.{net}.{cha}.{loc}.D.{y:04d}.{j:03d}")


def day_windows(t0: UTCDateTime, t1: UTCDateTime):
    """(day start, window start, window end) for each UTC day overlapping [t0, t1)."""
    day = UTCDateTime(t0.year, t0.month, t0.day)
    while day < t1:
        yield day, max(day, t0), min(day + DAY, t1)
        day += DAY


def _fetch(url: str, retries: int = 4):
    """File bytes, or None if the archive has no such file."""
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            # A missing key is 404 (403 if the bucket ever stops allowing listing).
            if exc.code in (403, 404):
                return None
            if attempt == retries:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries:
                raise
        time.sleep(2 * attempt)


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n:.0f} B"
        n /= 1024


def _fmt_secs(t: float) -> str:
    t = int(t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def _one(cfg, archive, net, sta, loc, cha, day, w0, w1, path):
    """Fetch, trim and write one channel-day.

    Returns (result, bytes downloaded); result is 'written' | 'no_data' | 'unwritable'.
    """
    from .waveforms import _write_trace

    data = _fetch(f"{BUCKETS[archive]}/{s3_key(archive, net, sta, loc, cha, day)}")
    if data is None:
        return "no_data", 0
    nbytes = len(data)
    st = read(BytesIO(data), format="MSEED")
    # Archive files can spill a few samples past midnight; trim to the window as FDSN would.
    st = st.select(network=net, station=sta, location=loc, channel=cha)
    st.trim(w0, w1)
    st.traces = [tr for tr in st if tr.stats.npts]
    if not st:
        return "no_data", nbytes
    path.parent.mkdir(parents=True, exist_ok=True)
    return ("written" if _write_trace(st, path, cfg.format) else "unwritable"), nbytes


PROGRESS_EVERY = 10.0  # seconds between progress lines


def download_s3(cfg, channels, archive: str, jobs: int = 8) -> int:
    """Download every selected channel-day from the archive's S3 bucket, ``jobs`` at a time."""
    from .waveforms import _outfile

    if cfg.chunk != DAY:
        log.info("The %s S3 archive stores one file per day; using 1-day files (chunk ignored)",
                 archive)

    tasks, skipped = [], 0
    for (net, sta), chans in sorted(channels.items()):
        for day, c0, c1 in day_windows(cfg.starttime, cfg.endtime):
            for (loc, cha), (e0, e1) in sorted(chans.items()):
                w0, w1 = max(c0, e0), min(c1, e1)
                if w0 >= w1:
                    continue
                path = _outfile(cfg, net, sta, loc, cha, c0, c1)
                if path.exists():
                    skipped += 1
                    continue
                tasks.append((net, sta, loc, cha, day, w0, w1, path))

    total = len(tasks)
    log.info("Fetching %d channel-days from the %s S3 archive (%d already present, %d at a time)",
             total, archive, skipped, jobs)
    if not total:
        log.info("Done: nothing to download")
        return 0

    # Per-station totals so we can announce when a station finishes.
    remaining = {}
    for t in tasks:
        remaining[t[:2]] = remaining.get(t[:2], 0) + 1

    counts = {"written": 0, "no_data": 0, "unwritable": 0, "failed": 0}
    nbytes = 0
    start = last = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = {pool.submit(_one, cfg, archive, *t): t for t in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            net, sta, loc, cha, day = futures[fut][:5]
            label = f"{net}.{sta}.{loc}.{cha} {day.strftime('%Y-%m-%d')}"
            try:
                result, size = fut.result()
            except Exception as exc:
                log.error("%s: failed: %s", label, exc)
                result, size = "failed", 0
            nbytes += size
            counts[result] += 1
            log.debug("%s: %s (%s)", label, result.replace("_", " "), _fmt_bytes(size))

            remaining[(net, sta)] -= 1
            if not remaining[(net, sta)]:
                log.info("%s.%s: all channel-days done", net, sta)

            now = time.monotonic()
            if now - last >= PROGRESS_EVERY or i == total:
                last = now
                elapsed = now - start
                rate = nbytes / elapsed if elapsed else 0.0
                eta = elapsed / i * (total - i)
                problems = counts["no_data"] + counts["failed"] + counts["unwritable"]
                log.info("Progress: %d/%d channel-days (%.1f%%)  %s at %s/s  elapsed %s  ETA %s"
                         "%s", i, total, 100 * i / total, _fmt_bytes(nbytes), _fmt_bytes(rate),
                         _fmt_secs(elapsed), _fmt_secs(eta),
                         f"  ({problems} without a file so far)" if problems else "")

    log.info(
        "Done in %s: %d files written (%s downloaded), %d already present, "
        "%d channel-days with no data, %d failed, %d files could not be written",
        _fmt_secs(time.monotonic() - start), counts["written"], _fmt_bytes(nbytes), skipped,
        counts["no_data"], counts["failed"], counts["unwritable"],
    )
    return 1 if counts["failed"] or counts["unwritable"] else 0
