"""Single-request public data archives, with credentials excluded from manifests."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import mkdtemp
from urllib.parse import urlencode
from urllib.request import Request, build_opener

from .tiingo import NoRedirect

LIMIT = 64 * 1024 * 1024


def archive(root, provider, params):
    params = dict(params)
    headers = {"Accept": "application/json"}
    if provider == "sec":
        cik = str(params["cik"])
        if not cik.isascii() or not cik.isdigit() or len(cik) > 10 or int(cik) == 0:
            raise ValueError("Invalid CIK")
        params = {"cik": cik}
        credential = os.environ["SEC_USER_AGENT"]
        if "@" not in credential:
            raise ValueError("Missing SEC contact")
        headers["User-Agent"] = credential
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json"
    elif provider == "fred":
        credential = os.environ["FRED_API_KEY"]
        required = {"series_id", "observation_start", "observation_end", "realtime_start", "realtime_end"}
        if not credential or set(params) != required:
            raise ValueError("Expected credentials and bounded observation and vintage ranges")
        url = "https://api.stlouisfed.org/fred/series/observations?" + urlencode(
            dict(params, file_type="json", output_type=1, api_key=credential))
    else:
        raise ValueError("Unknown provider")
    try:
        request = Request(url, headers=headers)
        with build_opener(NoRedirect()).open(request, timeout=30) as response:
            raw = response.read(LIMIT + 1)
        if len(raw) > LIMIT or credential.encode() in raw:
            raise ValueError
        payload = json.loads(raw)
        if provider == "sec":
            if int(payload["cik"]) != int(cik) or "facts" not in payload:
                raise ValueError
        elif int(payload["count"]) != len(payload["observations"]):
            raise ValueError
    except Exception as exc:
        status = getattr(exc, "code", None)
        raise RuntimeError(f"{provider} request failed or incomplete (HTTP {status})") from None
    Path(root).mkdir(parents=True, exist_ok=True)
    path = Path(mkdtemp(prefix=provider + "-", dir=root))
    (path / "response.json").write_bytes(raw)
    meta = dict(provider=provider, params=params, sha256=sha256(raw).hexdigest(),
                ingested_at=datetime.now(timezone.utc).isoformat())
    (path / "manifest.json").write_text(json.dumps(meta, indent=2))
    return path


def read_archive(path, provider):
    path = Path(path)
    meta = json.loads((path / "manifest.json").read_text())
    raw = (path / "response.json").read_bytes()
    if meta["provider"] != provider or sha256(raw).hexdigest() != meta["sha256"]:
        raise ValueError("Archive provenance mismatch")
    return meta, json.loads(raw)
