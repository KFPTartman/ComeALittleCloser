import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from come_a_little_bit_closer.data.schemas import RadioBrowserRecord
from come_a_little_bit_closer.storage.catalog import rebuild_catalog
from come_a_little_bit_closer.storage.schemas import CatalogStats, DatabaseSettings


class RadioBrowserSettings(BaseModel):
    base_url: str = "https://de1.api.radio-browser.info"
    user_agent: str = "come-a-little-bit-closer/0.1 (research demo)"
    timeout_seconds: float = Field(default=90, gt=0)
    limit: int = Field(default=100_000, gt=0)
    snapshot_directory: Path = Path("data/raw/snapshots")


class FetchMetadata(BaseModel):
    url: str
    fetched_at: str
    source_sha256: str
    record_count: int
    skipped_records: int


def search_url(settings: RadioBrowserSettings) -> str:
    query = urlencode(
        {
            "has_geo_info": "true",
            "hidebroken": "true",
            "order": "name",
            "limit": settings.limit,
        }
    )
    return f"{settings.base_url.rstrip('/')}/json/stations/search?{query}"


def fetch_records(
    settings: RadioBrowserSettings,
) -> tuple[list[RadioBrowserRecord], int]:
    payload: list[dict[str, object]] | None = None
    for attempt in range(3):
        try:
            request = Request(
                search_url(settings), headers={"User-Agent": settings.user_agent}
            )
            with urlopen(request, timeout=settings.timeout_seconds) as response:
                payload = json.loads(response.read())
            break
        except OSError:
            if attempt == 2:
                raise
            sleep(attempt + 1)
    if payload is None:
        raise ValueError("The Radio Browser API returned no payload.")
    record_adapter = TypeAdapter(RadioBrowserRecord)
    records: list[RadioBrowserRecord] = []
    skipped_records = 0
    for item in payload:
        try:
            records.append(record_adapter.validate_python(item))
        except ValidationError:
            skipped_records += 1
    if not records:
        raise ValueError("The Radio Browser API returned no usable records.")
    return records, skipped_records


def write_snapshot(
    records: list[RadioBrowserRecord],
    source_path: Path,
    settings: RadioBrowserSettings,
) -> str:
    source_path.parent.mkdir(parents=True, exist_ok=True)
    if source_path.exists():
        settings.snapshot_directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        backup_path = (
            settings.snapshot_directory
            / f"{source_path.stem}-{timestamp}{source_path.suffix}"
        )
        shutil.copy2(source_path, backup_path)
    payload = json.dumps(
        [record.model_dump() for record in records], ensure_ascii=False
    )
    temporary_path = source_path.with_suffix(f"{source_path.suffix}.tmp")
    temporary_path.write_text(payload, encoding="utf-8")
    temporary_path.replace(source_path)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sync_catalog(
    settings: RadioBrowserSettings, database_settings: DatabaseSettings
) -> CatalogStats:
    records, skipped_records = fetch_records(settings)
    source_sha256 = write_snapshot(records, database_settings.source_path, settings)
    metadata = FetchMetadata(
        url=search_url(settings),
        fetched_at=datetime.now(UTC).isoformat(),
        source_sha256=source_sha256,
        record_count=len(records),
        skipped_records=skipped_records,
    )
    metadata_path = database_settings.source_path.with_suffix(".fetch.json")
    metadata_path.write_text(metadata.model_dump_json(indent=2) + "\n")
    stats = rebuild_catalog(database_settings)
    if stats.source_sha256 != source_sha256:
        raise ValueError("The rebuilt catalog does not match the fetched snapshot.")
    print(metadata.model_dump_json(indent=2), flush=True)
    print(stats.model_dump_json(indent=2), flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Refresh the station catalog from the live Radio Browser API."
    )
    parser.add_argument("--source", type=Path)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--base-url")
    parser.add_argument("--limit", type=int)
    arguments = parser.parse_args()
    database_defaults = DatabaseSettings()
    database_settings = DatabaseSettings(
        source_path=arguments.source or database_defaults.source_path,
        database_path=arguments.database or database_defaults.database_path,
    )
    browser_defaults = RadioBrowserSettings()
    browser_settings = RadioBrowserSettings(
        base_url=arguments.base_url or browser_defaults.base_url,
        limit=arguments.limit or browser_defaults.limit,
    )
    sync_catalog(browser_settings, database_settings)


if __name__ == "__main__":
    main()
