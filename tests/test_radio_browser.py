from pathlib import Path

from come_a_little_bit_closer.data.radio_browser import (
    RadioBrowserRecord,
    RadioBrowserSettings,
    sync_catalog,
)
from come_a_little_bit_closer.storage.schemas import DatabaseSettings


def make_record(station_id: str, name: str) -> RadioBrowserRecord:
    return RadioBrowserRecord(
        stationuuid=station_id,
        name=name,
        url_resolved=f"https://example.org/{station_id}",
        countrycode="US",
        tags="rock",
        geo_lat=40.0,
        geo_long=-73.0,
    )


def test_sync_catalog_writes_snapshot_metadata_and_backup(
    tmp_path: Path, monkeypatch
) -> None:
    records = [make_record("first", "First station")]
    monkeypatch.setattr(
        "come_a_little_bit_closer.data.radio_browser.fetch_records",
        lambda settings: (records, 1),
    )
    database_settings = DatabaseSettings(
        source_path=tmp_path / "stations.json",
        database_path=tmp_path / "stations.duckdb",
    )
    browser_settings = RadioBrowserSettings(snapshot_directory=tmp_path / "snapshots")
    stats = sync_catalog(browser_settings, database_settings)
    assert stats.station_count == 1
    assert stats.source_sha256
    assert (tmp_path / "stations.json").is_file()
    assert (tmp_path / "stations.fetch.json").is_file()

    monkeypatch.setattr(
        "come_a_little_bit_closer.data.radio_browser.fetch_records",
        lambda settings: ([make_record("second", "Second station")], 0),
    )
    refreshed = sync_catalog(browser_settings, database_settings)
    assert refreshed.station_count == 1
    backups = list((tmp_path / "snapshots").glob("*.json"))
    assert len(backups) == 1
