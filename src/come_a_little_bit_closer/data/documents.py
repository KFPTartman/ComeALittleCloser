import hashlib

from come_a_little_bit_closer.data.schemas import Station


def station_document(station: Station) -> str:
    return (
        f"Station: {station.name}\nCountry code: {station.country_code}\n"
        f"Genres: {', '.join(station.genre_tags)}\n"
        f"Latitude: {station.coordinates.latitude:.5f}\n"
        f"Longitude: {station.coordinates.longitude:.5f}"
    )


def document_sha256(document: str) -> str:
    return hashlib.sha256(document.encode("utf-8")).hexdigest()


def station_document_sha256(station: Station) -> str:
    return document_sha256(station_document(station))


def station_document_hashes(stations: list[Station]) -> dict[str, str]:
    return {
        station.station_id: station_document_sha256(station) for station in stations
    }
