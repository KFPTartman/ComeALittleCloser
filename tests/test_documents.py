from pathlib import Path

import numpy as np

from come_a_little_bit_closer.data.documents import (
    station_document_hashes,
    station_document_sha256,
)
from come_a_little_bit_closer.data.schemas import Station
from come_a_little_bit_closer.geometry.schemas import Coordinates
from come_a_little_bit_closer.models.artifacts import EmbeddingArtifact, save_embeddings
from come_a_little_bit_closer.models.schemas import EmbeddingManifest


def make_station(genre_tags: list[str]) -> Station:
    return Station(
        station_id="station",
        name="Rock station",
        stream_url="https://example.org/audio",
        country_code="US",
        genre_tags=genre_tags,
        coordinates=Coordinates(latitude=40.0, longitude=-73.0),
    )


def test_station_document_hash_tracks_metadata_changes() -> None:
    original = make_station(["rock"])
    same = make_station(["rock"])
    changed = make_station(["jazz"])
    assert station_document_sha256(original) == station_document_sha256(same)
    assert station_document_sha256(original) != station_document_sha256(changed)
    assert station_document_hashes([original])["station"] == (
        station_document_sha256(original)
    )


def test_embedding_reuse_uses_document_hashes_and_legacy_trust(tmp_path: Path) -> None:
    artifact_path = tmp_path / "fixture.npz"
    station_ids = ["first", "second"]
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]])
    manifest = EmbeddingManifest(
        model_id="fixture",
        checkpoint="fixture",
        revision="fixture",
        source_sha256="fixture",
        station_count=2,
        dimensions=2,
        created_at="fixture",
        document_hashes=["hash-first", "hash-second"],
        max_sequence_length=32,
        sentence_transformers_version="fixture",
    )
    save_embeddings(artifact_path, station_ids, embeddings, manifest)
    artifact = EmbeddingArtifact(artifact_path)
    current = {"first": "hash-first", "second": "changed"}
    assert artifact.reusable_ids(current, trust_legacy=False) == {"first"}
    assert artifact.reusable_ids(current, trust_legacy=True) == {"first"}

    legacy_manifest = manifest.model_copy(update={"document_hashes": []})
    legacy_path = tmp_path / "legacy.npz"
    save_embeddings(legacy_path, station_ids, embeddings, legacy_manifest)
    legacy = EmbeddingArtifact(legacy_path)
    assert legacy.reusable_ids(current, trust_legacy=True) == {"first", "second"}
    assert legacy.reusable_ids(current, trust_legacy=False) == set()
