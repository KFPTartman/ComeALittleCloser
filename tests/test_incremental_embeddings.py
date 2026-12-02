import json
from pathlib import Path

import numpy as np
import pytest

from come_a_little_bit_closer.models import batch
from come_a_little_bit_closer.models.artifacts import EmbeddingArtifact
from come_a_little_bit_closer.models.schemas import InferenceSettings, ModelSpec
from come_a_little_bit_closer.storage.catalog import initialize_catalog
from come_a_little_bit_closer.storage.schemas import DatabaseSettings


class CountingEncoder:
    def __init__(self) -> None:
        self.document_calls: list[list[str]] = []

    def documents(self, texts: list[str], batch_size: int) -> np.ndarray:
        self.document_calls.append(list(texts))
        return np.eye(2, dtype=np.float64)[: len(texts)]

    def query(self, text: str) -> np.ndarray:
        raise RuntimeError("The fixture only supports document inference.")

    def token_lengths(self, texts: list[str], document: bool) -> list[int]:
        raise RuntimeError("The fixture only supports document inference.")


def write_source(path: Path, first_tags: str, second_tags: str) -> None:
    path.write_text(
        json.dumps(
            [
                {
                    "stationuuid": "first",
                    "name": "First station",
                    "url_resolved": "https://example.org/first",
                    "countrycode": "US",
                    "tags": first_tags,
                    "geo_lat": 0.0,
                    "geo_long": 0.0,
                },
                {
                    "stationuuid": "second",
                    "name": "Second station",
                    "url_resolved": "https://example.org/second",
                    "countrycode": "US",
                    "tags": second_tags,
                    "geo_lat": 1.0,
                    "geo_long": 1.0,
                },
            ]
        )
    )


def test_incremental_embedding_reuses_and_updates_changed_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_path = tmp_path / "stations.json"
    database_settings = DatabaseSettings(
        source_path=source_path, database_path=tmp_path / "stations.duckdb"
    )
    write_source(source_path, "rock", "jazz")
    initialize_catalog(database_settings)
    encoder = CountingEncoder()
    spec = ModelSpec(
        model_id="qwen3",
        label="Fixture",
        checkpoint="fixture",
        revision="fixture",
        description="Fixture encoder.",
    )

    def create_fixture_encoder(
        model_spec: ModelSpec,
        revision: str,
        device: str,
        max_sequence_length: int,
    ) -> CountingEncoder:
        return encoder

    monkeypatch.setattr(batch, "find_model", lambda model_id: spec)
    monkeypatch.setattr(batch, "create_encoder", create_fixture_encoder)
    settings = InferenceSettings(
        model_id="qwen3",
        embedding_directory=tmp_path / "embeddings",
        batch_size=2,
    )
    first = batch.build_embeddings(settings, database_settings)
    assert first.station_count == 2
    assert sum(len(call) for call in encoder.document_calls) == 2

    second = batch.build_embeddings(settings, database_settings)
    assert second.station_count == 2
    assert sum(len(call) for call in encoder.document_calls) == 2

    write_source(source_path, "rock", "blues")
    initialize_catalog(database_settings, refresh=True)
    third = batch.build_embeddings(settings, database_settings)
    assert third.station_count == 2
    assert sum(len(call) for call in encoder.document_calls) == 3

    artifact = EmbeddingArtifact(tmp_path / "embeddings" / "qwen3.npz")
    assert len(artifact.manifest.document_hashes) == 2
    assert artifact.document_hashes["second"] == third.document_hashes[1]
