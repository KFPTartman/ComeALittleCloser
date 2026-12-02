import argparse
from datetime import UTC, datetime
from importlib.metadata import version

import numpy as np

from come_a_little_bit_closer.data.documents import (
    station_document,
    station_document_hashes,
)
from come_a_little_bit_closer.models.artifacts import EmbeddingArtifact, save_embeddings
from come_a_little_bit_closer.models.catalog import find_model, model_specs
from come_a_little_bit_closer.models.factory import create_encoder
from come_a_little_bit_closer.models.schemas import (
    EmbeddingManifest,
    InferenceSettings,
    ModelSpec,
)
from come_a_little_bit_closer.storage.catalog import StationCatalog, initialize_catalog
from come_a_little_bit_closer.storage.schemas import DatabaseSettings


def artifact_matches(
    artifact: EmbeddingArtifact, spec: ModelSpec, settings: InferenceSettings
) -> bool:
    manifest = artifact.manifest
    return (
        manifest.model_id == spec.model_id
        and manifest.checkpoint == spec.checkpoint
        and manifest.revision == spec.revision
        and manifest.max_sequence_length == settings.max_sequence_length
    )


def build_embeddings(
    settings: InferenceSettings,
    database_settings: DatabaseSettings | None = None,
) -> EmbeddingManifest:
    database = database_settings or DatabaseSettings()
    stats = initialize_catalog(database)
    stations = StationCatalog(database.database_path).stations()
    spec = find_model(settings.model_id)
    if not spec.text_supported:
        raise ValueError(f"{spec.label} has no verified text embedding pipeline yet.")
    revision = spec.revision
    if revision is None:
        raise ValueError("An immutable checkpoint revision must be configured first.")
    artifact_path = settings.embedding_directory / f"{spec.model_id}.npz"
    document_hashes = station_document_hashes(stations)
    vectors_by_id: dict[str, np.ndarray] = {}
    if settings.incremental and artifact_path.is_file():
        existing = EmbeddingArtifact(artifact_path)
        if artifact_matches(existing, spec, settings):
            reusable_ids = existing.reusable_ids(document_hashes, settings.trust_legacy)
            for station_id in reusable_ids:
                vectors_by_id[station_id] = existing.embeddings[
                    existing.positions[station_id]
                ]
        else:
            print(
                f"{spec.label}: existing cache is incompatible; rebuilding.",
                flush=True,
            )
    pending = [
        station for station in stations if station.station_id not in vectors_by_id
    ]
    reused_count = len(stations) - len(pending)
    if pending:
        encoder = create_encoder(
            spec, revision, settings.device, settings.max_sequence_length
        )
        pending_embeddings = encoder.documents(
            [station_document(station) for station in pending], settings.batch_size
        )
        for position, station in enumerate(pending):
            vectors_by_id[station.station_id] = pending_embeddings[position]
    ordered_ids = [station.station_id for station in stations]
    embeddings = np.asarray(
        [vectors_by_id[station_id] for station_id in ordered_ids], dtype=np.float64
    )
    manifest = EmbeddingManifest(
        model_id=spec.model_id,
        checkpoint=spec.checkpoint,
        revision=revision,
        source_sha256=stats.source_sha256,
        station_count=len(stations),
        dimensions=embeddings.shape[1],
        created_at=datetime.now(UTC).isoformat(),
        document_hashes=[document_hashes[station_id] for station_id in ordered_ids],
        max_sequence_length=settings.max_sequence_length,
        sentence_transformers_version=version("sentence-transformers"),
        encoder_settings=spec,
    )
    save_embeddings(
        artifact_path,
        ordered_ids,
        embeddings,
        manifest,
    )
    print(
        f"{spec.label}: reused {reused_count}, embedded {len(pending)}, "
        f"total {len(ordered_ids)} stations.",
        flush=True,
    )
    print(manifest.model_dump_json(indent=2), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cache frozen station text embeddings."
    )
    parser.add_argument("--model", default="qwen3")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--ampere", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-incremental", action="store_true")
    parser.add_argument("--no-trust-legacy", action="store_true")
    arguments = parser.parse_args()
    settings = InferenceSettings(
        model_id=arguments.model,
        device="cuda" if arguments.ampere else "cpu",
        batch_size=arguments.batch_size,
        incremental=not arguments.no_incremental,
        trust_legacy=not arguments.no_trust_legacy,
    )
    if arguments.all:
        for spec in model_specs():
            if not spec.text_supported:
                continue
            print(f"=== {spec.label} ===", flush=True)
            build_embeddings(settings.model_copy(update={"model_id": spec.model_id}))
    else:
        build_embeddings(settings)


if __name__ == "__main__":
    main()
