from heapq import nsmallest
from threading import Lock

import numpy as np

from come_a_little_bit_closer.data.genre_matching import GenreMatcher
from come_a_little_bit_closer.data.schemas import Station
from come_a_little_bit_closer.geometry.distances import (
    cosine_similarities,
    haversine_distances,
    spherical_vectors,
)
from come_a_little_bit_closer.geometry.schemas import (
    Coordinates,
    EmbeddingMatrix,
    EmbeddingVector,
    ScoreVector,
)
from come_a_little_bit_closer.models.artifacts import (
    EmbeddingArtifact,
    read_artifact_manifest,
)
from come_a_little_bit_closer.models.catalog import find_model, model_specs
from come_a_little_bit_closer.models.encoder import inference_installed
from come_a_little_bit_closer.models.factory import create_encoder
from come_a_little_bit_closer.models.schemas import (
    EmbeddingManifest,
    ModelEncoder,
    ModelStatus,
)
from come_a_little_bit_closer.projection.clustering import (
    cluster_embeddings,
    describe_clusters,
)
from come_a_little_bit_closer.projection.pca import ProjectionFrame
from come_a_little_bit_closer.projection.schemas import (
    EmbeddingProjection,
    ProjectionCluster,
    ProjectionPoint,
    ProjectionQuery,
)
from come_a_little_bit_closer.storage.catalog import StationCatalog
from come_a_little_bit_closer.storage.vector_index import DuckDBVectorIndex
from come_a_little_bit_closer.web.metrics import comparison_metrics
from come_a_little_bit_closer.web.schemas import (
    Neighbor,
    SearchParameters,
    SearchResult,
    WebSettings,
)


class Retriever:
    def __init__(self, settings: WebSettings) -> None:
        self.settings = settings
        self.catalog = StationCatalog(settings.database.database_path)
        self.stats = self.catalog.stats()
        self.stations = self.catalog.stations()
        self.catalog_ids = {station.station_id for station in self.stations}
        self.genre_matcher = GenreMatcher(settings.genre_vocabulary_path, self.stations)
        self.corpora: dict[str, EmbeddingMatrix] = {}
        self.artifact_headers: dict[str, tuple[EmbeddingManifest, frozenset[str]]] = {}
        self.encoders: dict[str, ModelEncoder] = {}
        self.projections: dict[str, ProjectionFrame] = {}
        self.cluster_labels: dict[str, dict[str, int]] = {}
        self.cluster_descriptions: dict[str, list[ProjectionCluster]] = {}
        self.vector_indexes: dict[str, DuckDBVectorIndex | None] = {}
        self.model_lock = Lock()

    def close(self) -> None:
        with self.model_lock:
            for index in self.vector_indexes.values():
                if index is not None:
                    index.close()
            self.vector_indexes.clear()

    def artifact_header(
        self, model_id: str
    ) -> tuple[EmbeddingManifest, frozenset[str]]:
        with self.model_lock:
            if model_id not in self.artifact_headers:
                artifact_path = self.settings.embedding_directory / f"{model_id}.npz"
                if not artifact_path.is_file():
                    raise ValueError(f"No embedding cache exists for {model_id}.")
                manifest, station_ids = read_artifact_manifest(artifact_path)
                self.artifact_headers[model_id] = (
                    manifest,
                    frozenset(station_ids),
                )
            return self.artifact_headers[model_id]

    def embedding_station_ids(self, model_id: str) -> frozenset[str]:
        artifact_path = self.settings.embedding_directory / f"{model_id}.npz"
        if not artifact_path.is_file():
            return frozenset()
        return self.artifact_header(model_id)[1]

    def embedding_manifest(self, model_id: str) -> EmbeddingManifest:
        return self.artifact_header(model_id)[0]

    def models(self) -> list[ModelStatus]:
        catalog_count = len(self.stations)
        statuses = [
            ModelStatus(
                model_id="spherical",
                label="Spherical coordinates · control",
                available=True,
                description=(
                    "Unit-vector coordinate cosine. Its ranking agrees with Haversine "
                    "by construction; no learned encoder is used."
                ),
                embedded_stations=catalog_count,
                catalog_stations=catalog_count,
            )
        ]
        for spec in model_specs():
            artifact_path = self.settings.embedding_directory / f"{spec.model_id}.npz"
            embedded_stations = 0
            checkpoint_matches = False
            if artifact_path.is_file():
                manifest, station_ids = self.artifact_header(spec.model_id)
                embedded_stations = len(set(station_ids) & self.catalog_ids)
                checkpoint_matches = (
                    manifest.checkpoint == spec.checkpoint
                    and manifest.revision == spec.revision
                )
            available = (
                spec.text_supported
                and checkpoint_matches
                and embedded_stations > 0
                and inference_installed()
            )
            statuses.append(
                ModelStatus(
                    model_id=spec.model_id,
                    label=spec.label,
                    available=available,
                    description=spec.description,
                    embedded_stations=embedded_stations,
                    catalog_stations=catalog_count,
                )
            )
        return statuses

    def model_vectors(
        self,
        parameters: SearchParameters,
        stations: list[Station],
        positions: list[int],
    ) -> tuple[EmbeddingVector, EmbeddingMatrix]:
        spec = find_model(parameters.model)
        with self.model_lock:
            if spec.model_id not in self.encoders:
                artifact_path = (
                    self.settings.embedding_directory / f"{spec.model_id}.npz"
                )
                artifact = EmbeddingArtifact(artifact_path)
                if (
                    artifact.manifest.checkpoint != spec.checkpoint
                    or artifact.manifest.revision != spec.revision
                ):
                    raise ValueError(
                        "Embedding cache uses a different checkpoint revision."
                    )
                station_ids = [stations[position].station_id for position in positions]
                vectors = artifact.select(station_ids)
                encoder = create_encoder(
                    artifact.manifest.encoder_settings or spec,
                    artifact.manifest.revision,
                    self.settings.query_device,
                    artifact.manifest.max_sequence_length,
                )
                self.corpora[spec.model_id] = vectors
                self.encoders[spec.model_id] = encoder
            encoder = self.encoders[spec.model_id]
            vectors = self.corpora[spec.model_id]
        query_text = (
            f"{parameters.query}\nOrigin latitude: {parameters.latitude:.5f}\n"
            f"Origin longitude: {parameters.longitude:.5f}"
        )
        return encoder.query(query_text), vectors

    def vector_index(
        self, model_id: str, positions: list[int], vectors: EmbeddingMatrix
    ) -> DuckDBVectorIndex | None:
        if model_id == "spherical" or not self.settings.use_hnsw:
            return None
        with self.model_lock:
            if model_id not in self.vector_indexes:
                self.vector_indexes[model_id] = DuckDBVectorIndex.build(
                    positions, vectors
                )
            return self.vector_indexes[model_id]

    def projection_frame(
        self, model_id: str, positions: list[int], vectors: EmbeddingMatrix
    ) -> ProjectionFrame:
        with self.model_lock:
            if model_id not in self.projections:
                corpus_stations = [self.stations[position] for position in positions]
                frame = ProjectionFrame(vectors)
                labels = cluster_embeddings(vectors, self.settings.projection)
                descriptions = describe_clusters(corpus_stations, labels)
                self.cluster_labels[model_id] = {
                    station.station_id: int(labels[position])
                    for position, station in enumerate(corpus_stations)
                }
                self.cluster_descriptions[model_id] = descriptions
                self.projections[model_id] = frame
            return self.projections[model_id]

    def search(self, parameters: SearchParameters) -> SearchResult:
        matching_models = [
            model for model in self.models() if model.model_id == parameters.model
        ]
        if not matching_models:
            raise ValueError(f"Unknown embedding model: {parameters.model}")
        model = matching_models[0]
        selection = self.genre_matcher.resolve(parameters.query, parameters.genre)
        stations = self.stations
        embedded_ids = (
            frozenset()
            if model.model_id == "spherical"
            else self.embedding_station_ids(model.model_id) & self.catalog_ids
        )
        scored_positions: list[int] | None = None
        if model.available:
            if model.model_id == "spherical":
                scored_positions = list(range(len(stations)))
            else:
                scored_positions = [
                    position
                    for position, station in enumerate(stations)
                    if station.station_id in embedded_ids
                ]
        geographic_positions = (
            scored_positions
            if scored_positions is not None
            else list(range(len(stations)))
        )
        candidate_positions = [
            position
            for position in geographic_positions
            if selection.source == "none"
            or any(
                tag in selection.station_tags for tag in stations[position].genre_tags
            )
        ]
        result = SearchResult(
            origin=Coordinates(
                latitude=parameters.latitude, longitude=parameters.longitude
            ),
            query=parameters.query,
            genre=selection.genre,
            genre_selection=selection,
            model_id=model.model_id,
            model_label=model.label,
            model_description=model.description,
            is_learned=model.model_id != "spherical",
            eligible_stations=len(candidate_positions),
            embedded_stations=(
                len(stations) if model.model_id == "spherical" else len(embedded_ids)
            ),
            catalog_stations=len(stations),
            overlap_at_k=0,
            geographic_neighbors=[],
            embedding_neighbors=[],
            model_available=model.available,
        )
        if not stations:
            result.message = "The station catalog is empty."
            return result
        if not candidate_positions:
            result.message = (
                "No stations match the requested genre tag in this snapshot."
            )
        locations = np.asarray(
            [
                [station.coordinates.latitude, station.coordinates.longitude]
                for station in stations
            ],
            dtype=np.float64,
        )
        origin = np.asarray(
            [parameters.latitude, parameters.longitude], dtype=np.float64
        )
        distances = haversine_distances(origin, locations, self.settings.geometry)
        geographic_order = nsmallest(
            parameters.limit,
            candidate_positions,
            key=lambda position: (distances[position], stations[position].station_id),
        )
        if scored_positions is None:
            result.geographic_neighbors = [
                make_neighbor(stations[position], position, distances, None)
                for position in geographic_order
            ]
            result.metrics = comparison_metrics(
                result.geographic_neighbors, [], [], selection
            )
            result.message = "This model has no usable embedding cache yet. " + (
                model.description
            )
            return result

        if model.model_id == "spherical":
            query_vector = spherical_vectors(origin[np.newaxis, :])[0]
            scored_vectors = spherical_vectors(locations)
        else:
            query_vector, scored_vectors = self.model_vectors(
                parameters, stations, scored_positions
            )
        index = self.vector_index(model.model_id, scored_positions, scored_vectors)
        scored_index = {
            position: vector_row for vector_row, position in enumerate(scored_positions)
        }
        raw_candidates = (
            index.nearest(query_vector, parameters.limit)
            if index is not None
            else scored_positions
        )
        similarities = np.full(len(stations), -np.inf, dtype=np.float64)
        same_pool = len(candidate_positions) == len(scored_positions)
        if index is None or same_pool:
            similarities[scored_positions] = cosine_similarities(
                query_vector, scored_vectors
            )
        else:
            score_positions = sorted(set(candidate_positions) | set(raw_candidates))
            selected_vectors = scored_vectors[
                [scored_index[position] for position in score_positions]
            ]
            similarities[score_positions] = cosine_similarities(
                query_vector, selected_vectors
            )
        unfiltered_order = self.cosine_order(
            raw_candidates, similarities, parameters.limit
        )
        result.unfiltered_embedding_ranking = (
            "duckdb_hnsw" if index is not None else "exact_cosine"
        )
        if selection.source == "none" or (same_pool and index is None):
            embedding_order = unfiltered_order
            result.embedding_ranking = result.unfiltered_embedding_ranking
        else:
            embedding_order = self.cosine_order(
                candidate_positions, similarities, parameters.limit
            )
            if embedding_order:
                result.embedding_ranking = "exact_cosine"
        result.geographic_neighbors = [
            make_neighbor(stations[position], position, distances, similarities)
            for position in geographic_order
        ]
        result.embedding_neighbors = [
            make_neighbor(stations[position], position, distances, similarities)
            for position in embedding_order
        ]
        result.unfiltered_embedding_neighbors = [
            make_neighbor(stations[position], position, distances, similarities)
            for position in unfiltered_order
        ]
        result.metrics = comparison_metrics(
            result.geographic_neighbors,
            result.embedding_neighbors,
            result.unfiltered_embedding_neighbors,
            selection,
        )
        result.overlap_at_k = (
            len(set(geographic_order) & set(embedding_order)) / len(geographic_order)
            if geographic_order
            else 0
        )
        frame = self.projection_frame(
            parameters.model, scored_positions, scored_vectors
        )
        projected_candidates = frame.projected_corpus[
            [scored_index[position] for position in candidate_positions]
        ]
        projected_query = frame.transform(query_vector[np.newaxis, :])[0]
        geographic_ranks = {
            position: rank + 1 for rank, position in enumerate(geographic_order)
        }
        embedding_ranks = {
            position: rank + 1 for rank, position in enumerate(embedding_order)
        }
        result.projection = EmbeddingProjection(
            description=(
                f"PCA of {model.label}. Basis fitted to the embedded station corpus; "
                "three-dimensional projection does not determine retrieval rank. "
                "Cluster colors come from native-space spherical k-means; "
                "tag labels describe clusters and are not ground truth."
            ),
            explained_variance_ratio=frame.variance_ratio,
            query=ProjectionQuery(
                x=projected_query[0], y=projected_query[1], z=projected_query[2]
            ),
            clusters=self.cluster_descriptions[parameters.model],
            frame_center=ProjectionQuery(
                x=frame.center[0], y=frame.center[1], z=frame.center[2]
            ),
            frame_radius=frame.radius,
            points=[
                ProjectionPoint(
                    station_id=stations[position].station_id,
                    name=stations[position].name,
                    country_code=stations[position].country_code,
                    stream_url=stations[position].stream_url,
                    latitude=stations[position].coordinates.latitude,
                    longitude=stations[position].coordinates.longitude,
                    x=projected_candidates[candidate_index, 0],
                    y=projected_candidates[candidate_index, 1],
                    z=projected_candidates[candidate_index, 2],
                    cluster_id=self.cluster_labels[parameters.model][
                        stations[position].station_id
                    ],
                    distance_km=distances[position],
                    similarity=similarities[position],
                    geographic_rank=geographic_ranks.get(position),
                    embedding_rank=embedding_ranks.get(position),
                )
                for candidate_index, position in enumerate(candidate_positions)
            ],
        )
        return result

    def cosine_order(
        self, positions: list[int], similarities: ScoreVector, limit: int
    ) -> list[int]:
        return nsmallest(
            limit,
            positions,
            key=lambda position: (
                -similarities[position],
                self.stations[position].station_id,
            ),
        )


def make_neighbor(
    station: Station,
    position: int,
    distances: ScoreVector,
    similarities: ScoreVector | None,
) -> Neighbor:
    return Neighbor(
        station_id=station.station_id,
        name=station.name,
        country_code=station.country_code,
        latitude=station.coordinates.latitude,
        longitude=station.coordinates.longitude,
        distance_km=float(distances[position]),
        similarity=float(similarities[position]) if similarities is not None else None,
        genre_tags=station.genre_tags,
        stream_url=station.stream_url,
    )
