from logging import getLogger
from threading import Lock
from typing import cast

import duckdb
import numpy as np
from beartype import beartype
from jaxtyping import jaxtyped

from come_a_little_bit_closer.geometry.schemas import EmbeddingMatrix, EmbeddingVector


class DuckDBVectorIndex:
    def __init__(self, connection: duckdb.DuckDBPyConnection, dimensions: int) -> None:
        self.connection = connection
        self.lock = Lock()
        self.nearest_sql = f"""
            SELECT station_position FROM vectors
            ORDER BY array_cosine_distance(embedding, ?::FLOAT[{dimensions}])
            LIMIT ?
        """

    @classmethod
    @jaxtyped(typechecker=beartype)
    def build(
        cls, positions: list[int], vectors: EmbeddingMatrix
    ) -> "DuckDBVectorIndex | None":
        assert len(positions) == len(vectors)
        dimensions = vectors.shape[1]
        connection = duckdb.connect(
            config={"threads": 4, "late_materialization_max_rows": 0}
        )
        try:
            try:
                connection.load_extension("vss")
            except duckdb.IOException as error:
                getLogger(__name__).warning(
                    "DuckDB VSS is unavailable. Using exact cosine. %s", error
                )
                connection.close()
                return None
            connection.register(
                "matrix_columns", np.ascontiguousarray(vectors.T, dtype=np.float32)
            )
            connection.register(
                "catalog_positions", np.asarray(positions, dtype=np.int32)
            )
            connection.execute("""
                CREATE TABLE vectors AS
                SELECT catalog_positions.column0 AS station_position,
                       array_value(*COLUMNS(matrix_columns.*)) AS embedding
                FROM matrix_columns POSITIONAL JOIN catalog_positions
            """)
            connection.unregister("matrix_columns")
            connection.unregister("catalog_positions")
            connection.execute(
                "CREATE INDEX vectors_hnsw ON vectors USING HNSW (embedding) "
                "WITH (metric = 'cosine')"
            )
        except BaseException:
            connection.close()
            raise
        return cls(connection, dimensions)

    @jaxtyped(typechecker=beartype)
    def nearest(self, query: EmbeddingVector, limit: int) -> list[int]:
        with self.lock:
            rows = self.connection.execute(
                self.nearest_sql, [query.tolist(), limit]
            ).fetchall()
        return [cast(int, row[0]) for row in rows]

    def close(self) -> None:
        with self.lock:
            self.connection.close()
