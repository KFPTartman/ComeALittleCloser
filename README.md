# Come A Little Bit Closer

A radio explorer and research codebase comparing geographic and embedding neighborhoods. FastAPI and DuckDB serve a full-screen HTMX/Canvas globe and a three-dimensional PCA view. The five text baselines are Qwen3, BGE-M3, multilingual E5, EmbeddingGemma 2, and CLAP's text tower.

**Team progress (2026-11-04):** see [docs/PROGRESS.md](docs/PROGRESS.md) for a plain-language summary of the layer-wise probe, reflected-geography and fix results (each frozen and tested once on held-out cities), the fix's baselines, the fresh-towns test (frozen and tested once on 32,148 new towns), figures, and next steps.

## Run the demo on a new machine

### Start with the globe and coordinate control

Install Git and uv. The commands fetch Python 3.12 and a live station catalog. The coordinate control runs on a CPU and needs no model weights. [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git clone https://github.com/afrenkai/ComeALittleCloser.git
cd ComeALittleCloser
uv python install 3.12
uv sync --locked --no-group cpu
uv run --locked --no-group cpu -m come_a_little_bit_closer.data.radio_browser
uv run --locked --no-group cpu uvicorn come_a_little_bit_closer.web.app:create_app --factory --host 127.0.0.1 --port 8765
```

Open the [local explorer](http://127.0.0.1:8765/). Enter `nearest rock station`, choose **Spherical coordinates · control**, and click an empty spot on the globe to set the origin. You can also enter latitude `40.73` and longitude `-73.99` under **Origin & filters**, then click **Explore**. The results drawer shows both rankings and their geographic distances by rank. In the coordinate control, the two rankings generally agree. Try **Embedding** to rotate the 3D PCA plot or **Aa** to toggle the top station names. Hover over a bar or station to highlight it across the rankings and active view. Click a station to stream audio from its provider.

For a shared demo catalog, copy `data/processed/stations.duckdb` from a collaborator and skip the live fetch. A standalone snapshot at `data/raw/radio-browser-geolocated.json` also works. The server builds the database on startup when needed. The fetch command saves metadata and a checksum next to the snapshot and backs up an existing snapshot under `data/raw/snapshots/`. These files are outside Git.

### Enable a learned model and DuckDB HNSW

Stop the server with Ctrl+C. Install the default CPU environment and DuckDB's VSS extension. Then copy a matching `data/processed/embeddings/<model>.npz` from a collaborator, or use the Qwen3 build command below to create one for your local catalog. A copied cache saves station embedding time. The first learned query still needs the cache's pinned model checkpoint, which it downloads if missing.

```bash
uv sync --locked
uv run --locked python -c "import duckdb; duckdb.install_extension('vss')"
# Run this line only if you need to generate the Qwen3 cache locally.
uv run --locked -m come_a_little_bit_closer.models.batch --model qwen3
uv run --locked uvicorn come_a_little_bit_closer.web.app:create_app --factory --host 127.0.0.1 --port 8765
```

Choose the learned representation and try `stations around Houston` to see **DuckDB HNSW · approximate** in the embedding ranking. With a genre filter, the main list uses exact cosine over eligible stations, and **Before genre filtering** shows the approximate unfiltered ranking. The first learned search per representation and server process builds the read-only HNSW index in memory from cached vectors for stations in the current catalog. Subsequent searches reuse it. If the VSS extension is unavailable, the server uses exact cosine. Set `CLOSER_USE_HNSW=false` when launching to select exact cosine explicitly. [DuckDB VSS](https://duckdb.org/docs/current/core_extensions/vss)

Build additional caches with `--model bge-m3`, `--model e5`, `--model embeddinggemma`, or `--model clap`, or use `--all`. Builds reuse vectors by station ID and document hash. Use `--no-trust-legacy` to re-embed legacy caches that lack document hashes. Restart the server after refreshing the catalog or embedding files. The drawer shows embedding coverage when the cache only contains some catalog stations. A full build can take a long time on CPU. [Ampere batch setup](ops/README.md)

The live demo catalog changes over time. Restore the recorded snapshot and outputs when reproducing a frozen experiment.

## Genre and distance

For `nearest rock station`, the query matcher resolves `rock` against the recorded MusicBrainz vocabulary. Both spatial rankings use the same genre-eligible stations: exact catalog tags after case, spacing, hyphen, and ampersand normalization. Longer genre names take precedence over their substrings. Multiple detected genres require an explicit station tag; a contradictory tag is rejected. The detected genre is shown in the result and recomputed for each query.

The main lists compare Haversine and full-dimensional cosine on that shared candidate pool. Mean distance, excess mean distance, and top-k overlap measure spatial ranking. **Unfiltered genre match** measures the fraction of the model's raw top-k stations with matching catalog tags. Its raw neighbors are available under **Before genre filtering**.

An unrecognized genre is shown as **All stations · no genre detected**. A recognized genre with no candidates produces empty spatial rankings. Matching is lexical; it does not infer taxonomy parents, synonyms, negation, or complex intent. The coordinate control uses unit-coordinate vectors rather than a learned encoder.

PCA and deterministic spherical k-means use the full embedded corpus for the selected model, or the full catalog for the coordinate control. The projection frame and cluster colors remain fixed across queries. Cosine retrieval uses original vectors, not projected distances. The globe always displays the full catalog independently of genre eligibility. Natural Earth geometry is unmodified; map colors are schematic.

## Embeddings and hardware

The CPU environment supports all five text encoders. Build one cache with:

```bash
uv run --locked -m come_a_little_bit_closer.models.batch --model qwen3
uv run --locked -m come_a_little_bit_closer.models.inspect
```

GPU use requires the Ampere dependency selection and the explicit `--ampere` command flag:

```bash
UV_PROJECT_ENVIRONMENT=.venv-ampere uv run --locked --no-group cpu --extra ampere -m come_a_little_bit_closer.models.batch --model qwen3 --ampere
```

The Ampere extra selects CUDA 12.9 wheels on Linux, matching the other projects. The CPU path selects CPU-only wheels. GPU jobs use a separate `.venv-ampere` so synchronization cannot replace the running CPU application's dependencies. Environment synchronization remains enabled on every run. Cached checkpoints are pinned in `models/catalog.py`; query encoders reuse the cache's revision and native prompts. Gemma checkpoint access may require the model's access grant.

Artifacts include station IDs, unit vectors, source checksum, checkpoint revision, document format, tokenizer limit, and encoder settings. Qwen/BGE use 1,024 dimensions, E5/Gemma 768, and CLAP 512. Loading rejects incompatible provenance. CLAP audio embeddings, audio-derived genre labels, and human annotation remain pending.

## Experiments

The primary frozen plan is [location-v2](experiments/location-v2.json): five models, 45 genres, twelve origins, and three geographic-block splits. The original six-tag pilot is retained.

- [Protocol](experiments/LOCATION_PROTOCOL.md): probes, controls, counterfactuals, and evaluation.
- [Expanded plan notes](experiments/LOCATION_V2.md): genre coverage and native-query amendment.
- [Findings](experiments/LOCATION_FINDINGS.md) and [run record](experiments/LOCATION_RUNS.md).
- [Explorer development record](experiments/EXPLORER_RUNS.md).
- [Remaining work](TODO.md).

Frozen final-embedding probes, country/global centroid controls, permutations, random features, origin counterfactuals, tokenizer audits, and retrieval evaluation are complete. Audio, human labels, buffered/family splits, and internal-layer probes are pending. Linear recovery does not establish causal use. The new web genre matcher and hardware defaults postdate the recorded experiment; they do not replace its frozen candidate pools or results.

Regenerate the report after restoring its frozen inputs and output files:

```bash
uv run --locked --extra research -m come_a_little_bit_closer.evaluation.location_report --config experiments/location-v2.json
```

Acquisition metadata is in `data/manifest.json`; exact experiment checksums remain in the frozen plans. The live API is not an archive. [Batch execution](ops/README.md) describes the compute-only remote boundary and Ampere commands.

## Development

```bash
uv run --locked ruff check src tests
uv run --locked black --check src tests
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q
node --check src/come_a_little_bit_closer/web/static/explorer.js
uv build --no-sources
```

GitHub checks use CPU workers. Spatial checks validate H3 round trips, antimeridian candidates, exact-distance reranking on a tiny fixture, and both GeoJSON files' checksums, coordinate ranges, and ring closure. The model check constructs a one-layer, 16-dimensional random BERT locally and exercises the production tokenizer, encoder, normalization, and artifact round trip without downloading weights. It is an infrastructure fixture, not a semantic baseline.

The repository uses `master` as its base branch. Create feature branches with `git checkout -b feature-name`. API documentation is served at `/docs`. [Frontend contract](src/come_a_little_bit_closer/web/UI_CONTRACT.md), [vendored assets](src/come_a_little_bit_closer/web/static/vendor/ASSETS.md).

## Paper and formalization

`paper/final.tex` is the full paper draft (sections in `abstract.tex` through `discussion.tex`); `paper/proposal_extended.tex` is the eight-page TMLR proposal; `paper/basic_math.tex` records the mathematical setup. Compile from `paper/` with `pdflatex -interaction=nonstopmode -output-directory=build final.tex`, then `bibtex build/final`, then `pdflatex` twice (latexmk is not installed on BC Andromeda; locally, `latexmk -pdf -outdir=build final.tex` also works).

The Lean 4.19.0 / Mathlib v4.19.0 project formalizes geometry, ranking, losses, projection, eligibility, and evaluation definitions. From `formal/`, run `lake build ComeCloser`; a fresh checkout first needs `lake update` and `lake exe cache get`. These proofs do not verify the numerical solver, learned encoders, or H3 implementation.
