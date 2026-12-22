# Image Search Tool

A self-hosted image search application using prompt-ensembled CLIP embeddings, multi-view image indexing, hybrid OCR/filename reranking, EXIF year filtering, folder scoping, and reverse image search, backed by ChromaDB.

## Security setup (required)

The API is protected by a shared API key. The server fails closed: API requests return `503` until `IMAGE_SEARCH_API_KEY` is configured, and `401` for missing or incorrect keys. Never commit the key to source control.

### Linux/macOS

```bash
export IMAGE_SEARCH_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
# Optional: restrict access to specific folders (omit or use * for all available roots)
# export IMAGE_SEARCH_ALLOWED_ROOTS="$HOME/Pictures"
uvicorn main:app --host 127.0.0.1 --port 8000
```

### Windows PowerShell

```powershell
$env:IMAGE_SEARCH_API_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"
# Optional: restrict access to specific folders (omit or use * for all drives)
# $env:IMAGE_SEARCH_ALLOWED_ROOTS = "$HOME\Pictures;D:\Photos"
uvicorn main:app --host 127.0.0.1 --port 8000
```

### Windows Command Prompt (CMD)

```bat
set IMAGE_SEARCH_API_KEY=your-secret-key
set IMAGE_SEARCH_ALLOWED_ROOTS=
uvicorn main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`, enter the key in the **Local API key** panel, and click **Connect**. The browser stores it in `sessionStorage` for the current tab session. API clients must send `X-API-Key`.

### Optional environment variables

- `IMAGE_SEARCH_ALLOWED_ROOTS`: List of permitted roots separated by the platform path separator (`:` on Linux/macOS, `;` on Windows). If omitted or set to `*`, all available local drives/roots are permitted. Set it to specific directories in shared or cloud deployments to restrict indexing and image retrieval.
- `IMAGE_SEARCH_MODEL`: Embedding model ID (default: `clip-ViT-B-32`, loaded offline-first when cached). Experimental alternative: `google/siglip2-so400m-patch14-384` (1152-dim, stored in its own separate versioned ChromaDB collection). `google/embeddinggemma-2` is reserved for separate text-only evaluation and cannot be mixed with visual collections.
- `IMAGE_SEARCH_NUM_VIEWS`: Independent views stored per image (`1` = global padded, `2` = global + center [default], `4` = global + center + directional crops for wide/tall images).
- `IMAGE_SEARCH_VIEW_AGG`: Multi-view aggregation mode (`max` [default] or `weighted`).
- `IMAGE_SEARCH_RETRIEVAL_MODE`: Hybrid fusion mode (`rrf` [default], `weighted`, or `vector`).
- `IMAGE_SEARCH_RRF_K`: Reciprocal Rank Fusion constant (default: `60`).
- `IMAGE_SEARCH_RERANK`: Set to `1` to enable the optional second-stage exact multi-view visual reranker over top candidates (default: `0`).
- `MEDIA_INDEX_DB_PATH`: Path to the persistent SQLite media registry, independent OCR cache, and FTS5 lexical index (default: `./media_index.db`).
- `MAX_UPLOAD_BYTES`: Maximum reverse-search upload size in bytes (default `10485760`, i.e. 10 MiB). Search results are limited to `100`.

### Resource requirements and fallback behaviour

- **`clip-ViT-B-32` (default):** ~1.0 GB RAM on CPU (~0.8 GB VRAM on GPU). Already cached locally; loads with `local_files_only=True` first to avoid network timeouts.
- **`google/siglip2-so400m-patch14-384` (experimental):** Recommended GPU with 4–6 GB VRAM (`fp16`) or 8+ GB RAM on CPU. Fails clearly with guidance if not cached locally and offline.
- **Model migration safety:** Each model/preprocessing/dimension tuple uses its own versioned collection (`img_<model>_p<preproc>_d<dim>`). Existing legacy `images_collection` data is never deleted or overwritten.
- **OCR fallback:** If `opencv-python` is unavailable (e.g. minimal Docker image), `OCRService` falls back gracefully to PIL RGB input. If Tesseract is missing, OCR returns empty text without failing indexing.

## Deploying on Render

When deploying with [Dockerfile](Dockerfile) or [Procfile](Procfile), local shell variables do not carry over to the cloud container:

1. In the **Render Dashboard**, open your service → **Environment** → **Environment Variables**.
2. Add `IMAGE_SEARCH_API_KEY` with a strong random secret (for example generated via `python -c "import secrets; print(secrets.token_urlsafe(32))"`).
3. Recommended: set `IMAGE_SEARCH_ALLOWED_ROOTS` to the image folder inside your container or Render Persistent Disk (e.g. `/app/images` or `/var/data/images`).
4. Save and redeploy, then open the Render URL and authenticate with that key in the **Local API key** box.

> **Note:** A service running on Render executes inside a Linux container and cannot access local drives on your PC (such as `D:\...` or `C:\Users\...`). Images indexed or served on Render must live inside the container or an attached Persistent Disk.

## Features

- **Prompt-ensembled semantic search**: Encodes text queries across multiple photo/screenshot CLIP prompt templates and supports `-term` exclusions (e.g., `nebula -screenshot`).
- **Multi-view image embeddings**: Indexes aspect-preserving padded global views, center crops, and directional crops for wide/tall images.
- **Two-stage hybrid reranking**: Over-fetches semantic candidates, injects strong OCR and filename/path token matches, and fuses visual, OCR, and filename signals (`Visual`, `OCR`, `Filename` badges).
- **Reverse image search**: Uses multi-view + horizontal-flip test-time augmentation and aspect-ratio matching to find visually similar images.
- **OCR preprocessing & boost**: Optional Tesseract OCR extraction (`skip_ocr=false`) with EXIF rotation fix, upscaling for small text, dark-mode inversion, and CLAHE contrast enhancement.
- **Database management & folder filtering**: Replace existing index on scan (`replace_existing`), clear the database (`POST /clear`), and filter searches by indexed folder or EXIF capture year (`DateTimeOriginal` / `DateTime`).
- **Broad format support**: Indexes `.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`, `.tif`, `.tiff`, `.webp`, `.heic`, and `.heif`, with automatic JPEG streaming for TIFF/BMP/HEIC/HEIF previews.
- **Windows-friendly path handling**: Automatically strips surrounding quotes from *"Copy as path"* and handles `file:///` URIs.

## Installation

```bash
pip install -r requirements.txt
```

Install Tesseract OCR separately if OCR is needed (Windows default `C:\Program Files\Tesseract-OCR\tesseract.exe` is auto-detected; [Dockerfile](Dockerfile) installs `tesseract-ocr` automatically).

## Run

Configure the environment variables above, then run:

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

Avoid `--host 0.0.0.0` unless remote access is intentional and protected by HTTPS, firewall rules, and a trusted gateway.

## API endpoints

Every API endpoint requires `X-API-Key: <configured-key>`.

- `POST /index`: JSON body `{"directory": "/path/to/images", "skip_ocr": false, "replace_existing": false}`; starts incremental background indexing (prefetched bounded queue + separate OCR pool).
- `POST /index/cancel`: Requests cooperative cancellation of the active indexing job.
- `POST /clear`: Clears the active versioned ChromaDB collection and SQLite registry/FTS5 index (preserves cached OCR by content hash and never touches legacy collections).
- `GET /status`: Indexing progress, throughput, skipped/deleted/failed counts, active model/collection, persisted unique media counts, and indexed folder counts.
- `GET /models`: Lists supported embedding models, resource hints, active model, and collection metadata.
- `GET /registry/check`: Runs consistency verification across the SQLite media registry, FTS5 table, and ChromaDB vector collection.
- `GET /search?query=...&top_k=20&year=2023&folder=...`: Hybrid multi-view vector + SQLite FTS5 BM25 search fused via Reciprocal Rank Fusion (RRF); `top_k` is limited to 1–100.
- `POST /search_image?top_k=20&year=2023&folder=...`: Reverse image search using multi-view + flip TTA embeddings; upload size is limited.
- `GET /image?path=...`: Serves supported images only when inside an allowed root and present in the index.

## State and storage

- ChromaDB persists versioned model collections in `./chroma_db` by default.
- SQLite persists `media_registry`, independent `ocr_cache` (keyed by content hash), `media_fts` (FTS5 BM25), and `index_runs` in `./media_index.db` by default.
- Treat both stores as private because they contain image paths, OCR text, and derived metadata/embeddings. Do not commit them.

## Benchmarks

```bash
python benchmarks/benchmark.py --mode baseline
python benchmarks/benchmark.py --mode suite
```

## Tests

```bash
pip install pytest httpx
python -m pytest -v
```
