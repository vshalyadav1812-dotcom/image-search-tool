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
- `IMAGE_SEARCH_MODEL`: Sentence Transformers CLIP model name (default: `clip-ViT-B-32`, loaded offline-first when cached). If switching to a model with a different embedding dimension, clear or replace the database before re-indexing.
- `MAX_UPLOAD_BYTES`: Maximum reverse-search upload size in bytes (default `10485760`, i.e. 10 MiB). Search results are limited to `100`.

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

- `POST /index`: JSON body `{"directory": "/path/to/images", "skip_ocr": false, "replace_existing": false}`; starts background indexing.
- `POST /clear`: Clears all records from the ChromaDB collection.
- `GET /status`: Indexing progress, persisted record counts, indexed folder counts, and last error/completion message.
- `GET /search?query=...&top_k=20&year=2023&folder=...`: Hybrid semantic + lexical search; `top_k` is limited to 1–100.
- `POST /search_image?top_k=20&year=2023&folder=...`: Reverse image search using multipart form data; upload size is limited.
- `GET /image?path=...`: Serves supported images only when inside an allowed root and present in the index.

## State and storage

ChromaDB persists its index in `./chroma_db` by default. Treat it as private because it contains image paths and derived metadata/embeddings. Back it up if needed and do not commit it.

## Tests

```bash
pip install pytest httpx
python -m pytest -v
```
