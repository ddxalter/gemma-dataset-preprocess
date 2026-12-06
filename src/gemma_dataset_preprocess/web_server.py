"""Local HTTP server and JSON API for the human handcrafted example studio."""

from __future__ import annotations

import json
import mimetypes
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from pydantic import BaseModel, Field, ValidationError

from gemma_dataset_preprocess.handcraft import (
    SAMPLING_ALGORITHM,
    DatasetCache,
    DatasetSpec,
    HandcraftSubmissionRequest,
    QuickTranslator,
    SubmissionStore,
    discover_style_presets,
    parse_id_spec,
)
from gemma_dataset_preprocess.models import MODEL_PRESETS, SourceRecord
from gemma_dataset_preprocess.validators import validate_translation

DEFAULT_WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_BODY_BYTES = 10 * 1024 * 1024  # 10 MB


class SampleRequest(DatasetSpec):
    """Request body for reproducible random ID sampling."""

    seed: int = Field(default=42)
    count: int = Field(default=5, ge=1, le=100)


class FetchRequest(DatasetSpec):
    """Request body for explicit ID-based record lookup."""

    ids: str | list[str | int] = Field(default="")


class TranslateRequest(BaseModel):
    """Request body for Gemma quick translation of one or more records."""

    records: list[SourceRecord]
    model: str | None = None
    style: str = "casual_ja"
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=64, le=4096)
    enable_thinking: bool = False


class ValidateRequest(BaseModel):
    """Request body for validating edited fields against dataset quality rules."""

    record: SourceRecord
    handcrafted: dict[str, str]


@dataclass
class HandcraftAppContext:
    """Shared application state and pure HTTP router for the handcraft studio."""

    output_dir: Path
    default_dataset: str = "gsm8k"
    default_dataset_config: str | None = "main"
    default_split: str = "train"
    default_style: str = "casual_ja"
    default_model: str = "e2b"
    dataset_cache: DatasetCache = field(default_factory=DatasetCache)
    translator: QuickTranslator | None = None
    store: SubmissionStore | None = None
    styles_dir: Path | None = None
    web_dir: Path = DEFAULT_WEB_DIR
    verbose: bool = False

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        if self.translator is None:
            self.translator = QuickTranslator(default_model=self.default_model)
        if self.store is None:
            self.store = SubmissionStore(self.output_dir)

    @staticmethod
    def _json_response(status: HTTPStatus, payload: Any) -> tuple[HTTPStatus, str, bytes]:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return status, "application/json; charset=utf-8", raw

    @classmethod
    def _error_response(
        cls, status: HTTPStatus, error: str, detail: Any = None
    ) -> tuple[HTTPStatus, str, bytes]:
        payload: dict[str, Any] = {"error": error}
        if detail is not None:
            payload["detail"] = detail
        return cls._json_response(status, payload)

    @classmethod
    def _file_response(cls, file_path: Path) -> tuple[HTTPStatus, str, bytes]:
        if not file_path.is_file():
            return cls._error_response(HTTPStatus.NOT_FOUND, "Not found")
        data = file_path.read_bytes()
        mime, _ = mimetypes.guess_type(str(file_path))
        if file_path.suffix == ".js":
            mime = "application/javascript"
        elif file_path.suffix == ".css":
            mime = "text/css"
        elif file_path.suffix == ".html":
            mime = "text/html"
        content_type = f"{mime or 'application/octet-stream'}; charset=utf-8"
        return HTTPStatus.OK, content_type, data

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[HTTPStatus, str, bytes]:
        """Handle an HTTP request and return (status, content_type, body_bytes)."""
        parsed = urlparse(raw_path)
        path = unquote(parsed.path)
        assert self.translator is not None and self.store is not None

        try:
            if method == "GET":
                return self._handle_get(path)
            if method == "POST":
                return self._handle_post(path, body_bytes)
            return self._error_response(
                HTTPStatus.METHOD_NOT_ALLOWED, f"Method '{method}' not allowed."
            )
        except ValidationError as exc:
            return self._error_response(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                "入力データの形式が正しくありません。",
                detail=exc.errors(),
            )
        except (ValueError, FileNotFoundError) as exc:
            return self._error_response(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            return self._error_response(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def _handle_get(self, path: str) -> tuple[HTTPStatus, str, bytes]:
        assert self.translator is not None and self.store is not None

        if path in ("/", "/index.html"):
            return self._file_response(self.web_dir / "index.html")

        if path.startswith("/static/"):
            rel = path.removeprefix("/static/")
            target = (self.web_dir / rel).resolve()
            web_root = self.web_dir.resolve()
            if web_root not in target.parents and target != web_root:
                return self._error_response(HTTPStatus.FORBIDDEN, "Forbidden path")
            return self._file_response(target)

        if path == "/api/config":
            norm_default = DatasetSpec(
                dataset=self.default_dataset,
                dataset_config=self.default_dataset_config,
                split=self.default_split,
            ).normalized()
            return self._json_response(
                HTTPStatus.OK,
                {
                    "datasets": [
                        {
                            "id": "openai/gsm8k",
                            "label": "openai/gsm8k (算数推論)",
                            "configs": ["main", "socratic"],
                            "default_config": "main",
                            "splits": ["train", "test"],
                            "supports_category": False,
                        },
                        {
                            "id": "databricks/databricks-dolly-15k",
                            "label": "databricks/databricks-dolly-15k (指示応答)",
                            "configs": [],
                            "default_config": None,
                            "splits": ["train"],
                            "supports_category": True,
                        },
                        {
                            "id": "__local_jsonl__",
                            "label": "ローカル .jsonl ファイル",
                            "configs": [],
                            "default_config": None,
                            "splits": ["train"],
                            "supports_category": True,
                        },
                    ],
                    "models": [
                        {
                            "id": "e2b",
                            "repo": MODEL_PRESETS["e2b"],
                            "label": "Gemma 4 E2B (高速・省メモリ / 推奨)",
                        },
                        {
                            "id": "e4b",
                            "repo": MODEL_PRESETS["e4b"],
                            "label": "Gemma 4 E4B (高品質)",
                        },
                    ],
                    "styles": discover_style_presets(self.styles_dir),
                    "defaults": {
                        "dataset": norm_default.dataset,
                        "dataset_config": norm_default.dataset_config,
                        "split": norm_default.split,
                        "style": self.default_style,
                        "model": self.default_model,
                        "output_dir": str(self.output_dir),
                    },
                    "engine_status": self.translator.status(),
                    "sampling_algorithm": SAMPLING_ALGORITHM,
                },
            )

        if path == "/api/model/status":
            return self._json_response(HTTPStatus.OK, self.translator.status())

        if path == "/api/submissions":
            summaries = self.store.list_submissions()
            return self._json_response(
                HTTPStatus.OK,
                {
                    "output_dir": str(self.store.output_dir),
                    "examples_jsonl": str(self.store.examples_path),
                    "sessions_jsonl": str(self.store.sessions_path),
                    "submissions": [s.model_dump() for s in summaries],
                },
            )

        if path.startswith("/api/submissions/"):
            sub_id = path.removeprefix("/api/submissions/").strip("/")
            submission = self.store.get_submission(sub_id)
            if submission is None:
                return self._error_response(
                    HTTPStatus.NOT_FOUND, f"Submission '{sub_id}' not found."
                )
            return self._json_response(HTTPStatus.OK, submission.model_dump())

        return self._error_response(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}")

    def _handle_post(self, path: str, body_bytes: bytes) -> tuple[HTTPStatus, str, bytes]:
        assert self.translator is not None and self.store is not None

        if len(body_bytes) > MAX_BODY_BYTES:
            raise ValueError(f"Request body too large (max {MAX_BODY_BYTES} bytes)")
        if body_bytes:
            try:
                body = json.loads(body_bytes.decode("utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON body: {exc}") from exc
            if not isinstance(body, dict):
                raise ValueError("JSON body must be an object.")
        else:
            body = {}

        if path == "/api/dataset/info":
            spec = DatasetSpec.model_validate(body)
            info = self.dataset_cache.get_dataset_info(spec)
            return self._json_response(HTTPStatus.OK, info.model_dump())

        if path == "/api/dataset/sample":
            req = SampleRequest.model_validate(body)
            records, sampling, info = self.dataset_cache.sample_random(
                req, seed=req.seed, count=req.count
            )
            return self._json_response(
                HTTPStatus.OK,
                {
                    "records": [r.model_dump() for r in records],
                    "sampling": sampling.model_dump(),
                    "dataset_info": info.model_dump(),
                },
            )

        if path == "/api/dataset/fetch":
            req = FetchRequest.model_validate(body)
            tokens = parse_id_spec(req.ids)
            if not tokens:
                return self._error_response(
                    HTTPStatus.BAD_REQUEST,
                    "IDを1つ以上指定してください（例: 0, 5, 42 または 0-4）。",
                )
            records, missing, info = self.dataset_cache.fetch_by_ids(req, tokens)
            return self._json_response(
                HTTPStatus.OK,
                {
                    "records": [r.model_dump() for r in records],
                    "requested_ids": tokens,
                    "missing_ids": missing,
                    "dataset_info": info.model_dump(),
                },
            )

        if path == "/api/translate":
            req = TranslateRequest.model_validate(body)
            if not req.records:
                return self._error_response(
                    HTTPStatus.BAD_REQUEST, "翻訳対象のレコードが空です。"
                )
            results = self.translator.translate_records(
                req.records,
                model=req.model,
                style=req.style,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                enable_thinking=req.enable_thinking,
            )
            return self._json_response(
                HTTPStatus.OK,
                {
                    "results": [r.model_dump() for r in results],
                    "engine_status": self.translator.status(),
                },
            )

        if path == "/api/validate":
            req = ValidateRequest.model_validate(body)
            warnings = validate_translation(req.record, req.handcrafted)
            return self._json_response(
                HTTPStatus.OK,
                {
                    "ok": len(warnings) == 0,
                    "warnings": warnings,
                },
            )

        if path == "/api/model/unload":
            status = self.translator.unload()
            return self._json_response(HTTPStatus.OK, {"engine_status": status})

        if path == "/api/submissions":
            req = HandcraftSubmissionRequest.model_validate(body)
            submission, summary = self.store.save_submission(req)
            return self._json_response(
                HTTPStatus.CREATED,
                {
                    "submission": submission.model_dump(),
                    "summary": summary.model_dump(),
                    "files": {
                        "batch_json": summary.file_path,
                        "handcrafted_jsonl": str(self.store.examples_path),
                        "sessions_jsonl": str(self.store.sessions_path),
                    },
                },
            )

        return self._error_response(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}")


class HandcraftHTTPServer(ThreadingHTTPServer):
    """Threaded local HTTP server carrying a HandcraftAppContext."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        context: HandcraftAppContext,
    ) -> None:
        self.context = context
        super().__init__(server_address, HandcraftRequestHandler)


class HandcraftRequestHandler(BaseHTTPRequestHandler):
    """Thin HTTP request handler delegating to HandcraftAppContext.dispatch()."""

    server: HandcraftHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if self.server.context.verbose:
            super().log_message(format, *args)

    def _handle(self, method: str) -> None:
        body = b""
        if method == "POST":
            length_header = self.headers.get("Content-Length", "0").strip()
            try:
                length = int(length_header)
            except ValueError:
                status, ctype, payload = self.server.context._error_response(
                    HTTPStatus.BAD_REQUEST, "Invalid Content-Length header"
                )
                self._write_response(status, ctype, payload)
                return
            if length < 0 or length > MAX_BODY_BYTES:
                status, ctype, payload = self.server.context._error_response(
                    HTTPStatus.BAD_REQUEST,
                    f"Request body too large (max {MAX_BODY_BYTES} bytes)",
                )
                self._write_response(status, ctype, payload)
                return
            body = self.rfile.read(length) if length > 0 else b""

        status, ctype, payload = self.server.context.dispatch(method, self.path, body)
        self._write_response(status, ctype, payload)

    def _write_response(self, status: HTTPStatus, content_type: str, payload: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")


def create_handcraft_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    context: HandcraftAppContext,
) -> HandcraftHTTPServer:
    """Create a configured threaded HTTP server for the handcraft studio."""
    return HandcraftHTTPServer((host, port), context)
