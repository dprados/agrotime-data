"""Minimal CloudKit Web Services client (public database, server-to-server key).

Configuration (environment, or constructor arguments):
  CK_CONTAINER   e.g. iCloud.com.diegoprados.agrotime
  CK_ENV         development | production  (default development)
  CK_KEY_ID      server-to-server key id
  CK_KEY_PEM     PEM contents of the EC P-256 private key, or
  CK_KEY_PATH    path to the PEM file
  CK_OMIT_FIELDS comma-separated field names the container schema lacks; they are dropped on write

Requests are signed as documented by Apple ("Composing Web Service Requests" → server-to-server):
  signature = ECDSA-SHA256( "{ISO8601 date}:{base64(sha256(body))}:{subpath}" ).
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

log = logging.getLogger(__name__)

API = "https://api.apple-cloudkit.com"
MAX_OPS = 200                    # CloudKit limit of operations per modify request
RETRYABLE_HTTP = {429, 500, 502, 503, 504}
RETRYABLE_RECORD = {"THROTTLED", "TRY_AGAIN_LATER", "ZONE_BUSY", "INTERNAL_ERROR", "SERVICE_UNAVAILABLE"}
EXISTS_CODES = {"CONFLICT", "RECORD_EXISTS", "UNIQUE_FIELD_ERROR"}


class CloudKitError(RuntimeError):
    def __init__(self, status: int, body: Any):
        self.status, self.body = status, body
        super().__init__(f"CloudKit HTTP {status}: {str(body)[:500]}")


@dataclass
class Result:
    ok: list[dict] = field(default_factory=list)        # records as returned by CloudKit
    errors: list[dict] = field(default_factory=list)    # {"recordName", "serverErrorCode", "reason", …}


def _ck_value(v: Any) -> dict:
    if isinstance(v, dict) and "value" in v:
        return v
    if isinstance(v, bool):
        return {"value": int(v), "type": "INT64"}
    if isinstance(v, int):
        return {"value": v, "type": "INT64"}
    if isinstance(v, float):
        return {"value": v, "type": "DOUBLE"}
    if isinstance(v, dt.datetime):
        return {"value": int(v.timestamp() * 1000), "type": "TIMESTAMP"}
    return {"value": str(v), "type": "STRING"}


class CloudKit:
    def __init__(self, container: str | None = None, env: str | None = None, key_id: str | None = None,
                 key_pem: str | bytes | None = None, key_path: str | None = None,
                 omit_fields: Iterable[str] | None = None, database: str = "public",
                 session: requests.Session | None = None, max_retries: int = 5, timeout: int = 60):
        self.container = container or os.environ["CK_CONTAINER"]
        self.env = env or os.environ.get("CK_ENV", "development")
        self.key_id = key_id or os.environ["CK_KEY_ID"]
        pem = key_pem or os.environ.get("CK_KEY_PEM")
        if not pem:
            path = key_path or os.environ["CK_KEY_PATH"]
            with open(path, "rb") as f:
                pem = f.read()
        if isinstance(pem, str):
            pem = pem.encode()
        self._key = serialization.load_pem_private_key(pem, None)
        if omit_fields is None:
            omit_fields = [s for s in os.environ.get("CK_OMIT_FIELDS", "").split(",") if s.strip()]
        self.omit_fields = {s.strip() for s in omit_fields}
        self.database = database
        self.session = session or requests.Session()
        self.max_retries = max_retries
        self.timeout = timeout

    # -- transport ---------------------------------------------------------------------------
    def _subpath(self, op: str) -> str:
        return f"/database/1/{self.container}/{self.env}/{self.database}/{op}"

    def _post(self, op: str, body: dict) -> dict:
        subpath = self._subpath(op)
        raw = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode()
        digest = base64.b64encode(hashlib.sha256(raw).digest()).decode()
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            date = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            sig = base64.b64encode(self._key.sign(f"{date}:{digest}:{subpath}".encode(),
                                                  ec.ECDSA(hashes.SHA256()))).decode()
            headers = {"Content-Type": "application/json",
                       "X-Apple-CloudKit-Request-KeyID": self.key_id,
                       "X-Apple-CloudKit-Request-ISO8601Date": date,
                       "X-Apple-CloudKit-Request-SignatureV1": sig}
            try:
                r = self.session.post(API + subpath, data=raw, headers=headers, timeout=self.timeout)
            except requests.RequestException as e:
                if attempt == self.max_retries:
                    raise
                log.warning("CloudKit %s: %s; retrying", op, e)
                time.sleep(delay)
                delay *= 2
                continue
            try:
                data = r.json()
            except ValueError:
                data = {"raw": r.text}
            if r.status_code == 200:
                return data
            if r.status_code in RETRYABLE_HTTP and attempt < self.max_retries:
                wait = float(data.get("retryAfter") or r.headers.get("Retry-After") or delay)
                log.warning("CloudKit %s HTTP %s; retrying in %.0f s", op, r.status_code, wait)
                time.sleep(min(wait, 60))
                delay *= 2
                continue
            raise CloudKitError(r.status_code, data)
        raise AssertionError("unreachable")

    # -- records -----------------------------------------------------------------------------
    def _clean_record(self, rec: Mapping) -> dict:
        out = {k: v for k, v in rec.items() if k != "fields"}
        if "fields" in rec:
            out["fields"] = {k: _ck_value(v) for k, v in rec["fields"].items() if k not in self.omit_fields}
        return out

    def _run_ops(self, ops: list[dict]) -> Result:
        res = Result()
        for i in range(0, len(ops), MAX_OPS):
            pending = ops[i:i + MAX_OPS]
            delay = 1.0
            for attempt in range(self.max_retries + 1):
                data = self._post("records/modify", {"operations": pending, "atomic": False})
                by_name = {op["record"]["recordName"]: op for op in pending if op["record"].get("recordName")}
                retry = []
                for rec in data.get("records", []):
                    code = rec.get("serverErrorCode")
                    if not code:
                        res.ok.append(rec)
                    elif code in RETRYABLE_RECORD and attempt < self.max_retries and rec.get("recordName") in by_name:
                        retry.append(by_name[rec["recordName"]])
                    else:
                        res.errors.append(rec)
                if not retry:
                    break
                wait = max([float(r.get("retryAfter") or 0) for r in data.get("records", [])] + [delay])
                time.sleep(min(wait, 60))
                delay *= 2
                pending = retry
        return res

    def modify(self, records: Sequence[Mapping], operation: str = "create") -> Result:
        """Create/update records. Each record: {"recordType", "recordName"?, "fields": {name: python value}}.

        `operation`: create | update | forceUpdate | replace | forceReplace. Fields listed in
        `omit_fields` are dropped. Per-record failures come back in `Result.errors`.
        """
        ops = [{"operationType": operation, "record": self._clean_record(r)} for r in records]
        return self._run_ops(ops)

    def delete(self, record_names: Iterable[str]) -> Result:
        """forceDelete by name. A record that no longer exists comes back as NOT_FOUND in errors."""
        ops = [{"operationType": "forceDelete", "record": {"recordName": n}} for n in record_names]
        return self._run_ops(ops)

    def query(self, record_type: str, filters: Sequence[Mapping] | Mapping[str, Any] | None = None,
              sort_by: Sequence[Mapping] | None = None, desired_keys: Sequence[str] | None = None,
              limit: int = 200, max_pages: int = 1000) -> list[dict]:
        """All matching records, following continuationMarker.

        `filters`: either CloudKit filterBy dicts ({"fieldName", "comparator", "fieldValue"}) or a plain
        {field: value} mapping, meaning EQUALS for each pair.
        """
        if isinstance(filters, Mapping):
            filters = [{"fieldName": k, "comparator": "EQUALS", "fieldValue": _ck_value(v)} for k, v in filters.items()]
        q: dict = {"recordType": record_type}
        if filters:
            q["filterBy"] = list(filters)
        if sort_by:
            q["sortBy"] = list(sort_by)
        body: dict = {"query": q, "resultsLimit": limit}
        if desired_keys:
            body["desiredKeys"] = list(desired_keys)
        out: list[dict] = []
        for _ in range(max_pages):
            data = self._post("records/query", body)
            out.extend(data.get("records", []))
            marker = data.get("continuationMarker")
            if not marker:
                break
            body["continuationMarker"] = marker
        return out


def from_env(**kw) -> CloudKit:
    return CloudKit(**kw)
