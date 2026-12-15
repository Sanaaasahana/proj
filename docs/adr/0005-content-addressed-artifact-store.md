# 0005. Content-addressed artifact store

- Status: Accepted
- Date: 2026-12-15
- Deciders: Sahana

## Context

EdgeForge stores many large binary files: uploaded ONNX models, quantized variants,
compiled engines for each backend, calibration sets and deployment packages. The same
file is often produced more than once, and agents on other machines download files and
must detect corruption or tampering.

## Decision

We will key every artifact by the SHA-256 of its contents (`sha256:<64 hex digits>`).
Server mode stores artifacts in an S3-compatible object store (MinIO when self-hosted);
local mode stores them in a directory. Both sit behind one store interface. Writers
compute the hash while streaming and write atomically, so a reader never sees a partial
file under a valid key. Readers verify the hash of anything they download.

## Consequences

- Identical files are stored once.
- Integrity checks need no extra metadata: the key is the checksum.
- Metadata (file name, media type, who uploaded it, licence) lives in the database, not
  in the store.
- Deleting an artifact needs a reference check, because several records can point to
  the same key.

## Alternatives considered

- **Files keyed by random IDs**: no deduplication, and integrity needs a separate
  checksum field that can drift.
- **Files in the database**: large blobs make backups slow and the database large.

## Revisit when

Not expected.
