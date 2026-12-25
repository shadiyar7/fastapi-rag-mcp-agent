# AWS S3 and MinIO Object Storage for RAG

## Raw Document Archival
Storing original uploaded Markdown and PDF files in S3-compatible object storage (AWS S3 in production, MinIO in local Docker Compose) decouples immutable source artifacts from replaceable search indexes. When embedding models or chunking sizes change, operators can replay raw objects from `s3://rag-docs/documents/...` to rebuild vector collections without asking users to re-upload files.

## Presigned URLs and Multipart Uploads
For large binaries, generate time-limited presigned PUT/GET URLs so clients transfer bytes directly to S3 without saturating FastAPI worker memory. Multipart uploads support parallel part transfer and resumable retries for unstable networks.
