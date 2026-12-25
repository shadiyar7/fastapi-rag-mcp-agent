# Docker Multi-Stage Builds and Container Security

## Slim Runtime Images and Layer Caching
Separate build toolchains from runtime environments using multi-stage Dockerfiles: install compilers and lockfile dependencies in a `builder` stage, then copy only compiled artifacts or virtual environments into a slim final image. Order `COPY pyproject.toml uv.lock ./` before application source files so dependency layers stay cached across code edits, and maintain a strict `.dockerignore` excluding `.git`, `.env`, local caches, and build outputs.

## Least Privilege and Reproducible Tags
Drop root privileges by creating a dedicated non-root `USER` in the final stage and setting a container-level `HEALTHCHECK` against `/health/live`. Pin third-party base images and local emulators to explicit versions or immutable digests rather than floating `latest` tags to prevent sudden breaking upgrades in CI and local developer environments.
