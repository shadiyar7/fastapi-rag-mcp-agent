# FastAPI and asyncpg Connection Pooling

## Pool Sizing
Calling `asyncpg.connect()` on every HTTP request adds TCP and TLS handshake overhead and exhausts PostgreSQL `max_connections` under concurrency. Production FastAPI services initialize a shared `asyncpg.create_pool(min_size=1, max_size=10)` inside the modern `@asynccontextmanager` lifespan hook and call `await pool.close()` during graceful shutdown.

## Read-Only Transactions for Safety
When executing dynamically generated analytics queries such as Text-to-SQL, combine a static SQL allowlist validator with PostgreSQL `async with conn.transaction(readonly=True):` so even a bypassed parser cannot mutate or drop production tables.
