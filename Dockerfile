# Multi-stage build for KiloRouter (single static-asset binary with embedded dashboard)
FROM rust:1-slim-bookworm AS builder

WORKDIR /app

# Cache dependency compilation
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src && echo "fn main() {}" > src/main.rs && cargo build --release && rm -rf src

# Build actual application (includes src/ui/dashboard.html via include_str!)
COPY src ./src
RUN touch src/main.rs && cargo build --release

FROM debian:bookworm-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /app/target/release/kilorouter /usr/local/bin/kilorouter

RUN mkdir -p /app/data

ENV KILOROUTER_ADDR=0.0.0.0:8080
ENV KILOROUTER_DATA_DIR=/app/data

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1

CMD ["kilorouter"]
