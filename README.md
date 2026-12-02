# Multicloud AI Pipeline (Rust: libp2p + NATS JetStream + Polars + AWS S3 + Burn)

Распределенный пайплайн на чистом Rust без FFI-привязок к C++:
1. **`ingest`**: P2P-узел (`libp2p` с mDNS и Gossipsub), отправляющий данные в NATS JetStream (`sensors.raw`).
2. **`etl`**: Воркер на `Polars`, очищающий батчи, сохраняющий их в формате Apache Parquet в S3/MinIO и публикующий событие в `datasets.ready`.
3. **`train`**: ML-сервис на `Burn` (бэкенд `NdArray`), загружающий Parquet из S3 и обучающий линейную модель.

## Быстрый запуск локально

1. Поднимите NATS JetStream и MinIO:
```bash
docker compose up -d
```
2. Откройте консоль MinIO (`http://127.0.0.1:9001`, логин `admin`, пароль `password123`) и создайте бакет `multicloud-ai-lake`.

3. Запустите три роли в отдельных терминалах:
```bash
export AWS_ACCESS_KEY_ID=admin
export AWS_SECRET_ACCESS_KEY=password123
export AWS_REGION=us-east-1
export AWS_ENDPOINT_URL=http://127.0.0.1:9000
export NATS_URL=nats://127.0.0.1:4222

# Терминал 1
cargo run --release -- ingest

# Терминал 2
cargo run --release -- etl

# Терминал 3
cargo run --release -- train
```
