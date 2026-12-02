use async_nats::jetstream::{self, consumer::PullConsumer, stream::Stream};
use aws_sdk_s3::primitives::ByteStream;
use burn::backend::{Autodiff, NdArray};
use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::optim::{GradientsParams, Optimizer, SgdConfig};
use burn::tensor::{backend::AutodiffBackend, Tensor, TensorData};
use futures::StreamExt;
use libp2p::{
    gossipsub, mdns, noise,
    swarm::{NetworkBehaviour, SwarmEvent},
    tcp, yamux, SwarmBuilder,
};
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::env;
use std::hash::{Hash, Hasher};
use std::io::Cursor;
use std::time::Duration;
use uuid::Uuid;

type MyBackend = Autodiff<NdArray>;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SensorRecord {
    feature1: f32,
    feature2: f32,
    target: f32,
    is_valid: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct DatasetReadyEvent {
    bucket: String,
    s3_key: String,
    row_count: usize,
}

#[derive(NetworkBehaviour)]
struct PipelineBehaviour {
    gossipsub: gossipsub::Behaviour,
    mdns: mdns::tokio::Behaviour,
}

#[derive(Module, Debug)]
struct LinearRegressionModel<B: burn::tensor::backend::Backend> {
    linear: Linear<B>,
}

impl<B: burn::tensor::backend::Backend> LinearRegressionModel<B> {
    fn new(device: &B::Device) -> Self {
        Self {
            linear: LinearConfig::new(2, 1).init(device),
        }
    }
    fn forward(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        self.linear.forward(input)
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mode = env::args().nth(1).unwrap_or_else(|| "ingest".to_string());
    let nats_url = env::var("NATS_URL").unwrap_or_else(|_| "nats://127.0.0.1:4222".to_string());
    let bucket_name = env::var("S3_BUCKET").unwrap_or_else(|_| "multicloud-ai-lake".to_string());

    let nats_client = async_nats::connect(&nats_url).await?;
    let jetstream = jetstream::new(nats_client);

    let _stream: Stream = jetstream
        .get_or_create_stream(jetstream::stream::Config {
            name: "AI_PIPELINE".to_string(),
            subjects: vec!["sensors.raw".to_string(), "datasets.ready".to_string()],
            ..Default::default()
        })
        .await?;

    match mode.as_str() {
        "ingest" => run_p2p_ingestor(jetstream).await?,
        "etl" => run_polars_etl(jetstream, &bucket_name).await?,
        "train" => run_burn_trainer(jetstream).await?,
        _ => eprintln!("Используйте режим: cargo run -- [ingest|etl|train]"),
    }

    Ok(())
}

/// РОЛЬ 1: P2P-шлюз -> NATS JetStream
async fn run_p2p_ingestor(
    jetstream: jetstream::Context,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut swarm = SwarmBuilder::with_new_identity()
        .with_tokio()
        .with_tcp(
            tcp::Config::default(),
            noise::Config::new,
            yamux::Config::default,
        )?
        .with_behaviour(|key| {
            let message_id_fn = |message: &gossipsub::Message| {
                let mut s = DefaultHasher::new();
                message.data.hash(&mut s);
                gossipsub::MessageId::from(s.finish().to_string())
            };
            let gossipsub_config = gossipsub::ConfigBuilder::default()
                .heartbeat_interval(Duration::from_secs(1))
                .message_id_fn(message_id_fn)
                .build()
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;

            let gossipsub = gossipsub::Behaviour::new(
                gossipsub::MessageAuthenticity::Signed(key.clone()),
                gossipsub_config,
            )?;
            let mdns =
                mdns::tokio::Behaviour::new(mdns::Config::default(), key.public().to_peer_id())?;
            Ok(PipelineBehaviour { gossipsub, mdns })
        })?
        .build();

    let topic = gossipsub::IdentTopic::new("sensor-data");
    swarm.behaviour_mut().gossipsub.subscribe(&topic)?;
    swarm.listen_on("/ip4/0.0.0.0/tcp/0".parse()?)?;
    println!(
        "🔗 [INGEST] P2P-узел запущен (PeerID: {}) и подключен к NATS JetStream",
        swarm.local_peer_id()
    );

    let mut mock_interval = tokio::time::interval(Duration::from_millis(100));
    let mut counter = 0.0_f32;

    loop {
        tokio::select! {
            event = swarm.select_next_some() => match event {
                SwarmEvent::Behaviour(PipelineBehaviourEvent::Mdns(mdns::Event::Discovered(list))) => {
                    for (peer_id, _multiaddr) in list {
                        swarm.behaviour_mut().gossipsub.add_explicit_peer(&peer_id);
                        println!("🤝 [INGEST] Найден пир: {}", peer_id);
                    }
                }
                SwarmEvent::Behaviour(PipelineBehaviourEvent::Gossipsub(gossipsub::Event::Message { message, .. })) => {
                    jetstream.publish("sensors.raw", message.data.into()).await?.await?;
                }
                _ => {}
            },
            _ = mock_interval.tick() => {
                counter += 0.1;
                let f1 = (counter % 10.0) / 10.0;
                let f2 = ((counter * 2.0) % 10.0) / 10.0;
                let record = SensorRecord {
                    feature1: f1,
                    feature2: f2,
                    target: 2.0 * f1 - 3.0 * f2 + 5.0,
                    is_valid: (counter as i32) % 10 != 0,
                };
                let payload = serde_json::to_vec(&record)?;
                let _ = swarm.behaviour_mut().gossipsub.publish(topic.clone(), payload.clone());
                jetstream.publish("sensors.raw", payload.into()).await?.await?;
            }
        }
    }
}

/// РОЛЬ 2: NATS JetStream -> Polars -> Parquet в AWS S3
async fn run_polars_etl(
    jetstream: jetstream::Context,
    bucket: &str,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let aws_cfg = aws_config::load_from_env().await;
    let s3_client = aws_sdk_s3::Client::new(&aws_cfg);

    let stream = jetstream.get_stream("AI_PIPELINE").await?;
    let consumer: PullConsumer = stream
        .get_or_create_consumer(
            "polars-etl-workers",
            jetstream::consumer::pull::Config {
                durable_name: Some("polars-etl-workers".to_string()),
                filter_subject: "sensors.raw".to_string(),
                ..Default::default()
            },
        )
        .await?;

    println!("📊 [ETL] Ожидание сообщений из NATS JetStream...");
    let batch_size = 50;

    loop {
        let mut messages = consumer.fetch().max_messages(batch_size).messages().await?;
        let mut records = Vec::with_capacity(batch_size);
        let mut ack_list = Vec::with_capacity(batch_size);

        while let Some(Ok(msg)) = messages.next().await {
            if let Ok(rec) = serde_json::from_slice::<SensorRecord>(&msg.payload) {
                records.push(rec);
            }
            ack_list.push(msg);
        }

        if records.is_empty() {
            tokio::time::sleep(Duration::from_secs(1)).await;
            continue;
        }

        let f1: Vec<f32> = records.iter().map(|r| r.feature1).collect();
        let f2: Vec<f32> = records.iter().map(|r| r.feature2).collect();
        let targets: Vec<f32> = records.iter().map(|r| r.target).collect();
        let valid: Vec<bool> = records.iter().map(|r| r.is_valid).collect();

        let df = df!(
            "feature1" => f1,
            "feature2" => f2,
            "target" => targets,
            "is_valid" => valid
        )?;
        let mut cleaned_df = df
            .lazy()
            .filter(col("is_valid").eq(lit(true)))
            .select([col("feature1"), col("feature2"), col("target")])
            .collect()?;

        let row_count = cleaned_df.height();

        if row_count == 0 {
            for msg in ack_list {
                let _ = msg.ack().await;
            }
            continue;
        }

        let mut parquet_buf = Vec::new();
        ParquetWriter::new(&mut parquet_buf).finish(&mut cleaned_df)?;

        let s3_key = format!("datasets/batch_{}.parquet", Uuid::new_v4());
        s3_client
            .put_object()
            .bucket(bucket)
            .key(&s3_key)
            .body(ByteStream::from(parquet_buf))
            .send()
            .await?;

        println!(
            "☁️ [ETL] Сохранен батч ({} строк) в s3://{}/{}",
            row_count, bucket, s3_key
        );

        for msg in ack_list {
            let _ = msg.ack().await;
        }

        let event = DatasetReadyEvent {
            bucket: bucket.to_string(),
            s3_key,
            row_count,
        };
        jetstream
            .publish("datasets.ready", serde_json::to_vec(&event)?.into())
            .await?
            .await?;
    }
}

/// РОЛЬ 3: AWS S3 (Parquet) -> Обучение нейросети Burn
async fn run_burn_trainer(
    jetstream: jetstream::Context,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let aws_cfg = aws_config::load_from_env().await;
    let s3_client = aws_sdk_s3::Client::new(&aws_cfg);

    let stream = jetstream.get_stream("AI_PIPELINE").await?;
    let consumer: PullConsumer = stream
        .get_or_create_consumer(
            "burn-ml-trainers",
            jetstream::consumer::pull::Config {
                durable_name: Some("burn-ml-trainers".to_string()),
                filter_subject: "datasets.ready".to_string(),
                ..Default::default()
            },
        )
        .await?;

    println!("🧠 [TRAIN] Ожидание готовых Parquet-датасетов из S3...");
    let mut messages = consumer.messages().await?;

    while let Some(Ok(msg)) = messages.next().await {
        let event: DatasetReadyEvent = serde_json::from_slice(&msg.payload)?;
        println!("📥 [TRAIN] Скачивание s3://{}/{}", event.bucket, event.s3_key);

        let resp = s3_client
            .get_object()
            .bucket(&event.bucket)
            .key(&event.s3_key)
            .send()
            .await?;
        let bytes = resp.body.collect().await?.into_bytes();

        let df = ParquetReader::new(Cursor::new(bytes)).finish()?;
        let rows = df.height();

        if rows == 0 {
            msg.ack().await?;
            continue;
        }

        let f1: Vec<f32> = df.column("feature1")?.f32()?.into_no_null_iter().collect();
        let f2: Vec<f32> = df.column("feature2")?.f32()?.into_no_null_iter().collect();
        let targets: Vec<f32> = df.column("target")?.f32()?.into_no_null_iter().collect();

        let mut features_flat = Vec::with_capacity(rows * 2);
        for i in 0..rows {
            features_flat.push(f1[i]);
            features_flat.push(f2[i]);
        }

        train_burn_step::<MyBackend>(features_flat, targets, rows);
        msg.ack().await?;
    }

    Ok(())
}

fn train_burn_step<B: AutodiffBackend>(
    features_flat: Vec<f32>,
    targets_flat: Vec<f32>,
    rows: usize,
) {
    let device = Default::default();
    let mut model = LinearRegressionModel::<B>::new(&device);
    let mut optim = SgdConfig::new().init();

    let x = Tensor::<B, 2>::from_data(TensorData::new(features_flat, [rows, 2]), &device);
    let y = Tensor::<B, 2>::from_data(TensorData::new(targets_flat, [rows, 1]), &device);

    for _ in 0..250 {
        let predictions = model.forward(x.clone());
        let loss = (predictions - y.clone()).powf_scalar(2.0).mean();
        let grads = loss.backward();
        let grads_params = GradientsParams::from_grads(grads, &model);
        model = optim.step(0.1, model, grads_params);
    }

    let test_input =
        Tensor::<B, 2>::from_data(TensorData::new(vec![0.5_f32, 0.2_f32], [1, 2]), &device);
    let pred = model.forward(test_input).into_scalar();
    println!(
        "✅ [TRAIN] Модель обучена на {} строках. Тест [0.5, 0.2] -> {:.4} (Ожидалось: 5.4000)",
        rows, pred
    );
}
