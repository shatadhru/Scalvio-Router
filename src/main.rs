mod cache;
mod config;
mod custom_keys;
mod planner;
mod providers;
mod ratelimit;
mod redact;
mod routes;
mod skills;
mod synthesizer;
mod verifier;

use config::Config;
use routes::AppState;
use std::time::Duration;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("kilorouter=info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let config = Config::load();
    let check_keys = std::env::args().any(|arg| arg == "--check-keys");

    let client = match reqwest::Client::builder()
        .use_rustls_tls()
        .pool_max_idle_per_host(64)
        .tcp_nodelay(true)
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(Duration::from_secs(60))
        .build()
    {
        Ok(c) => c,
        Err(err) => {
            tracing::error!(error = %err, "failed to build shared reqwest::Client");
            std::process::exit(1);
        }
    };

    if check_keys {
        tracing::info!(
            total_llm_keys = config.total_llm_keys(),
            "probing all configured provider keys"
        );
        let (passed, _total) = providers::run_check_keys(&config, &client).await;
        if passed == 0 {
            std::process::exit(1);
        }
        return;
    }

    let listen_addr = config.listen_addr.clone();
    tracing::info!(
        listen_addr = %listen_addr,
        total_llm_keys = config.total_llm_keys(),
        groq_keys = config.groq_keys.len(),
        google_keys = config.google_keys.len(),
        cloudflare_keys = config.cloudflare_keys.len(),
        electronhub_keys = config.electronhub_keys.len(),
        freellm_fallback = config.freellm_api_key.is_some(),
        "starting kilorouter"
    );

    let state = AppState::new(config, client).await;
    let (t1, t2, t3) = state.pool.tier_counts();
    tracing::info!(
        tier1 = t1,
        tier2 = t2,
        tier3 = t3,
        l2_redis_enabled = state.cache.l2_enabled(),
        "kilorouter subsystems initialized"
    );

    let app = routes::router(state);

    let listener = match tokio::net::TcpListener::bind(&listen_addr).await {
        Ok(l) => l,
        Err(err) => {
            tracing::error!(addr = %listen_addr, error = %err, "failed to bind TCP listener");
            std::process::exit(1);
        }
    };

    tracing::info!(addr = %listen_addr, "kilorouter listening");

    if let Err(err) = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await
    {
        tracing::error!(error = %err, "axum server error");
        std::process::exit(1);
    }
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("shutdown signal received");
}
