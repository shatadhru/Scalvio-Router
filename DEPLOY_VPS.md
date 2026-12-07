# Deploying KiloRouter to a VPS

This guide covers deploying KiloRouter + Redis + the embedded Control Plane UI on a Linux VPS with Docker Compose and Caddy (automatic HTTPS).

## 1. Prerequisites

- Ubuntu 22.04+ / Debian 12+ VPS with Docker Engine and Docker Compose v2 (`docker compose version`)
- Ports `80` and `443` open in your firewall (if using Caddy HTTPS), or `8080` for direct testing
- Your existing env files in the project root:
  - `.env`
  - `Freellmapikey.env`
  - `FreellmProvidorakkleys.env`

## 2. Configure Admin Token (Strongly Recommended for VPS)

Before exposing the Control UI on a public IP or domain, set `KILOROUTER_ADMIN_TOKEN` in your shell or a host `.env` override so `/api/admin/*` requires authentication:

```bash
export KILOROUTER_ADMIN_TOKEN="$(openssl rand -hex 24)"
echo "Save this token: $KILOROUTER_ADMIN_TOKEN"
```

> **Note:** All 40+ keys in `.env`, `Freellmapikey.env`, and `FreellmProvidorakkleys.env` are mounted read-only (`:ro`) into the container and are never overwritten. Any new keys you add from the Dashboard are persisted in `./data/custom_keys.json`.

## 3. Build and Start

```bash
mkdir -p data
docker compose up -d --build
```

Verify both containers are healthy:

```bash
docker compose ps
curl -s http://127.0.0.1:8080/health
```

Open the Control Plane UI in your browser:

- Local/SSH tunnel: `http://127.0.0.1:8080/`
- Public (with Caddy HTTPS below): `https://router.yourdomain.com/`

## 4. HTTPS Reverse Proxy (Caddy)

Install Caddy on the VPS and configure `/etc/caddy/Caddyfile` with `flush_interval -1` so SSE streaming (`/v1/chat/completions` with `stream: true`) flushes immediately without buffering:

```caddyfile
router.yourdomain.com {
    reverse_proxy 127.0.0.1:8080 {
        flush_interval -1
    }
}
```

Reload Caddy:

```bash
sudo systemctl reload caddy
```

## 5. Connect Kilo Code / OpenAI-Compatible Clients

- **API Provider:** OpenAI Compatible
- **Base URL:** `https://router.yourdomain.com/v1` (or `http://YOUR_VPS_IP:8080/v1`)
- **API Key:** any non-empty placeholder (e.g. `kilorouter-local`)
- **Model:** `kilorouter-auto`, `kilorouter-fast`, or `kilorouter-pro`

## 6. Managing Keys & Cache from the Dashboard

- **Add Keys:** Click **Add Provider Key** in the top bar to hot-load new Groq, Google Gemini, Cloudflare (`account_id:api_token`), OpenRouter, or Custom OpenAI-compatible endpoints (`base_url` + `model`).
- **Live Test:** Click **Test** on any row or **Test All Keys** to probe every `.env` and custom key concurrently with latency reporting.
- **Flush Cache:** Click **Flush Cache** to clear both L1 `moka` and L2 Redis (`kilorouter:v1:*`) entries.
