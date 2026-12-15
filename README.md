# Self-Hosted Multi-Node Kubernetes AI & Inference Platform

A production-style, multi-node self-hosted LLM, agent tooling, and fine-tuning platform built on **Kubernetes v1.33.13** across 3 physical nodes, 6 compute GPUs (**67.4 GB total VRAM**), centralized **1.8 TB NFS NAS storage**, **CloudNativePG PostgreSQL + pgvector**, **Redis**, **LiteLLM**, **Open WebUI**, **Stirling PDF**, **Excalidraw MCP Proxy**, **Cloudflare Zero Trust Tunnel**, and **QLoRA fine-tuning**.

![System Architecture](docs/system-architecture.png)

---

## Cluster Topology & Hardware

| Node | Role | CPU / RAM | GPUs (VRAM) | Workloads |
| :--- | :--- | :--- | :--- | :--- |
| `user-z97x-ud5h-bk` (`10.10.1.91`) | Kubernetes Control Plane + K40c Pool Node | 8 vCPU / 32 GB | Tesla K40c (`11.4 GB`) + GT 610 (`Display`) | `kube-apiserver`, `etcd`, Flannel, CoreDNS, NodePorts (`:30400`, `:30880`), `llama-cybersec-k40c.service` (`:8081`) |
| `gpu-2` (`10.10.1.149`) | App Gateway, API Router & Large-GPU Worker | 40 vCPU / 128 GB | Quadro RTX 5000 (`16 GB`) | `cloudflared`, `open-webui` (HPA 2–4), `litellm` (HPA 2–4), `llm-lb` (HAProxy), `redis`, `stirling-pdf`, `excalidraw-mcp-proxy`, `llama-rtx5000`, QLoRA Fine-Tuning |
| `worker3` (`10.10.3.232`) | Storage NAS & Multi-GPU Worker | 20 vCPU / 64 GB | 4x GTX 1080 (`32 GB` total) | `openwebui-db-1` (CNPG Postgres 16 + pgvector), 1.8 TB LVM `/mnt/nas-models` + NFS CSI, `llama-cybersec-1080` (2x), `llama-qwen4b`, `llama-gemma4b` |

---

## Key Capabilities & Architecture

1. **Multi-GPU Model Pooling & Idle VRAM Unloading (`sleep-idle-seconds: 300`)**
   - Large models (**Qwen3-14B-Q4_K_M**, **Qwen2.5-7B-Instruct-Q4_K_M**) run on the **RTX 5000 (16 GB)** via `llama-rtx5000` with `load-on-startup = false` and `sleep-idle-seconds = 300`, automatically swapping models on demand and freeing VRAM after 5 minutes of inactivity.
   - 4B models (**Qwen3-4B-Q4_K_M**, **Qwen3-4B-Tools-LoRA**, **gemma-3-4b-it-q4_0**) run on **GTX 1080** GPUs on `worker3`, with a custom Jinja chat template ([`gemma3-chat-template.jinja`](k8s/inference/inference.yaml)) resolving role-alternation errors.
   - GPU deployments use `strategy.type: Recreate` so rolling updates release GPUs cleanly without scheduling deadlocks.

2. **40-User Concurrent Load Balancing (`CyberSec-Assistant-3B`)**
   - [`haproxy-config`](k8s/inference/inference.yaml) (`llm-lb`) routes requests with `balance leastconn` and `/health` checks across `llama-cybersec-1080` (`2` GTX 1080 pods, `parallel=4`) and `llama-cybersec-k40c` (`10.10.1.91:8081` Tesla K40c systemd unit bridged via headless Service + Endpoints).

3. **Centralized NAS & Decoupled Persistent State**
   - All GGUF model weights and LoRA adapters live centrally on `worker3:/mnt/nas-models` (`pv-nas-models` `1Ti ROX`).
   - Open WebUI user accounts, RBAC, chat histories, AI memories, and `pgvector` embeddings live in CloudNativePG (`openwebui-db-1`) + `nfs-nas` CSI PVCs + `redis`.

4. **Unified API Gateway & Coding Agent Integration**
   - **LiteLLM** (`NodePort :30400`, HPA `2–4`, Redis-backed) exposes all 6 models via an OpenAI-compatible `/v1` API for both Open WebUI and CLI agents such as **OpenCode** ([`configs/opencode.json`](configs/opencode.json)).
   - **Cloudflare Tunnel (`cloudflared`)** securely exposes Open WebUI at `https://chat.sunita.space` with RBAC enforced (`BYPASS_MODEL_ACCESS_CONTROL=False`, signup role `pending`, models restricted to Admin).

5. **Document & Diagram Tooling (Stirling PDF + Excalidraw MCP Proxy)**
   - **Stirling PDF** (`stirling-pdf`, `:30880`) paired with [`tools/openwebui/stirling_pdf.py`](tools/openwebui/stirling_pdf.py) gives models 14 server-side PDF operations (extract, OCR, merge, split, rotate, redact, watermark, HTML/Markdown to PDF, AES-256 encryption).
   - **Self-Hosted Excalidraw MCP Proxy** ([`services/excalidraw-mcp-proxy/app.py`](services/excalidraw-mcp-proxy/app.py)) proxies `https://mcp.excalidraw.com/mcp`, auto-repairs common LLM JSON formatting errors in `create_view` calls (unescaped newlines, dropped braces, invalid arrow roundness), and streams the interactive `ui://excalidraw/mcp-app.html` widget to Open WebUI.

6. **QLoRA Fine-Tuning (`Qwen3-4B-Tools-LoRA`)**
   - Fine-tuned `Qwen/Qwen3-4B` on the RTX 5000 using [`finetune-qwen3-4b/build_dataset.py`](finetune-qwen3-4b/build_dataset.py) and [`finetune-qwen3-4b/train_qlora.py`](finetune-qwen3-4b/train_qlora.py), converted to a `64 MB` GGUF LoRA (`qwen3-4b-tools-lora.gguf`), and served hot alongside base `Qwen3-4B-Q4_K_M` inside `llama-qwen4b`. See [`finetune-qwen3-4b/README.md`](finetune-qwen3-4b/README.md) for training metrics.

---

## Repository Layout

```text
├── docs/
│   └── system-architecture.png        # Full multi-node platform architecture diagram
├── k8s/
│   ├── base/
│   │   ├── namespace.yaml             # ai-platform namespace
│   │   ├── datastore.yaml             # CloudNativePG Postgres + Redis
│   │   └── secrets.example.yaml       # Secret templates (redacted)
│   ├── storage/
│   │   └── storage.yaml               # StorageClasses, NFS NAS PV/PVCs, local Postgres PV
│   ├── inference/
│   │   └── inference.yaml             # llama.cpp presets, GPU deployments, HAProxy LB, K40c Endpoints
│   └── apps/
│       └── apps.yaml                  # LiteLLM, Open WebUI, Stirling PDF, Excalidraw MCP Proxy, Cloudflared
├── services/
│   └── excalidraw-mcp-proxy/
│       ├── app.py                     # FastAPI Streamable HTTP MCP proxy & JSON auto-repair
│       └── requirements.txt
├── tools/
│   └── openwebui/
│       ├── stirling_pdf.py            # Custom Open WebUI Stirling PDF tool (14 PDF functions)
│       └── qwen3-4b-tools-lora.json   # Open WebUI model definition & builtinTools profile
├── finetune-qwen3-4b/
│   ├── build_dataset.py               # Combined Excalidraw + Stirling + Hermes + NoRobots builder
│   ├── train_qlora.py                 # 4-bit NF4 QLoRA trainer (TRL SFTTrainer + PEFT)
│   ├── requirements.txt
│   └── README.md                      # Hyperparameters, dataset split & eval metrics
├── systemd/
│   ├── llama-cybersec-k40c.service    # Control-plane Tesla K40c inference daemon
│   └── cybersec-k40c.ini              # llama.cpp preset for K40c
├── configs/
│   └── opencode.json                  # OpenCode CLI config pointing at LiteLLM + Excalidraw MCP
└── .env.example                       # Sanitized environment variables template
```

---

## Quick Deployment Notes

1. Copy `.env.example` and `k8s/base/secrets.example.yaml`, fill in your own secrets/tokens, and apply secrets first.
2. Apply storage, datastore, inference, and app manifests in order:
   ```bash
   kubectl apply -f k8s/base/namespace.yaml
   kubectl apply -f k8s/storage/storage.yaml
   kubectl apply -f k8s/base/datastore.yaml
   kubectl apply -f k8s/inference/inference.yaml
   kubectl apply -f k8s/apps/apps.yaml
   ```
3. Import `tools/openwebui/stirling_pdf.py` in Open WebUI Workspace Tools, register the `excalidraw-mcp-proxy` MCP URL (`http://excalidraw-mcp-proxy.ai-platform.svc.cluster.local:8080/mcp`), and apply `tools/openwebui/qwen3-4b-tools-lora.json`.

