# Unified Backend Integration Layer

Central orchestration service that connects all WowStore backend systems:

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           CMS ADMIN DASHBOARD                               │
│                         (cms.wowstore.live)                                 │
└───────────────────────────────────┬─────────────────────────────────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │    UNIFIED ORCHESTRATOR       │
                    │   (Python Flask Service)      │
                    │                               │
                    │  Routes jobs to appropriate   │
                    │  processing backends          │
                    └───────────────┬───────────────┘
                                    │
        ┌───────────────┬───────────┼───────────────┬───────────────┐
        │               │           │               │               │
        ▼               ▼           ▼               ▼               ▼
┌───────────────┐ ┌───────────┐ ┌───────────┐ ┌───────────┐ ┌───────────────┐
│   KUBERNETES  │ │   HuMo    │ │  FAL.ai   │ │    n8n    │ │  VERTEX AI    │
│   Manager     │ │   (GPU)   │ │  (Cloud)  │ │ Workflows │ │   Gateway     │
│               │ │           │ │           │ │           │ │               │
│ • Scale pods  │ │ • Video   │ │ • Text→3D │ │ • Shopify │ │ • Gemini LLM  │
│ • Deploy      │ │   gen     │ │ • Img→3D  │ │   MCP     │ │ • Vision API  │
│ • Monitor     │ │ • Self-   │ │ • Product │ │ • Order   │ │ • Embeddings  │
│               │ │   hosted  │ │   3D      │ │   flows   │ │ • SEO         │
└───────────────┘ └───────────┘ └───────────┘ └───────────┘ └───────────────┘
       │                │              │              │               │
       │                │              │              │               │
       └────────────────┴──────────────┴──────────────┴───────────────┘
                                       │
                    ┌──────────────────▼──────────────────┐
                    │          PostgreSQL                 │
                    │      (wowstore-data ns)             │
                    │                                     │
                    │  • ai_job_queue                     │
                    │  • workflow_executions              │
                    │  • orchestration_logs               │
                    └─────────────────────────────────────┘
```

## Job Routing

| Job Type | Processor | Description |
|----------|-----------|-------------|
| `humo_video` | HuMo (Self-hosted GPU) | Video generation using HuMo on GKE L4/T4 GPUs |
| `3d_render` | FAL.ai (Cloud) | Text-to-3D model generation |
| `product_3d` | FAL.ai (Cloud) | E-commerce product 3D models |
| `image_to_3d` | FAL.ai (Cloud) | Convert images to 3D models |
| `vertex_ai` | Vertex AI | LLM content generation |
| `image_gen` | Vertex AI / FAL.ai | Image generation |
| `workflow` | n8n | Trigger automation workflows |

## API Endpoints

### System Status
```bash
GET /health                    # Health check
GET /api/status                # Full system status
GET /api/queue/stats           # Job queue statistics
```

### Job Management
```bash
POST /api/jobs                 # Submit any job type
GET /api/jobs/<job_id>         # Get job status
```

### HuMo (Self-hosted GPU)
```bash
POST /api/humo/video           # Submit video generation job
```

### FAL.ai (3D Rendering)
```bash
POST /api/fal/text-to-3d       # Generate 3D from text
POST /api/fal/image-to-3d      # Convert image to 3D
POST /api/fal/product-3d       # Generate product 3D model
GET /api/fal/status/<id>       # Check FAL.ai job status
```

### Vertex AI
```bash
POST /api/vertex/generate      # Generate content
```

### n8n Workflows
```bash
GET /api/n8n/workflows         # List workflows
POST /api/n8n/trigger/<id>     # Trigger workflow
```

### Kubernetes
```bash
GET /api/k8s/status            # Deployment status
POST /api/k8s/scale            # Scale deployment
```

### Production Pipeline
```bash
POST /api/production/3d        # Full 3D production pipeline
```

## Example Requests

### Submit HuMo Video Job
```bash
curl -X POST http://localhost:8080/api/humo/video \
  -H "Content-Type: application/json" \
  -d '{
    "input_params": {
      "mode": "TIA",
      "text": "Welcome to WowStore",
      "image_url": "gs://bucket/image.jpg",
      "audio_url": "gs://bucket/audio.mp3",
      "resolution": "720p"
    },
    "priority": 3
  }'
```

### Generate 3D Product Model (FAL.ai)
```bash
curl -X POST http://localhost:8080/api/fal/product-3d \
  -H "Content-Type: application/json" \
  -d '{
    "product_name": "Modern Chair",
    "description": "Minimalist wooden chair with curved backrest"
  }'
```

### Generate Content (Vertex AI)
```bash
curl -X POST http://localhost:8080/api/vertex/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Write a compelling product description for eco-friendly water bottle",
    "model": "gemini-1.5-pro"
  }'
```

## Deployment

### Prerequisites
- GKE cluster with GPU nodes (for HuMo)
- FAL.ai API key
- Vertex AI enabled on GCP project
- n8n deployed in n8n-workflows namespace
- PostgreSQL in wowstore-data namespace

### Deploy to Kubernetes
```bash
cd /home/user/integration-layer
./deploy.sh
```

### Manual Deployment
```bash
# Build image
docker build -t gcr.io/wowstore-ai-media-agent/unified-orchestrator:latest -f Dockerfile.orchestrator .
docker push gcr.io/wowstore-ai-media-agent/unified-orchestrator:latest

# Apply manifests
kubectl apply -f kubernetes/orchestrator-deployment.yaml
kubectl apply -f kubernetes/vertex-ai-gateway.yaml
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `POSTGRES_HOST` | PostgreSQL host | `postgres.wowstore-data.svc.cluster.local` |
| `POSTGRES_DB` | Database name | `wowstore` |
| `POSTGRES_PASSWORD` | DB password | (from secret) |
| `N8N_URL` | n8n API URL | `http://n8n.n8n-workflows:5678` |
| `N8N_API_KEY` | n8n API key | (from secret) |
| `FAL_KEY` | FAL.ai API key | (from secret) |
| `VERTEX_AI_PROJECT` | GCP project ID | `wowstore-ai-media-agent` |
| `VERTEX_AI_LOCATION` | GCP region | `europe-west4` |

## n8n Workflows

Two pre-built workflows are included:

1. **unified-production-workflow.json** - General production orchestration
2. **product-media-pipeline.json** - Product media generation pipeline

Import these into n8n to enable webhook-based orchestration.

## Monitoring

The orchestrator logs all operations to the `orchestration_logs` table:

```sql
SELECT * FROM orchestration_logs
ORDER BY created_at DESC
LIMIT 100;
```

## Files Structure

```
integration-layer/
├── services/
│   ├── orchestrator.py          # Main orchestration service
│   ├── vertex_gateway.py        # Vertex AI gateway
│   └── fal_processor.py         # FAL.ai processor
├── kubernetes/
│   ├── orchestrator-deployment.yaml
│   └── vertex-ai-gateway.yaml
├── n8n-workflows/
│   ├── unified-production-workflow.json
│   └── product-media-pipeline.json
├── Dockerfile.orchestrator
├── requirements.txt
├── deploy.sh
└── README.md
```
