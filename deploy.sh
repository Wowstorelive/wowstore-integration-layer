#!/bin/bash
# =============================================================================
# Deploy Unified Integration Layer to Kubernetes
# =============================================================================
# This script deploys the orchestrator that connects:
# - Kubernetes (AI Workstation scaling)
# - HuMo (Self-hosted GPU on GKE)
# - FAL.ai (Cloud 3D rendering)
# - n8n (Workflow automation)
# - Vertex AI (LLM/Vision)
# =============================================================================

set -e

echo "=========================================="
echo " Deploying Unified Integration Layer"
echo "=========================================="

# Configuration
PROJECT_ID="wowstore-ai-media-agent"
REGION="europe-west4"
IMAGE_NAME="unified-orchestrator"
TAG="latest"

# Build the Docker image
echo ""
echo "[1/5] Building Docker image..."
docker build -t gcr.io/${PROJECT_ID}/${IMAGE_NAME}:${TAG} -f Dockerfile.orchestrator .

# Push to GCR
echo ""
echo "[2/5] Pushing to Container Registry..."
docker push gcr.io/${PROJECT_ID}/${IMAGE_NAME}:${TAG}

# Create FAL.ai secret if not exists
echo ""
echo "[3/5] Creating secrets..."
kubectl get secret fal-secret -n production > /dev/null 2>&1 || \
kubectl create secret generic fal-secret -n production \
    --from-literal=api-key="${FAL_KEY:-placeholder}" \
    --dry-run=client -o yaml | kubectl apply -f -

# Apply Kubernetes manifests
echo ""
echo "[4/5] Applying Kubernetes manifests..."
kubectl apply -f kubernetes/orchestrator-deployment.yaml
kubectl apply -f kubernetes/vertex-ai-gateway.yaml

# Wait for rollout
echo ""
echo "[5/5] Waiting for deployment..."
kubectl rollout status deployment/unified-orchestrator -n production --timeout=120s

echo ""
echo "=========================================="
echo " Deployment Complete!"
echo "=========================================="
echo ""
echo "Services deployed:"
echo "  - unified-orchestrator (production namespace)"
echo "  - vertex-ai-gateway (production namespace)"
echo ""
echo "Endpoints:"
echo "  - http://unified-orchestrator.production.svc.cluster.local/api/status"
echo "  - http://unified-orchestrator.production.svc.cluster.local/api/jobs"
echo "  - http://unified-orchestrator.production.svc.cluster.local/api/fal/*"
echo "  - http://unified-orchestrator.production.svc.cluster.local/api/humo/*"
echo "  - http://unified-orchestrator.production.svc.cluster.local/api/vertex/*"
echo ""
echo "To test:"
echo '  kubectl port-forward svc/unified-orchestrator 8080:80 -n production'
echo '  curl http://localhost:8080/health'
