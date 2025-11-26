#!/usr/bin/env python3
"""
Unified Orchestration Service
Connects Kubernetes, HuMo (3D Factory), n8n Workflows, and Vertex AI

This service acts as the central hub that coordinates all backend systems:
- K8s: Manages AI workstation scaling and deployments
- HuMo: Routes 3D/video generation jobs
- n8n: Triggers and monitors workflows
- Vertex AI: Handles AI inference requests

Deployed as a Kubernetes service in the 'production' namespace
"""

import os
import json
import logging
import asyncio
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum
import aiohttp
import psycopg2
from psycopg2.extras import RealDictCursor, Json
from flask import Flask, request, jsonify
from flask_cors import CORS
import threading

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)


# =============================================================================
# Configuration
# =============================================================================

class ServiceConfig:
    """Central configuration for all integrated services"""

    # PostgreSQL (shared database)
    POSTGRES_HOST = os.environ.get("POSTGRES_HOST", "postgres.wowstore-data.svc.cluster.local")
    POSTGRES_DB = os.environ.get("POSTGRES_DB", "wowstore")
    POSTGRES_USER = os.environ.get("POSTGRES_USER", "wowstore_admin")
    POSTGRES_PASSWORD = os.environ.get("POSTGRES_PASSWORD", "")
    POSTGRES_PORT = int(os.environ.get("POSTGRES_PORT", "5432"))

    # n8n Workflow Engine
    N8N_URL = os.environ.get("N8N_URL", "http://n8n.n8n-workflows.svc.cluster.local:5678")
    N8N_API_KEY = os.environ.get("N8N_API_KEY", "")

    # AI Workstation (HuMo/3D Factory)
    AI_WORKSTATION_NAMESPACE = "3d-factory"
    AI_WORKSTATION_DEPLOYMENT = "ai-workstation"
    AI_WORKSTATION_SERVICE = "http://ai-workstation.3d-factory.svc.cluster.local:8080"

    # Vertex AI
    VERTEX_AI_PROJECT = os.environ.get("VERTEX_AI_PROJECT", "wowstore-ai-media-agent")
    VERTEX_AI_LOCATION = os.environ.get("VERTEX_AI_LOCATION", "europe-west4")
    VERTEX_AI_ENDPOINT = os.environ.get("VERTEX_AI_ENDPOINT", "")

    # Kubernetes API
    K8S_API_SERVER = os.environ.get("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc")
    K8S_TOKEN_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/token"
    K8S_CA_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"

    # CMS/Shopify MCP
    SHOPIFY_MCP_URL = os.environ.get("SHOPIFY_MCP_URL", "http://shopify-mcp-server.production.svc.cluster.local:3000")
    CMS_API_URL = os.environ.get("CMS_API_URL", "https://api.wowstore.live")

    # FAL.ai (3D Rendering)
    FAL_API_KEY = os.environ.get("FAL_KEY", "")
    FAL_WEBHOOK_URL = os.environ.get("FAL_WEBHOOK_URL", "")


# =============================================================================
# Job Types and Status
# =============================================================================

class JobType(Enum):
    # Self-hosted on GKE with GPU (HuMo)
    HUMO_VIDEO = "humo_video"

    # FAL.ai cloud (3D rendering)
    THREE_D_RENDER = "3d_render"      # FAL.ai - text/image to 3D
    PRODUCT_3D = "product_3d"          # FAL.ai - product 3D generation
    RENDER_VIDEO = "render_video"      # FAL.ai - 3D video rendering

    # Vertex AI (cloud)
    VERTEX_AI = "vertex_ai"
    IMAGE_GEN = "image_gen"            # Can use Vertex AI or FAL.ai

    # n8n workflows
    WORKFLOW = "workflow"


class JobStatus(Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class JobRequest:
    job_type: str
    input_params: Dict[str, Any]
    priority: int = 5
    callback_url: Optional[str] = None
    tenant_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


# =============================================================================
# Database Manager
# =============================================================================

class DatabaseManager:
    """Handles all PostgreSQL operations"""

    def __init__(self):
        self.config = {
            "host": ServiceConfig.POSTGRES_HOST,
            "database": ServiceConfig.POSTGRES_DB,
            "user": ServiceConfig.POSTGRES_USER,
            "password": ServiceConfig.POSTGRES_PASSWORD,
            "port": ServiceConfig.POSTGRES_PORT,
        }

    def get_connection(self):
        return psycopg2.connect(**self.config, cursor_factory=RealDictCursor)

    def create_job(self, job: JobRequest) -> str:
        """Create a new job in the queue"""
        conn = self.get_connection()
        try:
            with conn.cursor() as cursor:
                # Determine GPU requirements based on job type
                gpu_memory = self._get_gpu_requirements(job.job_type)
                estimated_duration = self._estimate_duration(job.job_type)

                cursor.execute("""
                    INSERT INTO ai_job_queue (
                        job_type, input_params, priority,
                        gpu_memory_gb, estimated_duration_seconds,
                        tenant_id, callback_url
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                    RETURNING job_id
                """, (
                    job.job_type,
                    Json(job.input_params),
                    job.priority,
                    gpu_memory,
                    estimated_duration,
                    job.tenant_id,
                    job.callback_url
                ))

                result = cursor.fetchone()
                conn.commit()
                job_id = str(result["job_id"])

                logger.info(f"Created job {job_id} of type {job.job_type}")
                return job_id

        except Exception as e:
            conn.rollback()
            logger.error(f"Error creating job: {e}")
            raise
        finally:
            conn.close()

    def get_job_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Get current status of a job"""
        conn = self.get_connection()
        try:
            with conn.cursor() as cursor:
                cursor.execute("""
                    SELECT job_id, job_type, status, priority,
                           created_at, started_at, completed_at,
                           output_url, output_metadata, error_message,
                           worker_id, retry_count
                    FROM ai_job_queue
                    WHERE job_id = %s
                """, (job_id,))

                result = cursor.fetchone()
                return dict(result) if result else None

        finally:
            conn.close()

    def get_queue_stats(self) -> Dict[str, Any]:
        """Get comprehensive queue statistics"""
        conn = self.get_connection()
        try:
            with conn.cursor() as cursor:
                # Overall stats
                cursor.execute("""
                    SELECT
                        COUNT(*) FILTER (WHERE status = 'queued') as queued,
                        COUNT(*) FILTER (WHERE status = 'processing') as processing,
                        COUNT(*) FILTER (WHERE status = 'completed') as completed_24h,
                        COUNT(*) FILTER (WHERE status = 'failed') as failed_24h,
                        AVG(actual_duration_seconds) FILTER (WHERE status = 'completed') as avg_duration
                    FROM ai_job_queue
                    WHERE created_at > NOW() - INTERVAL '24 hours'
                """)
                overall = dict(cursor.fetchone())

                # Per job type stats
                cursor.execute("""
                    SELECT job_type, status, COUNT(*) as count
                    FROM ai_job_queue
                    WHERE created_at > NOW() - INTERVAL '24 hours'
                    GROUP BY job_type, status
                """)
                by_type = [dict(row) for row in cursor.fetchall()]

                return {
                    "overall": overall,
                    "by_type": by_type,
                    "timestamp": datetime.utcnow().isoformat()
                }

        finally:
            conn.close()

    def log_orchestration_event(self, event_type: str, details: Dict[str, Any]):
        """Log orchestration events for monitoring"""
        conn = self.get_connection()
        try:
            with conn.cursor() as cursor:
                cursor.execute("""
                    INSERT INTO orchestration_logs (event_type, details, created_at)
                    VALUES (%s, %s, NOW())
                """, (event_type, Json(details)))
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to log event: {e}")
        finally:
            conn.close()

    def _get_gpu_requirements(self, job_type: str) -> int:
        """Determine GPU memory requirements"""
        requirements = {
            "humo_video": 24,
            "3d_render": 16,
            "image_gen": 12,
            "vertex_ai": 0,  # Uses Vertex AI endpoints
        }
        return requirements.get(job_type, 16)

    def _estimate_duration(self, job_type: str) -> int:
        """Estimate job duration in seconds"""
        estimates = {
            "humo_video": 480,  # 8 minutes
            "3d_render": 1800,  # 30 minutes
            "image_gen": 60,    # 1 minute
            "vertex_ai": 10,    # 10 seconds
        }
        return estimates.get(job_type, 300)


# =============================================================================
# Kubernetes Manager
# =============================================================================

class KubernetesManager:
    """Manages Kubernetes operations for AI workstation scaling"""

    def __init__(self):
        self.api_server = ServiceConfig.K8S_API_SERVER
        self.namespace = ServiceConfig.AI_WORKSTATION_NAMESPACE
        self.deployment = ServiceConfig.AI_WORKSTATION_DEPLOYMENT
        self._token = None

    @property
    def token(self) -> str:
        if self._token is None:
            try:
                with open(ServiceConfig.K8S_TOKEN_PATH, 'r') as f:
                    self._token = f.read().strip()
            except FileNotFoundError:
                logger.warning("K8s token not found, using fallback")
                self._token = os.environ.get("K8S_TOKEN", "")
        return self._token

    async def get_deployment_status(self) -> Dict[str, Any]:
        """Get current deployment status"""
        url = f"https://{self.api_server}/apis/apps/v1/namespaces/{self.namespace}/deployments/{self.deployment}"

        async with aiohttp.ClientSession() as session:
            headers = {"Authorization": f"Bearer {self.token}"}
            try:
                async with session.get(url, headers=headers, ssl=False) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        spec = data.get("spec", {})
                        status = data.get("status", {})
                        return {
                            "name": self.deployment,
                            "namespace": self.namespace,
                            "desired_replicas": spec.get("replicas", 0),
                            "ready_replicas": status.get("readyReplicas", 0),
                            "available_replicas": status.get("availableReplicas", 0),
                            "conditions": status.get("conditions", [])
                        }
                    else:
                        logger.error(f"Failed to get deployment: {resp.status}")
                        return {"error": f"Status {resp.status}"}
            except Exception as e:
                logger.error(f"K8s API error: {e}")
                return {"error": str(e)}

    async def scale_deployment(self, replicas: int) -> bool:
        """Scale the AI workstation deployment"""
        url = f"https://{self.api_server}/apis/apps/v1/namespaces/{self.namespace}/deployments/{self.deployment}/scale"

        payload = {
            "apiVersion": "autoscaling/v1",
            "kind": "Scale",
            "metadata": {"name": self.deployment, "namespace": self.namespace},
            "spec": {"replicas": replicas}
        }

        async with aiohttp.ClientSession() as session:
            headers = {
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json"
            }
            try:
                async with session.put(url, headers=headers, json=payload, ssl=False) as resp:
                    if resp.status in [200, 201]:
                        logger.info(f"Scaled {self.deployment} to {replicas} replicas")
                        return True
                    else:
                        logger.error(f"Failed to scale: {resp.status}")
                        return False
            except Exception as e:
                logger.error(f"Scale error: {e}")
                return False

    async def check_gpu_availability(self) -> Dict[str, Any]:
        """Check GPU node availability in cluster"""
        url = f"https://{self.api_server}/api/v1/nodes"

        async with aiohttp.ClientSession() as session:
            headers = {"Authorization": f"Bearer {self.token}"}
            try:
                async with session.get(url, headers=headers, ssl=False) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        gpu_nodes = []
                        for node in data.get("items", []):
                            labels = node.get("metadata", {}).get("labels", {})
                            if "nvidia.com/gpu" in labels or "cloud.google.com/gke-accelerator" in labels:
                                gpu_nodes.append({
                                    "name": node["metadata"]["name"],
                                    "accelerator": labels.get("cloud.google.com/gke-accelerator", "unknown"),
                                    "status": node["status"]["conditions"][-1]["type"] if node["status"].get("conditions") else "unknown"
                                })
                        return {"gpu_nodes": gpu_nodes, "count": len(gpu_nodes)}
                    return {"error": f"Status {resp.status}"}
            except Exception as e:
                return {"error": str(e)}


# =============================================================================
# n8n Workflow Manager
# =============================================================================

class N8nManager:
    """Manages n8n workflow operations"""

    def __init__(self):
        self.base_url = ServiceConfig.N8N_URL
        self.api_key = ServiceConfig.N8N_API_KEY

    async def trigger_workflow(self, workflow_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Trigger an n8n workflow via webhook"""
        url = f"{self.base_url}/webhook/{workflow_id}"

        async with aiohttp.ClientSession() as session:
            headers = {
                "Content-Type": "application/json",
                "X-N8N-API-KEY": self.api_key
            }
            try:
                async with session.post(url, headers=headers, json=data) as resp:
                    result = await resp.json() if resp.status == 200 else {"error": await resp.text()}
                    return {
                        "status": resp.status,
                        "workflow_id": workflow_id,
                        "result": result
                    }
            except Exception as e:
                return {"error": str(e), "workflow_id": workflow_id}

    async def get_workflow_executions(self, workflow_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent executions of a workflow"""
        url = f"{self.base_url}/api/v1/executions"

        async with aiohttp.ClientSession() as session:
            headers = {"X-N8N-API-KEY": self.api_key}
            params = {"workflowId": workflow_id, "limit": limit}
            try:
                async with session.get(url, headers=headers, params=params) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    return []
            except Exception as e:
                logger.error(f"Failed to get executions: {e}")
                return []

    async def list_workflows(self) -> List[Dict[str, Any]]:
        """List all available workflows"""
        url = f"{self.base_url}/api/v1/workflows"

        async with aiohttp.ClientSession() as session:
            headers = {"X-N8N-API-KEY": self.api_key}
            try:
                async with session.get(url, headers=headers) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        return data.get("data", [])
                    return []
            except Exception as e:
                logger.error(f"Failed to list workflows: {e}")
                return []


# =============================================================================
# Vertex AI Manager
# =============================================================================

class VertexAIManager:
    """Manages Vertex AI operations"""

    def __init__(self):
        self.project = ServiceConfig.VERTEX_AI_PROJECT
        self.location = ServiceConfig.VERTEX_AI_LOCATION
        self.endpoint = ServiceConfig.VERTEX_AI_ENDPOINT

    async def generate_content(self, prompt: str, model: str = "gemini-1.5-pro") -> Dict[str, Any]:
        """Generate content using Vertex AI"""
        url = f"https://{self.location}-aiplatform.googleapis.com/v1/projects/{self.project}/locations/{self.location}/publishers/google/models/{model}:generateContent"

        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "maxOutputTokens": 2048,
                "temperature": 0.7
            }
        }

        async with aiohttp.ClientSession() as session:
            # Use default credentials from workload identity
            try:
                async with session.post(url, json=payload) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        return {
                            "success": True,
                            "content": data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", ""),
                            "model": model
                        }
                    return {"success": False, "error": f"Status {resp.status}"}
            except Exception as e:
                return {"success": False, "error": str(e)}

    async def analyze_image(self, image_url: str, prompt: str) -> Dict[str, Any]:
        """Analyze an image using Vertex AI Vision"""
        url = f"https://{self.location}-aiplatform.googleapis.com/v1/projects/{self.project}/locations/{self.location}/publishers/google/models/gemini-1.5-pro-vision:generateContent"

        payload = {
            "contents": [{
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {"fileData": {"mimeType": "image/jpeg", "fileUri": image_url}}
                ]
            }]
        }

        async with aiohttp.ClientSession() as session:
            try:
                async with session.post(url, json=payload) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        return {
                            "success": True,
                            "analysis": data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                        }
                    return {"success": False, "error": f"Status {resp.status}"}
            except Exception as e:
                return {"success": False, "error": str(e)}

    async def generate_embeddings(self, texts: List[str]) -> Dict[str, Any]:
        """Generate text embeddings for vector search"""
        url = f"https://{self.location}-aiplatform.googleapis.com/v1/projects/{self.project}/locations/{self.location}/publishers/google/models/text-embedding-004:predict"

        payload = {"instances": [{"content": text} for text in texts]}

        async with aiohttp.ClientSession() as session:
            try:
                async with session.post(url, json=payload) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        embeddings = [p.get("embeddings", {}).get("values", []) for p in data.get("predictions", [])]
                        return {"success": True, "embeddings": embeddings}
                    return {"success": False, "error": f"Status {resp.status}"}
            except Exception as e:
                return {"success": False, "error": str(e)}


# =============================================================================
# FAL.ai Manager (3D Rendering)
# =============================================================================

class FalAIManager:
    """Manages FAL.ai 3D rendering operations"""

    MODELS = {
        "text_to_3d": "fal-ai/triposr",
        "image_to_3d": "fal-ai/triposr",
        "instant_mesh": "fal-ai/instant-mesh",
        "stable_3d": "fal-ai/stable-3d",
    }

    def __init__(self):
        self.api_key = ServiceConfig.FAL_API_KEY
        self.base_url = "https://queue.fal.run"
        self.webhook_url = ServiceConfig.FAL_WEBHOOK_URL

    @property
    def headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Key {self.api_key}",
            "Content-Type": "application/json"
        }

    async def submit_3d_job(self, job_type: str, input_params: Dict[str, Any]) -> Dict[str, Any]:
        """Submit a 3D rendering job to FAL.ai"""
        model = self.MODELS.get(job_type, self.MODELS["text_to_3d"])
        url = f"{self.base_url}/{model}"

        payload = {"input": input_params}
        if self.webhook_url:
            payload["webhook_url"] = self.webhook_url

        async with aiohttp.ClientSession() as session:
            try:
                async with session.post(url, headers=self.headers, json=payload) as resp:
                    if resp.status in [200, 201]:
                        data = await resp.json()
                        return {
                            "success": True,
                            "request_id": data.get("request_id"),
                            "model": model,
                            "status_url": f"{self.base_url}/{model}/requests/{data.get('request_id')}/status"
                        }
                    else:
                        error = await resp.text()
                        return {"success": False, "error": error}
            except Exception as e:
                return {"success": False, "error": str(e)}

    async def get_job_status(self, model: str, request_id: str) -> Dict[str, Any]:
        """Get status of a FAL.ai job"""
        url = f"{self.base_url}/{model}/requests/{request_id}/status"

        async with aiohttp.ClientSession() as session:
            try:
                async with session.get(url, headers=self.headers) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    return {"error": f"Status {resp.status}"}
            except Exception as e:
                return {"error": str(e)}

    async def text_to_3d(self, prompt: str, negative_prompt: str = "") -> Dict[str, Any]:
        """Generate 3D model from text"""
        input_params = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "num_inference_steps": 50,
            "guidance_scale": 7.5
        }
        return await self.submit_3d_job("text_to_3d", input_params)

    async def image_to_3d(self, image_url: str) -> Dict[str, Any]:
        """Convert image to 3D model"""
        input_params = {
            "image_url": image_url,
            "do_remove_background": True,
            "foreground_ratio": 0.85
        }
        return await self.submit_3d_job("image_to_3d", input_params)

    async def generate_product_3d(self, product_name: str, description: str) -> Dict[str, Any]:
        """Generate 3D product model for e-commerce"""
        prompt = f"""High-quality 3D product model of {product_name}.
{description}
Professional e-commerce product photography quality.
Clean background, studio lighting."""
        return await self.text_to_3d(prompt)


# =============================================================================
# Unified Orchestrator
# =============================================================================

class UnifiedOrchestrator:
    """
    Central orchestration service that coordinates all backend systems
    """

    def __init__(self):
        self.db = DatabaseManager()
        self.k8s = KubernetesManager()
        self.n8n = N8nManager()
        self.vertex = VertexAIManager()
        self.fal = FalAIManager()

        logger.info("=" * 80)
        logger.info("Unified Orchestrator initialized")
        logger.info(f"  PostgreSQL: {ServiceConfig.POSTGRES_HOST}")
        logger.info(f"  n8n: {ServiceConfig.N8N_URL}")
        logger.info(f"  Vertex AI: {ServiceConfig.VERTEX_AI_PROJECT}/{ServiceConfig.VERTEX_AI_LOCATION}")
        logger.info(f"  FAL.ai: {'Configured' if ServiceConfig.FAL_API_KEY else 'Not configured'}")
        logger.info(f"  HuMo (GPU): {ServiceConfig.AI_WORKSTATION_SERVICE}")
        logger.info("=" * 80)

    async def submit_job(self, job_request: JobRequest) -> Dict[str, Any]:
        """
        Submit a job to the appropriate processing pipeline

        Routes based on job type:
        - humo_video, 3d_render, image_gen -> AI Workstation (GPU)
        - vertex_ai -> Vertex AI endpoints
        - workflow -> n8n workflows
        """
        job_type = job_request.job_type

        # Create job in database
        job_id = self.db.create_job(job_request)

        # Log the event
        self.db.log_orchestration_event("job_submitted", {
            "job_id": job_id,
            "job_type": job_type,
            "priority": job_request.priority
        })

        # Route based on job type
        # =====================================================================
        # HuMo Video Generation - Self-hosted on GKE with GPU
        # =====================================================================
        if job_type == "humo_video":
            # Goes to AI workstation via job queue (self-hosted GPU)
            await self._ensure_workers_available()
            return {
                "job_id": job_id,
                "status": "queued",
                "processor": "humo-gpu",
                "message": "Job queued for HuMo video generation on GKE GPU"
            }

        # =====================================================================
        # 3D Rendering - FAL.ai Cloud
        # =====================================================================
        elif job_type in ["3d_render", "product_3d", "render_video"]:
            # Routes to FAL.ai for 3D rendering
            subtype = job_request.input_params.get("subtype", "text_to_3d")

            if subtype == "image_to_3d":
                image_url = job_request.input_params.get("image_url", "")
                result = await self.fal.image_to_3d(image_url)
            elif subtype == "product_3d":
                product_name = job_request.input_params.get("product_name", "")
                description = job_request.input_params.get("description", "")
                result = await self.fal.generate_product_3d(product_name, description)
            else:
                prompt = job_request.input_params.get("prompt", "")
                result = await self.fal.text_to_3d(prompt)

            return {
                "job_id": job_id,
                "status": "submitted" if result.get("success") else "failed",
                "processor": "fal-ai",
                "fal_request_id": result.get("request_id"),
                "status_url": result.get("status_url"),
                "message": "Job submitted to FAL.ai for 3D rendering"
            }

        # =====================================================================
        # Image Generation - Vertex AI or FAL.ai
        # =====================================================================
        elif job_type == "image_gen":
            # Can use either Vertex AI Imagen or FAL.ai
            provider = job_request.input_params.get("provider", "vertex")

            if provider == "fal":
                prompt = job_request.input_params.get("prompt", "")
                result = await self.fal.text_to_3d(prompt)  # Or use dedicated image model
                return {
                    "job_id": job_id,
                    "status": "submitted" if result.get("success") else "failed",
                    "processor": "fal-ai",
                    "result": result
                }
            else:
                # Use Vertex AI Imagen
                prompt = job_request.input_params.get("prompt", "")
                result = await self.vertex.generate_content(
                    f"Generate an image description for: {prompt}"
                )
                return {
                    "job_id": job_id,
                    "status": "completed" if result["success"] else "failed",
                    "processor": "vertex-ai",
                    "result": result
                }

        # =====================================================================
        # Vertex AI - LLM/Vision operations
        # =====================================================================
        elif job_type == "vertex_ai":
            # Direct Vertex AI call
            prompt = job_request.input_params.get("prompt", "")
            result = await self.vertex.generate_content(prompt)
            return {
                "job_id": job_id,
                "status": "completed" if result["success"] else "failed",
                "processor": "vertex-ai",
                "result": result
            }

        # =====================================================================
        # n8n Workflow
        # =====================================================================
        elif job_type == "workflow":
            # Trigger n8n workflow
            workflow_id = job_request.input_params.get("workflow_id", "")
            workflow_data = job_request.input_params.get("data", {})
            result = await self.n8n.trigger_workflow(workflow_id, workflow_data)
            return {
                "job_id": job_id,
                "status": "triggered",
                "processor": "n8n",
                "result": result
            }

        else:
            return {
                "job_id": job_id,
                "status": "error",
                "message": f"Unknown job type: {job_type}"
            }

    async def _ensure_workers_available(self):
        """Check if AI workers are available, scale up if needed"""
        status = await self.k8s.get_deployment_status()

        if status.get("ready_replicas", 0) == 0:
            # No workers available, check queue
            queue_stats = self.db.get_queue_stats()
            queued_count = queue_stats["overall"].get("queued", 0)

            if queued_count > 0:
                logger.info(f"Scaling up AI workstation: {queued_count} jobs queued")
                await self.k8s.scale_deployment(1)

    async def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status"""
        # Gather all status information concurrently
        k8s_status, queue_stats, workflows = await asyncio.gather(
            self.k8s.get_deployment_status(),
            asyncio.to_thread(self.db.get_queue_stats),
            self.n8n.list_workflows(),
            return_exceptions=True
        )

        return {
            "timestamp": datetime.utcnow().isoformat(),
            "kubernetes": k8s_status if not isinstance(k8s_status, Exception) else {"error": str(k8s_status)},
            "job_queue": queue_stats if not isinstance(queue_stats, Exception) else {"error": str(queue_stats)},
            "n8n_workflows": len(workflows) if not isinstance(workflows, Exception) else 0,
            "services": {
                "postgres": "connected",
                "n8n": ServiceConfig.N8N_URL,
                "vertex_ai": f"{ServiceConfig.VERTEX_AI_PROJECT}/{ServiceConfig.VERTEX_AI_LOCATION}",
                "ai_workstation": ServiceConfig.AI_WORKSTATION_SERVICE
            }
        }

    async def orchestrate_3d_production(self, production_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        End-to-end 3D production orchestration

        Flow:
        1. Generate script with Vertex AI
        2. Create 3D assets with Blender
        3. Generate video with HuMo
        4. Trigger post-processing workflow
        """
        production_id = production_config.get("production_id", f"prod-{datetime.now().strftime('%Y%m%d%H%M%S')}")

        results = {
            "production_id": production_id,
            "stages": []
        }

        # Stage 1: Script generation (Vertex AI)
        if production_config.get("generate_script", True):
            script_prompt = production_config.get("script_prompt", "Create a product showcase script")
            script_result = await self.vertex.generate_content(script_prompt)
            results["stages"].append({
                "stage": "script_generation",
                "status": "completed" if script_result["success"] else "failed",
                "result": script_result
            })

        # Stage 2: 3D Render job
        if production_config.get("render_3d", True):
            render_job = JobRequest(
                job_type="3d_render",
                input_params=production_config.get("render_params", {}),
                priority=production_config.get("priority", 3),
                callback_url=production_config.get("callback_url")
            )
            render_result = await self.submit_job(render_job)
            results["stages"].append({
                "stage": "3d_render",
                "status": "queued",
                "job_id": render_result["job_id"]
            })

        # Stage 3: Video generation (HuMo)
        if production_config.get("generate_video", True):
            video_job = JobRequest(
                job_type="humo_video",
                input_params=production_config.get("video_params", {}),
                priority=production_config.get("priority", 3),
                callback_url=production_config.get("callback_url")
            )
            video_result = await self.submit_job(video_job)
            results["stages"].append({
                "stage": "humo_video",
                "status": "queued",
                "job_id": video_result["job_id"]
            })

        # Stage 4: Post-processing workflow (n8n)
        if production_config.get("post_process", True):
            workflow_id = production_config.get("post_process_workflow", "production-complete")
            workflow_result = await self.n8n.trigger_workflow(workflow_id, {
                "production_id": production_id,
                "stages": results["stages"]
            })
            results["stages"].append({
                "stage": "post_processing",
                "status": "triggered",
                "workflow": workflow_result
            })

        return results


# =============================================================================
# Flask API Routes
# =============================================================================

orchestrator = UnifiedOrchestrator()


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "service": "orchestrator"})


@app.route('/api/status', methods=['GET'])
def get_status():
    """Get system status"""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        status = loop.run_until_complete(orchestrator.get_system_status())
        return jsonify(status)
    finally:
        loop.close()


@app.route('/api/jobs', methods=['POST'])
def submit_job():
    """Submit a new job"""
    data = request.json

    job_request = JobRequest(
        job_type=data.get("job_type"),
        input_params=data.get("input_params", {}),
        priority=data.get("priority", 5),
        callback_url=data.get("callback_url"),
        tenant_id=data.get("tenant_id")
    )

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = loop.run_until_complete(orchestrator.submit_job(job_request))
        return jsonify(result)
    finally:
        loop.close()


@app.route('/api/jobs/<job_id>', methods=['GET'])
def get_job_status(job_id):
    """Get job status"""
    status = orchestrator.db.get_job_status(job_id)
    if status:
        return jsonify(status)
    return jsonify({"error": "Job not found"}), 404


@app.route('/api/queue/stats', methods=['GET'])
def get_queue_stats():
    """Get queue statistics"""
    stats = orchestrator.db.get_queue_stats()
    return jsonify(stats)


@app.route('/api/k8s/scale', methods=['POST'])
def scale_deployment():
    """Scale AI workstation deployment"""
    data = request.json
    replicas = data.get("replicas", 1)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        success = loop.run_until_complete(orchestrator.k8s.scale_deployment(replicas))
        return jsonify({"success": success, "replicas": replicas})
    finally:
        loop.close()


@app.route('/api/k8s/status', methods=['GET'])
def get_k8s_status():
    """Get Kubernetes deployment status"""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        status = loop.run_until_complete(orchestrator.k8s.get_deployment_status())
        return jsonify(status)
    finally:
        loop.close()


@app.route('/api/n8n/workflows', methods=['GET'])
def list_workflows():
    """List n8n workflows"""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        workflows = loop.run_until_complete(orchestrator.n8n.list_workflows())
        return jsonify({"workflows": workflows})
    finally:
        loop.close()


@app.route('/api/n8n/trigger/<workflow_id>', methods=['POST'])
def trigger_workflow(workflow_id):
    """Trigger an n8n workflow"""
    data = request.json or {}

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = loop.run_until_complete(orchestrator.n8n.trigger_workflow(workflow_id, data))
        return jsonify(result)
    finally:
        loop.close()


@app.route('/api/vertex/generate', methods=['POST'])
def vertex_generate():
    """Generate content with Vertex AI"""
    data = request.json
    prompt = data.get("prompt", "")
    model = data.get("model", "gemini-1.5-pro")

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = loop.run_until_complete(orchestrator.vertex.generate_content(prompt, model))
        return jsonify(result)
    finally:
        loop.close()


@app.route('/api/production/3d', methods=['POST'])
def orchestrate_3d():
    """Orchestrate full 3D production pipeline"""
    config = request.json

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = loop.run_until_complete(orchestrator.orchestrate_3d_production(config))
        return jsonify(result)
    finally:
        loop.close()


# =============================================================================
# FAL.ai Routes (3D Rendering)
# =============================================================================

@app.route('/api/fal/text-to-3d', methods=['POST'])
def fal_text_to_3d():
    """Generate 3D model from text using FAL.ai"""
    data = request.json
    prompt = data.get("prompt", "")
    negative_prompt = data.get("negative_prompt", "")

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = loop.run_until_complete(orchestrator.fal.text_to_3d(prompt, negative_prompt))
        return jsonify(result)
    finally:
        loop.close()


@app.route('/api/fal/image-to-3d', methods=['POST'])
def fal_image_to_3d():
    """Convert image to 3D using FAL.ai"""
    data = request.json
    image_url = data.get("image_url", "")

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = loop.run_until_complete(orchestrator.fal.image_to_3d(image_url))
        return jsonify(result)
    finally:
        loop.close()


@app.route('/api/fal/product-3d', methods=['POST'])
def fal_product_3d():
    """Generate product 3D model using FAL.ai"""
    data = request.json
    product_name = data.get("product_name", "")
    description = data.get("description", "")

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = loop.run_until_complete(orchestrator.fal.generate_product_3d(product_name, description))
        return jsonify(result)
    finally:
        loop.close()


@app.route('/api/fal/status/<request_id>', methods=['GET'])
def fal_job_status(request_id):
    """Get FAL.ai job status"""
    model = request.args.get("model", "fal-ai/triposr")

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = loop.run_until_complete(orchestrator.fal.get_job_status(model, request_id))
        return jsonify(result)
    finally:
        loop.close()


# =============================================================================
# HuMo Routes (Self-hosted GPU)
# =============================================================================

@app.route('/api/humo/video', methods=['POST'])
def humo_video():
    """Submit HuMo video generation job (self-hosted GPU)"""
    data = request.json

    job_request = JobRequest(
        job_type="humo_video",
        input_params=data.get("input_params", {}),
        priority=data.get("priority", 5),
        callback_url=data.get("callback_url")
    )

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = loop.run_until_complete(orchestrator.submit_job(job_request))
        return jsonify(result)
    finally:
        loop.close()


# =============================================================================
# Webhook Handlers
# =============================================================================

@app.route('/webhooks/fal', methods=['POST'])
def fal_webhook():
    """Handle FAL.ai completion webhooks"""
    data = request.json
    logger.info(f"FAL webhook received: {data.get('request_id')}")

    # Update job status in database
    request_id = data.get("request_id")
    status = data.get("status")
    output = data.get("output", {})

    # TODO: Map FAL request_id to our job_id and update status
    # This would be stored when we submit the job

    return jsonify({"received": True, "request_id": request_id})


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    logger.info(f"Starting Unified Orchestrator on port {port}")
    app.run(host="0.0.0.0", port=port, debug=False)
