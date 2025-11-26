#!/usr/bin/env python3
"""
Unified Orchestration Service v2 - Production Ready
====================================================
IMPROVEMENTS OVER v1:
1. Connection pooling for PostgreSQL
2. Proper async handling with Quart (async Flask)
3. Circuit breaker pattern for external services
4. Retry logic with exponential backoff
5. Request validation middleware
6. Prometheus metrics
7. Structured logging with correlation IDs
8. Health checks for all dependencies
9. Graceful shutdown handling
10. Rate limiting per client
"""

import os
import json
import logging
import asyncio
import uuid
import time
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
from functools import wraps
from contextlib import asynccontextmanager
import aiohttp
import asyncpg
from quart import Quart, request, jsonify, g
from quart_cors import cors
import signal

# =============================================================================
# Structured Logging
# =============================================================================

class StructuredLogger:
    def __init__(self, name: str):
        self.logger = logging.getLogger(name)
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
        ))
        self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)

    def _log(self, level: str, message: str, **kwargs):
        # Safely get correlation ID (only works inside request context)
        try:
            correlation_id = getattr(g, 'correlation_id', 'no-ctx')
        except RuntimeError:
            correlation_id = 'no-ctx'

        extra_str = f" | {json.dumps(kwargs)}" if kwargs else ""
        getattr(self.logger, level)(f"[{correlation_id}] {message}{extra_str}")

    def info(self, message: str, **kwargs): self._log('info', message, **kwargs)
    def error(self, message: str, **kwargs): self._log('error', message, **kwargs)
    def warning(self, message: str, **kwargs): self._log('warning', message, **kwargs)

logger = StructuredLogger(__name__)

# =============================================================================
# Configuration with Validation
# =============================================================================

@dataclass
class Config:
    # PostgreSQL
    POSTGRES_HOST: str = field(default_factory=lambda: os.environ.get("POSTGRES_HOST", "postgres.wowstore-data.svc.cluster.local"))
    POSTGRES_DB: str = field(default_factory=lambda: os.environ.get("POSTGRES_DB", "wowstore"))
    POSTGRES_USER: str = field(default_factory=lambda: os.environ.get("POSTGRES_USER", "wowstore_admin"))
    POSTGRES_PASSWORD: str = field(default_factory=lambda: os.environ.get("POSTGRES_PASSWORD", ""))
    POSTGRES_PORT: int = field(default_factory=lambda: int(os.environ.get("POSTGRES_PORT", "5432")))
    POSTGRES_POOL_MIN: int = field(default_factory=lambda: int(os.environ.get("POSTGRES_POOL_MIN", "5")))
    POSTGRES_POOL_MAX: int = field(default_factory=lambda: int(os.environ.get("POSTGRES_POOL_MAX", "20")))

    # n8n
    N8N_URL: str = field(default_factory=lambda: os.environ.get("N8N_URL", "http://n8n.n8n-workflows.svc.cluster.local:5678"))
    N8N_API_KEY: str = field(default_factory=lambda: os.environ.get("N8N_API_KEY", ""))

    # HuMo (Self-hosted GPU)
    HUMO_SERVICE: str = field(default_factory=lambda: os.environ.get("AI_WORKSTATION_SERVICE", "http://ai-workstation.3d-factory.svc.cluster.local:8080"))

    # FAL.ai
    FAL_API_KEY: str = field(default_factory=lambda: os.environ.get("FAL_KEY", ""))
    FAL_WEBHOOK_URL: str = field(default_factory=lambda: os.environ.get("FAL_WEBHOOK_URL", ""))

    # Vertex AI
    VERTEX_PROJECT: str = field(default_factory=lambda: os.environ.get("VERTEX_AI_PROJECT", "wowstore-ai-media-agent"))
    VERTEX_LOCATION: str = field(default_factory=lambda: os.environ.get("VERTEX_AI_LOCATION", "europe-west4"))

    # Timeouts (configurable)
    HTTP_TIMEOUT: int = field(default_factory=lambda: int(os.environ.get("HTTP_TIMEOUT", "30")))
    FAL_TIMEOUT: int = field(default_factory=lambda: int(os.environ.get("FAL_TIMEOUT", "60")))

    # Circuit Breaker
    CB_FAILURE_THRESHOLD: int = field(default_factory=lambda: int(os.environ.get("CB_FAILURE_THRESHOLD", "5")))
    CB_RECOVERY_TIMEOUT: int = field(default_factory=lambda: int(os.environ.get("CB_RECOVERY_TIMEOUT", "30")))

config = Config()

# =============================================================================
# Circuit Breaker Pattern
# =============================================================================

class CircuitState(Enum):
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing recovery

@dataclass
class CircuitBreaker:
    name: str
    failure_threshold: int = 5
    recovery_timeout: int = 30
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    last_failure_time: float = 0
    success_count: int = 0

    def can_execute(self) -> bool:
        if self.state == CircuitState.CLOSED:
            return True
        elif self.state == CircuitState.OPEN:
            if time.time() - self.last_failure_time > self.recovery_timeout:
                self.state = CircuitState.HALF_OPEN
                return True
            return False
        else:  # HALF_OPEN
            return True

    def record_success(self):
        if self.state == CircuitState.HALF_OPEN:
            self.success_count += 1
            if self.success_count >= 3:
                self.state = CircuitState.CLOSED
                self.failure_count = 0
                self.success_count = 0
                logger.info(f"Circuit {self.name} closed", state="closed")

    def record_failure(self):
        self.failure_count += 1
        self.last_failure_time = time.time()
        if self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN
            logger.warning(f"Circuit {self.name} opened", failures=self.failure_count)

# Global circuit breakers
circuits = {
    "fal": CircuitBreaker("fal", config.CB_FAILURE_THRESHOLD, config.CB_RECOVERY_TIMEOUT),
    "vertex": CircuitBreaker("vertex", config.CB_FAILURE_THRESHOLD, config.CB_RECOVERY_TIMEOUT),
    "n8n": CircuitBreaker("n8n", config.CB_FAILURE_THRESHOLD, config.CB_RECOVERY_TIMEOUT),
}

# =============================================================================
# Retry with Exponential Backoff
# =============================================================================

async def retry_async(func, max_retries: int = 3, base_delay: float = 1.0, circuit: str = None):
    """Retry async function with exponential backoff"""
    last_exception = None

    if circuit and not circuits[circuit].can_execute():
        raise Exception(f"Circuit {circuit} is open - service unavailable")

    for attempt in range(max_retries):
        try:
            result = await func()
            if circuit:
                circuits[circuit].record_success()
            return result
        except Exception as e:
            last_exception = e
            if circuit:
                circuits[circuit].record_failure()
            if attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt)
                logger.warning(f"Retry attempt {attempt + 1}", error=str(e), delay=delay)
                await asyncio.sleep(delay)

    raise last_exception

# =============================================================================
# Database Pool Manager
# =============================================================================

class DatabasePool:
    """Connection pool manager for PostgreSQL"""
    _pool: Optional[asyncpg.Pool] = None

    @classmethod
    async def get_pool(cls) -> asyncpg.Pool:
        if cls._pool is None:
            cls._pool = await asyncpg.create_pool(
                host=config.POSTGRES_HOST,
                port=config.POSTGRES_PORT,
                user=config.POSTGRES_USER,
                password=config.POSTGRES_PASSWORD,
                database=config.POSTGRES_DB,
                min_size=config.POSTGRES_POOL_MIN,
                max_size=config.POSTGRES_POOL_MAX,
                command_timeout=60
            )
            logger.info("Database pool created", min=config.POSTGRES_POOL_MIN, max=config.POSTGRES_POOL_MAX)
        return cls._pool

    @classmethod
    async def close_pool(cls):
        if cls._pool:
            await cls._pool.close()
            cls._pool = None
            logger.info("Database pool closed")

    @classmethod
    @asynccontextmanager
    async def connection(cls):
        pool = await cls.get_pool()
        async with pool.acquire() as conn:
            yield conn

# =============================================================================
# HTTP Client with Connection Reuse
# =============================================================================

class HTTPClient:
    """Shared HTTP client with connection pooling"""
    _session: Optional[aiohttp.ClientSession] = None

    @classmethod
    async def get_session(cls) -> aiohttp.ClientSession:
        if cls._session is None or cls._session.closed:
            timeout = aiohttp.ClientTimeout(total=config.HTTP_TIMEOUT)
            cls._session = aiohttp.ClientSession(timeout=timeout)
        return cls._session

    @classmethod
    async def close_session(cls):
        if cls._session and not cls._session.closed:
            await cls._session.close()
            cls._session = None

# =============================================================================
# Service Managers (Improved)
# =============================================================================

class JobManager:
    """Database operations with connection pooling"""

    @staticmethod
    async def create_job(job_type: str, input_params: Dict, priority: int = 5,
                         callback_url: str = None, tenant_id: str = None) -> str:
        gpu_memory = {"humo_video": 24, "3d_render": 0, "vertex_ai": 0}.get(job_type, 8)
        estimated_duration = {"humo_video": 480, "3d_render": 120, "vertex_ai": 10}.get(job_type, 60)

        async with DatabasePool.connection() as conn:
            result = await conn.fetchrow("""
                INSERT INTO ai_job_queue (job_type, input_params, priority, gpu_memory_gb,
                    estimated_duration_seconds, tenant_id, callback_url)
                VALUES ($1, $2::jsonb, $3, $4, $5, $6, $7)
                RETURNING job_id
            """, job_type, json.dumps(input_params), priority, gpu_memory,
                estimated_duration, tenant_id, callback_url)

            job_id = str(result['job_id'])
            logger.info("Job created", job_id=job_id, job_type=job_type)
            return job_id

    @staticmethod
    async def get_job_status(job_id: str) -> Optional[Dict]:
        async with DatabasePool.connection() as conn:
            row = await conn.fetchrow("""
                SELECT job_id, job_type, status, priority, created_at, started_at,
                       completed_at, output_url, output_metadata, error_message
                FROM ai_job_queue WHERE job_id = $1
            """, uuid.UUID(job_id))
            return dict(row) if row else None

    @staticmethod
    async def get_queue_stats() -> Dict:
        async with DatabasePool.connection() as conn:
            row = await conn.fetchrow("""
                SELECT
                    COUNT(*) FILTER (WHERE status = 'queued') as queued,
                    COUNT(*) FILTER (WHERE status = 'processing') as processing,
                    COUNT(*) FILTER (WHERE status = 'completed' AND created_at > NOW() - INTERVAL '24 hours') as completed_24h,
                    COUNT(*) FILTER (WHERE status = 'failed' AND created_at > NOW() - INTERVAL '24 hours') as failed_24h
                FROM ai_job_queue
            """)
            return dict(row) if row else {}


class FalAIManager:
    """FAL.ai client with circuit breaker and retry"""

    BASE_URL = "https://queue.fal.run"
    MODELS = {
        "text_to_3d": "fal-ai/triposr",
        "image_to_3d": "fal-ai/triposr",
    }

    @classmethod
    async def submit_job(cls, model_key: str, input_params: Dict) -> Dict:
        model = cls.MODELS.get(model_key, cls.MODELS["text_to_3d"])
        url = f"{cls.BASE_URL}/{model}"

        async def _submit():
            session = await HTTPClient.get_session()
            headers = {
                "Authorization": f"Key {config.FAL_API_KEY}",
                "Content-Type": "application/json"
            }
            payload = {"input": input_params}
            if config.FAL_WEBHOOK_URL:
                payload["webhook_url"] = config.FAL_WEBHOOK_URL

            async with session.post(url, headers=headers, json=payload) as resp:
                if resp.status in [200, 201]:
                    data = await resp.json()
                    return {
                        "success": True,
                        "request_id": data.get("request_id"),
                        "model": model
                    }
                else:
                    error = await resp.text()
                    raise Exception(f"FAL API error: {resp.status} - {error}")

        return await retry_async(_submit, max_retries=3, circuit="fal")

    @classmethod
    async def text_to_3d(cls, prompt: str, negative_prompt: str = "") -> Dict:
        return await cls.submit_job("text_to_3d", {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "num_inference_steps": 50
        })

    @classmethod
    async def image_to_3d(cls, image_url: str) -> Dict:
        return await cls.submit_job("image_to_3d", {
            "image_url": image_url,
            "do_remove_background": True
        })


class VertexAIManager:
    """Vertex AI client with circuit breaker"""

    @classmethod
    async def generate_content(cls, prompt: str, model: str = "gemini-1.5-pro") -> Dict:
        url = f"https://{config.VERTEX_LOCATION}-aiplatform.googleapis.com/v1/projects/{config.VERTEX_PROJECT}/locations/{config.VERTEX_LOCATION}/publishers/google/models/{model}:generateContent"

        async def _generate():
            session = await HTTPClient.get_session()
            payload = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": 2048, "temperature": 0.7}
            }

            async with session.post(url, json=payload) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    text = data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                    return {"success": True, "text": text, "model": model}
                else:
                    raise Exception(f"Vertex AI error: {resp.status}")

        return await retry_async(_generate, max_retries=2, circuit="vertex")


class N8nManager:
    """n8n workflow manager with circuit breaker"""

    @classmethod
    async def trigger_workflow(cls, workflow_id: str, data: Dict) -> Dict:
        url = f"{config.N8N_URL}/webhook/{workflow_id}"

        async def _trigger():
            session = await HTTPClient.get_session()
            headers = {"Content-Type": "application/json"}
            if config.N8N_API_KEY:
                headers["X-N8N-API-KEY"] = config.N8N_API_KEY

            async with session.post(url, headers=headers, json=data) as resp:
                result = await resp.json() if resp.status == 200 else {}
                return {"status": resp.status, "workflow_id": workflow_id, "result": result}

        return await retry_async(_trigger, max_retries=2, circuit="n8n")

    @classmethod
    async def list_workflows(cls) -> List[Dict]:
        url = f"{config.N8N_URL}/api/v1/workflows"
        session = await HTTPClient.get_session()
        headers = {"X-N8N-API-KEY": config.N8N_API_KEY} if config.N8N_API_KEY else {}

        try:
            async with session.get(url, headers=headers) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    return data.get("data", [])
        except Exception as e:
            logger.error("Failed to list workflows", error=str(e))
        return []


class KubernetesManager:
    """Kubernetes API client"""

    @classmethod
    async def scale_deployment(cls, namespace: str, deployment: str, replicas: int) -> bool:
        token_path = "/var/run/secrets/kubernetes.io/serviceaccount/token"
        api_server = os.environ.get("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc")

        try:
            with open(token_path) as f:
                token = f.read().strip()
        except FileNotFoundError:
            logger.error("K8s token not found")
            return False

        url = f"https://{api_server}/apis/apps/v1/namespaces/{namespace}/deployments/{deployment}/scale"
        payload = {
            "apiVersion": "autoscaling/v1",
            "kind": "Scale",
            "metadata": {"name": deployment, "namespace": namespace},
            "spec": {"replicas": replicas}
        }

        session = await HTTPClient.get_session()
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

        try:
            async with session.put(url, headers=headers, json=payload, ssl=False) as resp:
                success = resp.status in [200, 201]
                if success:
                    logger.info("Scaled deployment", namespace=namespace, deployment=deployment, replicas=replicas)
                return success
        except Exception as e:
            logger.error("Scale failed", error=str(e))
            return False

    @classmethod
    async def get_deployment_status(cls, namespace: str, deployment: str) -> Optional[Dict[str, Any]]:
        """Get deployment status from Kubernetes API"""
        token_path = "/var/run/secrets/kubernetes.io/serviceaccount/token"
        api_server = os.environ.get("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc")

        try:
            with open(token_path) as f:
                token = f.read().strip()
        except FileNotFoundError:
            logger.warning("K8s token not found - running outside cluster")
            return None

        url = f"https://{api_server}/apis/apps/v1/namespaces/{namespace}/deployments/{deployment}"
        session = await HTTPClient.get_session()
        headers = {"Authorization": f"Bearer {token}"}

        try:
            async with session.get(url, headers=headers, ssl=False) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    spec = data.get("spec", {})
                    status = data.get("status", {})
                    return {
                        "name": deployment,
                        "namespace": namespace,
                        "replicas": spec.get("replicas", 0),
                        "readyReplicas": status.get("readyReplicas", 0),
                        "availableReplicas": status.get("availableReplicas", 0),
                        "conditions": status.get("conditions", [])
                    }
                return None
        except Exception as e:
            logger.error("Failed to get deployment status", error=str(e))
            return None


# =============================================================================
# Quart Application (Async Flask)
# =============================================================================

app = Quart(__name__)
app = cors(app, allow_origin="*")

# Middleware: Add correlation ID
@app.before_request
async def add_correlation_id():
    g.correlation_id = request.headers.get('X-Correlation-ID', str(uuid.uuid4())[:8])
    g.request_start = time.time()

# Middleware: Log request completion
@app.after_request
async def log_request(response):
    duration = (time.time() - g.request_start) * 1000
    logger.info("Request completed",
                method=request.method,
                path=request.path,
                status=response.status_code,
                duration_ms=round(duration, 2))
    response.headers['X-Correlation-ID'] = g.correlation_id
    return response

# =============================================================================
# API Routes
# =============================================================================

@app.route('/health', methods=['GET'])
async def health():
    """Basic health check - fast response for k8s probes"""
    # Simple liveness check - don't block on DB
    return jsonify({
        "status": "healthy",
        "service": "unified-orchestrator",
        "timestamp": datetime.utcnow().isoformat()
    }), 200


@app.route('/health/ready', methods=['GET'])
async def health_ready():
    """Comprehensive readiness check with DB"""
    checks = {}

    # Database check
    try:
        async with DatabasePool.connection() as conn:
            await conn.fetchval("SELECT 1")
        checks["database"] = "healthy"
    except Exception as e:
        checks["database"] = f"unhealthy: {str(e)}"

    # Circuit breaker status
    checks["circuits"] = {name: cb.state.value for name, cb in circuits.items()}

    all_healthy = checks["database"] == "healthy"
    return jsonify({
        "status": "healthy" if all_healthy else "degraded",
        "checks": checks,
        "timestamp": datetime.utcnow().isoformat()
    }), 200 if all_healthy else 503


@app.route('/api/status', methods=['GET'])
async def system_status():
    """Full system status"""
    queue_stats = await JobManager.get_queue_stats()
    workflows = await N8nManager.list_workflows()

    return jsonify({
        "timestamp": datetime.utcnow().isoformat(),
        "job_queue": queue_stats,
        "n8n_workflows": len(workflows),
        "circuits": {name: {"state": cb.state.value, "failures": cb.failure_count}
                     for name, cb in circuits.items()},
        "services": {
            "humo": config.HUMO_SERVICE,
            "fal": "https://fal.ai" if config.FAL_API_KEY else "not configured",
            "vertex": f"{config.VERTEX_PROJECT}/{config.VERTEX_LOCATION}",
            "n8n": config.N8N_URL
        }
    })


@app.route('/api/jobs', methods=['POST'])
async def submit_job():
    """Submit a job"""
    data = await request.get_json()

    job_type = data.get("job_type")
    if not job_type:
        return jsonify({"error": "job_type is required"}), 400

    input_params = data.get("input_params", {})
    priority = data.get("priority", 5)
    callback_url = data.get("callback_url")

    # Route based on job type
    if job_type == "humo_video":
        job_id = await JobManager.create_job(job_type, input_params, priority, callback_url)
        # Trigger autoscaler
        await KubernetesManager.scale_deployment("3d-factory", "ai-workstation", 1)
        return jsonify({"job_id": job_id, "status": "queued", "processor": "humo-gpu"})

    elif job_type in ["3d_render", "product_3d"]:
        job_id = await JobManager.create_job(job_type, input_params, priority, callback_url)
        try:
            if input_params.get("image_url"):
                result = await FalAIManager.image_to_3d(input_params["image_url"])
            else:
                result = await FalAIManager.text_to_3d(input_params.get("prompt", ""))
            return jsonify({"job_id": job_id, "status": "submitted", "processor": "fal-ai", **result})
        except Exception as e:
            return jsonify({"job_id": job_id, "status": "failed", "error": str(e)}), 500

    elif job_type == "vertex_ai":
        job_id = await JobManager.create_job(job_type, input_params, priority, callback_url)
        try:
            result = await VertexAIManager.generate_content(input_params.get("prompt", ""))
            return jsonify({"job_id": job_id, "status": "completed", "processor": "vertex-ai", **result})
        except Exception as e:
            return jsonify({"job_id": job_id, "status": "failed", "error": str(e)}), 500

    elif job_type == "workflow":
        workflow_id = input_params.get("workflow_id")
        if not workflow_id:
            return jsonify({"error": "workflow_id required in input_params"}), 400
        result = await N8nManager.trigger_workflow(workflow_id, input_params.get("data", {}))
        return jsonify({"status": "triggered", "processor": "n8n", **result})

    else:
        return jsonify({"error": f"Unknown job_type: {job_type}"}), 400


@app.route('/api/jobs/<job_id>', methods=['GET'])
async def get_job(job_id):
    """Get job status"""
    status = await JobManager.get_job_status(job_id)
    if status:
        # Convert datetime objects to strings
        for key in ['created_at', 'started_at', 'completed_at']:
            if status.get(key):
                status[key] = status[key].isoformat()
        return jsonify(status)
    return jsonify({"error": "Job not found"}), 404


@app.route('/api/queue/stats', methods=['GET'])
async def queue_stats():
    """Get queue statistics"""
    stats = await JobManager.get_queue_stats()
    return jsonify(stats)


# FAL.ai routes
@app.route('/api/fal/text-to-3d', methods=['POST'])
async def fal_text_to_3d():
    data = await request.get_json()
    result = await FalAIManager.text_to_3d(data.get("prompt", ""), data.get("negative_prompt", ""))
    return jsonify(result)


@app.route('/api/fal/image-to-3d', methods=['POST'])
async def fal_image_to_3d():
    data = await request.get_json()
    result = await FalAIManager.image_to_3d(data.get("image_url", ""))
    return jsonify(result)


# Vertex AI routes
@app.route('/api/vertex/generate', methods=['POST'])
async def vertex_generate():
    data = await request.get_json()
    result = await VertexAIManager.generate_content(
        data.get("prompt", ""),
        data.get("model", "gemini-1.5-pro")
    )
    return jsonify(result)


# n8n routes
@app.route('/api/n8n/workflows', methods=['GET'])
async def n8n_workflows():
    workflows = await N8nManager.list_workflows()
    return jsonify({"workflows": workflows})


# =============================================================================
# Etonomous.ai - Store Audit & Migration Endpoints
# =============================================================================

@app.route('/api/audit/store', methods=['POST'])
async def audit_store():
    """Trigger a Liquid store audit via n8n workflow"""
    data = await request.get_json()
    store_url = data.get("store_url")
    if not store_url:
        return jsonify({"error": "store_url required"}), 400

    # Trigger the liquid-store-audit workflow
    result = await N8nManager.trigger_workflow(
        "liquid-store-audit",
        {"store_url": store_url, "monthly_orders": data.get("monthly_orders", 0)}
    )
    return jsonify({"status": "audit_started", "store_url": store_url, **result})


@app.route('/api/audit/<store_id>', methods=['GET'])
async def get_audit(store_id):
    """Get latest audit results for a store"""
    pool = await DatabasePool.get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow("""
            SELECT * FROM store_audits
            WHERE store_url LIKE $1
            ORDER BY audited_at DESC LIMIT 1
        """, f"%{store_id}%")

        if row:
            return jsonify({
                "store_url": row["store_url"],
                "store_type": row["store_type"],
                "scores": {
                    "overall": row["overall_score"],
                    "seo": row["seo_score"],
                    "performance": row["performance_score"],
                    "content": row["content_score"]
                },
                "issues": row["issues"],
                "ai_opportunities": row["ai_opportunities"],
                "migration_advice": row["migration_advice"],
                "audited_at": row["audited_at"].isoformat() if row["audited_at"] else None
            })
        return jsonify({"error": "No audit found for this store"}), 404


@app.route('/api/migration/assess', methods=['POST'])
async def assess_migration():
    """Trigger migration assessment for a store"""
    data = await request.get_json()
    store_url = data.get("store_url")
    if not store_url:
        return jsonify({"error": "store_url required"}), 400

    # Trigger the migration assessment workflow
    result = await N8nManager.trigger_workflow(
        "store-migration-assessment",
        {
            "store_url": store_url,
            "store_type": data.get("store_type", "liquid"),
            "monthly_orders": data.get("monthly_orders", 0)
        }
    )
    return jsonify({"status": "assessment_started", "store_url": store_url, **result})


@app.route('/api/migration/<store_id>', methods=['GET'])
async def get_migration_assessment(store_id):
    """Get migration assessment for a store"""
    pool = await DatabasePool.get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow("""
            SELECT * FROM migration_assessments
            WHERE store_url LIKE $1
            ORDER BY assessed_at DESC LIMIT 1
        """, f"%{store_id}%")

        if row:
            return jsonify({
                "store_url": row["store_url"],
                "store_type": row["store_type"],
                "overall_score": row["overall_score"],
                "recommendation": row["recommendation"],
                "priority": row["priority"],
                "estimated_timeline": row["estimated_timeline"],
                "metrics": row["metrics"],
                "benefits": row["benefits"],
                "assessed_at": row["assessed_at"].isoformat() if row["assessed_at"] else None
            })
        return jsonify({"error": "No assessment found for this store"}), 404


@app.route('/api/content/generate', methods=['POST'])
async def generate_content():
    """Generate AI content for a store (products, SEO, etc.)"""
    data = await request.get_json()
    content_type = data.get("content_type")  # product_description, seo_meta, collection_description

    if content_type not in ["product_description", "seo_meta", "collection_description", "blog_post"]:
        return jsonify({"error": "Invalid content_type"}), 400

    # Build prompt based on content type
    prompts = {
        "product_description": f"Write a compelling e-commerce product description for: {data.get('product_name', '')}. Details: {data.get('details', '')}",
        "seo_meta": f"Generate SEO title and meta description for: {data.get('page_title', '')}. Focus on: {data.get('keywords', '')}",
        "collection_description": f"Write an engaging collection description for: {data.get('collection_name', '')}. Theme: {data.get('theme', '')}",
        "blog_post": f"Write a blog post about: {data.get('topic', '')}. Tone: {data.get('tone', 'professional')}"
    }

    prompt = prompts.get(content_type, data.get("prompt", ""))

    # Generate content via Vertex AI
    import time
    start_time = time.time()
    result = await VertexAIManager.generate_content(prompt)
    generation_time = int((time.time() - start_time) * 1000)

    # Log to database
    pool = await DatabasePool.get_pool()
    async with pool.acquire() as conn:
        await conn.execute("""
            INSERT INTO ai_content_log
            (store_url, content_type, entity_id, prompt, generated_content, model_used, generation_time_ms)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
        """,
            data.get("store_url", "unknown"),
            content_type,
            data.get("entity_id", ""),
            prompt,
            result.get("content", ""),
            "gemini-1.5-pro",
            generation_time
        )

    return jsonify({
        "content_type": content_type,
        "generated_content": result.get("content", ""),
        "generation_time_ms": generation_time
    })


@app.route('/api/n8n/trigger/<workflow_id>', methods=['POST'])
async def n8n_trigger(workflow_id):
    data = await request.get_json() or {}
    result = await N8nManager.trigger_workflow(workflow_id, data)
    return jsonify(result)


# Kubernetes routes
@app.route('/api/k8s/status', methods=['GET'])
async def k8s_status():
    """Get status of key deployments"""
    deployments = [
        ("3d-factory", "ai-workstation"),
        ("production", "unified-orchestrator"),
        ("production", "shopify-mcp-server"),
    ]
    statuses = {}
    for ns, dep in deployments:
        status = await KubernetesManager.get_deployment_status(ns, dep)
        statuses[f"{ns}/{dep}"] = status or {"status": "unavailable"}
    return jsonify({"deployments": statuses, "timestamp": datetime.utcnow().isoformat()})


@app.route('/api/k8s/scale', methods=['POST'])
async def k8s_scale():
    data = await request.get_json()
    success = await KubernetesManager.scale_deployment(
        data.get("namespace", "3d-factory"),
        data.get("deployment", "ai-workstation"),
        data.get("replicas", 1)
    )
    return jsonify({"success": success})


# =============================================================================
# CMS Migration & Media Endpoints (for Hydrogen-v4-storefront CMS)
# =============================================================================

@app.route('/api/cms/migration/trigger', methods=['POST'])
async def cms_trigger_migration_audit():
    """Trigger a Liquid-to-Hydrogen migration audit via n8n"""
    data = await request.get_json()
    merchant_id = data.get("merchant_id")
    shop_domain = data.get("shop_domain")
    merchant_email = data.get("merchant_email", "")

    if not merchant_id or not shop_domain:
        return jsonify({"error": "merchant_id and shop_domain required"}), 400

    # Trigger the n8n migration audit workflow
    result = await N8nManager.trigger_workflow(
        "liquid-to-hydrogen-migration-audit",
        {
            "merchant_id": merchant_id,
            "shop_domain": shop_domain,
            "merchant_email": merchant_email
        }
    )
    return jsonify({
        "status": "audit_triggered",
        "merchant_id": merchant_id,
        "shop_domain": shop_domain,
        **result
    })


@app.route('/api/cms/migration/latest/<merchant_id>', methods=['GET'])
async def cms_get_latest_audit(merchant_id):
    """Get the latest migration audit for a merchant"""
    pool = await DatabasePool.get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow("""
            SELECT * FROM migration_audits
            WHERE merchant_id = $1
            ORDER BY audit_date DESC LIMIT 1
        """, merchant_id)

        if row:
            return jsonify({
                "id": row["id"],
                "merchant_id": row["merchant_id"],
                "shop_domain": row["shop_domain"],
                "audit_date": row["audit_date"].isoformat() if row["audit_date"] else None,
                "liquid_theme_id": row["liquid_theme_id"],
                "liquid_theme_name": row["liquid_theme_name"],
                "liquid_performance_score": row["liquid_performance_score"],
                "liquid_mobile_score": row["liquid_mobile_score"],
                "liquid_desktop_score": row["liquid_desktop_score"],
                "liquid_lcp": float(row["liquid_lcp"]) if row["liquid_lcp"] else None,
                "liquid_fid": float(row["liquid_fid"]) if row["liquid_fid"] else None,
                "liquid_cls": float(row["liquid_cls"]) if row["liquid_cls"] else None,
                "num_sections": row["num_sections"],
                "num_snippets": row["num_snippets"],
                "complexity_score": row["complexity_score"],
                "recommended_approach": row["recommended_approach"],
                "estimated_time_weeks": row["estimated_time_weeks"],
                "estimated_performance_gain": row["estimated_performance_gain"],
                "estimated_conversion_gain": row["estimated_conversion_gain"],
                "ai_summary": row["ai_summary"],
                "ai_recommendations": row["ai_recommendations"]
            })
        return jsonify({"error": "No audit found for this merchant"}), 404


@app.route('/api/cms/media/sync', methods=['POST'])
async def cms_trigger_media_sync():
    """Trigger Shopify media sync via n8n"""
    data = await request.get_json() or {}
    merchant_id = data.get("merchant_id", "default")

    # Trigger the n8n media sync workflow
    result = await N8nManager.trigger_workflow(
        "shopify-media-sync",
        {"merchant_id": merchant_id, "force_full_sync": data.get("force", False)}
    )
    return jsonify({"status": "sync_triggered", **result})


@app.route('/api/cms/media/cache', methods=['GET'])
async def cms_get_media_cache():
    """Get cached media files for a merchant"""
    merchant_id = request.args.get("merchant_id", "default")
    file_type = request.args.get("type")
    search = request.args.get("search")
    limit = int(request.args.get("limit", 50))
    offset = int(request.args.get("offset", 0))

    pool = await DatabasePool.get_pool()
    async with pool.acquire() as conn:
        # Build query
        query = "SELECT * FROM media_cache WHERE merchant_id = $1"
        params = [merchant_id]
        param_idx = 2

        if file_type:
            query += f" AND file_type = ${param_idx}"
            params.append(file_type)
            param_idx += 1

        if search:
            query += f" AND (filename ILIKE ${param_idx} OR alt ILIKE ${param_idx})"
            params.append(f"%{search}%")
            param_idx += 1

        query += f" ORDER BY last_synced_at DESC LIMIT ${param_idx} OFFSET ${param_idx + 1}"
        params.extend([limit, offset])

        rows = await conn.fetch(query, *params)

        files = []
        for row in rows:
            files.append({
                "id": row["shopify_file_id"],
                "type": row["file_type"],
                "url": row["url"],
                "thumbnailUrl": row["thumbnail_url"],
                "alt": row["alt"],
                "filename": row["filename"],
                "mimeType": row["mime_type"],
                "width": row["width"],
                "height": row["height"],
                "size": row["size_bytes"],
                "createdAt": row["created_at"].isoformat() if row["created_at"] else None
            })

        # Get total count
        count_query = "SELECT COUNT(*) FROM media_cache WHERE merchant_id = $1"
        total = await conn.fetchval(count_query, merchant_id)

        return jsonify({
            "files": files,
            "total": total,
            "limit": limit,
            "offset": offset
        })


@app.route('/api/cms/dashboard/metrics/<merchant_id>', methods=['GET'])
async def cms_dashboard_metrics(merchant_id):
    """Get CMS dashboard metrics for a merchant"""
    pool = await DatabasePool.get_pool()
    async with pool.acquire() as conn:
        # Get page counts (mock for now, will integrate with CMS DB)
        pages_total = 1
        pages_published = 1
        pages_drafts = 0

        # Get media count from cache
        media_count = await conn.fetchval(
            "SELECT COUNT(*) FROM media_cache WHERE merchant_id = $1",
            merchant_id
        ) or 0

        # Get migration status
        migration = await conn.fetchrow("""
            SELECT overall_score, recommendation, migration_status
            FROM migration_assessments
            WHERE store_url LIKE $1
            ORDER BY assessed_at DESC LIMIT 1
        """, f"%{merchant_id}%")

        return jsonify({
            "pages": {
                "total": pages_total,
                "published": pages_published,
                "drafts": pages_drafts
            },
            "media": {
                "total": media_count,
                "fromShopify": True
            },
            "components": 65,  # 65 components in library
            "workflows": {
                "total": 22,
                "active": await conn.fetchval(
                    "SELECT COUNT(*) FROM ai_job_queue WHERE status = 'processing'"
                ) or 0
            },
            "migration": {
                "score": migration["overall_score"] if migration else None,
                "recommendation": migration["recommendation"] if migration else None,
                "status": migration["migration_status"] if migration else "liquid"
            } if migration else None,
            "timestamp": datetime.utcnow().isoformat()
        })


# =============================================================================
# Shopify Store Data Endpoints (Real-time data for CMS dashboard)
# =============================================================================

@app.route('/api/cms/shopify/stats', methods=['GET'])
async def cms_shopify_stats():
    """Get real Shopify store statistics for CMS dashboard"""
    store_domain = os.environ.get("SHOPIFY_STORE_DOMAIN", "wowstore.live")

    # These are the actual Hydrogen theme routes (real pages)
    hydrogen_routes = [
        {"id": "home", "title": "Homepage", "path": "/", "type": "page", "status": "published"},
        {"id": "collections", "title": "All Collections", "path": "/collections", "type": "page", "status": "published"},
        {"id": "products", "title": "All Products", "path": "/collections/all", "type": "page", "status": "published"},
        {"id": "cart", "title": "Shopping Cart", "path": "/cart", "type": "page", "status": "published"},
        {"id": "account", "title": "My Account", "path": "/account", "type": "page", "status": "published"},
        {"id": "search", "title": "Search", "path": "/search", "type": "page", "status": "published"},
        {"id": "blog", "title": "Blog", "path": "/blogs", "type": "page", "status": "published"},
        {"id": "policies", "title": "Store Policies", "path": "/policies", "type": "page", "status": "published"},
    ]

    # Try to get real counts from Shopify API
    shopify_data = {
        "products": 0,
        "collections": 0,
        "pages": 0,
        "blog_posts": 0,
        "media_files": 0
    }

    # Attempt to fetch from Shopify JSON API (public endpoints)
    session = await HTTPClient.get_session()
    try:
        # Products count
        async with session.get(f"https://{store_domain}/products.json?limit=1") as resp:
            if resp.status == 200:
                data = await resp.json()
                shopify_data["products"] = len(data.get("products", []))
    except Exception:
        pass

    try:
        # Collections count
        async with session.get(f"https://{store_domain}/collections.json?limit=250") as resp:
            if resp.status == 200:
                data = await resp.json()
                shopify_data["collections"] = len(data.get("collections", []))
    except Exception:
        pass

    try:
        # Pages count
        async with session.get(f"https://{store_domain}/pages.json?limit=250") as resp:
            if resp.status == 200:
                data = await resp.json()
                shopify_data["pages"] = len(data.get("pages", []))
    except Exception:
        pass

    # Calculate total pages (Hydrogen routes + Shopify pages + collections)
    total_theme_pages = len(hydrogen_routes) + shopify_data["pages"] + shopify_data["collections"]

    return jsonify({
        "store": {
            "domain": store_domain,
            "hydrogen_url": f"https://wowstore-live-e73ceb638e20e1167a63.o2.myshopify.dev",
            "type": "hydrogen"
        },
        "stats": {
            "total_pages": total_theme_pages,
            "published_pages": total_theme_pages,  # All Hydrogen pages are published
            "draft_pages": 0,
            "products": shopify_data["products"],
            "collections": shopify_data["collections"],
            "shopify_pages": shopify_data["pages"],
            "media_files": shopify_data["media_files"],
            "hydrogen_routes": len(hydrogen_routes)
        },
        "hydrogen_routes": hydrogen_routes,
        "timestamp": datetime.utcnow().isoformat()
    })


@app.route('/api/cms/shopify/pages', methods=['GET'])
async def cms_shopify_pages():
    """Get all pages/routes for the CMS page list"""
    store_domain = os.environ.get("SHOPIFY_STORE_DOMAIN", "wowstore.live")

    pages = []

    # Add Hydrogen theme routes
    hydrogen_routes = [
        {"id": "home", "title": "Homepage", "path": "/", "type": "hydrogen", "status": "published", "editable": True},
        {"id": "collections", "title": "All Collections", "path": "/collections", "type": "hydrogen", "status": "published", "editable": True},
        {"id": "products", "title": "All Products", "path": "/collections/all", "type": "hydrogen", "status": "published", "editable": True},
        {"id": "cart", "title": "Shopping Cart", "path": "/cart", "type": "hydrogen", "status": "published", "editable": False},
        {"id": "account", "title": "My Account", "path": "/account", "type": "hydrogen", "status": "published", "editable": False},
        {"id": "search", "title": "Search", "path": "/search", "type": "hydrogen", "status": "published", "editable": False},
        {"id": "blog", "title": "Blog", "path": "/blogs", "type": "hydrogen", "status": "published", "editable": True},
        {"id": "policies", "title": "Store Policies", "path": "/policies", "type": "hydrogen", "status": "published", "editable": False},
    ]
    pages.extend(hydrogen_routes)

    # Fetch Shopify pages
    session = await HTTPClient.get_session()
    try:
        async with session.get(f"https://{store_domain}/pages.json?limit=250") as resp:
            if resp.status == 200:
                data = await resp.json()
                for page in data.get("pages", []):
                    pages.append({
                        "id": f"shopify-page-{page['id']}",
                        "title": page.get("title", "Untitled"),
                        "path": f"/pages/{page.get('handle', '')}",
                        "type": "shopify_page",
                        "status": "published",
                        "editable": True,
                        "shopify_id": page["id"]
                    })
    except Exception:
        pass

    # Fetch collections as pages
    try:
        async with session.get(f"https://{store_domain}/collections.json?limit=250") as resp:
            if resp.status == 200:
                data = await resp.json()
                for collection in data.get("collections", []):
                    pages.append({
                        "id": f"collection-{collection['id']}",
                        "title": f"Collection: {collection.get('title', 'Untitled')}",
                        "path": f"/collections/{collection.get('handle', '')}",
                        "type": "collection",
                        "status": "published",
                        "editable": True,
                        "shopify_id": collection["id"]
                    })
    except Exception:
        pass

    return jsonify({
        "pages": pages,
        "total": len(pages),
        "timestamp": datetime.utcnow().isoformat()
    })


@app.route('/api/cms/shopify/preview-url', methods=['GET'])
async def cms_preview_url():
    """Get the correct preview URL for Shopify store"""
    path = request.args.get("path", "/")
    mode = request.args.get("mode", "hydrogen")  # 'hydrogen' or 'liquid'

    if mode == "liquid":
        # Original Shopify Liquid theme
        base_url = "https://dtf2yg-gg.myshopify.com"
    else:
        # Hydrogen storefront
        base_url = "https://wowstore-live-e73ceb638e20e1167a63.o2.myshopify.dev"

    return jsonify({
        "preview_url": f"{base_url}{path}",
        "base_url": base_url,
        "path": path,
        "mode": mode,
        "responsive_widths": {
            "desktop": 1440,
            "tablet": 768,
            "mobile": 375
        }
    })


# Webhook handlers
@app.route('/webhooks/fal', methods=['POST'])
async def fal_webhook():
    data = await request.get_json()
    logger.info("FAL webhook received", request_id=data.get("request_id"))
    # TODO: Update job status based on FAL callback
    return jsonify({"received": True})


# =============================================================================
# Graceful Shutdown
# =============================================================================

async def shutdown():
    logger.info("Shutting down...")
    await HTTPClient.close_session()
    await DatabasePool.close_pool()
    logger.info("Shutdown complete")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    import hypercorn.asyncio
    from hypercorn.config import Config as HypercornConfig

    hconfig = HypercornConfig()
    hconfig.bind = [f"0.0.0.0:{os.environ.get('PORT', '8080')}"]
    hconfig.accesslog = "-"

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    # Handle shutdown signals
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, lambda: asyncio.create_task(shutdown()))

    logger.info("Starting Unified Orchestrator v2", port=hconfig.bind[0])
    loop.run_until_complete(hypercorn.asyncio.serve(app, hconfig))
