#!/usr/bin/env python3
"""
Vertex AI Gateway Service
Provides unified API for all Vertex AI operations with:
- Rate limiting
- Semantic caching (using Qdrant)
- Request validation
- Response formatting
"""

import os
import json
import logging
import hashlib
import time
from typing import Dict, Any, Optional, List
from datetime import datetime
from dataclasses import dataclass
from flask import Flask, request, jsonify
from flask_cors import CORS
import google.auth
from google.auth.transport.requests import Request
from google.oauth2 import service_account
import requests
from qdrant_client import QdrantClient
from qdrant_client.http import models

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

class Config:
    PROJECT_ID = os.environ.get("VERTEX_AI_PROJECT", "wowstore-ai-media-agent")
    LOCATION = os.environ.get("VERTEX_AI_LOCATION", "europe-west4")

    # Models
    TEXT_MODEL = os.environ.get("TEXT_MODEL", "gemini-1.5-pro")
    VISION_MODEL = os.environ.get("VISION_MODEL", "gemini-1.5-pro-vision")
    EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "text-embedding-004")

    # Rate limiting
    MAX_REQUESTS_PER_MINUTE = int(os.environ.get("MAX_REQUESTS_PER_MINUTE", "60"))
    MAX_TOKENS_PER_REQUEST = int(os.environ.get("MAX_TOKENS_PER_REQUEST", "4096"))

    # Caching
    CACHE_TTL_SECONDS = int(os.environ.get("CACHE_TTL_SECONDS", "3600"))
    ENABLE_SEMANTIC_CACHE = os.environ.get("ENABLE_SEMANTIC_CACHE", "true").lower() == "true"

    # Qdrant
    QDRANT_HOST = os.environ.get("QDRANT_HOST", "qdrant.wowstore-data.svc.cluster.local")
    QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6333"))


# =============================================================================
# Rate Limiter
# =============================================================================

class RateLimiter:
    """Simple in-memory rate limiter"""

    def __init__(self, max_requests: int, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.requests: Dict[str, List[float]] = {}

    def is_allowed(self, client_id: str) -> bool:
        now = time.time()
        if client_id not in self.requests:
            self.requests[client_id] = []

        # Clean old requests
        self.requests[client_id] = [
            ts for ts in self.requests[client_id]
            if now - ts < self.window_seconds
        ]

        # Check limit
        if len(self.requests[client_id]) >= self.max_requests:
            return False

        self.requests[client_id].append(now)
        return True

    def get_remaining(self, client_id: str) -> int:
        if client_id not in self.requests:
            return self.max_requests
        return max(0, self.max_requests - len(self.requests[client_id]))


# =============================================================================
# Semantic Cache (using Qdrant)
# =============================================================================

class SemanticCache:
    """Semantic caching using vector similarity"""

    def __init__(self):
        self.enabled = Config.ENABLE_SEMANTIC_CACHE
        self.collection_name = "vertex_cache"
        self.client = None

        if self.enabled:
            try:
                self.client = QdrantClient(
                    host=Config.QDRANT_HOST,
                    port=Config.QDRANT_PORT
                )
                self._ensure_collection()
                logger.info("Semantic cache initialized with Qdrant")
            except Exception as e:
                logger.warning(f"Failed to connect to Qdrant: {e}")
                self.enabled = False

    def _ensure_collection(self):
        """Ensure cache collection exists"""
        try:
            self.client.get_collection(self.collection_name)
        except Exception:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=768,  # text-embedding-004 dimension
                    distance=models.Distance.COSINE
                )
            )

    def get(self, embedding: List[float], threshold: float = 0.95) -> Optional[Dict[str, Any]]:
        """Get cached response if similar prompt exists"""
        if not self.enabled or not self.client:
            return None

        try:
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=embedding,
                limit=1,
                score_threshold=threshold
            )

            if results:
                payload = results[0].payload
                # Check TTL
                if time.time() - payload.get("timestamp", 0) < Config.CACHE_TTL_SECONDS:
                    logger.info("Cache hit!")
                    return payload.get("response")
        except Exception as e:
            logger.error(f"Cache get error: {e}")

        return None

    def set(self, embedding: List[float], prompt: str, response: Dict[str, Any]):
        """Cache a response"""
        if not self.enabled or not self.client:
            return

        try:
            point_id = hashlib.md5(prompt.encode()).hexdigest()
            self.client.upsert(
                collection_name=self.collection_name,
                points=[
                    models.PointStruct(
                        id=point_id,
                        vector=embedding,
                        payload={
                            "prompt": prompt,
                            "response": response,
                            "timestamp": time.time()
                        }
                    )
                ]
            )
        except Exception as e:
            logger.error(f"Cache set error: {e}")


# =============================================================================
# Vertex AI Client
# =============================================================================

class VertexAIClient:
    """Client for Vertex AI API calls"""

    def __init__(self):
        self.project = Config.PROJECT_ID
        self.location = Config.LOCATION
        self.credentials = None
        self._token = None
        self._token_expiry = 0

    def _get_token(self) -> str:
        """Get access token using Workload Identity"""
        if self._token and time.time() < self._token_expiry:
            return self._token

        try:
            credentials, project = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            credentials.refresh(Request())
            self._token = credentials.token
            self._token_expiry = time.time() + 3500  # Token valid for ~1 hour
            return self._token
        except Exception as e:
            logger.error(f"Failed to get token: {e}")
            raise

    def _api_url(self, model: str, method: str = "generateContent") -> str:
        """Build API URL for model"""
        return f"https://{self.location}-aiplatform.googleapis.com/v1/projects/{self.project}/locations/{self.location}/publishers/google/models/{model}:{method}"

    def generate_content(
        self,
        prompt: str,
        model: str = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        system_instruction: str = None
    ) -> Dict[str, Any]:
        """Generate text content"""
        model = model or Config.TEXT_MODEL
        url = self._api_url(model)

        contents = [{"role": "user", "parts": [{"text": prompt}]}]

        payload = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": min(max_tokens, Config.MAX_TOKENS_PER_REQUEST),
                "temperature": temperature
            }
        }

        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        headers = {
            "Authorization": f"Bearer {self._get_token()}",
            "Content-Type": "application/json"
        }

        try:
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()

            # Extract text from response
            candidates = data.get("candidates", [])
            if candidates:
                content = candidates[0].get("content", {})
                parts = content.get("parts", [])
                if parts:
                    return {
                        "success": True,
                        "text": parts[0].get("text", ""),
                        "model": model,
                        "usage": data.get("usageMetadata", {})
                    }

            return {"success": False, "error": "No content generated"}

        except requests.exceptions.RequestException as e:
            logger.error(f"API error: {e}")
            return {"success": False, "error": str(e)}

    def analyze_image(
        self,
        image_url: str,
        prompt: str,
        model: str = None
    ) -> Dict[str, Any]:
        """Analyze an image"""
        model = model or Config.VISION_MODEL
        url = self._api_url(model)

        payload = {
            "contents": [{
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {"fileData": {"mimeType": "image/jpeg", "fileUri": image_url}}
                ]
            }]
        }

        headers = {
            "Authorization": f"Bearer {self._get_token()}",
            "Content-Type": "application/json"
        }

        try:
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()

            candidates = data.get("candidates", [])
            if candidates:
                text = candidates[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                return {"success": True, "analysis": text, "model": model}

            return {"success": False, "error": "No analysis generated"}

        except requests.exceptions.RequestException as e:
            return {"success": False, "error": str(e)}

    def generate_embeddings(self, texts: List[str]) -> Dict[str, Any]:
        """Generate text embeddings"""
        url = self._api_url(Config.EMBEDDING_MODEL, "predict")

        payload = {
            "instances": [{"content": text} for text in texts]
        }

        headers = {
            "Authorization": f"Bearer {self._get_token()}",
            "Content-Type": "application/json"
        }

        try:
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()

            predictions = data.get("predictions", [])
            embeddings = [p.get("embeddings", {}).get("values", []) for p in predictions]

            return {"success": True, "embeddings": embeddings}

        except requests.exceptions.RequestException as e:
            return {"success": False, "error": str(e)}


# =============================================================================
# Initialize Services
# =============================================================================

rate_limiter = RateLimiter(Config.MAX_REQUESTS_PER_MINUTE)
semantic_cache = SemanticCache()
vertex_client = VertexAIClient()


# =============================================================================
# API Routes
# =============================================================================

@app.before_request
def check_rate_limit():
    """Check rate limit before processing request"""
    if request.endpoint in ['health_check', 'static']:
        return

    client_id = request.headers.get('X-Client-ID', request.remote_addr)
    if not rate_limiter.is_allowed(client_id):
        return jsonify({
            "error": "Rate limit exceeded",
            "retry_after": 60
        }), 429


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "service": "vertex-ai-gateway",
        "cache_enabled": semantic_cache.enabled
    })


@app.route('/api/generate', methods=['POST'])
def generate_content():
    """Generate text content"""
    data = request.json

    prompt = data.get("prompt")
    if not prompt:
        return jsonify({"error": "prompt is required"}), 400

    model = data.get("model", Config.TEXT_MODEL)
    temperature = data.get("temperature", 0.7)
    max_tokens = data.get("max_tokens", 2048)
    system_instruction = data.get("system_instruction")
    use_cache = data.get("use_cache", True)

    # Check cache
    if use_cache and semantic_cache.enabled:
        embedding_result = vertex_client.generate_embeddings([prompt])
        if embedding_result["success"]:
            embedding = embedding_result["embeddings"][0]
            cached = semantic_cache.get(embedding)
            if cached:
                cached["from_cache"] = True
                return jsonify(cached)

    # Generate content
    result = vertex_client.generate_content(
        prompt=prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        system_instruction=system_instruction
    )

    # Cache result
    if use_cache and result["success"] and semantic_cache.enabled:
        embedding_result = vertex_client.generate_embeddings([prompt])
        if embedding_result["success"]:
            semantic_cache.set(embedding_result["embeddings"][0], prompt, result)

    result["from_cache"] = False
    return jsonify(result)


@app.route('/api/analyze-image', methods=['POST'])
def analyze_image():
    """Analyze an image"""
    data = request.json

    image_url = data.get("image_url")
    prompt = data.get("prompt", "Describe this image in detail")

    if not image_url:
        return jsonify({"error": "image_url is required"}), 400

    result = vertex_client.analyze_image(image_url, prompt)
    return jsonify(result)


@app.route('/api/embeddings', methods=['POST'])
def get_embeddings():
    """Generate embeddings for texts"""
    data = request.json

    texts = data.get("texts", [])
    if not texts:
        return jsonify({"error": "texts is required"}), 400

    if len(texts) > 100:
        return jsonify({"error": "Maximum 100 texts per request"}), 400

    result = vertex_client.generate_embeddings(texts)
    return jsonify(result)


@app.route('/api/chat', methods=['POST'])
def chat():
    """Multi-turn chat"""
    data = request.json

    messages = data.get("messages", [])
    if not messages:
        return jsonify({"error": "messages is required"}), 400

    # Build prompt from messages
    prompt_parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        prompt_parts.append(f"{role.upper()}: {content}")

    prompt = "\n".join(prompt_parts)

    system_instruction = data.get("system_instruction", "You are a helpful AI assistant.")

    result = vertex_client.generate_content(
        prompt=prompt,
        system_instruction=system_instruction,
        temperature=data.get("temperature", 0.7),
        max_tokens=data.get("max_tokens", 2048)
    )

    return jsonify(result)


@app.route('/api/product/description', methods=['POST'])
def generate_product_description():
    """Generate product description"""
    data = request.json

    product_name = data.get("product_name")
    features = data.get("features", [])
    target_audience = data.get("target_audience", "general consumers")
    tone = data.get("tone", "professional")

    prompt = f"""Generate a compelling product description for:

Product: {product_name}
Features: {', '.join(features) if features else 'Not specified'}
Target Audience: {target_audience}
Tone: {tone}

Create a description that:
1. Highlights key benefits
2. Uses engaging language
3. Includes a call to action
4. Is SEO-friendly

Format: Start with a hook, then benefits, then call to action."""

    result = vertex_client.generate_content(prompt, temperature=0.8)

    if result["success"]:
        return jsonify({
            "success": True,
            "description": result["text"],
            "product": product_name
        })

    return jsonify(result)


@app.route('/api/seo/optimize', methods=['POST'])
def optimize_seo():
    """SEO optimization suggestions"""
    data = request.json

    content = data.get("content")
    keywords = data.get("keywords", [])
    page_type = data.get("page_type", "product")

    prompt = f"""Analyze this content for SEO and provide optimization suggestions:

Content: {content[:2000]}...

Target Keywords: {', '.join(keywords) if keywords else 'Not specified'}
Page Type: {page_type}

Provide:
1. Meta title suggestion (60 chars max)
2. Meta description suggestion (160 chars max)
3. Header optimization suggestions
4. Keyword density analysis
5. Content improvement suggestions
6. Schema markup recommendations

Format as JSON."""

    result = vertex_client.generate_content(prompt, temperature=0.3)
    return jsonify(result)


@app.route('/api/translate', methods=['POST'])
def translate_content():
    """Translate content"""
    data = request.json

    content = data.get("content")
    source_lang = data.get("source_language", "auto")
    target_lang = data.get("target_language")

    if not content or not target_lang:
        return jsonify({"error": "content and target_language are required"}), 400

    prompt = f"""Translate the following text to {target_lang}.
Maintain the tone and style of the original.
If source language is specified as '{source_lang}', translate from that language.

Text to translate:
{content}

Provide only the translation, no explanations."""

    result = vertex_client.generate_content(prompt, temperature=0.2)

    if result["success"]:
        return jsonify({
            "success": True,
            "translation": result["text"],
            "source_language": source_lang,
            "target_language": target_lang
        })

    return jsonify(result)


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get gateway statistics"""
    client_id = request.headers.get('X-Client-ID', request.remote_addr)

    return jsonify({
        "rate_limit": {
            "remaining": rate_limiter.get_remaining(client_id),
            "max": Config.MAX_REQUESTS_PER_MINUTE,
            "window_seconds": 60
        },
        "cache": {
            "enabled": semantic_cache.enabled,
            "ttl_seconds": Config.CACHE_TTL_SECONDS
        },
        "config": {
            "project": Config.PROJECT_ID,
            "location": Config.LOCATION,
            "models": {
                "text": Config.TEXT_MODEL,
                "vision": Config.VISION_MODEL,
                "embedding": Config.EMBEDDING_MODEL
            }
        }
    })


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    logger.info(f"Starting Vertex AI Gateway on port {port}")
    logger.info(f"Project: {Config.PROJECT_ID}, Location: {Config.LOCATION}")
    app.run(host="0.0.0.0", port=port, debug=False)
