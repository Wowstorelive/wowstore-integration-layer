#!/usr/bin/env python3
"""
FAL.ai 3D Rendering Processor
Handles 3D rendering jobs through FAL.ai API

FAL.ai provides:
- Fast 3D model generation
- Image-to-3D conversion
- Text-to-3D generation
- High-quality rendering
"""

import os
import json
import logging
import time
import asyncio
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import aiohttp

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class FalJob:
    """FAL.ai job configuration"""
    job_type: str  # 'text_to_3d', 'image_to_3d', 'render_3d'
    input_params: Dict[str, Any]
    callback_url: Optional[str] = None
    webhook_secret: Optional[str] = None


class FalAIClient:
    """
    Client for FAL.ai API
    Supports various 3D generation and rendering models
    """

    # Available FAL.ai models for 3D
    MODELS = {
        "text_to_3d": "fal-ai/triposr",           # Text to 3D model
        "image_to_3d": "fal-ai/triposr",          # Image to 3D model
        "instant_mesh": "fal-ai/instant-mesh",    # Fast mesh generation
        "stable_3d": "fal-ai/stable-3d",          # Stable Diffusion 3D
        "video_3d": "fal-ai/stable-video-diffusion",  # 3D video generation
    }

    def __init__(self):
        self.api_key = os.environ.get("FAL_KEY", "")
        self.base_url = "https://queue.fal.run"
        self.webhook_url = os.environ.get("FAL_WEBHOOK_URL", "")

        if not self.api_key:
            logger.warning("FAL_KEY not set - FAL.ai operations will fail")

    @property
    def headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Key {self.api_key}",
            "Content-Type": "application/json"
        }

    async def submit_job(self, model: str, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Submit a job to FAL.ai queue

        Args:
            model: FAL.ai model endpoint
            input_data: Model input parameters

        Returns:
            Job submission response with request_id
        """
        url = f"{self.base_url}/{model}"

        payload = {
            "input": input_data
        }

        # Add webhook if configured
        if self.webhook_url:
            payload["webhook_url"] = self.webhook_url

        async with aiohttp.ClientSession() as session:
            try:
                async with session.post(url, headers=self.headers, json=payload) as resp:
                    if resp.status in [200, 201]:
                        data = await resp.json()
                        logger.info(f"FAL job submitted: {data.get('request_id')}")
                        return {
                            "success": True,
                            "request_id": data.get("request_id"),
                            "status_url": f"{self.base_url}/{model}/requests/{data.get('request_id')}/status"
                        }
                    else:
                        error = await resp.text()
                        logger.error(f"FAL submit error: {resp.status} - {error}")
                        return {"success": False, "error": error, "status_code": resp.status}
            except Exception as e:
                logger.error(f"FAL submit exception: {e}")
                return {"success": False, "error": str(e)}

    async def get_job_status(self, model: str, request_id: str) -> Dict[str, Any]:
        """Get status of a queued job"""
        url = f"{self.base_url}/{model}/requests/{request_id}/status"

        async with aiohttp.ClientSession() as session:
            try:
                async with session.get(url, headers=self.headers) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    return {"error": f"Status {resp.status}"}
            except Exception as e:
                return {"error": str(e)}

    async def get_job_result(self, model: str, request_id: str) -> Dict[str, Any]:
        """Get result of a completed job"""
        url = f"{self.base_url}/{model}/requests/{request_id}"

        async with aiohttp.ClientSession() as session:
            try:
                async with session.get(url, headers=self.headers) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    return {"error": f"Status {resp.status}"}
            except Exception as e:
                return {"error": str(e)}

    async def wait_for_completion(
        self,
        model: str,
        request_id: str,
        timeout_seconds: int = 600,
        poll_interval: int = 5
    ) -> Dict[str, Any]:
        """Wait for job to complete (polling)"""
        start_time = time.time()

        while time.time() - start_time < timeout_seconds:
            status = await self.get_job_status(model, request_id)

            if "error" in status:
                return {"success": False, "error": status["error"]}

            state = status.get("status")

            if state == "COMPLETED":
                result = await self.get_job_result(model, request_id)
                return {"success": True, "result": result}

            elif state == "FAILED":
                return {"success": False, "error": status.get("error", "Job failed")}

            logger.info(f"Job {request_id} status: {state}")
            await asyncio.sleep(poll_interval)

        return {"success": False, "error": "Timeout waiting for job completion"}

    # ==========================================================================
    # High-level operations
    # ==========================================================================

    async def text_to_3d(
        self,
        prompt: str,
        negative_prompt: str = "",
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5
    ) -> Dict[str, Any]:
        """
        Generate 3D model from text description

        Args:
            prompt: Text description of the 3D model
            negative_prompt: What to avoid in generation
            num_inference_steps: Number of diffusion steps
            guidance_scale: How closely to follow the prompt

        Returns:
            Generated 3D model URLs (GLB, OBJ formats)
        """
        input_data = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale
        }

        result = await self.submit_job(self.MODELS["text_to_3d"], input_data)

        if result["success"]:
            # Wait for completion
            final = await self.wait_for_completion(
                self.MODELS["text_to_3d"],
                result["request_id"]
            )
            return final

        return result

    async def image_to_3d(
        self,
        image_url: str,
        remove_background: bool = True,
        foreground_ratio: float = 0.85
    ) -> Dict[str, Any]:
        """
        Convert image to 3D model

        Args:
            image_url: URL of the input image
            remove_background: Whether to remove background first
            foreground_ratio: Ratio of foreground in the image

        Returns:
            Generated 3D model URLs
        """
        input_data = {
            "image_url": image_url,
            "do_remove_background": remove_background,
            "foreground_ratio": foreground_ratio
        }

        result = await self.submit_job(self.MODELS["image_to_3d"], input_data)

        if result["success"]:
            final = await self.wait_for_completion(
                self.MODELS["image_to_3d"],
                result["request_id"]
            )
            return final

        return result

    async def generate_product_3d(
        self,
        product_name: str,
        product_description: str,
        style: str = "realistic",
        views: List[str] = None
    ) -> Dict[str, Any]:
        """
        Generate 3D product model for e-commerce

        Args:
            product_name: Name of the product
            product_description: Description for 3D generation
            style: Visual style (realistic, stylized, minimal)
            views: List of render views to generate

        Returns:
            3D model and rendered views
        """
        views = views or ["front", "side", "top", "perspective"]

        prompt = f"""High-quality 3D product model of {product_name}.
{product_description}
Style: {style}
Professional e-commerce product photography quality.
Clean background, studio lighting."""

        result = await self.text_to_3d(
            prompt=prompt,
            negative_prompt="blurry, low quality, distorted, ugly",
            num_inference_steps=75,
            guidance_scale=8.0
        )

        return {
            **result,
            "product_name": product_name,
            "requested_views": views
        }

    async def render_3d_video(
        self,
        model_url: str,
        animation_type: str = "turntable",
        duration_seconds: int = 5,
        resolution: str = "1080p"
    ) -> Dict[str, Any]:
        """
        Render 3D model as video

        Args:
            model_url: URL of the 3D model (GLB/OBJ)
            animation_type: Type of animation (turntable, explode, etc.)
            duration_seconds: Video duration
            resolution: Output resolution

        Returns:
            Rendered video URL
        """
        input_data = {
            "model_url": model_url,
            "animation": animation_type,
            "duration": duration_seconds,
            "resolution": resolution
        }

        result = await self.submit_job(self.MODELS["video_3d"], input_data)

        if result["success"]:
            final = await self.wait_for_completion(
                self.MODELS["video_3d"],
                result["request_id"],
                timeout_seconds=300
            )
            return final

        return result


class FalProcessor:
    """
    Processor for FAL.ai jobs in the unified worker system
    Integrates with job queue and storage manager
    """

    def __init__(self, storage_manager=None):
        self.client = FalAIClient()
        self.storage = storage_manager
        logger.info("FalProcessor initialized")

    async def process(self, job: Dict[str, Any]) -> tuple:
        """
        Process a 3D rendering job

        Args:
            job: Job dict from database with input_params

        Returns:
            Tuple of (output_url, metadata)
        """
        job_id = job.get("job_id")
        input_params = job.get("input_params", {})
        job_subtype = input_params.get("subtype", "text_to_3d")

        logger.info(f"Processing FAL job {job_id}: {job_subtype}")

        try:
            if job_subtype == "text_to_3d":
                result = await self.client.text_to_3d(
                    prompt=input_params.get("prompt", ""),
                    negative_prompt=input_params.get("negative_prompt", ""),
                    num_inference_steps=input_params.get("steps", 50),
                    guidance_scale=input_params.get("guidance", 7.5)
                )

            elif job_subtype == "image_to_3d":
                result = await self.client.image_to_3d(
                    image_url=input_params.get("image_url", ""),
                    remove_background=input_params.get("remove_bg", True)
                )

            elif job_subtype == "product_3d":
                result = await self.client.generate_product_3d(
                    product_name=input_params.get("product_name", ""),
                    product_description=input_params.get("description", ""),
                    style=input_params.get("style", "realistic")
                )

            elif job_subtype == "render_video":
                result = await self.client.render_3d_video(
                    model_url=input_params.get("model_url", ""),
                    animation_type=input_params.get("animation", "turntable"),
                    duration_seconds=input_params.get("duration", 5)
                )

            else:
                raise ValueError(f"Unknown FAL job subtype: {job_subtype}")

            if result.get("success"):
                # Extract output URL from result
                output_data = result.get("result", {})
                output_url = output_data.get("mesh", {}).get("url") or output_data.get("video", {}).get("url", "")

                metadata = {
                    "fal_request_id": result.get("request_id"),
                    "subtype": job_subtype,
                    "output_data": output_data
                }

                logger.info(f"FAL job {job_id} completed: {output_url}")
                return output_url, metadata

            else:
                raise Exception(result.get("error", "FAL processing failed"))

        except Exception as e:
            logger.error(f"FAL job {job_id} failed: {e}")
            raise


# =============================================================================
# Flask API for FAL.ai operations (standalone service)
# =============================================================================

from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

fal_client = FalAIClient()


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "healthy",
        "service": "fal-processor",
        "api_configured": bool(fal_client.api_key)
    })


@app.route('/api/text-to-3d', methods=['POST'])
def text_to_3d():
    """Generate 3D from text"""
    data = request.json

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = loop.run_until_complete(fal_client.text_to_3d(
            prompt=data.get("prompt"),
            negative_prompt=data.get("negative_prompt", ""),
            num_inference_steps=data.get("steps", 50),
            guidance_scale=data.get("guidance", 7.5)
        ))
        return jsonify(result)
    finally:
        loop.close()


@app.route('/api/image-to-3d', methods=['POST'])
def image_to_3d():
    """Convert image to 3D"""
    data = request.json

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = loop.run_until_complete(fal_client.image_to_3d(
            image_url=data.get("image_url"),
            remove_background=data.get("remove_background", True)
        ))
        return jsonify(result)
    finally:
        loop.close()


@app.route('/api/product-3d', methods=['POST'])
def product_3d():
    """Generate product 3D model"""
    data = request.json

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = loop.run_until_complete(fal_client.generate_product_3d(
            product_name=data.get("product_name"),
            product_description=data.get("description", ""),
            style=data.get("style", "realistic")
        ))
        return jsonify(result)
    finally:
        loop.close()


@app.route('/api/job/<request_id>/status', methods=['GET'])
def job_status(request_id):
    """Get job status"""
    model = request.args.get("model", "fal-ai/triposr")

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = loop.run_until_complete(fal_client.get_job_status(model, request_id))
        return jsonify(result)
    finally:
        loop.close()


@app.route('/webhook/fal', methods=['POST'])
def fal_webhook():
    """Handle FAL.ai webhook callbacks"""
    data = request.json
    logger.info(f"FAL webhook received: {data.get('request_id')}")

    # Process webhook - update job status in database
    # This would integrate with the job queue system

    return jsonify({"received": True})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8081"))
    logger.info(f"Starting FAL Processor on port {port}")
    app.run(host="0.0.0.0", port=port, debug=False)
