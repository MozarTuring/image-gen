from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import time
import base64
import io
import os
import logging
from pathlib import Path
from datetime import datetime
from collections import deque
from typing import Dict, Optional
import threading

from src.models import (
    OpenAIImageRequest,
    OpenAIImageResponse,
    ImageData,
    NativeImageRequest,
    NativeImageResponse,
    ModelsListResponse,
    ModelInfo
)
from src.generator import get_generator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="FLUX Image Generation API",
    description="SOTA image generation using FLUX.1-schnell",
    version="1.0.0"
)

# CORS middleware (for web UI and external integrations)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure outputs directory exists
OUTPUTS_DIR = Path("/app/outputs")
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Timing tracker for empirical time estimates
class TimingTracker:
    """Track generation times for progress estimation with resolution-dependent modeling"""
    def __init__(self, max_history=20):
        self.history: Dict[str, deque] = {}  # key -> deque of times
        self.max_history = max_history
        self.lock = threading.Lock()
    
    def _parse_resolution(self, resolution: str) -> tuple[int, int]:
        """Parse resolution string like '1024x1024' into (width, height)"""
        try:
            w, h = resolution.split('x')
            return int(w), int(h)
        except:
            return 1024, 1024  # default
    
    def _get_pixel_count(self, resolution: str) -> int:
        """Get total pixel count from resolution"""
        w, h = self._parse_resolution(resolution)
        return w * h
    
    def add_timing(self, resolution: str, steps: int, duration: float):
        """Add a timing measurement"""
        key = f"{resolution}_{steps}"
        with self.lock:
            if key not in self.history:
                self.history[key] = deque(maxlen=self.max_history)
            self.history[key].append(duration)
    
    def _estimate_from_scaling(self, target_resolution: str, target_steps: int) -> Optional[float]:
        """
        Estimate time for unseen resolution by scaling from known resolutions.
        Uses pixel count ratio as basis for estimation.
        """
        target_pixels = self._get_pixel_count(target_resolution)
        
        with self.lock:
            # Find closest resolution with same step count
            best_ratio = None
            best_estimate = None
            
            for key, timings in self.history.items():
                if len(timings) == 0:
                    continue
                
                # Parse key: "WxH_steps"
                parts = key.split('_')
                if len(parts) != 2:
                    continue
                
                res, steps_str = parts
                try:
                    steps = int(steps_str)
                except:
                    continue
                
                # Only use data from same step count
                if steps != target_steps:
                    continue
                
                source_pixels = self._get_pixel_count(res)
                pixel_ratio = target_pixels / source_pixels
                
                # Get recent average time for this resolution
                recent = list(timings)[-3:]
                avg_time = sum(recent) / len(recent)
                
                # Estimate scales roughly with pixel count
                # Using very conservative scaling due to CPU offloading overhead
                # Exponent 0.15 accounts for large fixed cost + small variable cost
                estimated_time = avg_time * (pixel_ratio ** 0.15)
                
                # Prefer estimates from similar resolutions
                ratio_distance = abs(1.0 - pixel_ratio)
                if best_ratio is None or ratio_distance < abs(1.0 - best_ratio):
                    best_ratio = pixel_ratio
                    best_estimate = estimated_time
            
            return best_estimate
    
    def get_estimate(self, resolution: str, steps: int) -> float:
        """
        Get estimated duration based on recent history.
        Uses resolution-aware scaling and max of last 3 generations.
        """
        key = f"{resolution}_{steps}"
        with self.lock:
            if key in self.history and len(self.history[key]) > 0:
                # Get last 3 generations (or fewer if not enough history)
                recent = list(self.history[key])[-3:]
                
                # Conservative estimate: use maximum of recent generations
                # This prevents under-estimating and disappointing users
                base_estimate = max(recent)
                
                # Add UCB-style confidence interval based on variance
                if len(recent) > 1:
                    mean = sum(recent) / len(recent)
                    variance = sum((x - mean) ** 2 for x in recent) / len(recent)
                    std_dev = variance ** 0.5
                    # Add 1 std dev for confidence (about 84% confidence)
                    ucb_estimate = mean + std_dev
                    # Use the more conservative of max or UCB
                    return max(base_estimate, ucb_estimate)
                
                return base_estimate
        
        # No direct history - try resolution-based scaling
        scaled_estimate = self._estimate_from_scaling(resolution, steps)
        if scaled_estimate is not None:
            # Add 10% buffer for uncertainty
            return scaled_estimate * 1.1
        
        # No history at all - use resolution-dependent defaults
        pixels = self._get_pixel_count(resolution)
        base_pixels = 1024 * 1024  # 1MP baseline
        base_time = 18.0  # seconds for 1024x1024
        
        # Scale with very conservative exponent due to CPU offloading
        # Most time is fixed overhead (model loading), not resolution-dependent
        pixel_ratio = pixels / base_pixels
        estimated = base_time * (pixel_ratio ** 0.15)
        
        # Add step multiplier (roughly linear with steps)
        step_multiplier = steps / 4.0  # 4 steps is baseline
        
        return estimated * step_multiplier

# Progress tracker for active generations
class ProgressTracker:
    """Track progress of active image generations"""
    def __init__(self):
        self.active: Dict[str, Dict] = {}  # job_id -> progress info
        self.lock = threading.Lock()
    
    def start(self, job_id: str, estimated_duration: float):
        """Start tracking a new generation"""
        with self.lock:
            self.active[job_id] = {
                "start_time": time.time(),
                "estimated_duration": estimated_duration,
                "progress": 0,
                "status": "starting"
            }
    
    def update(self, job_id: str, progress: float, status: str = "generating"):
        """Update progress (0-100)"""
        with self.lock:
            if job_id in self.active:
                self.active[job_id]["progress"] = progress
                self.active[job_id]["status"] = status
    
    def complete(self, job_id: str):
        """Mark generation as complete"""
        with self.lock:
            if job_id in self.active:
                self.active[job_id]["progress"] = 100
                self.active[job_id]["status"] = "complete"
    
    def get(self, job_id: str) -> Optional[Dict]:
        """Get progress info"""
        with self.lock:
            if job_id in self.active:
                info = self.active[job_id].copy()
                # Calculate elapsed time and estimate remaining
                elapsed = time.time() - info["start_time"]
                estimated = info["estimated_duration"]
                if info["progress"] > 0:
                    # Adjust estimate based on actual progress
                    estimated_total = elapsed / (info["progress"] / 100.0)
                    remaining = max(0, estimated_total - elapsed)
                else:
                    remaining = estimated
                info["elapsed"] = round(elapsed, 1)
                info["remaining"] = round(remaining, 1)
                return info
            return None
    
    def cleanup(self, job_id: str):
        """Remove completed job from tracker"""
        with self.lock:
            if job_id in self.active:
                del self.active[job_id]

# Global instances
timing_tracker = TimingTracker()
progress_tracker = ProgressTracker()

# Serve static files for web UI
try:
    app.mount("/static", StaticFiles(directory="public"), name="static")
except Exception as e:
    logger.warning(f"Could not mount static files: {e}")


@app.get("/")
async def serve_ui():
    """Serve the web UI"""
    try:
        return FileResponse("public/index.html")
    except Exception as e:
        logger.error(f"Error serving UI: {e}")
        return {
            "message": "Image Generation API",
            "docs": "/docs",
            "endpoints": {
                "openai_compatible": "/v1/images/generations",
                "native": "/generate",
                "health": "/health",
                "models": "/v1/models"
            }
        }


@app.get("/health")
async def health():
    """Health check endpoint"""
    try:
        generator = get_generator()
        model_loaded = generator.pipe is not None
        
        return {
            "status": "healthy",
            "model": "flux-schnell",
            "model_loaded": model_loaded,
            "device": generator.device,
            "timestamp": int(time.time())
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail=f"Service unhealthy: {str(e)}")


@app.get("/v1/models", response_model=ModelsListResponse)
async def list_models():
    """List available models (OpenAI-compatible)"""
    return ModelsListResponse(
        object="list",
        data=[
            ModelInfo(
                id="flux-schnell",
                object="model",
                created=int(time.time()),
                owned_by="black-forest-labs"
            )
        ]
    )


@app.post("/v1/images/generations", response_model=OpenAIImageResponse)
async def openai_generate_image(request: OpenAIImageRequest):
    """
    OpenAI-compatible image generation endpoint
    For integration with Open WebUI and other OpenAI-compatible clients
    """
    try:
        logger.info(f"OpenAI API: Generating {request.n} image(s) with prompt: {request.prompt[:100]}...")
        
        # Parse size (e.g., "1024x1024")
        try:
            width, height = map(int, request.size.split('x'))
        except ValueError:
            width, height = 1024, 1024
        
        # Get generator
        generator = get_generator()
        
        # Generate images
        images_data = []
        for i in range(request.n):
            logger.info(f"Generating image {i+1}/{request.n}")
            
            image, seed = generator.generate(
                prompt=request.prompt,
                width=width,
                height=height,
                steps=request.steps,
                guidance_scale=request.guidance_scale,
                seed=request.seed
            )
            
            # Save or encode image based on response format
            if request.response_format == "url":
                # Save to file and return URL
                timestamp = int(time.time())
                filename = f"image_{timestamp}_{seed}.png"
                filepath = OUTPUTS_DIR / filename
                image.save(filepath, format="PNG")
                
                images_data.append(ImageData(
                    url=f"/outputs/{filename}"
                ))
                logger.info(f"Image saved to {filepath}")
                
            elif request.response_format == "b64_json":
                # Encode as base64
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                buffer.seek(0)
                b64_string = base64.b64encode(buffer.read()).decode('utf-8')
                
                images_data.append(ImageData(
                    b64_json=b64_string
                ))
                logger.info(f"Image encoded as base64 ({len(b64_string)} bytes)")
        
        response = OpenAIImageResponse(
            created=int(time.time()),
            data=images_data
        )
        
        logger.info(f"Successfully generated {request.n} image(s)")
        return response
        
    except Exception as e:
        logger.error(f"Error generating image: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Image generation failed: {str(e)}")


@app.get("/estimate")
async def get_time_estimate(width: int = 1024, height: int = 1024, steps: int = 4):
    """Get estimated generation time based on recent history"""
    resolution = f"{width}x{height}"
    estimate = timing_tracker.get_estimate(resolution, steps)
    
    # Get history stats for transparency
    key = f"{resolution}_{steps}"
    history = []
    estimation_method = "default"
    source_resolution = None
    
    # Determine estimation method WITHOUT holding lock for method calls
    with timing_tracker.lock:
        if key in timing_tracker.history and len(timing_tracker.history[key]) > 0:
            history = list(timing_tracker.history[key])
            estimation_method = "direct_history"
            source_resolution = resolution
        else:
            # Check if we have any history for same step count
            has_scaling_source = False
            for hist_key in timing_tracker.history.keys():
                if len(timing_tracker.history[hist_key]) > 0 and hist_key.endswith(f"_{steps}"):
                    has_scaling_source = True
                    source_resolution = hist_key.split('_')[0]
                    estimation_method = "resolution_scaling"
                    break
            
            if not has_scaling_source:
                estimation_method = "pixel_ratio_default"
                source_resolution = "1024x1024 (baseline)"
    
    # Calculate pixel count for reference
    pixels = timing_tracker._get_pixel_count(resolution)
    megapixels = round(pixels / 1_000_000, 2)
    
    return JSONResponse(content={
        "resolution": resolution,
        "steps": steps,
        "megapixels": megapixels,
        "estimated_seconds": round(estimate, 1),
        "estimation_method": estimation_method,
        "source_resolution": source_resolution,
        "history_count": len(history),
        "recent_times": [round(t, 1) for t in history[-3:]] if history else []
    })


@app.get("/progress/{job_id}")
async def get_progress(job_id: str):
    """Get progress for an active generation job"""
    info = progress_tracker.get(job_id)
    if info is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JSONResponse(content=info)


@app.post("/generate", response_model=NativeImageResponse)
async def native_generate_image(request: NativeImageRequest):
    """
    Native REST endpoint for image generation
    Provides more control and detailed response
    """
    # Generate job ID
    job_id = f"{int(time.time())}_{hash(request.prompt) % 100000}"
    
    try:
        logger.info(f"Native API: Generating image with prompt: {request.prompt[:100]}... (job_id: {job_id})")
        
        # Get empirical time estimate
        resolution = f"{request.width}x{request.height}"
        estimated_duration = timing_tracker.get_estimate(resolution, request.steps)
        
        # Start progress tracking
        progress_tracker.start(job_id, estimated_duration)
        
        # Get generator
        generator = get_generator()
        
        # Track generation time
        gen_start = time.time()
        
        # Update progress: model loading
        progress_tracker.update(job_id, 10, "loading model")
        
        # Create progress callback
        def update_progress(progress_value):
            progress_tracker.update(job_id, progress_value, "generating")
        
        # Generate image with progress tracking
        image, seed = generator.generate(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            width=request.width,
            height=request.height,
            steps=request.steps,
            guidance_scale=request.guidance_scale,
            seed=request.seed,
            progress_callback=update_progress
        )
        
        # Update progress: saving
        progress_tracker.update(job_id, 95, "saving")
        
        # Save image
        timestamp = int(time.time())
        filename = f"image_{timestamp}_{seed}.png"
        filepath = OUTPUTS_DIR / filename
        image.save(filepath, format="PNG")
        
        # Complete and record timing
        gen_duration = time.time() - gen_start
        timing_tracker.add_timing(resolution, request.steps, gen_duration)
        progress_tracker.complete(job_id)
        
        logger.info(f"Image saved to {filepath} (took {gen_duration:.1f}s)")
        
        response = NativeImageResponse(
            image_url=f"/outputs/{filename}",
            seed=seed,
            model=request.model,
            width=request.width,
            height=request.height,
            steps=request.steps,
            job_id=job_id,
            generation_time=round(gen_duration, 2)
        )
        
        # Cleanup progress after 10 seconds
        async def cleanup_later():
            await asyncio.sleep(10)
            progress_tracker.cleanup(job_id)
        
        import asyncio
        asyncio.create_task(cleanup_later())
        
        logger.info(f"Successfully generated image")
        return response
        
    except Exception as e:
        logger.error(f"Error generating image: {e}", exc_info=True)
        progress_tracker.cleanup(job_id)
        raise HTTPException(status_code=500, detail=f"Image generation failed: {str(e)}")


@app.get("/outputs/{filename}")
async def get_output_image(filename: str):
    """Serve generated images"""
    filepath = OUTPUTS_DIR / filename
    
    if not filepath.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    
    if not filepath.is_file():
        raise HTTPException(status_code=400, detail="Invalid file")
    
    return FileResponse(filepath, media_type="image/png")


@app.get("/outputs")
async def list_outputs():
    """List all generated images"""
    try:
        files = []
        for filepath in sorted(OUTPUTS_DIR.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True):
            stat = filepath.stat()
            files.append({
                "filename": filepath.name,
                "url": f"/outputs/{filepath.name}",
                "size": stat.st_size,
                "created": stat.st_mtime
            })
        
        return {
            "count": len(files),
            "files": files
        }
    except Exception as e:
        logger.error(f"Error listing outputs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/outputs/{filename}")
async def delete_output_image(filename: str):
    """Delete a generated image"""
    filepath = OUTPUTS_DIR / filename
    
    if not filepath.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    
    try:
        filepath.unlink()
        logger.info(f"Deleted image: {filename}")
        return {"message": f"Deleted {filename}"}
    except Exception as e:
        logger.error(f"Error deleting image: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/unload")
async def unload_model():
    """Unload model from memory"""
    try:
        generator = get_generator()
        generator.unload_model()
        logger.info("Model unloaded successfully")
        return {"message": "Model unloaded", "status": "success"}
    except Exception as e:
        logger.error(f"Error unloading model: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/reload")
async def reload_model():
    """Reload model into memory"""
    try:
        generator = get_generator()
        generator.load_model()
        logger.info("Model reloaded successfully")
        return {"message": "Model reloaded", "status": "success"}
    except Exception as e:
        logger.error(f"Error reloading model: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_stats():
    """Get service statistics"""
    try:
        generator = get_generator()
        
        # Count output files
        output_count = len(list(OUTPUTS_DIR.glob("*.png")))
        
        # Calculate total size
        total_size = sum(f.stat().st_size for f in OUTPUTS_DIR.glob("*.png"))
        
        return {
            "model": "flux-schnell",
            "model_loaded": generator.pipe is not None,
            "device": generator.device,
            "outputs_count": output_count,
            "outputs_size_mb": round(total_size / 1024 / 1024, 2),
            "outputs_dir": str(OUTPUTS_DIR)
        }
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)

