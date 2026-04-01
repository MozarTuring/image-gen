import torch
from diffusers import FluxPipeline
from PIL import Image
import logging
import os
import random
from typing import Optional

logger = logging.getLogger(__name__)


class ImageGenerator:
    """FLUX.1-schnell image generator"""
    
    def __init__(self, model_name: str = "black-forest-labs/FLUX.1-schnell"):
        self.model_name = model_name
        self.pipe = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Initializing ImageGenerator on device: {self.device}")
        
        if self.device == "cpu":
            logger.warning("CUDA not available! Image generation will be very slow.")
    
    def load_model(self):
        """Load the FLUX.1-schnell model"""
        if self.pipe is not None:
            logger.info("Model already loaded")
            return
        
        try:
            logger.info(f"Loading model: {self.model_name}")
            
            # Load FLUX.1-schnell with bfloat16 for efficiency
            self.pipe = FluxPipeline.from_pretrained(
                self.model_name,
                torch_dtype=torch.bfloat16
            )
            
            # FLUX.1-schnell requires ~33GB VRAM to load + run
            # With vLLM using 68GB, we only have 30GB free
            # Must use CPU offloading to fit
            if self.device == "cuda":
                # Model CPU offloading: optimal for memory-constrained scenarios
                # Keeps most of model on CPU, streams to GPU as needed
                self.pipe.enable_model_cpu_offload()
                logger.info("Enabled model CPU offloading (FLUX needs ~33GB, have 30GB free)")
                
                # Enable attention slicing for memory efficiency
                self.pipe.enable_attention_slicing(slice_size="auto")
                logger.info("Enabled attention slicing")
                
                # Try to enable xformers if available (faster attention)
                try:
                    self.pipe.enable_xformers_memory_efficient_attention()
                    logger.info("Enabled xformers memory efficient attention")
                except Exception as e:
                    logger.info(f"xformers not available: {e}")
            else:
                # CPU mode
                self.pipe = self.pipe.to(self.device)
            
            logger.info(f"Model loaded successfully on {self.device}")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def generate(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        width: int = 1024,
        height: int = 1024,
        steps: int = 4,
        guidance_scale: float = 0.0,
        seed: Optional[int] = None,
        progress_callback: Optional[callable] = None
    ) -> tuple[Image.Image, int]:
        """
        Generate an image using FLUX.1-schnell
        
        Args:
            progress_callback: Optional callback(step, total_steps) for progress updates
        
        Returns:
            tuple: (generated_image, seed_used)
        """
        # Ensure model is loaded
        if self.pipe is None:
            self.load_model()
        
        # Set random seed if provided, otherwise generate one
        if seed is None:
            seed = random.randint(0, 2**32 - 1)
        
        generator = torch.Generator(device=self.device).manual_seed(seed)
        
        try:
            logger.info(f"Generating image: {width}x{height}, steps={steps}, seed={seed}")
            logger.info(f"Prompt: {prompt[:100]}...")
            
            # Setup callback for progress tracking
            def step_callback(pipe, step_index, timestep, callback_kwargs):
                if progress_callback:
                    # Map step to progress (10% to 95%, reserving 0-10% for loading, 95-100% for saving)
                    progress = 10 + (step_index / steps) * 85
                    progress_callback(progress)
                return callback_kwargs
            
            # FLUX.1-schnell is optimized for 1-4 steps with guidance_scale=0.0
            # Generate image
            result = self.pipe(
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
                callback_on_step_end=step_callback if progress_callback else None
            )
            
            image = result.images[0]
            
            logger.info(f"Image generated successfully with seed {seed}")
            return image, seed
            
        except Exception as e:
            logger.error(f"Error generating image: {e}")
            raise
    
    def unload_model(self):
        """Unload model from memory"""
        if self.pipe is not None:
            logger.info("Unloading model...")
            del self.pipe
            self.pipe = None
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            logger.info("Model unloaded")


# Singleton instance
_generator = None


def get_generator() -> ImageGenerator:
    """Get or create ImageGenerator singleton"""
    global _generator
    if _generator is None:
        _generator = ImageGenerator()
        # Preload model on first access
        try:
            _generator.load_model()
        except Exception as e:
            logger.error(f"Failed to preload model: {e}")
            # Continue anyway - model will be loaded on first generation attempt
    return _generator


from typing import Optional

