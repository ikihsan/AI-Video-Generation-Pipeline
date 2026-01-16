"""
Mochi-1 Video Generation Model
Genmo's Mochi-1 for cinematic realism and short shots.
"""

import logging
from typing import Any, Dict, Optional

import numpy as np
import torch
from PIL import Image

from .base_model import (
    BaseVideoModel,
    GenerationParams,
    GenerationResult,
    ModelCapabilities,
)
from .model_registry import register_model

logger = logging.getLogger(__name__)


@register_model("mochi_1")
class MochiModel(BaseVideoModel):
    """
    Mochi-1 Video Generation Model.
    
    Strengths:
    - Cinematic realism
    - Short shots (up to 3.5 seconds)
    - Character close-ups
    - Dramatic lighting
    """
    
    def _get_capabilities(self) -> ModelCapabilities:
        model_config = self.config.get("model_specific", {})
        return ModelCapabilities(
            max_frames=model_config.get("max_frames", 84),
            native_resolution=(
                model_config.get("resolution", {}).get("width", 848),
                model_config.get("resolution", {}).get("height", 480)
            ),
            native_fps=model_config.get("fps", 24),
            supports_image_conditioning=False,
            supports_video_conditioning=False,
            supports_controlnet=False,
            supports_ip_adapter=False,
            supports_lora=False,
            min_frames=24,
            frame_step=6,
            strengths=model_config.get("strengths", [
                "cinematic_realism",
                "short_shots", 
                "character_closeups",
                "dramatic_lighting"
            ]),
            vram_required_gb=model_config.get("vram_required_gb", 24.0)
        )
    
    def load(self) -> None:
        """Load Mochi-1 model using Diffusers."""
        if self._is_loaded:
            return
        
        try:
            from diffusers import MochiPipeline
            from diffusers.utils import export_to_video
            
            logger.info(f"Loading Mochi-1 from {self.model_id}")
            
            self.pipeline = MochiPipeline.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype,
                variant="bf16" if self.dtype == torch.bfloat16 else None
            )
            
            # Apply memory optimizations
            self._apply_memory_optimizations()
            
            # Move to device if not using CPU offload
            if not self.enable_model_cpu_offload:
                self.pipeline = self.pipeline.to(self.device)
            
            self._is_loaded = True
            logger.info("Mochi-1 model loaded successfully")
            
        except ImportError as e:
            logger.error(f"Missing dependency for Mochi-1: {e}")
            raise RuntimeError(f"Mochi-1 requires specific dependencies: {e}")
        except Exception as e:
            logger.error(f"Failed to load Mochi-1: {e}")
            raise
    
    def unload(self) -> None:
        """Unload model from memory."""
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
        
        self._is_loaded = False
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        logger.info("Mochi-1 model unloaded")
    
    def _generate_impl(self, params: GenerationParams) -> GenerationResult:
        """Generate video using Mochi-1."""
        if self.pipeline is None:
            return GenerationResult(
                success=False,
                error_message="Pipeline not loaded"
            )
        
        model_config = self.config.get("model_specific", {})
        
        # Get optimal frame count (must be compatible with model)
        num_frames = self._get_valid_frame_count(params.num_frames)
        
        # Get resolution
        width, height = self.get_optimal_resolution(params.width, params.height)
        
        try:
            # Generate video
            output = self.pipeline(
                prompt=params.prompt,
                negative_prompt=params.negative_prompt,
                num_frames=num_frames,
                height=height,
                width=width,
                num_inference_steps=params.num_inference_steps or model_config.get("default_steps", 64),
                guidance_scale=params.guidance_scale or model_config.get("default_guidance", 4.5),
                generator=params.extra_params.get("generator"),
            )
            
            # Extract frames from output
            frames = self._extract_frames(output)
            
            return GenerationResult(
                success=True,
                frames=frames,
                fps=self.capabilities.native_fps,
                metadata={
                    "model": "mochi_1",
                    "num_frames": num_frames,
                    "resolution": (width, height),
                    "prompt": params.prompt
                }
            )
            
        except Exception as e:
            logger.error(f"Mochi-1 generation failed: {e}")
            return GenerationResult(
                success=False,
                error_message=str(e)
            )
    
    def _get_valid_frame_count(self, requested: int) -> int:
        """
        Get a valid frame count for Mochi-1.
        Frames must be in specific increments.
        """
        caps = self.capabilities
        
        # Round to nearest valid frame count
        valid = max(caps.min_frames, min(requested, caps.max_frames))
        
        # Mochi requires specific frame counts
        # Valid: 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84
        valid_counts = list(range(caps.min_frames, caps.max_frames + 1, caps.frame_step))
        
        # Find closest valid count
        closest = min(valid_counts, key=lambda x: abs(x - valid))
        return closest
    
    def _extract_frames(self, output) -> np.ndarray:
        """Extract frames from pipeline output."""
        # Handle different output formats
        if hasattr(output, 'frames'):
            frames = output.frames
        elif hasattr(output, 'videos'):
            frames = output.videos
        else:
            frames = output
        
        # Convert to numpy if tensor
        if isinstance(frames, torch.Tensor):
            frames = frames.cpu().numpy()
        
        # Handle list of PIL images
        if isinstance(frames, list):
            if isinstance(frames[0], Image.Image):
                frames = np.stack([np.array(f) for f in frames])
            elif isinstance(frames[0], list):
                # Nested list (batch)
                frames = np.stack([np.array(f) for f in frames[0]])
        
        # Ensure correct shape: (num_frames, height, width, 3)
        if frames.ndim == 4:
            if frames.shape[-1] != 3:
                # Channels might be first
                frames = np.transpose(frames, (0, 2, 3, 1))
        
        # Ensure uint8
        if frames.dtype != np.uint8:
            if frames.max() <= 1.0:
                frames = (frames * 255).astype(np.uint8)
            else:
                frames = frames.astype(np.uint8)
        
        return frames
