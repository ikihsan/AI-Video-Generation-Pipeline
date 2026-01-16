"""
LTX Video Generation Model
Lightricks' LTX Video for lightweight and fast generation.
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


@register_model("ltx_video")
class LTXVideoModel(BaseVideoModel):
    """
    LTX Video Generation Model.
    
    Strengths:
    - Lightweight and fast
    - Filler shots
    - Transitions
    - B-roll footage
    - Quick iterations
    """
    
    def _get_capabilities(self) -> ModelCapabilities:
        model_config = self.config.get("model_specific", {})
        return ModelCapabilities(
            max_frames=model_config.get("max_frames", 121),
            native_resolution=(
                model_config.get("resolution", {}).get("width", 768),
                model_config.get("resolution", {}).get("height", 512)
            ),
            native_fps=model_config.get("fps", 24),
            supports_image_conditioning=True,
            supports_video_conditioning=False,
            supports_controlnet=False,
            supports_ip_adapter=False,
            supports_lora=False,
            min_frames=9,
            frame_step=8,
            strengths=model_config.get("strengths", [
                "lightweight",
                "filler_shots",
                "transitions",
                "fast_generation",
                "b_roll"
            ]),
            vram_required_gb=model_config.get("vram_required_gb", 12.0)
        )
    
    def load(self) -> None:
        """Load LTX Video model."""
        if self._is_loaded:
            return
        
        try:
            from diffusers import LTXPipeline, LTXImageToVideoPipeline
            
            logger.info(f"Loading LTX Video from {self.model_id}")
            
            # Load text-to-video pipeline
            self.pipeline = LTXPipeline.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype,
            )
            
            # Apply memory optimizations
            self._apply_memory_optimizations()
            
            # Try to load image-to-video pipeline
            try:
                self.i2v_pipeline = LTXImageToVideoPipeline.from_pretrained(
                    self.model_id,
                    torch_dtype=self.dtype,
                )
                if self.enable_model_cpu_offload and hasattr(self.i2v_pipeline, 'enable_model_cpu_offload'):
                    self.i2v_pipeline.enable_model_cpu_offload()
                logger.info("LTX I2V pipeline loaded")
            except Exception as e:
                logger.warning(f"Could not load I2V pipeline: {e}")
                self.i2v_pipeline = None
            
            self._is_loaded = True
            logger.info("LTX Video model loaded successfully")
            
        except ImportError as e:
            logger.error(f"Missing dependency for LTX: {e}")
            raise RuntimeError(f"LTX requires specific dependencies: {e}")
        except Exception as e:
            logger.error(f"Failed to load LTX: {e}")
            raise
    
    def unload(self) -> None:
        """Unload model from memory."""
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
        
        if hasattr(self, 'i2v_pipeline') and self.i2v_pipeline is not None:
            del self.i2v_pipeline
            self.i2v_pipeline = None
        
        self._is_loaded = False
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        logger.info("LTX Video model unloaded")
    
    def _generate_impl(self, params: GenerationParams) -> GenerationResult:
        """Generate video using LTX Video."""
        if self.pipeline is None:
            return GenerationResult(
                success=False,
                error_message="Pipeline not loaded"
            )
        
        model_config = self.config.get("model_specific", {})
        
        # Get valid frame count
        num_frames = self._get_valid_frame_count(params.num_frames)
        
        # Get resolution (LTX works best with specific resolutions)
        width, height = self.get_optimal_resolution(params.width, params.height)
        
        try:
            # Choose pipeline based on reference image
            if params.reference_image is not None and self.i2v_pipeline is not None:
                output = self.i2v_pipeline(
                    prompt=params.prompt,
                    image=params.reference_image,
                    negative_prompt=params.negative_prompt,
                    num_frames=num_frames,
                    height=height,
                    width=width,
                    num_inference_steps=params.num_inference_steps or model_config.get("default_steps", 40),
                    guidance_scale=params.guidance_scale or model_config.get("default_guidance", 7.5),
                    generator=params.extra_params.get("generator"),
                )
            else:
                output = self.pipeline(
                    prompt=params.prompt,
                    negative_prompt=params.negative_prompt,
                    num_frames=num_frames,
                    height=height,
                    width=width,
                    num_inference_steps=params.num_inference_steps or model_config.get("default_steps", 40),
                    guidance_scale=params.guidance_scale or model_config.get("default_guidance", 7.5),
                    generator=params.extra_params.get("generator"),
                )
            
            # Extract frames
            frames = self._extract_frames(output)
            
            return GenerationResult(
                success=True,
                frames=frames,
                fps=self.capabilities.native_fps,
                metadata={
                    "model": "ltx_video",
                    "num_frames": num_frames,
                    "resolution": (width, height),
                    "prompt": params.prompt,
                    "used_i2v": params.reference_image is not None
                }
            )
            
        except Exception as e:
            logger.error(f"LTX generation failed: {e}")
            return GenerationResult(
                success=False,
                error_message=str(e)
            )
    
    def _get_valid_frame_count(self, requested: int) -> int:
        """Get valid frame count for LTX Video."""
        caps = self.capabilities
        
        # LTX supports: 9, 17, 25, 33, 41, 49, 57, 65, 73, 81, 89, 97, 105, 113, 121
        valid_counts = list(range(caps.min_frames, caps.max_frames + 1, caps.frame_step))
        
        closest = min(valid_counts, key=lambda x: abs(x - requested))
        return closest
    
    def _extract_frames(self, output) -> np.ndarray:
        """Extract frames from pipeline output."""
        if hasattr(output, 'frames'):
            frames = output.frames
        else:
            frames = output
        
        # Handle list
        if isinstance(frames, list):
            if isinstance(frames[0], list):
                frames = frames[0]
            if isinstance(frames[0], Image.Image):
                frames = np.stack([np.array(f) for f in frames])
        
        # Convert tensor
        if isinstance(frames, torch.Tensor):
            frames = frames.cpu().numpy()
            if frames.ndim == 5:
                frames = frames[0]
            if frames.shape[1] == 3:
                frames = np.transpose(frames, (0, 2, 3, 1))
        
        # Ensure uint8
        if frames.dtype != np.uint8:
            if frames.max() <= 1.0:
                frames = (frames * 255).astype(np.uint8)
            else:
                frames = frames.astype(np.uint8)
        
        return frames
