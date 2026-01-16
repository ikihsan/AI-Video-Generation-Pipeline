"""
CogVideoX Video Generation Model
THUDM's CogVideoX for longer continuous shots.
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


@register_model("cogvideox")
class CogVideoXModel(BaseVideoModel):
    """
    CogVideoX Video Generation Model.
    
    Strengths:
    - Longer continuous shots (6+ seconds)
    - Smooth motion
    - Scene transitions
    - Wide shots and landscapes
    """
    
    def _get_capabilities(self) -> ModelCapabilities:
        model_config = self.config.get("model_specific", {})
        return ModelCapabilities(
            max_frames=model_config.get("max_frames", 49),
            native_resolution=(
                model_config.get("resolution", {}).get("width", 720),
                model_config.get("resolution", {}).get("height", 480)
            ),
            native_fps=model_config.get("fps", 8),  # Native is 8fps, interpolate to 24
            supports_image_conditioning=True,
            supports_video_conditioning=False,
            supports_controlnet=False,
            supports_ip_adapter=False,
            supports_lora=True,
            min_frames=13,
            frame_step=4,
            strengths=model_config.get("strengths", [
                "continuous_shots",
                "smooth_motion",
                "scene_transitions",
                "wide_shots"
            ]),
            vram_required_gb=model_config.get("vram_required_gb", 20.0)
        )
    
    def load(self) -> None:
        """Load CogVideoX model using Diffusers."""
        if self._is_loaded:
            return
        
        try:
            from diffusers import CogVideoXPipeline, CogVideoXImageToVideoPipeline
            
            logger.info(f"Loading CogVideoX from {self.model_id}")
            
            # Load text-to-video pipeline
            self.pipeline = CogVideoXPipeline.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype,
            )
            
            # Apply memory optimizations
            self._apply_memory_optimizations()
            
            # Also load image-to-video pipeline for reference frame support
            try:
                self.i2v_pipeline = CogVideoXImageToVideoPipeline.from_pretrained(
                    self.model_id.replace("CogVideoX-5b", "CogVideoX-5b-I2V"),
                    torch_dtype=self.dtype,
                )
                if self.enable_model_cpu_offload:
                    self.i2v_pipeline.enable_model_cpu_offload()
                logger.info("CogVideoX I2V pipeline loaded")
            except Exception as e:
                logger.warning(f"Could not load I2V pipeline: {e}")
                self.i2v_pipeline = None
            
            self._is_loaded = True
            logger.info("CogVideoX model loaded successfully")
            
        except ImportError as e:
            logger.error(f"Missing dependency for CogVideoX: {e}")
            raise RuntimeError(f"CogVideoX requires specific dependencies: {e}")
        except Exception as e:
            logger.error(f"Failed to load CogVideoX: {e}")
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
        
        logger.info("CogVideoX model unloaded")
    
    def _generate_impl(self, params: GenerationParams) -> GenerationResult:
        """Generate video using CogVideoX."""
        if self.pipeline is None:
            return GenerationResult(
                success=False,
                error_message="Pipeline not loaded"
            )
        
        model_config = self.config.get("model_specific", {})
        
        # Get valid frame count
        num_frames = self._get_valid_frame_count(params.num_frames)
        
        # Get resolution
        width, height = self.get_optimal_resolution(params.width, params.height)
        
        try:
            # Choose pipeline based on whether we have a reference image
            if params.reference_image is not None and self.i2v_pipeline is not None:
                # Use image-to-video pipeline
                output = self.i2v_pipeline(
                    prompt=params.prompt,
                    image=params.reference_image,
                    negative_prompt=params.negative_prompt,
                    num_frames=num_frames,
                    height=height,
                    width=width,
                    num_inference_steps=params.num_inference_steps or model_config.get("default_steps", 50),
                    guidance_scale=params.guidance_scale or model_config.get("default_guidance", 6.0),
                    generator=params.extra_params.get("generator"),
                )
            else:
                # Use text-to-video pipeline
                output = self.pipeline(
                    prompt=params.prompt,
                    negative_prompt=params.negative_prompt,
                    num_frames=num_frames,
                    height=height,
                    width=width,
                    num_inference_steps=params.num_inference_steps or model_config.get("default_steps", 50),
                    guidance_scale=params.guidance_scale or model_config.get("default_guidance", 6.0),
                    generator=params.extra_params.get("generator"),
                )
            
            # Extract frames
            frames = self._extract_frames(output)
            
            return GenerationResult(
                success=True,
                frames=frames,
                fps=self.capabilities.native_fps,
                metadata={
                    "model": "cogvideox",
                    "num_frames": num_frames,
                    "resolution": (width, height),
                    "prompt": params.prompt,
                    "used_i2v": params.reference_image is not None
                }
            )
            
        except Exception as e:
            logger.error(f"CogVideoX generation failed: {e}")
            return GenerationResult(
                success=False,
                error_message=str(e)
            )
    
    def _get_valid_frame_count(self, requested: int) -> int:
        """Get valid frame count for CogVideoX."""
        caps = self.capabilities
        
        # CogVideoX supports specific frame counts: 13, 17, 21, 25, 29, 33, 37, 41, 45, 49
        valid_counts = list(range(caps.min_frames, caps.max_frames + 1, caps.frame_step))
        
        # Find closest valid count
        closest = min(valid_counts, key=lambda x: abs(x - requested))
        return closest
    
    def _extract_frames(self, output) -> np.ndarray:
        """Extract frames from pipeline output."""
        if hasattr(output, 'frames'):
            frames = output.frames
        elif hasattr(output, 'videos'):
            frames = output.videos
        else:
            frames = output
        
        # Handle nested list format from CogVideoX
        if isinstance(frames, list):
            if isinstance(frames[0], list):
                # List of list of PIL Images
                frames = frames[0]
            
            if isinstance(frames[0], Image.Image):
                frames = np.stack([np.array(f) for f in frames])
        
        # Convert tensor
        if isinstance(frames, torch.Tensor):
            frames = frames.cpu().numpy()
            if frames.ndim == 5:  # (batch, frames, channels, height, width)
                frames = frames[0]
            if frames.shape[1] == 3:  # (frames, channels, height, width)
                frames = np.transpose(frames, (0, 2, 3, 1))
        
        # Ensure uint8
        if frames.dtype != np.uint8:
            if frames.max() <= 1.0:
                frames = (frames * 255).astype(np.uint8)
            else:
                frames = frames.astype(np.uint8)
        
        return frames
