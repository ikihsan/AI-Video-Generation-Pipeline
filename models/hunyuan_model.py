"""
Hunyuan Video Generation Model
Tencent's Hunyuan Video for stylized and UI animations.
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


@register_model("hunyuan")
class HunyuanModel(BaseVideoModel):
    """
    Hunyuan Video Generation Model.
    
    Strengths:
    - Stylized content
    - UI animations
    - Abstract visuals
    - Motion graphics
    - Artistic styles
    """
    
    def _get_capabilities(self) -> ModelCapabilities:
        model_config = self.config.get("model_specific", {})
        return ModelCapabilities(
            max_frames=model_config.get("max_frames", 45),
            native_resolution=(
                model_config.get("resolution", {}).get("width", 960),
                model_config.get("resolution", {}).get("height", 544)
            ),
            native_fps=model_config.get("fps", 24),
            supports_image_conditioning=True,
            supports_video_conditioning=False,
            supports_controlnet=False,
            supports_ip_adapter=True,
            supports_lora=True,
            min_frames=9,
            frame_step=4,
            strengths=model_config.get("strengths", [
                "stylized",
                "ui_animation",
                "abstract",
                "artistic",
                "motion_graphics"
            ]),
            vram_required_gb=model_config.get("vram_required_gb", 24.0)
        )
    
    def load(self) -> None:
        """Load Hunyuan Video model."""
        if self._is_loaded:
            return
        
        try:
            from diffusers import HunyuanVideoPipeline, HunyuanVideoTransformer3DModel
            from diffusers import BitsAndBytesConfig as DiffusersBitsAndBytesConfig
            
            logger.info(f"Loading Hunyuan Video from {self.model_id}")
            
            # Try to use quantization for memory efficiency
            try:
                quant_config = DiffusersBitsAndBytesConfig(
                    load_in_8bit=True,
                )
                transformer = HunyuanVideoTransformer3DModel.from_pretrained(
                    self.model_id,
                    subfolder="transformer",
                    quantization_config=quant_config,
                    torch_dtype=self.dtype,
                )
                self.pipeline = HunyuanVideoPipeline.from_pretrained(
                    self.model_id,
                    transformer=transformer,
                    torch_dtype=self.dtype,
                )
            except Exception as e:
                logger.warning(f"Could not load with quantization: {e}, loading normally")
                self.pipeline = HunyuanVideoPipeline.from_pretrained(
                    self.model_id,
                    torch_dtype=self.dtype,
                )
            
            # Apply memory optimizations
            self._apply_memory_optimizations()
            
            # Enable VAE tiling for Hunyuan specifically
            if hasattr(self.pipeline, 'vae') and hasattr(self.pipeline.vae, 'enable_tiling'):
                self.pipeline.vae.enable_tiling()
            
            self._is_loaded = True
            logger.info("Hunyuan Video model loaded successfully")
            
        except ImportError as e:
            logger.error(f"Missing dependency for Hunyuan: {e}")
            raise RuntimeError(f"Hunyuan requires specific dependencies: {e}")
        except Exception as e:
            logger.error(f"Failed to load Hunyuan: {e}")
            raise
    
    def unload(self) -> None:
        """Unload model from memory."""
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
        
        self._is_loaded = False
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        logger.info("Hunyuan model unloaded")
    
    def _generate_impl(self, params: GenerationParams) -> GenerationResult:
        """Generate video using Hunyuan."""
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
            # Hunyuan-specific generation
            output = self.pipeline(
                prompt=params.prompt,
                negative_prompt=params.negative_prompt,
                num_frames=num_frames,
                height=height,
                width=width,
                num_inference_steps=params.num_inference_steps or model_config.get("default_steps", 50),
                guidance_scale=params.guidance_scale or model_config.get("default_guidance", 7.0),
                generator=params.extra_params.get("generator"),
            )
            
            # Extract frames
            frames = self._extract_frames(output)
            
            return GenerationResult(
                success=True,
                frames=frames,
                fps=self.capabilities.native_fps,
                metadata={
                    "model": "hunyuan",
                    "num_frames": num_frames,
                    "resolution": (width, height),
                    "prompt": params.prompt
                }
            )
            
        except Exception as e:
            logger.error(f"Hunyuan generation failed: {e}")
            return GenerationResult(
                success=False,
                error_message=str(e)
            )
    
    def _get_valid_frame_count(self, requested: int) -> int:
        """Get valid frame count for Hunyuan."""
        caps = self.capabilities
        
        # Hunyuan supports: 9, 13, 17, 21, 25, 29, 33, 37, 41, 45
        valid_counts = list(range(caps.min_frames, caps.max_frames + 1, caps.frame_step))
        
        closest = min(valid_counts, key=lambda x: abs(x - requested))
        return closest
    
    def _extract_frames(self, output) -> np.ndarray:
        """Extract frames from pipeline output."""
        if hasattr(output, 'frames'):
            frames = output.frames
        else:
            frames = output
        
        # Handle list of PIL images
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
