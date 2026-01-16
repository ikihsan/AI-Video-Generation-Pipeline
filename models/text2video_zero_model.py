"""
Text2Video-Zero Model
Zero-shot video generation from images.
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


@register_model("text2video_zero")
class Text2VideoZeroModel(BaseVideoModel):
    """
    Text2Video-Zero Model.
    
    Strengths:
    - Image-to-video generation
    - Logo animation
    - Diagram animation
    - Still to motion conversion
    - Works with any SD model
    """
    
    def _get_capabilities(self) -> ModelCapabilities:
        model_config = self.config.get("model_specific", {})
        return ModelCapabilities(
            max_frames=model_config.get("max_frames", 24),
            native_resolution=(
                model_config.get("resolution", {}).get("width", 512),
                model_config.get("resolution", {}).get("height", 512)
            ),
            native_fps=model_config.get("fps", 8),
            supports_image_conditioning=True,
            supports_video_conditioning=False,
            supports_controlnet=True,
            supports_ip_adapter=False,
            supports_lora=True,
            min_frames=4,
            frame_step=1,
            strengths=model_config.get("strengths", [
                "image_to_video",
                "logo_animation",
                "diagram_animation",
                "still_to_motion"
            ]),
            vram_required_gb=model_config.get("vram_required_gb", 8.0)
        )
    
    def load(self) -> None:
        """Load Text2Video-Zero pipeline."""
        if self._is_loaded:
            return
        
        try:
            from diffusers import (
                StableDiffusionPipeline,
                DPMSolverMultistepScheduler,
            )
            
            logger.info(f"Loading Text2Video-Zero with base model {self.model_id}")
            
            # Load base Stable Diffusion model
            self.pipeline = StableDiffusionPipeline.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype,
            )
            
            # Use DPM++ scheduler for faster generation
            self.pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
                self.pipeline.scheduler.config
            )
            
            # Apply memory optimizations
            self._apply_memory_optimizations()
            
            self._is_loaded = True
            logger.info("Text2Video-Zero pipeline loaded successfully")
            
        except ImportError as e:
            logger.error(f"Missing dependency for Text2Video-Zero: {e}")
            raise RuntimeError(f"Text2Video-Zero requires specific dependencies: {e}")
        except Exception as e:
            logger.error(f"Failed to load Text2Video-Zero: {e}")
            raise
    
    def unload(self) -> None:
        """Unload model from memory."""
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
        
        self._is_loaded = False
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        logger.info("Text2Video-Zero model unloaded")
    
    def _generate_impl(self, params: GenerationParams) -> GenerationResult:
        """Generate video using Text2Video-Zero approach."""
        if self.pipeline is None:
            return GenerationResult(
                success=False,
                error_message="Pipeline not loaded"
            )
        
        model_config = self.config.get("model_specific", {})
        num_frames = min(params.num_frames, self.capabilities.max_frames)
        width, height = self.get_optimal_resolution(params.width, params.height)
        
        try:
            frames = []
            generator = params.extra_params.get("generator")
            
            if params.reference_image is not None:
                # Image-to-video mode: animate from reference image
                frames = self._generate_from_image(
                    reference_image=params.reference_image,
                    prompt=params.prompt,
                    negative_prompt=params.negative_prompt,
                    num_frames=num_frames,
                    width=width,
                    height=height,
                    num_inference_steps=params.num_inference_steps or model_config.get("default_steps", 30),
                    guidance_scale=params.guidance_scale or model_config.get("default_guidance", 7.5),
                    generator=generator,
                )
            else:
                # Text-to-video mode: generate sequence with motion
                frames = self._generate_from_text(
                    prompt=params.prompt,
                    negative_prompt=params.negative_prompt,
                    num_frames=num_frames,
                    width=width,
                    height=height,
                    num_inference_steps=params.num_inference_steps or model_config.get("default_steps", 30),
                    guidance_scale=params.guidance_scale or model_config.get("default_guidance", 7.5),
                    generator=generator,
                )
            
            frames_array = np.stack(frames)
            
            return GenerationResult(
                success=True,
                frames=frames_array,
                fps=self.capabilities.native_fps,
                metadata={
                    "model": "text2video_zero",
                    "num_frames": num_frames,
                    "resolution": (width, height),
                    "prompt": params.prompt,
                    "used_reference_image": params.reference_image is not None
                }
            )
            
        except Exception as e:
            logger.error(f"Text2Video-Zero generation failed: {e}")
            return GenerationResult(
                success=False,
                error_message=str(e)
            )
    
    def _generate_from_image(
        self,
        reference_image: Image.Image,
        prompt: str,
        negative_prompt: str,
        num_frames: int,
        width: int,
        height: int,
        num_inference_steps: int,
        guidance_scale: float,
        generator: Optional[torch.Generator],
    ) -> list:
        """Generate video frames from a reference image."""
        import torch.nn.functional as F
        
        # Resize reference image
        reference_image = reference_image.resize((width, height), Image.LANCZOS)
        ref_array = np.array(reference_image)
        
        frames = []
        
        # Get latent representation of reference
        ref_tensor = torch.from_numpy(ref_array).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        ref_tensor = ref_tensor.to(self.device, dtype=self.dtype)
        ref_tensor = ref_tensor * 2.0 - 1.0  # Normalize to [-1, 1]
        
        with torch.no_grad():
            ref_latent = self.pipeline.vae.encode(ref_tensor).latent_dist.sample()
            ref_latent = ref_latent * self.pipeline.vae.config.scaling_factor
        
        # Generate frames with progressive motion
        for i in range(num_frames):
            # Apply motion to latent (simple translation/zoom effect)
            motion_strength = i / num_frames
            
            # Create motion vector (combination of zoom and pan)
            zoom_factor = 1.0 + motion_strength * 0.1
            pan_x = motion_strength * 0.05
            pan_y = motion_strength * 0.02
            
            # Apply transformation to latent
            theta = torch.tensor([
                [zoom_factor, 0, pan_x],
                [0, zoom_factor, pan_y]
            ], dtype=self.dtype, device=self.device).unsqueeze(0)
            
            grid = F.affine_grid(theta, ref_latent.size(), align_corners=False)
            transformed_latent = F.grid_sample(ref_latent, grid, align_corners=False, mode='bilinear')
            
            # Add noise based on frame index for variation
            noise_strength = 0.1 * (i / num_frames)
            noise = torch.randn_like(transformed_latent) * noise_strength
            noisy_latent = transformed_latent + noise
            
            # Denoise with prompt guidance
            frame = self.pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                latents=noisy_latent,
                num_inference_steps=max(5, num_inference_steps // 4),  # Fewer steps for speed
                guidance_scale=guidance_scale,
                generator=generator,
                output_type="np",
            ).images[0]
            
            frames.append((frame * 255).astype(np.uint8))
        
        return frames
    
    def _generate_from_text(
        self,
        prompt: str,
        negative_prompt: str,
        num_frames: int,
        width: int,
        height: int,
        num_inference_steps: int,
        guidance_scale: float,
        generator: Optional[torch.Generator],
    ) -> list:
        """Generate video frames from text using latent interpolation."""
        frames = []
        
        # Generate first frame
        first_output = self.pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            output_type="latent",
        )
        first_latent = first_output.images
        
        # Generate last frame with slight prompt variation
        last_output = self.pipeline(
            prompt=prompt + ", motion, dynamic",
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            output_type="latent",
        )
        last_latent = last_output.images
        
        # Interpolate between latents
        for i in range(num_frames):
            t = i / (num_frames - 1) if num_frames > 1 else 0
            
            # Spherical interpolation (slerp) for smoother transitions
            interp_latent = self._slerp(first_latent, last_latent, t)
            
            # Decode latent to image
            with torch.no_grad():
                interp_latent = interp_latent / self.pipeline.vae.config.scaling_factor
                image = self.pipeline.vae.decode(interp_latent).sample
                image = (image / 2 + 0.5).clamp(0, 1)
                image = image.cpu().permute(0, 2, 3, 1).numpy()[0]
                frames.append((image * 255).astype(np.uint8))
        
        return frames
    
    def _slerp(self, v0: torch.Tensor, v1: torch.Tensor, t: float) -> torch.Tensor:
        """Spherical linear interpolation."""
        v0_flat = v0.flatten()
        v1_flat = v1.flatten()
        
        # Normalize
        v0_norm = v0_flat / torch.norm(v0_flat)
        v1_norm = v1_flat / torch.norm(v1_flat)
        
        # Calculate angle
        dot = torch.clamp(torch.dot(v0_norm, v1_norm), -1.0, 1.0)
        omega = torch.acos(dot)
        
        if omega.abs() < 1e-10:
            return v0 * (1 - t) + v1 * t
        
        sin_omega = torch.sin(omega)
        s0 = torch.sin((1 - t) * omega) / sin_omega
        s1 = torch.sin(t * omega) / sin_omega
        
        result = s0 * v0_flat + s1 * v1_flat
        return result.reshape(v0.shape)
