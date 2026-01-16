"""
Base Video Model Interface
Abstract base class defining the contract for all video generation models.
"""

import abc
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


class ModelBackend(Enum):
    """Supported model backends."""
    DIFFUSERS = "diffusers"
    COMFYUI = "comfyui"
    CUSTOM = "custom"


@dataclass
class ModelCapabilities:
    """Describes what a model can do."""
    max_frames: int
    native_resolution: Tuple[int, int]
    native_fps: int
    supports_image_conditioning: bool = False
    supports_video_conditioning: bool = False
    supports_controlnet: bool = False
    supports_ip_adapter: bool = False
    supports_lora: bool = False
    min_frames: int = 1
    frame_step: int = 1
    strengths: List[str] = field(default_factory=list)
    vram_required_gb: float = 12.0


@dataclass
class GenerationParams:
    """Parameters for video generation."""
    prompt: str
    negative_prompt: str = ""
    num_frames: int = 24
    width: int = 512
    height: int = 512
    num_inference_steps: int = 50
    guidance_scale: float = 7.5
    seed: Optional[int] = None
    reference_image: Optional[Image.Image] = None
    reference_frame: Optional[np.ndarray] = None
    controlnet_image: Optional[Image.Image] = None
    ip_adapter_image: Optional[Image.Image] = None
    lora_weights: Optional[Dict[str, float]] = None
    extra_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationResult:
    """Result of video generation."""
    success: bool
    frames: Optional[np.ndarray] = None  # Shape: (num_frames, height, width, 3)
    fps: int = 24
    seed_used: Optional[int] = None
    generation_time_seconds: float = 0.0
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def num_frames(self) -> int:
        if self.frames is None:
            return 0
        return self.frames.shape[0]
    
    @property
    def resolution(self) -> Tuple[int, int]:
        if self.frames is None:
            return (0, 0)
        return (self.frames.shape[2], self.frames.shape[1])  # width, height


class BaseVideoModel(abc.ABC):
    """
    Abstract base class for video generation models.
    
    All video models must inherit from this class and implement
    the abstract methods to provide a consistent interface.
    """
    
    def __init__(
        self,
        model_id: str,
        config: Dict[str, Any],
        device: str = "cuda",
        dtype: torch.dtype = torch.float16
    ):
        """
        Initialize the model.
        
        Args:
            model_id: Identifier for the model (e.g., HuggingFace repo ID)
            config: Model configuration from YAML
            device: Device to run on ("cuda", "cpu")
            dtype: Data type for model weights
        """
        self.model_id = model_id
        self.config = config
        self.device = device
        self.dtype = dtype
        self.pipeline = None
        self._is_loaded = False
        self._capabilities: Optional[ModelCapabilities] = None
        
        # Memory management settings
        self.offload_to_cpu = config.get("memory", {}).get("offload_to_cpu", True)
        self.enable_attention_slicing = config.get("memory", {}).get("enable_attention_slicing", True)
        self.enable_vae_slicing = config.get("memory", {}).get("enable_vae_slicing", True)
        self.enable_model_cpu_offload = config.get("memory", {}).get("enable_model_cpu_offload", True)
        
        logger.info(f"Initialized {self.__class__.__name__} with model_id={model_id}")
    
    @property
    def name(self) -> str:
        """Human-readable model name."""
        return self.__class__.__name__.replace("Model", "")
    
    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded into memory."""
        return self._is_loaded
    
    @property
    def capabilities(self) -> ModelCapabilities:
        """Get model capabilities."""
        if self._capabilities is None:
            self._capabilities = self._get_capabilities()
        return self._capabilities
    
    @abc.abstractmethod
    def _get_capabilities(self) -> ModelCapabilities:
        """Define model capabilities. Must be implemented by subclasses."""
        pass
    
    @abc.abstractmethod
    def load(self) -> None:
        """
        Load model into memory.
        Must be implemented by subclasses.
        """
        pass
    
    @abc.abstractmethod
    def unload(self) -> None:
        """
        Unload model from memory.
        Must be implemented by subclasses.
        """
        pass
    
    @abc.abstractmethod
    def _generate_impl(self, params: GenerationParams) -> GenerationResult:
        """
        Internal generation implementation.
        Must be implemented by subclasses.
        
        Args:
            params: Generation parameters
            
        Returns:
            GenerationResult with frames or error
        """
        pass
    
    def generate(self, params: GenerationParams) -> GenerationResult:
        """
        Generate video frames from parameters.
        
        This method handles loading, error handling, and timing.
        Subclasses should implement _generate_impl.
        
        Args:
            params: Generation parameters
            
        Returns:
            GenerationResult with frames or error
        """
        start_time = time.time()
        
        # Ensure model is loaded
        if not self.is_loaded:
            logger.info(f"Loading {self.name} model...")
            try:
                self.load()
            except Exception as e:
                logger.error(f"Failed to load model: {e}")
                return GenerationResult(
                    success=False,
                    error_message=f"Model loading failed: {str(e)}"
                )
        
        # Validate parameters against capabilities
        validation_error = self._validate_params(params)
        if validation_error:
            return GenerationResult(
                success=False,
                error_message=validation_error
            )
        
        # Set seed for reproducibility
        seed = params.seed
        if seed is None:
            seed = torch.randint(0, 2**32 - 1, (1,)).item()
        
        generator = torch.Generator(device=self.device).manual_seed(seed)
        params.extra_params["generator"] = generator
        
        try:
            logger.info(f"Generating with {self.name}: {params.num_frames} frames at {params.width}x{params.height}")
            result = self._generate_impl(params)
            result.seed_used = seed
            result.generation_time_seconds = time.time() - start_time
            
            if result.success:
                logger.info(f"Generation successful in {result.generation_time_seconds:.2f}s")
            else:
                logger.warning(f"Generation failed: {result.error_message}")
                
            return result
            
        except torch.cuda.OutOfMemoryError:
            logger.error("CUDA out of memory during generation")
            self._handle_oom()
            return GenerationResult(
                success=False,
                error_message="GPU out of memory. Try reducing resolution or frame count.",
                generation_time_seconds=time.time() - start_time
            )
        except Exception as e:
            logger.error(f"Generation error: {e}", exc_info=True)
            return GenerationResult(
                success=False,
                error_message=str(e),
                generation_time_seconds=time.time() - start_time
            )
    
    def _validate_params(self, params: GenerationParams) -> Optional[str]:
        """
        Validate generation parameters against model capabilities.
        
        Args:
            params: Parameters to validate
            
        Returns:
            Error message if invalid, None if valid
        """
        caps = self.capabilities
        
        if params.num_frames > caps.max_frames:
            return f"Requested {params.num_frames} frames exceeds max {caps.max_frames}"
        
        if params.num_frames < caps.min_frames:
            return f"Requested {params.num_frames} frames below min {caps.min_frames}"
        
        if params.reference_image is not None and not caps.supports_image_conditioning:
            logger.warning(f"{self.name} doesn't support image conditioning, ignoring reference_image")
        
        return None
    
    def _handle_oom(self) -> None:
        """Handle out of memory errors."""
        logger.info("Attempting to recover from OOM...")
        
        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        # Try to unload and free memory
        self.unload()
        
        import gc
        gc.collect()
    
    def _apply_memory_optimizations(self) -> None:
        """Apply memory optimizations to the loaded pipeline."""
        if self.pipeline is None:
            return
            
        if self.enable_attention_slicing:
            if hasattr(self.pipeline, "enable_attention_slicing"):
                self.pipeline.enable_attention_slicing("auto")
                logger.debug("Enabled attention slicing")
        
        if self.enable_vae_slicing:
            if hasattr(self.pipeline, "enable_vae_slicing"):
                self.pipeline.enable_vae_slicing()
                logger.debug("Enabled VAE slicing")
        
        if self.enable_model_cpu_offload:
            if hasattr(self.pipeline, "enable_model_cpu_offload"):
                self.pipeline.enable_model_cpu_offload()
                logger.debug("Enabled model CPU offload")
    
    def get_optimal_resolution(self, target_width: int, target_height: int) -> Tuple[int, int]:
        """
        Get optimal resolution for this model given target dimensions.
        
        Args:
            target_width: Desired width
            target_height: Desired height
            
        Returns:
            Tuple of (width, height) optimized for the model
        """
        native_w, native_h = self.capabilities.native_resolution
        
        # Calculate aspect ratios
        target_aspect = target_width / target_height
        native_aspect = native_w / native_h
        
        # Match aspect ratio to native resolution
        if abs(target_aspect - native_aspect) < 0.1:
            return (native_w, native_h)
        
        # Adjust to match target aspect while staying within native bounds
        if target_aspect > native_aspect:
            # Target is wider
            new_h = int(native_w / target_aspect)
            new_h = (new_h // 8) * 8  # Ensure divisible by 8
            return (native_w, new_h)
        else:
            # Target is taller
            new_w = int(native_h * target_aspect)
            new_w = (new_w // 8) * 8
            return (new_w, native_h)
    
    def estimate_generation_time(self, params: GenerationParams) -> float:
        """
        Estimate generation time in seconds.
        
        Args:
            params: Generation parameters
            
        Returns:
            Estimated time in seconds
        """
        # Base estimate: 1 second per frame per 10 steps
        base_time = (params.num_frames * params.num_inference_steps) / 10
        
        # Adjust for resolution
        native_pixels = self.capabilities.native_resolution[0] * self.capabilities.native_resolution[1]
        target_pixels = params.width * params.height
        resolution_factor = target_pixels / native_pixels
        
        return base_time * resolution_factor
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model_id='{self.model_id}', loaded={self.is_loaded})"
