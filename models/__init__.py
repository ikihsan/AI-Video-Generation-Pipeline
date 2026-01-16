"""
Video Generation Models Package
Provides unified interfaces to multiple AI video generation models.
"""

from .base_model import BaseVideoModel, ModelCapabilities, GenerationResult, GenerationParams
from .model_registry import ModelRegistry, get_model_registry, register_model

# Import models to trigger registration via @register_model decorator
from .mochi_model import MochiModel
from .cogvideo_model import CogVideoXModel
from .hunyuan_model import HunyuanModel
from .ltx_model import LTXVideoModel
from .text2video_zero_model import Text2VideoZeroModel

__all__ = [
    # Base classes
    'BaseVideoModel',
    'ModelCapabilities', 
    'GenerationResult',
    'GenerationParams',
    # Registry
    'ModelRegistry',
    'get_model_registry',
    'register_model',
    # Model implementations
    'MochiModel',
    'CogVideoXModel',
    'HunyuanModel',
    'LTXVideoModel',
    'Text2VideoZeroModel',
]
