"""
Model Registry
Central registry for managing video generation models.
"""

import logging
from typing import Any, Dict, List, Optional, Type

import torch

from .base_model import BaseVideoModel, ModelCapabilities

logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    Registry for video generation models.
    
    Manages model instantiation, caching, and lifecycle.
    Implements singleton pattern for global access.
    """
    
    _instance: Optional["ModelRegistry"] = None
    _models: Dict[str, Type[BaseVideoModel]] = {}
    _instances: Dict[str, BaseVideoModel] = {}
    _config: Dict[str, Any] = {}
    
    def __new__(cls) -> "ModelRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    @classmethod
    def register(cls, name: str, model_class: Type[BaseVideoModel]) -> None:
        """
        Register a model class.
        
        Args:
            name: Unique identifier for the model
            model_class: The model class to register
        """
        cls._models[name] = model_class
        logger.info(f"Registered model: {name}")
    
    @classmethod
    def set_config(cls, config: Dict[str, Any]) -> None:
        """
        Set the global configuration.
        
        Args:
            config: Configuration dictionary from YAML
        """
        cls._config = config
    
    def get_model(self, name: str, force_reload: bool = False) -> Optional[BaseVideoModel]:
        """
        Get a model instance by name.
        
        Args:
            name: Model identifier
            force_reload: If True, reload even if cached
            
        Returns:
            Model instance or None if not found
        """
        if name not in self._models:
            logger.error(f"Unknown model: {name}")
            return None
        
        # Check if model is enabled
        model_config = self._config.get("models", {}).get(name, {})
        if not model_config.get("enabled", True):
            logger.warning(f"Model {name} is disabled in config")
            return None
        
        # Return cached instance if available
        if name in self._instances and not force_reload:
            return self._instances[name]
        
        # Create new instance
        try:
            model_class = self._models[name]
            model_id = model_config.get("model_id", "")
            
            # Determine device and dtype
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32
            
            instance = model_class(
                model_id=model_id,
                config={**self._config, "model_specific": model_config},
                device=device,
                dtype=dtype
            )
            
            self._instances[name] = instance
            logger.info(f"Created model instance: {name}")
            return instance
            
        except Exception as e:
            logger.error(f"Failed to create model {name}: {e}")
            return None
    
    def get_available_models(self) -> List[str]:
        """
        Get list of available (enabled) models.
        
        Returns:
            List of model names
        """
        available = []
        for name in self._models:
            model_config = self._config.get("models", {}).get(name, {})
            if model_config.get("enabled", True):
                available.append(name)
        return available
    
    def get_model_capabilities(self, name: str) -> Optional[ModelCapabilities]:
        """
        Get capabilities of a model without loading it.
        
        Args:
            name: Model identifier
            
        Returns:
            ModelCapabilities or None
        """
        model = self.get_model(name)
        if model:
            return model.capabilities
        return None
    
    def unload_all(self) -> None:
        """Unload all loaded models to free memory."""
        for name, instance in list(self._instances.items()):
            try:
                if instance.is_loaded:
                    logger.info(f"Unloading model: {name}")
                    instance.unload()
            except Exception as e:
                logger.error(f"Error unloading {name}: {e}")
        
        # Clear cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def unload_model(self, name: str) -> None:
        """
        Unload a specific model.
        
        Args:
            name: Model identifier
        """
        if name in self._instances:
            instance = self._instances[name]
            if instance.is_loaded:
                instance.unload()
            del self._instances[name]
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    def get_memory_usage(self) -> Dict[str, float]:
        """
        Get current GPU memory usage.
        
        Returns:
            Dictionary with memory stats in GB
        """
        if not torch.cuda.is_available():
            return {"available": False}
        
        return {
            "allocated_gb": torch.cuda.memory_allocated() / 1e9,
            "reserved_gb": torch.cuda.memory_reserved() / 1e9,
            "max_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        }
    
    def __repr__(self) -> str:
        return f"ModelRegistry(registered={list(self._models.keys())}, loaded={list(self._instances.keys())})"


def get_model_registry() -> ModelRegistry:
    """Get the global model registry instance."""
    return ModelRegistry()


# Decorator for registering models
def register_model(name: str):
    """
    Decorator to register a model class.
    
    Usage:
        @register_model("my_model")
        class MyModel(BaseVideoModel):
            ...
    """
    def decorator(cls: Type[BaseVideoModel]) -> Type[BaseVideoModel]:
        ModelRegistry.register(name, cls)
        return cls
    return decorator
