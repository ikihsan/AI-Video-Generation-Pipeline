"""
Consistency Manager
Manages visual consistency across generated clips.
"""

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class StyleContext:
    """Stores style context for consistency."""
    color_palette: List[Tuple[int, int, int]] = field(default_factory=list)
    dominant_colors: List[Tuple[int, int, int]] = field(default_factory=list)
    lighting_histogram: Optional[np.ndarray] = None
    average_brightness: float = 0.5
    average_saturation: float = 0.5
    style_embedding: Optional[np.ndarray] = None
    reference_seeds: Dict[str, int] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "color_palette": self.color_palette,
            "dominant_colors": self.dominant_colors,
            "average_brightness": self.average_brightness,
            "average_saturation": self.average_saturation,
            "reference_seeds": self.reference_seeds,
        }


@dataclass
class ReferenceFrame:
    """A reference frame for visual consistency."""
    shot_id: str
    frame_index: int
    image: Image.Image
    features: Optional[np.ndarray] = None
    seed_used: Optional[int] = None


class ConsistencyManager:
    """
    Manages visual consistency across generated video clips.
    
    Supports:
    - Seed reuse for deterministic outputs
    - Reference frame extraction and injection
    - Color palette consistency
    - Style embedding matching
    - Character appearance consistency
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the consistency manager.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config
        self.consistency_config = config.get("consistency", {})
        
        self.style_context = StyleContext()
        self.reference_frames: Dict[str, ReferenceFrame] = {}
        self.character_references: Dict[str, Image.Image] = {}
        self.seed_map: Dict[str, int] = {}
        
        # Settings
        self.reuse_seeds = self.consistency_config.get("reuse_seeds", True)
        self.ref_frame_enabled = self.consistency_config.get("reference_frames", {}).get("enabled", True)
        self.extraction_method = self.consistency_config.get("reference_frames", {}).get("extraction_method", "last_frame")
        self.blend_strength = self.consistency_config.get("reference_frames", {}).get("blend_strength", 0.7)
    
    def register_seed(self, shot_id: str, seed: int) -> None:
        """
        Register a seed used for a shot.
        
        Args:
            shot_id: Shot identifier
            seed: Seed value used
        """
        self.seed_map[shot_id] = seed
        self.style_context.reference_seeds[shot_id] = seed
        logger.debug(f"Registered seed {seed} for shot {shot_id}")
    
    def get_seed_for_reference(self, reference_shot_id: str) -> Optional[int]:
        """
        Get the seed used for a reference shot.
        
        Args:
            reference_shot_id: ID of the reference shot
            
        Returns:
            Seed value or None if not found
        """
        return self.seed_map.get(reference_shot_id)
    
    def extract_reference_frame(
        self,
        shot_id: str,
        frames: np.ndarray,
        seed_used: Optional[int] = None
    ) -> ReferenceFrame:
        """
        Extract a reference frame from generated video.
        
        Args:
            shot_id: Shot identifier
            frames: Generated frames (N, H, W, 3)
            seed_used: Seed used for generation
            
        Returns:
            ReferenceFrame object
        """
        if frames is None or len(frames) == 0:
            raise ValueError("No frames provided")
        
        # Select frame based on extraction method
        if self.extraction_method == "first_frame":
            frame_idx = 0
        elif self.extraction_method == "last_frame":
            frame_idx = len(frames) - 1
        elif self.extraction_method == "keyframe":
            frame_idx = self._find_keyframe(frames)
        else:
            frame_idx = len(frames) - 1
        
        frame = frames[frame_idx]
        
        # Ensure correct format
        if frame.dtype != np.uint8:
            if frame.max() <= 1.0:
                frame = (frame * 255).astype(np.uint8)
            else:
                frame = frame.astype(np.uint8)
        
        image = Image.fromarray(frame)
        
        ref_frame = ReferenceFrame(
            shot_id=shot_id,
            frame_index=frame_idx,
            image=image,
            seed_used=seed_used,
        )
        
        # Store reference
        self.reference_frames[shot_id] = ref_frame
        
        # Update style context from this frame
        self._update_style_context(image)
        
        logger.debug(f"Extracted reference frame {frame_idx} from shot {shot_id}")
        return ref_frame
    
    def get_reference_frame(self, shot_id: str) -> Optional[ReferenceFrame]:
        """
        Get a stored reference frame.
        
        Args:
            shot_id: Shot identifier
            
        Returns:
            ReferenceFrame or None
        """
        return self.reference_frames.get(shot_id)
    
    def get_reference_image(self, shot_id: str) -> Optional[Image.Image]:
        """
        Get reference image for a shot.
        
        Args:
            shot_id: Shot identifier
            
        Returns:
            PIL Image or None
        """
        ref = self.reference_frames.get(shot_id)
        if ref:
            return ref.image
        return None
    
    def register_character_reference(
        self,
        character_id: str,
        image: Image.Image
    ) -> None:
        """
        Register a character reference image.
        
        Args:
            character_id: Character identifier
            image: Reference image
        """
        self.character_references[character_id] = image
        logger.info(f"Registered character reference for {character_id}")
    
    def get_character_reference(self, character_id: str) -> Optional[Image.Image]:
        """Get character reference image."""
        return self.character_references.get(character_id)
    
    def _find_keyframe(self, frames: np.ndarray) -> int:
        """
        Find the most representative keyframe.
        
        Uses a simple approach: find frame closest to average.
        """
        # Calculate average frame
        avg_frame = frames.mean(axis=0)
        
        # Find frame closest to average
        min_diff = float('inf')
        keyframe_idx = len(frames) // 2
        
        for i, frame in enumerate(frames):
            diff = np.abs(frame.astype(float) - avg_frame).mean()
            if diff < min_diff:
                min_diff = diff
                keyframe_idx = i
        
        return keyframe_idx
    
    def _update_style_context(self, image: Image.Image) -> None:
        """Update style context from an image."""
        # Convert to numpy
        img_array = np.array(image)
        
        # Extract dominant colors using simple binning
        dominant_colors = self._extract_dominant_colors(img_array)
        self.style_context.dominant_colors = dominant_colors
        
        # Calculate brightness and saturation
        if len(img_array.shape) == 3:
            # Convert to HSV-like values
            r, g, b = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
            
            # Brightness (average of max channel)
            brightness = np.max(img_array, axis=2).mean() / 255.0
            self.style_context.average_brightness = float(brightness)
            
            # Saturation estimate
            max_val = np.max(img_array, axis=2).astype(float)
            min_val = np.min(img_array, axis=2).astype(float)
            saturation = np.where(max_val > 0, (max_val - min_val) / max_val, 0).mean()
            self.style_context.average_saturation = float(saturation)
    
    def _extract_dominant_colors(
        self,
        img_array: np.ndarray,
        n_colors: int = 5
    ) -> List[Tuple[int, int, int]]:
        """Extract dominant colors using simple binning."""
        # Reshape to list of pixels
        pixels = img_array.reshape(-1, 3)
        
        # Simple binning approach (faster than k-means)
        # Reduce color space to 32 levels per channel
        binned = (pixels // 32) * 32 + 16
        
        # Count occurrences
        from collections import Counter
        pixel_tuples = [tuple(p) for p in binned]
        color_counts = Counter(pixel_tuples)
        
        # Get most common
        dominant = color_counts.most_common(n_colors)
        return [color for color, count in dominant]
    
    def get_consistency_params(
        self,
        shot_id: str,
        reference_shot_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Get consistency parameters for a shot.
        
        Args:
            shot_id: Current shot ID
            reference_shot_id: Optional reference shot ID
            
        Returns:
            Dictionary of consistency parameters
        """
        params = {}
        
        # Seed reuse
        if reference_shot_id and self.reuse_seeds:
            ref_seed = self.get_seed_for_reference(reference_shot_id)
            if ref_seed:
                params["seed"] = ref_seed
        
        # Reference frame
        if reference_shot_id and self.ref_frame_enabled:
            ref_image = self.get_reference_image(reference_shot_id)
            if ref_image:
                params["reference_image"] = ref_image
                params["reference_strength"] = self.blend_strength
        
        # Style context
        if self.style_context.dominant_colors:
            params["style_context"] = self.style_context.to_dict()
        
        return params
    
    def save_state(self, path: Path) -> None:
        """Save consistency state to disk."""
        import json
        
        state = {
            "seed_map": self.seed_map,
            "style_context": self.style_context.to_dict(),
        }
        
        # Save reference frames as images
        refs_dir = path.parent / "reference_frames"
        refs_dir.mkdir(exist_ok=True)
        
        ref_paths = {}
        for shot_id, ref in self.reference_frames.items():
            ref_path = refs_dir / f"{shot_id}.png"
            ref.image.save(ref_path)
            ref_paths[shot_id] = str(ref_path)
        
        state["reference_frame_paths"] = ref_paths
        
        path.write_text(json.dumps(state, indent=2))
        logger.info(f"Saved consistency state to {path}")
    
    def load_state(self, path: Path) -> None:
        """Load consistency state from disk."""
        import json
        
        if not path.exists():
            logger.warning(f"No consistency state found at {path}")
            return
        
        state = json.loads(path.read_text())
        
        self.seed_map = state.get("seed_map", {})
        
        style_data = state.get("style_context", {})
        self.style_context = StyleContext(
            color_palette=style_data.get("color_palette", []),
            dominant_colors=[tuple(c) for c in style_data.get("dominant_colors", [])],
            average_brightness=style_data.get("average_brightness", 0.5),
            average_saturation=style_data.get("average_saturation", 0.5),
            reference_seeds=style_data.get("reference_seeds", {}),
        )
        
        # Load reference frames
        ref_paths = state.get("reference_frame_paths", {})
        for shot_id, ref_path in ref_paths.items():
            if Path(ref_path).exists():
                image = Image.open(ref_path)
                self.reference_frames[shot_id] = ReferenceFrame(
                    shot_id=shot_id,
                    frame_index=0,
                    image=image,
                    seed_used=self.seed_map.get(shot_id),
                )
        
        logger.info(f"Loaded consistency state from {path}")
