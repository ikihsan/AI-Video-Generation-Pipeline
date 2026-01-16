"""
Color Correction
Ensures color consistency across clips.
"""

import logging
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from generators.clip_manager import VideoClip

logger = logging.getLogger(__name__)


class ColorCorrector:
    """
    Applies color correction to ensure consistency across clips.
    
    Supports:
    - Histogram matching
    - LUT application
    - Color grading
    - Brightness/contrast normalization
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize color corrector.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config
        self.cc_config = config.get("post_processing", {}).get("color_correction", {})
        
        self.enabled = self.cc_config.get("enabled", True)
        self.method = self.cc_config.get("method", "histogram_matching")
        self.reference_clip = self.cc_config.get("reference", "first_clip")
    
    def correct_clips(
        self,
        clips: List[VideoClip],
        output_dir: Path,
        reference_clip: Optional[VideoClip] = None,
    ) -> List[VideoClip]:
        """
        Apply color correction to all clips.
        
        Args:
            clips: List of clips to correct
            output_dir: Directory for corrected clips
            reference_clip: Optional reference clip for matching
            
        Returns:
            List of corrected VideoClip objects
        """
        if not self.enabled or not clips:
            return clips
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Determine reference
        if reference_clip is None:
            if self.reference_clip == "first_clip":
                reference_clip = clips[0]
            else:
                # Use clip with best exposure
                reference_clip = self._find_best_reference(clips)
        
        logger.info(f"Color correcting {len(clips)} clips using {self.method}")
        
        # Extract reference statistics
        ref_stats = self._extract_color_stats(reference_clip)
        
        corrected = []
        for i, clip in enumerate(clips):
            if clip.clip_id == reference_clip.clip_id:
                corrected.append(clip)
                continue
            
            output_path = output_dir / f"{clip.clip_id}_corrected.mp4"
            
            try:
                if self.method == "histogram_matching":
                    corrected_clip = self._histogram_match(clip, ref_stats, output_path)
                elif self.method == "lut":
                    corrected_clip = self._apply_lut(clip, output_path)
                else:
                    # Simple color balance
                    corrected_clip = self._color_balance(clip, ref_stats, output_path)
                
                corrected.append(corrected_clip)
                
            except Exception as e:
                logger.warning(f"Color correction failed for {clip.clip_id}: {e}")
                corrected.append(clip)
        
        return corrected
    
    def _extract_color_stats(self, clip: VideoClip) -> Dict[str, Any]:
        """Extract color statistics from a clip."""
        # Extract a frame from the clip
        cmd = [
            "ffmpeg",
            "-i", str(clip.path),
            "-vf", "select=eq(n\\,0)",
            "-vframes", "1",
            "-f", "image2pipe",
            "-vcodec", "png",
            "-"
        ]
        
        result = subprocess.run(cmd, capture_output=True)
        
        if result.returncode != 0:
            logger.warning("Could not extract frame for color stats")
            return {"brightness": 128, "contrast": 50}
        
        from io import BytesIO
        img = Image.open(BytesIO(result.stdout))
        img_array = np.array(img)
        
        # Calculate statistics
        stats = {
            "mean_r": float(img_array[:, :, 0].mean()),
            "mean_g": float(img_array[:, :, 1].mean()),
            "mean_b": float(img_array[:, :, 2].mean()),
            "std_r": float(img_array[:, :, 0].std()),
            "std_g": float(img_array[:, :, 1].std()),
            "std_b": float(img_array[:, :, 2].std()),
            "brightness": float(img_array.mean()),
            "histogram_r": np.histogram(img_array[:, :, 0], bins=256, range=(0, 256))[0],
            "histogram_g": np.histogram(img_array[:, :, 1], bins=256, range=(0, 256))[0],
            "histogram_b": np.histogram(img_array[:, :, 2], bins=256, range=(0, 256))[0],
        }
        
        return stats
    
    def _histogram_match(
        self,
        clip: VideoClip,
        ref_stats: Dict[str, Any],
        output_path: Path,
    ) -> VideoClip:
        """Apply histogram matching to a clip."""
        # Use ffmpeg's colorbalance and eq filters
        brightness_diff = ref_stats["brightness"] - 128
        brightness_adj = brightness_diff / 255 * 0.5  # Scale to ffmpeg range
        
        # Calculate color adjustments
        r_adj = (ref_stats["mean_r"] - 128) / 128 * 0.3
        g_adj = (ref_stats["mean_g"] - 128) / 128 * 0.3
        b_adj = (ref_stats["mean_b"] - 128) / 128 * 0.3
        
        filter_str = (
            f"eq=brightness={brightness_adj:.3f},"
            f"colorbalance=rs={r_adj:.3f}:gs={g_adj:.3f}:bs={b_adj:.3f}"
        )
        
        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(clip.path),
            "-vf", filter_str,
            "-c:v", self.config.get("video", {}).get("codec", "libx264"),
            "-crf", str(self.config.get("video", {}).get("crf", 18)),
            "-c:a", "copy",
            str(output_path)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            raise RuntimeError(f"Histogram matching failed: {result.stderr}")
        
        return VideoClip.from_file(output_path, f"{clip.clip_id}_corrected")
    
    def _color_balance(
        self,
        clip: VideoClip,
        ref_stats: Dict[str, Any],
        output_path: Path,
    ) -> VideoClip:
        """Apply simple color balance."""
        # Calculate adjustments
        r_adj = (ref_stats["mean_r"] - 128) / 256
        g_adj = (ref_stats["mean_g"] - 128) / 256
        b_adj = (ref_stats["mean_b"] - 128) / 256
        
        filter_str = f"colorbalance=rs={r_adj:.2f}:gs={g_adj:.2f}:bs={b_adj:.2f}"
        
        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(clip.path),
            "-vf", filter_str,
            "-c:v", self.config.get("video", {}).get("codec", "libx264"),
            "-crf", str(self.config.get("video", {}).get("crf", 18)),
            "-c:a", "copy",
            str(output_path)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            raise RuntimeError(f"Color balance failed: {result.stderr}")
        
        return VideoClip.from_file(output_path, f"{clip.clip_id}_corrected")
    
    def _apply_lut(
        self,
        clip: VideoClip,
        output_path: Path,
        lut_path: Optional[Path] = None,
    ) -> VideoClip:
        """Apply a LUT (Look-Up Table) to a clip."""
        if lut_path is None:
            # Use default neutral LUT or skip
            logger.warning("No LUT specified, skipping LUT application")
            return clip
        
        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(clip.path),
            "-vf", f"lut3d={lut_path}",
            "-c:v", self.config.get("video", {}).get("codec", "libx264"),
            "-crf", str(self.config.get("video", {}).get("crf", 18)),
            "-c:a", "copy",
            str(output_path)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            raise RuntimeError(f"LUT application failed: {result.stderr}")
        
        return VideoClip.from_file(output_path, f"{clip.clip_id}_corrected")
    
    def _find_best_reference(self, clips: List[VideoClip]) -> VideoClip:
        """Find the clip with the best exposure for reference."""
        best_clip = clips[0]
        best_score = float('inf')
        
        for clip in clips:
            stats = self._extract_color_stats(clip)
            
            # Score based on how close to middle brightness
            brightness_score = abs(stats["brightness"] - 128)
            
            if brightness_score < best_score:
                best_score = brightness_score
                best_clip = clip
        
        return best_clip
    
    def create_color_report(
        self,
        clips: List[VideoClip],
        output_path: Path,
    ) -> None:
        """Create a color analysis report."""
        report = {
            "clips": [],
            "summary": {}
        }
        
        all_brightness = []
        
        for clip in clips:
            stats = self._extract_color_stats(clip)
            
            report["clips"].append({
                "clip_id": clip.clip_id,
                "mean_brightness": stats["brightness"],
                "mean_r": stats["mean_r"],
                "mean_g": stats["mean_g"],
                "mean_b": stats["mean_b"],
            })
            
            all_brightness.append(stats["brightness"])
        
        report["summary"] = {
            "mean_brightness": float(np.mean(all_brightness)),
            "brightness_std": float(np.std(all_brightness)),
            "brightness_range": (float(min(all_brightness)), float(max(all_brightness))),
        }
        
        import json
        output_path.write_text(json.dumps(report, indent=2))
        logger.info(f"Color report saved to {output_path}")
