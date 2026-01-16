"""
Video Upscaler
Upscales video clips using various methods.
"""

import logging
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from generators.clip_manager import VideoClip

logger = logging.getLogger(__name__)


class VideoUpscaler:
    """
    Upscales video clips using various methods.
    
    Supports:
    - Real-ESRGAN
    - FFmpeg native scaling
    - Topaz Video AI (if available)
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the upscaler.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config
        self.upscale_config = config.get("post_processing", {}).get("upscale", {})
        
        self.enabled = self.upscale_config.get("enabled", False)
        self.method = self.upscale_config.get("method", "realesrgan")
        self.scale_factor = self.upscale_config.get("scale_factor", 2)
        
        # Check for Real-ESRGAN
        self.realesrgan_available = self._check_realesrgan()
    
    def _check_realesrgan(self) -> bool:
        """Check if Real-ESRGAN is available."""
        try:
            result = subprocess.run(
                ["realesrgan-ncnn-vulkan", "-h"],
                capture_output=True,
            )
            return True
        except FileNotFoundError:
            return False
    
    def upscale_clips(
        self,
        clips: List[VideoClip],
        output_dir: Path,
    ) -> List[VideoClip]:
        """
        Upscale all clips.
        
        Args:
            clips: List of clips to upscale
            output_dir: Directory for upscaled clips
            
        Returns:
            List of upscaled VideoClip objects
        """
        if not self.enabled or not clips:
            return clips
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Upscaling {len(clips)} clips using {self.method}")
        
        upscaled = []
        for clip in clips:
            output_path = output_dir / f"{clip.clip_id}_upscaled.mp4"
            
            try:
                if self.method == "realesrgan" and self.realesrgan_available:
                    upscaled_clip = self._upscale_realesrgan(clip, output_path)
                else:
                    upscaled_clip = self._upscale_ffmpeg(clip, output_path)
                
                upscaled.append(upscaled_clip)
                
            except Exception as e:
                logger.warning(f"Upscaling failed for {clip.clip_id}: {e}")
                upscaled.append(clip)
        
        return upscaled
    
    def _upscale_realesrgan(
        self,
        clip: VideoClip,
        output_path: Path,
    ) -> VideoClip:
        """Upscale using Real-ESRGAN."""
        # Extract frames
        temp_dir = output_path.parent / f".upscale_temp_{clip.clip_id}"
        temp_dir.mkdir(exist_ok=True)
        input_frames_dir = temp_dir / "input"
        output_frames_dir = temp_dir / "output"
        input_frames_dir.mkdir(exist_ok=True)
        output_frames_dir.mkdir(exist_ok=True)
        
        try:
            # Extract frames
            cmd = [
                "ffmpeg",
                "-i", str(clip.path),
                "-qscale:v", "2",
                str(input_frames_dir / "frame_%06d.png")
            ]
            subprocess.run(cmd, capture_output=True, check=True)
            
            # Upscale with Real-ESRGAN
            cmd = [
                "realesrgan-ncnn-vulkan",
                "-i", str(input_frames_dir),
                "-o", str(output_frames_dir),
                "-n", "realesrgan-x4plus",
                "-s", str(self.scale_factor),
                "-f", "png"
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                raise RuntimeError(f"Real-ESRGAN failed: {result.stderr}")
            
            # Reassemble video
            new_width = clip.resolution[0] * self.scale_factor
            new_height = clip.resolution[1] * self.scale_factor
            
            cmd = [
                "ffmpeg",
                "-y",
                "-framerate", str(clip.fps),
                "-i", str(output_frames_dir / "frame_%06d.png"),
                "-c:v", self.config.get("video", {}).get("codec", "libx264"),
                "-crf", str(self.config.get("video", {}).get("crf", 18)),
                "-pix_fmt", "yuv420p",
                str(output_path)
            ]
            subprocess.run(cmd, capture_output=True, check=True)
            
            return VideoClip(
                clip_id=f"{clip.clip_id}_upscaled",
                path=output_path,
                duration_seconds=clip.duration_seconds,
                fps=clip.fps,
                resolution=(new_width, new_height),
                frame_count=clip.frame_count,
                metadata=clip.metadata,
            )
            
        finally:
            # Cleanup
            import shutil
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
    
    def _upscale_ffmpeg(
        self,
        clip: VideoClip,
        output_path: Path,
    ) -> VideoClip:
        """Upscale using FFmpeg's native scaling."""
        new_width = clip.resolution[0] * self.scale_factor
        new_height = clip.resolution[1] * self.scale_factor
        
        # Use lanczos for best quality
        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(clip.path),
            "-vf", f"scale={new_width}:{new_height}:flags=lanczos",
            "-c:v", self.config.get("video", {}).get("codec", "libx264"),
            "-crf", str(self.config.get("video", {}).get("crf", 18)),
            "-preset", "slow",
            "-c:a", "copy",
            str(output_path)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg upscaling failed: {result.stderr}")
        
        return VideoClip(
            clip_id=f"{clip.clip_id}_upscaled",
            path=output_path,
            duration_seconds=clip.duration_seconds,
            fps=clip.fps,
            resolution=(new_width, new_height),
            frame_count=clip.frame_count,
            metadata=clip.metadata,
        )
    
    def upscale_single(
        self,
        clip: VideoClip,
        output_path: Path,
        target_resolution: Optional[tuple] = None,
    ) -> VideoClip:
        """
        Upscale a single clip to a specific resolution.
        
        Args:
            clip: Clip to upscale
            output_path: Output path
            target_resolution: Optional (width, height) target
            
        Returns:
            Upscaled VideoClip
        """
        if target_resolution:
            new_width, new_height = target_resolution
        else:
            new_width = clip.resolution[0] * self.scale_factor
            new_height = clip.resolution[1] * self.scale_factor
        
        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(clip.path),
            "-vf", f"scale={new_width}:{new_height}:flags=lanczos",
            "-c:v", self.config.get("video", {}).get("codec", "libx264"),
            "-crf", str(self.config.get("video", {}).get("crf", 18)),
            "-c:a", "copy",
            str(output_path)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            raise RuntimeError(f"Upscaling failed: {result.stderr}")
        
        return VideoClip.from_file(output_path, f"{clip.clip_id}_upscaled")
