"""
Frame Interpolation
Increases frame rate through interpolation.
"""

import logging
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from generators.clip_manager import VideoClip

logger = logging.getLogger(__name__)


class FrameInterpolator:
    """
    Interpolates frames to increase video frame rate.
    
    Supports:
    - RIFE (Real-Time Intermediate Flow Estimation)
    - FFmpeg minterpolate
    - Simple frame duplication
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the frame interpolator.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config
        self.interp_config = config.get("post_processing", {}).get("interpolation", {})
        
        self.enabled = self.interp_config.get("enabled", True)
        self.method = self.interp_config.get("method", "rife")
        self.target_fps = self.interp_config.get("target_fps", 24)
        
        # Check for RIFE
        self.rife_available = self._check_rife()
    
    def _check_rife(self) -> bool:
        """Check if RIFE is available."""
        try:
            result = subprocess.run(
                ["rife-ncnn-vulkan", "-h"],
                capture_output=True,
            )
            return True
        except FileNotFoundError:
            return False
    
    def interpolate_clips(
        self,
        clips: List[VideoClip],
        output_dir: Path,
    ) -> List[VideoClip]:
        """
        Interpolate all clips to target FPS.
        
        Args:
            clips: List of clips to interpolate
            output_dir: Directory for interpolated clips
            
        Returns:
            List of interpolated VideoClip objects
        """
        if not self.enabled or not clips:
            return clips
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Interpolating {len(clips)} clips to {self.target_fps} FPS")
        
        interpolated = []
        for clip in clips:
            # Skip if already at or above target FPS
            if clip.fps >= self.target_fps:
                interpolated.append(clip)
                continue
            
            output_path = output_dir / f"{clip.clip_id}_interpolated.mp4"
            
            try:
                if self.method == "rife" and self.rife_available:
                    interp_clip = self._interpolate_rife(clip, output_path)
                else:
                    interp_clip = self._interpolate_ffmpeg(clip, output_path)
                
                interpolated.append(interp_clip)
                
            except Exception as e:
                logger.warning(f"Interpolation failed for {clip.clip_id}: {e}")
                interpolated.append(clip)
        
        return interpolated
    
    def _interpolate_rife(
        self,
        clip: VideoClip,
        output_path: Path,
    ) -> VideoClip:
        """Interpolate using RIFE."""
        # Calculate multiplier
        multiplier = self.target_fps / clip.fps
        
        # RIFE works with power of 2 multipliers
        rife_multiplier = 2
        while rife_multiplier < multiplier:
            rife_multiplier *= 2
        
        # Extract frames
        temp_dir = output_path.parent / f".interp_temp_{clip.clip_id}"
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
            
            # Run RIFE
            cmd = [
                "rife-ncnn-vulkan",
                "-i", str(input_frames_dir),
                "-o", str(output_frames_dir),
                "-m", "rife-v4.6",
                "-n", str(rife_multiplier),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                raise RuntimeError(f"RIFE failed: {result.stderr}")
            
            # Reassemble at target FPS
            cmd = [
                "ffmpeg",
                "-y",
                "-framerate", str(clip.fps * rife_multiplier),
                "-i", str(output_frames_dir / "frame_%06d.png"),
                "-r", str(self.target_fps),
                "-c:v", self.config.get("video", {}).get("codec", "libx264"),
                "-crf", str(self.config.get("video", {}).get("crf", 18)),
                "-pix_fmt", "yuv420p",
                str(output_path)
            ]
            subprocess.run(cmd, capture_output=True, check=True)
            
            return VideoClip(
                clip_id=f"{clip.clip_id}_interpolated",
                path=output_path,
                duration_seconds=clip.duration_seconds,
                fps=self.target_fps,
                resolution=clip.resolution,
                frame_count=int(clip.duration_seconds * self.target_fps),
                metadata=clip.metadata,
            )
            
        finally:
            # Cleanup
            import shutil
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
    
    def _interpolate_ffmpeg(
        self,
        clip: VideoClip,
        output_path: Path,
    ) -> VideoClip:
        """Interpolate using FFmpeg's minterpolate filter."""
        # minterpolate provides motion-compensated interpolation
        filter_str = (
            f"minterpolate='mi_mode=mci:mc_mode=aobmc:vsbmc=1:fps={self.target_fps}'"
        )
        
        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(clip.path),
            "-filter:v", filter_str,
            "-c:v", self.config.get("video", {}).get("codec", "libx264"),
            "-crf", str(self.config.get("video", {}).get("crf", 18)),
            "-preset", "slow",
            "-c:a", "copy",
            str(output_path)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            # Fall back to simple fps conversion
            logger.warning("minterpolate failed, falling back to simple fps conversion")
            return self._simple_fps_convert(clip, output_path)
        
        return VideoClip(
            clip_id=f"{clip.clip_id}_interpolated",
            path=output_path,
            duration_seconds=clip.duration_seconds,
            fps=self.target_fps,
            resolution=clip.resolution,
            frame_count=int(clip.duration_seconds * self.target_fps),
            metadata=clip.metadata,
        )
    
    def _simple_fps_convert(
        self,
        clip: VideoClip,
        output_path: Path,
    ) -> VideoClip:
        """Simple FPS conversion without motion compensation."""
        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(clip.path),
            "-filter:v", f"fps={self.target_fps}",
            "-c:v", self.config.get("video", {}).get("codec", "libx264"),
            "-crf", str(self.config.get("video", {}).get("crf", 18)),
            "-c:a", "copy",
            str(output_path)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            raise RuntimeError(f"FPS conversion failed: {result.stderr}")
        
        return VideoClip(
            clip_id=f"{clip.clip_id}_interpolated",
            path=output_path,
            duration_seconds=clip.duration_seconds,
            fps=self.target_fps,
            resolution=clip.resolution,
            frame_count=int(clip.duration_seconds * self.target_fps),
            metadata=clip.metadata,
        )
    
    def interpolate_single(
        self,
        clip: VideoClip,
        output_path: Path,
        target_fps: Optional[int] = None,
    ) -> VideoClip:
        """
        Interpolate a single clip.
        
        Args:
            clip: Clip to interpolate
            output_path: Output path
            target_fps: Optional target FPS
            
        Returns:
            Interpolated VideoClip
        """
        target = target_fps or self.target_fps
        
        if clip.fps >= target:
            return clip
        
        if self.method == "rife" and self.rife_available:
            return self._interpolate_rife(clip, output_path)
        else:
            return self._interpolate_ffmpeg(clip, output_path)
