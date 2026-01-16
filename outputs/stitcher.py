"""
Video Stitcher
Concatenates video clips into a final output.
"""

import json
import logging
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from generators.clip_manager import VideoClip

logger = logging.getLogger(__name__)


class VideoStitcher:
    """
    Stitches multiple video clips into a single output video.
    
    Handles:
    - Concatenation with proper transitions
    - Resolution normalization
    - FPS normalization
    - Audio track handling
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the stitcher.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config
        self.video_config = config.get("video", {})
        
        self.target_resolution = (
            self.video_config.get("target_resolution", {}).get("width", 1920),
            self.video_config.get("target_resolution", {}).get("height", 1080),
        )
        self.target_fps = self.video_config.get("target_fps", 24)
        self.codec = self.video_config.get("codec", "libx264")
        self.crf = self.video_config.get("crf", 18)
        self.preset = self.video_config.get("preset", "slow")
    
    def stitch(
        self,
        clips: List[VideoClip],
        output_path: Path,
        transitions: Optional[List[Dict[str, Any]]] = None,
        normalize: bool = True,
    ) -> Path:
        """
        Stitch clips together into a single video.
        
        Args:
            clips: List of VideoClip objects in order
            output_path: Output video path
            transitions: Optional list of transitions between clips
            normalize: Whether to normalize resolution and FPS
            
        Returns:
            Path to output video
        """
        if not clips:
            raise ValueError("No clips provided for stitching")
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Stitching {len(clips)} clips into {output_path}")
        
        # Prepare clips (normalize if needed)
        if normalize:
            clips = self._normalize_clips(clips)
        
        # Create concat file
        concat_file = output_path.parent / f".concat_{output_path.stem}.txt"
        
        try:
            with open(concat_file, 'w') as f:
                for clip in clips:
                    # Escape single quotes in path
                    escaped_path = str(clip.path).replace("'", "'\\''")
                    f.write(f"file '{escaped_path}'\n")
            
            # Build ffmpeg command
            cmd = [
                "ffmpeg",
                "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", str(concat_file),
                "-c:v", self.codec,
                "-crf", str(self.crf),
                "-preset", self.preset,
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
            ]
            
            # Add audio settings if any clip has audio
            cmd.extend(["-c:a", "aac", "-b:a", "192k"])
            
            cmd.append(str(output_path))
            
            logger.debug(f"Running ffmpeg: {' '.join(cmd)}")
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
            )
            
            if result.returncode != 0:
                logger.error(f"FFmpeg error: {result.stderr}")
                raise RuntimeError(f"Failed to stitch videos: {result.stderr}")
            
            logger.info(f"Successfully stitched video to {output_path}")
            return output_path
            
        finally:
            # Clean up concat file
            if concat_file.exists():
                concat_file.unlink()
    
    def stitch_with_transitions(
        self,
        clips: List[VideoClip],
        output_path: Path,
        transition_type: str = "fade",
        transition_duration: float = 0.5,
    ) -> Path:
        """
        Stitch clips with transitions between them.
        
        Args:
            clips: List of VideoClip objects
            output_path: Output path
            transition_type: Type of transition (fade, dissolve, wipe)
            transition_duration: Duration of each transition in seconds
            
        Returns:
            Path to output video
        """
        if len(clips) < 2:
            return self.stitch(clips, output_path)
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Normalize clips first
        clips = self._normalize_clips(clips)
        
        # Build complex filter for transitions
        filter_parts = []
        
        # Input labels
        for i in range(len(clips)):
            filter_parts.append(f"[{i}:v]")
        
        # Build xfade chain
        # xfade filter: [0][1]xfade=transition=fade:duration=0.5:offset=X[v01]
        current_offset = 0
        current_label = "[v0]"
        
        filter_complex = []
        
        # First, scale all inputs
        for i, clip in enumerate(clips):
            filter_complex.append(
                f"[{i}:v]scale={self.target_resolution[0]}:{self.target_resolution[1]}:force_original_aspect_ratio=decrease,"
                f"pad={self.target_resolution[0]}:{self.target_resolution[1]}:(ow-iw)/2:(oh-ih)/2,fps={self.target_fps}[v{i}]"
            )
        
        # Then chain xfade filters
        for i in range(len(clips) - 1):
            offset = sum(c.duration_seconds for c in clips[:i+1]) - transition_duration * (i + 1)
            offset = max(0, offset)
            
            if i == 0:
                in1 = f"[v{i}]"
            else:
                in1 = f"[vt{i-1}]"
            
            in2 = f"[v{i+1}]"
            out_label = f"[vt{i}]" if i < len(clips) - 2 else "[vout]"
            
            # Map transition type to ffmpeg xfade transition
            xfade_type = self._get_xfade_type(transition_type)
            
            filter_complex.append(
                f"{in1}{in2}xfade=transition={xfade_type}:duration={transition_duration}:offset={offset}{out_label}"
            )
        
        filter_string = ";".join(filter_complex)
        
        # Build command
        cmd = ["ffmpeg", "-y"]
        
        for clip in clips:
            cmd.extend(["-i", str(clip.path)])
        
        cmd.extend([
            "-filter_complex", filter_string,
            "-map", "[vout]",
            "-c:v", self.codec,
            "-crf", str(self.crf),
            "-preset", self.preset,
            "-pix_fmt", "yuv420p",
            str(output_path)
        ])
        
        logger.debug(f"Running ffmpeg with transitions")
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            logger.warning(f"Transition stitching failed: {result.stderr}")
            # Fall back to simple concatenation
            return self.stitch(clips, output_path, normalize=False)
        
        return output_path
    
    def _normalize_clips(self, clips: List[VideoClip]) -> List[VideoClip]:
        """Normalize all clips to target resolution and FPS."""
        normalized = []
        temp_dir = clips[0].path.parent / ".normalized"
        temp_dir.mkdir(exist_ok=True)
        
        for i, clip in enumerate(clips):
            needs_normalize = (
                clip.resolution != self.target_resolution or
                clip.fps != self.target_fps
            )
            
            if needs_normalize:
                output_path = temp_dir / f"norm_{i:04d}.mp4"
                
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-i", str(clip.path),
                    "-vf", f"scale={self.target_resolution[0]}:{self.target_resolution[1]}:force_original_aspect_ratio=decrease,"
                           f"pad={self.target_resolution[0]}:{self.target_resolution[1]}:(ow-iw)/2:(oh-ih)/2,"
                           f"fps={self.target_fps}",
                    "-c:v", self.codec,
                    "-crf", str(self.crf),
                    "-preset", "fast",  # Use fast for intermediate files
                    "-pix_fmt", "yuv420p",
                    str(output_path)
                ]
                
                result = subprocess.run(cmd, capture_output=True, text=True)
                
                if result.returncode != 0:
                    logger.warning(f"Failed to normalize clip {clip.clip_id}: {result.stderr}")
                    normalized.append(clip)
                else:
                    # Create new clip object for normalized version
                    norm_clip = VideoClip(
                        clip_id=f"{clip.clip_id}_norm",
                        path=output_path,
                        duration_seconds=clip.duration_seconds,
                        fps=self.target_fps,
                        resolution=self.target_resolution,
                        frame_count=int(clip.duration_seconds * self.target_fps),
                        metadata=clip.metadata,
                    )
                    normalized.append(norm_clip)
            else:
                normalized.append(clip)
        
        return normalized
    
    def _get_xfade_type(self, transition_type: str) -> str:
        """Map transition type to ffmpeg xfade filter type."""
        mapping = {
            "fade": "fade",
            "dissolve": "dissolve",
            "wipe": "wipeleft",
            "wipe_left": "wipeleft",
            "wipe_right": "wiperight",
            "wipe_up": "wipeup",
            "wipe_down": "wipedown",
            "slide_left": "slideleft",
            "slide_right": "slideright",
            "circle": "circleopen",
            "radial": "radial",
            "pixelize": "pixelize",
        }
        return mapping.get(transition_type, "fade")
    
    def create_preview(
        self,
        clips: List[VideoClip],
        output_path: Path,
        max_duration: float = 30.0,
        clips_per_preview: int = 5,
    ) -> Path:
        """
        Create a quick preview video from clips.
        
        Takes short segments from each clip.
        
        Args:
            clips: All clips
            output_path: Preview output path
            max_duration: Maximum preview duration
            clips_per_preview: Number of clips to include
            
        Returns:
            Path to preview video
        """
        # Select evenly spaced clips
        step = max(1, len(clips) // clips_per_preview)
        selected = clips[::step][:clips_per_preview]
        
        # Calculate duration per clip
        duration_per_clip = max_duration / len(selected)
        
        # Extract segments
        segments = []
        temp_dir = output_path.parent / ".preview_temp"
        temp_dir.mkdir(exist_ok=True)
        
        try:
            for i, clip in enumerate(selected):
                segment_path = temp_dir / f"segment_{i:04d}.mp4"
                
                # Take segment from middle of clip
                start_time = max(0, (clip.duration_seconds - duration_per_clip) / 2)
                
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-ss", str(start_time),
                    "-i", str(clip.path),
                    "-t", str(min(duration_per_clip, clip.duration_seconds)),
                    "-c:v", self.codec,
                    "-crf", "23",  # Lower quality for preview
                    "-preset", "fast",
                    str(segment_path)
                ]
                
                result = subprocess.run(cmd, capture_output=True)
                
                if result.returncode == 0:
                    segments.append(VideoClip.from_file(segment_path, f"segment_{i}"))
            
            # Stitch segments
            if segments:
                return self.stitch(segments, output_path, normalize=True)
            
            raise RuntimeError("No segments created for preview")
            
        finally:
            # Clean up
            import shutil
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
