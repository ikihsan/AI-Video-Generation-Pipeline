"""
Clip Manager
Manages video clips: saving, loading, and metadata.
"""

import json
import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class VideoClip:
    """Represents a video clip."""
    clip_id: str
    path: Path
    duration_seconds: float
    fps: int
    resolution: Tuple[int, int]  # (width, height)
    frame_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def from_file(cls, path: Path, clip_id: Optional[str] = None) -> "VideoClip":
        """Create VideoClip from existing file."""
        if not path.exists():
            raise FileNotFoundError(f"Clip not found: {path}")
        
        # Get video info using ffprobe
        info = cls._get_video_info(path)
        
        return cls(
            clip_id=clip_id or path.stem,
            path=path,
            duration_seconds=info["duration"],
            fps=info["fps"],
            resolution=(info["width"], info["height"]),
            frame_count=info["frame_count"],
        )
    
    @staticmethod
    def _get_video_info(path: Path) -> Dict[str, Any]:
        """Get video information using ffprobe."""
        try:
            cmd = [
                "ffprobe",
                "-v", "quiet",
                "-print_format", "json",
                "-show_format",
                "-show_streams",
                str(path)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            data = json.loads(result.stdout)
            
            # Find video stream
            video_stream = None
            for stream in data.get("streams", []):
                if stream.get("codec_type") == "video":
                    video_stream = stream
                    break
            
            if not video_stream:
                raise ValueError("No video stream found")
            
            # Parse frame rate
            fps_str = video_stream.get("r_frame_rate", "24/1")
            if "/" in fps_str:
                num, den = fps_str.split("/")
                fps = int(float(num) / float(den))
            else:
                fps = int(float(fps_str))
            
            duration = float(data.get("format", {}).get("duration", 0))
            frame_count = int(video_stream.get("nb_frames", duration * fps))
            
            return {
                "width": int(video_stream.get("width", 0)),
                "height": int(video_stream.get("height", 0)),
                "fps": fps,
                "duration": duration,
                "frame_count": frame_count,
            }
            
        except subprocess.CalledProcessError as e:
            logger.error(f"ffprobe error: {e}")
            # Return defaults
            return {
                "width": 512,
                "height": 512,
                "fps": 24,
                "duration": 0,
                "frame_count": 0,
            }
        except Exception as e:
            logger.error(f"Error getting video info: {e}")
            return {
                "width": 512,
                "height": 512,
                "fps": 24,
                "duration": 0,
                "frame_count": 0,
            }
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "path": str(self.path),
            "duration_seconds": self.duration_seconds,
            "fps": self.fps,
            "resolution": self.resolution,
            "frame_count": self.frame_count,
            "metadata": self.metadata,
        }


class ClipManager:
    """
    Manages video clips throughout the pipeline.
    
    Handles:
    - Saving frames as video files
    - Loading and validating clips
    - Converting between formats
    - Extracting frames from videos
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize clip manager.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config
        self.video_config = config.get("video", {})
        
        # Default settings
        self.default_fps = self.video_config.get("target_fps", 24)
        self.default_codec = self.video_config.get("codec", "libx264")
        self.default_crf = self.video_config.get("crf", 18)
        self.default_preset = self.video_config.get("preset", "slow")
        
        # Clip storage
        self.clips: Dict[str, VideoClip] = {}
    
    def save_frames_as_video(
        self,
        frames: np.ndarray,
        output_path: Path,
        fps: Optional[int] = None,
        codec: Optional[str] = None,
        crf: Optional[int] = None,
    ) -> VideoClip:
        """
        Save numpy frames as a video file.
        
        Args:
            frames: Numpy array of shape (N, H, W, 3)
            output_path: Output video path
            fps: Frames per second
            codec: Video codec
            crf: Constant rate factor (quality)
            
        Returns:
            VideoClip object
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        fps = fps or self.default_fps
        codec = codec or self.default_codec
        crf = crf or self.default_crf
        
        # Ensure frames are uint8
        if frames.dtype != np.uint8:
            if frames.max() <= 1.0:
                frames = (frames * 255).astype(np.uint8)
            else:
                frames = frames.astype(np.uint8)
        
        num_frames, height, width = frames.shape[:3]
        
        # Save frames to temporary directory
        temp_dir = output_path.parent / f".temp_{output_path.stem}"
        temp_dir.mkdir(exist_ok=True)
        
        try:
            # Save frames as images
            for i, frame in enumerate(frames):
                frame_path = temp_dir / f"frame_{i:06d}.png"
                Image.fromarray(frame).save(frame_path)
            
            # Use ffmpeg to create video
            cmd = [
                "ffmpeg",
                "-y",  # Overwrite output
                "-framerate", str(fps),
                "-i", str(temp_dir / "frame_%06d.png"),
                "-c:v", codec,
                "-crf", str(crf),
                "-preset", self.default_preset,
                "-pix_fmt", "yuv420p",
                str(output_path)
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
            )
            
            if result.returncode != 0:
                logger.error(f"FFmpeg error: {result.stderr}")
                raise RuntimeError(f"Failed to create video: {result.stderr}")
            
            # Create clip object
            clip = VideoClip(
                clip_id=output_path.stem,
                path=output_path,
                duration_seconds=num_frames / fps,
                fps=fps,
                resolution=(width, height),
                frame_count=num_frames,
            )
            
            self.clips[clip.clip_id] = clip
            return clip
            
        finally:
            # Clean up temp directory
            import shutil
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
    
    def load_clip(self, path: Path, clip_id: Optional[str] = None) -> VideoClip:
        """
        Load an existing video clip.
        
        Args:
            path: Path to video file
            clip_id: Optional clip identifier
            
        Returns:
            VideoClip object
        """
        clip = VideoClip.from_file(path, clip_id)
        self.clips[clip.clip_id] = clip
        return clip
    
    def extract_frames(
        self,
        clip: VideoClip,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
    ) -> np.ndarray:
        """
        Extract frames from a video clip.
        
        Args:
            clip: VideoClip to extract from
            start_frame: Starting frame index
            end_frame: Ending frame index (exclusive)
            
        Returns:
            Numpy array of frames (N, H, W, 3)
        """
        end_frame = end_frame or clip.frame_count
        
        # Use ffmpeg to extract frames
        cmd = [
            "ffmpeg",
            "-i", str(clip.path),
            "-vf", f"select='between(n,{start_frame},{end_frame-1})'",
            "-vsync", "vfr",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-"
        ]
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
            )
            
            if result.returncode != 0:
                raise RuntimeError(f"Failed to extract frames: {result.stderr.decode()}")
            
            # Parse raw video data
            width, height = clip.resolution
            frame_size = width * height * 3
            num_frames = len(result.stdout) // frame_size
            
            frames = np.frombuffer(result.stdout, dtype=np.uint8)
            frames = frames.reshape((num_frames, height, width, 3))
            
            return frames
            
        except Exception as e:
            logger.error(f"Error extracting frames: {e}")
            raise
    
    def extract_single_frame(
        self,
        clip: VideoClip,
        frame_index: int,
    ) -> Image.Image:
        """
        Extract a single frame from a video clip.
        
        Args:
            clip: VideoClip to extract from
            frame_index: Frame index to extract
            
        Returns:
            PIL Image
        """
        timestamp = frame_index / clip.fps
        
        cmd = [
            "ffmpeg",
            "-ss", str(timestamp),
            "-i", str(clip.path),
            "-vframes", "1",
            "-f", "image2pipe",
            "-vcodec", "png",
            "-"
        ]
        
        result = subprocess.run(cmd, capture_output=True)
        
        if result.returncode != 0:
            raise RuntimeError(f"Failed to extract frame: {result.stderr.decode()}")
        
        from io import BytesIO
        return Image.open(BytesIO(result.stdout))
    
    def get_last_frame(self, clip: VideoClip) -> Image.Image:
        """Get the last frame of a clip."""
        return self.extract_single_frame(clip, clip.frame_count - 1)
    
    def get_first_frame(self, clip: VideoClip) -> Image.Image:
        """Get the first frame of a clip."""
        return self.extract_single_frame(clip, 0)
    
    def resize_clip(
        self,
        clip: VideoClip,
        width: int,
        height: int,
        output_path: Optional[Path] = None,
    ) -> VideoClip:
        """
        Resize a video clip.
        
        Args:
            clip: Source clip
            width: Target width
            height: Target height
            output_path: Optional output path
            
        Returns:
            New VideoClip
        """
        if output_path is None:
            output_path = clip.path.parent / f"{clip.clip_id}_resized.mp4"
        
        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(clip.path),
            "-vf", f"scale={width}:{height}",
            "-c:v", self.default_codec,
            "-crf", str(self.default_crf),
            str(output_path)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            raise RuntimeError(f"Failed to resize clip: {result.stderr}")
        
        return self.load_clip(output_path, f"{clip.clip_id}_resized")
    
    def change_fps(
        self,
        clip: VideoClip,
        target_fps: int,
        output_path: Optional[Path] = None,
    ) -> VideoClip:
        """
        Change the frame rate of a clip.
        
        Args:
            clip: Source clip
            target_fps: Target FPS
            output_path: Optional output path
            
        Returns:
            New VideoClip
        """
        if output_path is None:
            output_path = clip.path.parent / f"{clip.clip_id}_{target_fps}fps.mp4"
        
        # Use minterpolate for smooth FPS conversion
        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(clip.path),
            "-filter:v", f"minterpolate='mi_mode=mci:mc_mode=aobmc:vsbmc=1:fps={target_fps}'",
            "-c:v", self.default_codec,
            "-crf", str(self.default_crf),
            str(output_path)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            # Fall back to simple fps filter
            cmd = [
                "ffmpeg",
                "-y",
                "-i", str(clip.path),
                "-filter:v", f"fps={target_fps}",
                "-c:v", self.default_codec,
                "-crf", str(self.default_crf),
                str(output_path)
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                raise RuntimeError(f"Failed to change FPS: {result.stderr}")
        
        return self.load_clip(output_path, f"{clip.clip_id}_{target_fps}fps")
    
    def get_all_clips(self) -> List[VideoClip]:
        """Get all loaded clips."""
        return list(self.clips.values())
    
    def get_clip(self, clip_id: str) -> Optional[VideoClip]:
        """Get a clip by ID."""
        return self.clips.get(clip_id)
    
    def save_manifest(self, path: Path) -> None:
        """Save clip manifest to JSON."""
        manifest = {
            "clips": {clip_id: clip.to_dict() for clip_id, clip in self.clips.items()}
        }
        path.write_text(json.dumps(manifest, indent=2))
    
    def load_manifest(self, path: Path) -> None:
        """Load clips from manifest."""
        if not path.exists():
            return
        
        manifest = json.loads(path.read_text())
        
        for clip_id, clip_data in manifest.get("clips", {}).items():
            clip_path = Path(clip_data["path"])
            if clip_path.exists():
                self.clips[clip_id] = VideoClip(
                    clip_id=clip_id,
                    path=clip_path,
                    duration_seconds=clip_data["duration_seconds"],
                    fps=clip_data["fps"],
                    resolution=tuple(clip_data["resolution"]),
                    frame_count=clip_data["frame_count"],
                    metadata=clip_data.get("metadata", {}),
                )
