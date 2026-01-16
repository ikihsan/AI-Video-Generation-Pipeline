"""
Post-Processor
Orchestrates all post-processing steps.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from generators.clip_manager import VideoClip, ClipManager
from .stitcher import VideoStitcher
from .color_correction import ColorCorrector
from .upscaler import VideoUpscaler
from .frame_interpolation import FrameInterpolator

logger = logging.getLogger(__name__)


class PostProcessor:
    """
    Orchestrates all post-processing steps for the video pipeline.
    
    Pipeline:
    1. Frame interpolation (if needed)
    2. Upscaling (optional)
    3. Color correction
    4. Video stitching
    5. Final output
    """
    
    def __init__(self, config: Dict[str, Any], output_dir: Path):
        """
        Initialize the post-processor.
        
        Args:
            config: Pipeline configuration
            output_dir: Base output directory
        """
        self.config = config
        self.output_dir = output_dir
        
        # Initialize components
        self.clip_manager = ClipManager(config)
        self.stitcher = VideoStitcher(config)
        self.color_corrector = ColorCorrector(config)
        self.upscaler = VideoUpscaler(config)
        self.interpolator = FrameInterpolator(config)
        
        # Create temp directories
        self.temp_dir = output_dir / "temp"
        self.temp_dir.mkdir(parents=True, exist_ok=True)
    
    def process(
        self,
        clip_paths: List[Path],
        output_path: Path,
        use_transitions: bool = False,
        transition_type: str = "fade",
        transition_duration: float = 0.5,
    ) -> Path:
        """
        Run the complete post-processing pipeline.
        
        Args:
            clip_paths: Ordered list of clip file paths
            output_path: Final output video path
            use_transitions: Whether to add transitions
            transition_type: Type of transition to use
            transition_duration: Duration of transitions
            
        Returns:
            Path to the final output video
        """
        logger.info(f"Starting post-processing of {len(clip_paths)} clips")
        
        # Load clips
        clips = []
        for i, path in enumerate(clip_paths):
            try:
                clip = self.clip_manager.load_clip(path, clip_id=f"clip_{i:04d}")
                clips.append(clip)
            except Exception as e:
                logger.warning(f"Could not load clip {path}: {e}")
        
        if not clips:
            raise ValueError("No clips could be loaded")
        
        # Step 1: Frame interpolation
        if self.interpolator.enabled:
            logger.info("Step 1: Frame interpolation")
            interp_dir = self.temp_dir / "interpolated"
            interp_dir.mkdir(exist_ok=True)
            clips = self.interpolator.interpolate_clips(clips, interp_dir)
        else:
            logger.info("Step 1: Frame interpolation (skipped)")
        
        # Step 2: Upscaling
        if self.upscaler.enabled:
            logger.info("Step 2: Upscaling")
            upscale_dir = self.temp_dir / "upscaled"
            upscale_dir.mkdir(exist_ok=True)
            clips = self.upscaler.upscale_clips(clips, upscale_dir)
        else:
            logger.info("Step 2: Upscaling (skipped)")
        
        # Step 3: Color correction
        if self.color_corrector.enabled:
            logger.info("Step 3: Color correction")
            cc_dir = self.temp_dir / "color_corrected"
            cc_dir.mkdir(exist_ok=True)
            clips = self.color_corrector.correct_clips(clips, cc_dir)
        else:
            logger.info("Step 3: Color correction (skipped)")
        
        # Step 4: Stitching
        logger.info("Step 4: Video stitching")
        if use_transitions:
            final_path = self.stitcher.stitch_with_transitions(
                clips=clips,
                output_path=output_path,
                transition_type=transition_type,
                transition_duration=transition_duration,
            )
        else:
            final_path = self.stitcher.stitch(
                clips=clips,
                output_path=output_path,
                normalize=True,
            )
        
        logger.info(f"Post-processing complete: {final_path}")
        return final_path
    
    def process_from_directory(
        self,
        clips_dir: Path,
        output_path: Path,
        pattern: str = "*.mp4",
        sort_by_name: bool = True,
    ) -> Path:
        """
        Process all clips in a directory.
        
        Args:
            clips_dir: Directory containing clips
            output_path: Output path
            pattern: Glob pattern for finding clips
            sort_by_name: Whether to sort clips by filename
            
        Returns:
            Path to final video
        """
        clip_paths = list(clips_dir.glob(pattern))
        
        if sort_by_name:
            clip_paths.sort()
        
        return self.process(clip_paths, output_path)
    
    def cleanup(self, keep_output: bool = True) -> None:
        """
        Clean up temporary files.
        
        Args:
            keep_output: Whether to keep the final output
        """
        import shutil
        
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
            logger.info("Cleaned up temporary files")
    
    def create_preview(
        self,
        clip_paths: List[Path],
        output_path: Path,
        max_duration: float = 30.0,
    ) -> Path:
        """
        Create a quick preview of the final video.
        
        Args:
            clip_paths: Clip paths
            output_path: Preview output path
            max_duration: Maximum preview duration
            
        Returns:
            Path to preview video
        """
        clips = []
        for path in clip_paths:
            try:
                clips.append(self.clip_manager.load_clip(path))
            except Exception:
                pass
        
        if not clips:
            raise ValueError("No clips for preview")
        
        return self.stitcher.create_preview(
            clips=clips,
            output_path=output_path,
            max_duration=max_duration,
        )
    
    def get_output_info(self, output_path: Path) -> Dict[str, Any]:
        """Get information about the output video."""
        if not output_path.exists():
            return {"error": "Output file not found"}
        
        clip = VideoClip.from_file(output_path, "final_output")
        
        return {
            "path": str(output_path),
            "duration_seconds": clip.duration_seconds,
            "fps": clip.fps,
            "resolution": clip.resolution,
            "frame_count": clip.frame_count,
            "file_size_mb": output_path.stat().st_size / (1024 * 1024),
        }
