"""
Video Pipeline - Main Entry Point
Production-grade long-form AI video generation pipeline.
"""

import argparse
import json
import logging
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# Defer heavy imports - these require torch, diffusers etc.
# Only import when actually needed for generation
if TYPE_CHECKING:
    from scripts import ScriptParser, ShotPlanner, ShotPlan
    from prompts import PromptEngine, ConsistencyManager
    from generators import VideoGenerator, ClipManager
    from outputs import PostProcessor


def check_system_requirements() -> Tuple[bool, List[str]]:
    """
    Check system requirements before running pipeline.
    
    Returns:
        Tuple of (all_ok, list of warning/error messages)
    """
    messages = []
    all_ok = True
    
    # Check FFmpeg
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        messages.append("ERROR: FFmpeg not found in PATH. Install FFmpeg and ensure it's in your PATH.")
        all_ok = False
    else:
        try:
            result = subprocess.run(
                ["ffmpeg", "-version"],
                capture_output=True,
                text=True,
                timeout=10
            )
            version_line = result.stdout.split('\n')[0] if result.stdout else "unknown"
            messages.append(f"FFmpeg: {version_line}")
        except Exception as e:
            messages.append(f"WARNING: Could not verify FFmpeg version: {e}")
    
    # Check ffprobe
    ffprobe_path = shutil.which("ffprobe")
    if not ffprobe_path:
        messages.append("WARNING: ffprobe not found. Some video analysis features may not work.")
    
    # Check CUDA/GPU
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            messages.append(f"GPU: {gpu_name} ({vram:.1f} GB VRAM)")
            
            if vram < 12:
                messages.append("WARNING: Less than 12GB VRAM. Some models may fail or be very slow.")
        else:
            messages.append("WARNING: CUDA not available. Running on CPU will be extremely slow.")
            messages.append("         Consider using a machine with an NVIDIA GPU.")
    except ImportError:
        messages.append("ERROR: PyTorch not installed. Run: pip install torch")
        all_ok = False
    
    # Check critical Python packages
    required_packages = [
        ("diffusers", "diffusers"),
        ("transformers", "transformers"),
        ("PIL", "Pillow"),
        ("numpy", "numpy"),
        ("yaml", "PyYAML"),
    ]
    
    missing = []
    for import_name, pip_name in required_packages:
        try:
            __import__(import_name)
        except ImportError:
            missing.append(pip_name)
    
    if missing:
        messages.append(f"ERROR: Missing packages: {', '.join(missing)}")
        messages.append(f"       Run: pip install {' '.join(missing)}")
        all_ok = False
    
    return all_ok, messages


def setup_logging(log_level: str, log_file: Optional[Path] = None) -> logging.Logger:
    """Configure logging for the pipeline."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    
    handlers = [logging.StreamHandler(sys.stdout)]
    
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
    )
    
    return logging.getLogger("video_pipeline")


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


class VideoPipeline:
    """
    Main orchestrator for the video generation pipeline.
    
    Coordinates all components:
    - Script parsing
    - Shot planning
    - Model routing
    - Video generation
    - Post-processing
    - Final output
    """
    
    def __init__(self, config: Dict[str, Any], project_dir: Path):
        """
        Initialize the pipeline.
        
        Args:
            config: Pipeline configuration
            project_dir: Base project directory
        """
        # Import heavy dependencies here (deferred import)
        from scripts import ScriptParser, ShotPlanner
        from prompts import PromptEngine, ConsistencyManager
        from generators import VideoGenerator
        from outputs import PostProcessor
        
        self.config = config
        self.project_dir = project_dir
        self.logger = logging.getLogger("video_pipeline.main")
        
        # Create output directories
        self.output_dir = project_dir / config.get("project", {}).get("output_dir", "outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.temp_dir = project_dir / config.get("project", {}).get("temp_dir", "outputs/temp")
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.script_parser = ScriptParser(config)
        self.shot_planner = ShotPlanner(config)
        self.prompt_engine = PromptEngine(config)
        self.consistency_manager = ConsistencyManager(config)
        self.generator = VideoGenerator(
            config=config,
            output_dir=self.output_dir,
            prompt_engine=self.prompt_engine,
            consistency_manager=self.consistency_manager,
        )
        self.post_processor = PostProcessor(config, self.output_dir)
        
        # State tracking
        self.current_plan: Optional[ShotPlan] = None
        self.start_time: Optional[float] = None
        self.project_name = config.get("project", {}).get("name", "video_project")
    
    def run(
        self,
        script_path: Path,
        output_name: Optional[str] = None,
        resume: bool = False,
    ) -> Path:
        """
        Run the complete video generation pipeline.
        
        Args:
            script_path: Path to the script file
            output_name: Optional name for output video
            resume: Whether to resume from previous state
            
        Returns:
            Path to the final output video
        """
        self.start_time = time.time()
        
        # Generate output name if not provided
        if output_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_name = f"{self.project_name}_{timestamp}"
        
        self.logger.info(f"Starting video pipeline: {output_name}")
        self.logger.info(f"Script: {script_path}")
        
        # Create project-specific output directory
        project_output = self.output_dir / output_name
        project_output.mkdir(parents=True, exist_ok=True)
        
        # State files for resume
        state_dir = project_output / ".state"
        state_dir.mkdir(exist_ok=True)
        plan_file = state_dir / "shot_plan.json"
        gen_state_file = state_dir / "generation_state.json"
        consistency_state_file = state_dir / "consistency_state.json"
        
        try:
            # Phase 1: Parse script
            self.logger.info("=" * 50)
            self.logger.info("Phase 1: Parsing script")
            script = self.script_parser.parse(script_path)
            self.logger.info(f"Parsed {script.total_shots} shots across {len(script.scenes)} scenes")
            self.logger.info(f"Target duration: {script.duration_target_seconds}s")
            
            # Phase 2: Create shot plan
            self.logger.info("=" * 50)
            self.logger.info("Phase 2: Creating shot plan")
            
            # Import ShotPlan for resume functionality
            from scripts import ShotPlan
            
            if resume and plan_file.exists():
                self.logger.info("Resuming from existing plan")
                self.current_plan = ShotPlan.load(plan_file, self.script_parser)
            else:
                self.current_plan = self.shot_planner.create_plan(script)
                self.current_plan.save(plan_file)
            
            # Log model assignments
            model_counts = {}
            for assignment in self.current_plan.assignments:
                model = assignment.assigned_model
                model_counts[model] = model_counts.get(model, 0) + 1
            
            self.logger.info("Model assignments:")
            for model, count in model_counts.items():
                self.logger.info(f"  {model}: {count} shots")
            
            # Phase 3: Generate videos
            self.logger.info("=" * 50)
            self.logger.info("Phase 3: Generating video clips")
            
            # Load state if resuming
            if resume and gen_state_file.exists():
                self.generator.load_state(gen_state_file, self.current_plan)
            
            if resume and consistency_state_file.exists():
                self.consistency_manager.load_state(consistency_state_file)
            
            # Set up progress callback
            def on_progress(completed: int, total: int):
                percent = completed / total * 100
                elapsed = time.time() - self.start_time
                eta = (elapsed / completed * (total - completed)) if completed > 0 else 0
                self.logger.info(f"Progress: {completed}/{total} ({percent:.1f}%) - ETA: {eta:.0f}s")
            
            self.generator.on_progress = on_progress
            
            # Generate
            jobs = self.generator.generate_all(self.current_plan)
            
            # Save state
            self.generator.save_state(gen_state_file)
            self.consistency_manager.save_state(consistency_state_file)
            
            # Check results
            successful = [j for j in jobs.values() if j.output_path and j.output_path.exists()]
            failed = [j for j in jobs.values() if j.status.value == "failed"]
            
            self.logger.info(f"Generation complete: {len(successful)} successful, {len(failed)} failed")
            
            if not successful:
                raise RuntimeError("No clips were successfully generated")
            
            # Phase 4: Post-processing
            self.logger.info("=" * 50)
            self.logger.info("Phase 4: Post-processing")
            
            # Get clip paths in order
            clip_paths = []
            for shot_id in self.current_plan.generation_order:
                job = jobs.get(shot_id)
                if job and job.output_path and job.output_path.exists():
                    clip_paths.append(job.output_path)
            
            final_output = project_output / f"{output_name}.mp4"
            
            final_path = self.post_processor.process(
                clip_paths=clip_paths,
                output_path=final_output,
                use_transitions=True,
                transition_type="fade",
                transition_duration=0.3,
            )
            
            # Phase 5: Generate report
            self.logger.info("=" * 50)
            self.logger.info("Phase 5: Generating report")
            
            self._generate_report(project_output, jobs, final_path)
            
            # Complete
            total_time = time.time() - self.start_time
            self.logger.info("=" * 50)
            self.logger.info(f"Pipeline complete!")
            self.logger.info(f"Total time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
            self.logger.info(f"Output: {final_path}")
            
            return final_path
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}", exc_info=True)
            raise
        finally:
            # Cleanup
            self.generator.cleanup()
    
    def _generate_report(
        self,
        output_dir: Path,
        jobs: Dict,
        final_path: Path,
    ) -> None:
        """Generate a summary report."""
        report = {
            "project_name": self.project_name,
            "generated_at": datetime.now().isoformat(),
            "total_time_seconds": time.time() - self.start_time,
            "output_path": str(final_path),
            "statistics": {
                "total_shots": len(jobs),
                "successful": sum(1 for j in jobs.values() if j.status.value == "completed"),
                "failed": sum(1 for j in jobs.values() if j.status.value == "failed"),
            },
            "shots": [
                {
                    "shot_id": shot_id,
                    "model": job.assignment.assigned_model,
                    "status": job.status.value,
                    "duration": job.duration,
                    "output": str(job.output_path) if job.output_path else None,
                }
                for shot_id, job in jobs.items()
            ],
        }
        
        # Add output info if available
        if final_path.exists():
            report["output_info"] = self.post_processor.get_output_info(final_path)
        
        report_path = output_dir / "generation_report.json"
        report_path.write_text(json.dumps(report, indent=2))
        self.logger.info(f"Report saved to {report_path}")
    
    def preview(self, script_path: Path) -> None:
        """
        Preview the shot plan without generating.
        
        Args:
            script_path: Path to script
        """
        script = self.script_parser.parse(script_path)
        plan = self.shot_planner.create_plan(script)
        
        print("\n" + "=" * 60)
        print("SHOT PLAN PREVIEW")
        print("=" * 60)
        print(f"\nTitle: {script.title}")
        print(f"Target Duration: {script.duration_target_seconds}s")
        print(f"Total Shots: {plan.total_shots}")
        print(f"Scenes: {len(script.scenes)}")
        
        print("\n" + "-" * 60)
        print("SHOT ASSIGNMENTS")
        print("-" * 60)
        
        for assignment in plan.assignments:
            shot = assignment.shot
            print(f"\n[{shot.shot_id}] {assignment.assigned_model}")
            print(f"  Duration: {shot.duration_seconds}s | Type: {shot.shot_type}")
            print(f"  Camera: {shot.camera_motion} | Tone: {shot.emotional_tone}")
            print(f"  Description: {shot.description[:80]}...")
            if assignment.dependencies:
                print(f"  Dependencies: {', '.join(assignment.dependencies)}")
        
        print("\n" + "-" * 60)
        print("MODEL SUMMARY")
        print("-" * 60)
        
        model_counts = {}
        for assignment in plan.assignments:
            model = assignment.assigned_model
            model_counts[model] = model_counts.get(model, 0) + 1
        
        for model, count in sorted(model_counts.items(), key=lambda x: -x[1]):
            print(f"  {model}: {count} shots")
        
        print("\n" + "=" * 60)


def preview_script_lightweight(script_path: Path, config: Dict[str, Any]) -> None:
    """
    Preview script without loading heavy dependencies.
    
    This allows previewing even without torch installed.
    """
    import json
    
    # Load script directly
    script_path = Path(script_path)
    
    if not script_path.exists():
        print(f"Error: Script file not found: {script_path}")
        return
    
    content = script_path.read_text()
    
    if script_path.suffix.lower() == '.json':
        data = json.loads(content)
    elif script_path.suffix.lower() in ['.yaml', '.yml']:
        data = yaml.safe_load(content)
    else:
        print("Plain text script - cannot preview without full dependencies")
        return
    
    # Extract info
    metadata = data.get("metadata", {})
    scenes = data.get("scenes", [])
    
    print("\n" + "=" * 60)
    print("SCRIPT PREVIEW (Lightweight Mode)")
    print("=" * 60)
    print(f"\nTitle: {metadata.get('title', 'Untitled')}")
    print(f"Target Duration: {metadata.get('duration_target_seconds', 0)}s")
    print(f"Style: {metadata.get('style_preset', 'default')}")
    print(f"Scenes: {len(scenes)}")
    
    total_shots = 0
    total_duration = 0
    
    for scene in scenes:
        shots = scene.get("shots", [])
        total_shots += len(shots)
        for shot in shots:
            total_duration += shot.get("duration_seconds", 0)
    
    print(f"Total Shots: {total_shots}")
    print(f"Calculated Duration: {total_duration}s")
    
    print("\n" + "-" * 60)
    print("SCENES")
    print("-" * 60)
    
    for scene in scenes:
        print(f"\n[{scene.get('scene_id')}] {scene.get('title')}")
        print(f"  Location: {scene.get('location', 'N/A')}")
        print(f"  Shots: {len(scene.get('shots', []))}")
        
        for shot in scene.get("shots", [])[:3]:  # Show first 3 shots
            print(f"    - {shot.get('shot_id')}: {shot.get('description', '')[:50]}...")
        
        if len(scene.get("shots", [])) > 3:
            print(f"    ... and {len(scene.get('shots', [])) - 3} more shots")
    
    print("\n" + "=" * 60)
    print("Note: For full preview with model assignments, install all dependencies")
    print("      and run: python main.py preview <script>")
    print("=" * 60)


def validate_setup(config: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validate pipeline setup including model availability.
    
    Returns:
        Tuple of (all_ok, messages)
    """
    messages = []
    all_ok = True
    
    # Check models configuration
    models_config = config.get("models", {})
    enabled_models = []
    
    for model_name, model_cfg in models_config.items():
        if model_cfg.get("enabled", False):
            enabled_models.append(model_name)
            model_id = model_cfg.get("model_id", "")
            
            if not model_id:
                messages.append(f"WARNING: Model {model_name} has no model_id configured")
            else:
                messages.append(f"Model {model_name}: {model_id}")
                
            vram = model_cfg.get("vram_required_gb", 0)
            if vram > 0:
                messages.append(f"  - Requires ~{vram}GB VRAM")
    
    if not enabled_models:
        messages.append("ERROR: No models are enabled in configuration")
        all_ok = False
    else:
        messages.append(f"\nEnabled models: {', '.join(enabled_models)}")
    
    # Check post-processing tools
    post_config = config.get("post_processing", {})
    
    if post_config.get("upscale", {}).get("enabled", False):
        method = post_config.get("upscale", {}).get("method", "realesrgan")
        if method == "realesrgan":
            realesrgan = shutil.which("realesrgan-ncnn-vulkan")
            if not realesrgan:
                messages.append("WARNING: realesrgan-ncnn-vulkan not found. Will fall back to FFmpeg lanczos.")
    
    if post_config.get("interpolate", {}).get("enabled", False):
        method = post_config.get("interpolate", {}).get("method", "rife")
        if method == "rife":
            rife = shutil.which("rife-ncnn-vulkan")
            if not rife:
                messages.append("WARNING: rife-ncnn-vulkan not found. Will fall back to FFmpeg minterpolate.")
    
    # Validate video settings
    video_config = config.get("video", {})
    width = video_config.get("default_width", 512)
    height = video_config.get("default_height", 512)
    
    if width % 8 != 0 or height % 8 != 0:
        messages.append(f"WARNING: Resolution {width}x{height} not divisible by 8. May cause issues.")
    
    return all_ok, messages


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="AI Video Generation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Validate system setup
  python main.py validate
  
  # Generate video from script
  python main.py generate scripts/my_script.json

  # Preview shot plan without generating
  python main.py preview scripts/my_script.json

  # Resume interrupted generation
  python main.py generate scripts/my_script.json --resume

  # Use custom config
  python main.py generate scripts/my_script.json --config configs/custom.yaml
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Validate command
    val_parser = subparsers.add_parser("validate", help="Validate system setup")
    val_parser.add_argument("--config", type=Path, default=None, help="Path to config file")
    
    # Generate command
    gen_parser = subparsers.add_parser("generate", help="Generate video from script")
    gen_parser.add_argument("script", type=Path, help="Path to script file")
    gen_parser.add_argument("--config", type=Path, default=None, help="Path to config file")
    gen_parser.add_argument("--output", "-o", type=str, default=None, help="Output name")
    gen_parser.add_argument("--resume", action="store_true", help="Resume from previous state")
    
    # Preview command
    prev_parser = subparsers.add_parser("preview", help="Preview shot plan")
    prev_parser.add_argument("script", type=Path, help="Path to script file")
    prev_parser.add_argument("--config", type=Path, default=None, help="Path to config file")
    
    # Parse arguments
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Determine config path
    project_root = Path(__file__).parent
    if args.config:
        config_path = args.config
    else:
        config_path = project_root / "configs" / "default_config.yaml"
    
    # Load config
    config = load_config(config_path)
    
    # Setup logging
    log_level = config.get("project", {}).get("log_level", "INFO")
    log_file = project_root / "outputs" / "pipeline.log"
    logger = setup_logging(log_level, log_file)
    
    # Check system requirements
    logger.info("Checking system requirements...")
    all_ok, req_messages = check_system_requirements()
    for msg in req_messages:
        if msg.startswith("ERROR"):
            logger.error(msg)
        elif msg.startswith("WARNING"):
            logger.warning(msg)
        else:
            logger.info(msg)
    
    # Run command
    if args.command == "validate":
        print("\n" + "=" * 60)
        print("PIPELINE CONFIGURATION VALIDATION")
        print("=" * 60)
        
        setup_ok, setup_messages = validate_setup(config)
        for msg in setup_messages:
            if msg.startswith("ERROR"):
                print(f"\033[91m{msg}\033[0m")  # Red
            elif msg.startswith("WARNING"):
                print(f"\033[93m{msg}\033[0m")  # Yellow
            else:
                print(msg)
        
        print("\n" + "=" * 60)
        if all_ok:
            print("\033[92m✓ All validation checks passed!\033[0m")
        else:
            print("\033[91m✗ Some checks failed. See messages above.\033[0m")
        print("=" * 60)
        
    elif args.command == "preview":
        # Preview can work without all dependencies
        if not all_ok:
            logger.info("Using lightweight preview mode (some dependencies missing)")
            preview_script_lightweight(args.script, config)
        else:
            pipeline = VideoPipeline(config, project_root)
            pipeline.preview(args.script)
            
    elif args.command == "generate":
        if not all_ok:
            logger.error("System requirements not met. Cannot generate video.")
            logger.error("Please install all dependencies first.")
            sys.exit(1)
            
        pipeline = VideoPipeline(config, project_root)
        try:
            output = pipeline.run(
                script_path=args.script,
                output_name=args.output,
                resume=args.resume,
            )
            print(f"\n✓ Video generated: {output}")
        except KeyboardInterrupt:
            logger.warning("\nInterrupted by user. State has been saved for resume.")
            sys.exit(130)
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            logger.info("You can retry with --resume to continue from the last checkpoint.")
            sys.exit(1)


if __name__ == "__main__":
    main()
