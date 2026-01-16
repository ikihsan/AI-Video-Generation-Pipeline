"""
Video Generator
Orchestrates video generation across multiple models.
"""

import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from models import ModelRegistry, get_model_registry, GenerationParams, GenerationResult
from prompts import PromptEngine, ConsistencyManager
from scripts import ShotPlan, ShotAssignment

logger = logging.getLogger(__name__)


class GenerationStatus(Enum):
    """Status of a generation job."""
    PENDING = "pending"
    QUEUED = "queued"
    GENERATING = "generating"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class GenerationJob:
    """A single generation job."""
    assignment: ShotAssignment
    status: GenerationStatus = GenerationStatus.PENDING
    attempts: int = 0
    result: Optional[GenerationResult] = None
    output_path: Optional[Path] = None
    error_message: Optional[str] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    
    @property
    def duration(self) -> float:
        if self.started_at and self.completed_at:
            return self.completed_at - self.started_at
        return 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "shot_id": self.assignment.shot.shot_id,
            "model": self.assignment.assigned_model,
            "status": self.status.value,
            "attempts": self.attempts,
            "output_path": str(self.output_path) if self.output_path else None,
            "error_message": self.error_message,
            "duration": self.duration,
        }


class VideoGenerator:
    """
    Orchestrates video generation across multiple models.
    
    Handles:
    - Job scheduling and execution
    - Model loading/unloading for memory management
    - Retry logic for failed generations
    - Progress tracking and reporting
    - Consistency management between shots
    """
    
    def __init__(
        self,
        config: Dict[str, Any],
        output_dir: Path,
        prompt_engine: PromptEngine,
        consistency_manager: ConsistencyManager,
    ):
        """
        Initialize the video generator.
        
        Args:
            config: Pipeline configuration
            output_dir: Directory for output clips
            prompt_engine: Prompt engineering engine
            consistency_manager: Consistency manager
        """
        self.config = config
        self.output_dir = output_dir
        self.prompt_engine = prompt_engine
        self.consistency_manager = consistency_manager
        
        # Initialize model registry
        self.registry = get_model_registry()
        self.registry.set_config(config)
        
        # Generation settings
        gen_config = config.get("generation", {})
        self.max_retries = gen_config.get("max_retries", 3)
        self.retry_delay = gen_config.get("retry_delay_seconds", 5)
        self.save_intermediate = gen_config.get("save_intermediate", True)
        
        # Job tracking
        self.jobs: Dict[str, GenerationJob] = {}
        self.current_model: Optional[str] = None
        
        # Callbacks
        self.on_job_start: Optional[Callable[[GenerationJob], None]] = None
        self.on_job_complete: Optional[Callable[[GenerationJob], None]] = None
        self.on_progress: Optional[Callable[[int, int], None]] = None
    
    def generate_all(self, plan: ShotPlan) -> Dict[str, GenerationJob]:
        """
        Generate all shots in a plan.
        
        Args:
            plan: Shot plan with assignments
            
        Returns:
            Dictionary of shot_id -> GenerationJob
        """
        logger.info(f"Starting generation of {plan.total_shots} shots")
        
        # Create jobs for all assignments
        for assignment in plan.assignments:
            self.jobs[assignment.shot.shot_id] = GenerationJob(
                assignment=assignment,
                status=GenerationStatus.PENDING,
            )
        
        # Process in order
        completed = 0
        total = len(plan.generation_order)
        
        for shot_id in plan.generation_order:
            job = self.jobs.get(shot_id)
            if not job:
                logger.warning(f"No job found for shot {shot_id}")
                continue
            
            # Check if we should skip (e.g., already completed in a previous run)
            if job.status == GenerationStatus.COMPLETED:
                completed += 1
                continue
            
            # Execute job
            self._execute_job(job)
            
            if job.status == GenerationStatus.COMPLETED:
                completed += 1
                
                # Extract reference frame for consistency
                if job.result and job.result.frames is not None:
                    self.consistency_manager.extract_reference_frame(
                        shot_id=shot_id,
                        frames=job.result.frames,
                        seed_used=job.result.seed_used,
                    )
                    
                    # Register seed
                    if job.result.seed_used:
                        self.consistency_manager.register_seed(
                            shot_id, job.result.seed_used
                        )
            
            # Report progress
            if self.on_progress:
                self.on_progress(completed, total)
        
        # Log summary
        successful = sum(1 for j in self.jobs.values() if j.status == GenerationStatus.COMPLETED)
        failed = sum(1 for j in self.jobs.values() if j.status == GenerationStatus.FAILED)
        logger.info(f"Generation complete: {successful} successful, {failed} failed")
        
        return self.jobs
    
    def _execute_job(self, job: GenerationJob) -> None:
        """Execute a single generation job."""
        shot_id = job.assignment.shot.shot_id
        logger.info(f"Generating shot {shot_id} with {job.assignment.assigned_model}")
        
        job.status = GenerationStatus.GENERATING
        job.started_at = time.time()
        
        if self.on_job_start:
            self.on_job_start(job)
        
        # Get the model
        model_name = job.assignment.assigned_model
        model = self._get_model(model_name)
        
        if not model:
            job.status = GenerationStatus.FAILED
            job.error_message = f"Model {model_name} not available"
            job.completed_at = time.time()
            return
        
        # Prepare generation parameters
        params = self._prepare_params(job)
        
        # Attempt generation with retries
        for attempt in range(self.max_retries):
            job.attempts = attempt + 1
            
            try:
                result = model.generate(params)
                
                if result.success:
                    job.result = result
                    job.status = GenerationStatus.COMPLETED
                    
                    # Save clip
                    if self.save_intermediate:
                        output_path = self._save_clip(job)
                        job.output_path = output_path
                    
                    break
                else:
                    logger.warning(f"Attempt {attempt + 1} failed: {result.error_message}")
                    
                    if attempt < self.max_retries - 1:
                        time.sleep(self.retry_delay)
                    else:
                        job.status = GenerationStatus.FAILED
                        job.error_message = result.error_message
                        
            except Exception as e:
                logger.error(f"Generation error on attempt {attempt + 1}: {e}")
                
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    job.status = GenerationStatus.FAILED
                    job.error_message = str(e)
        
        job.completed_at = time.time()
        
        if self.on_job_complete:
            self.on_job_complete(job)
    
    def _get_model(self, model_name: str):
        """Get model, managing memory by unloading others if needed."""
        # If we're switching models, unload the current one
        if self.current_model and self.current_model != model_name:
            logger.info(f"Switching from {self.current_model} to {model_name}")
            self.registry.unload_model(self.current_model)
        
        model = self.registry.get_model(model_name)
        self.current_model = model_name
        
        return model
    
    def _prepare_params(self, job: GenerationJob) -> GenerationParams:
        """Prepare generation parameters for a job."""
        assignment = job.assignment
        shot = assignment.shot
        
        # Get consistency parameters
        consistency_params = {}
        if shot.reference_frame:
            consistency_params = self.consistency_manager.get_consistency_params(
                shot_id=shot.shot_id,
                reference_shot_id=shot.reference_frame,
            )
        
        # Build enhanced prompt
        enhanced = self.prompt_engine.generate(
            model_name=assignment.assigned_model,
            description=shot.description,
            camera_motion=shot.camera_motion,
            lighting="natural",  # Could be extracted from scene
            emotional_tone=shot.emotional_tone,
            visual_elements=shot.visual_elements,
        )
        
        # Override with assignment prompts if provided
        main_prompt = assignment.prompt or enhanced.main_prompt
        negative_prompt = assignment.negative_prompt or enhanced.negative_prompt
        
        # Get reference image
        reference_image = None
        if shot.reference_image:
            from PIL import Image
            try:
                reference_image = Image.open(shot.reference_image)
            except Exception as e:
                logger.warning(f"Could not load reference image: {e}")
        
        # Use consistency reference image if available
        if not reference_image and "reference_image" in consistency_params:
            reference_image = consistency_params["reference_image"]
        
        # Determine seed
        seed = shot.seed
        if not seed and "seed" in consistency_params:
            seed = consistency_params["seed"]
        
        return GenerationParams(
            prompt=main_prompt,
            negative_prompt=negative_prompt,
            num_frames=assignment.generation_params.get("num_frames", 24),
            width=assignment.generation_params.get("width", 512),
            height=assignment.generation_params.get("height", 512),
            num_inference_steps=assignment.generation_params.get("num_inference_steps", 50),
            guidance_scale=assignment.generation_params.get("guidance_scale", 7.5),
            seed=seed,
            reference_image=reference_image,
        )
    
    def _save_clip(self, job: GenerationJob) -> Path:
        """Save generated clip to disk."""
        from .clip_manager import ClipManager
        
        shot_id = job.assignment.shot.shot_id
        result = job.result
        
        # Create output path
        clips_dir = self.output_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        
        output_path = clips_dir / f"{shot_id}.mp4"
        
        # Save using clip manager
        clip_manager = ClipManager(self.config)
        clip_manager.save_frames_as_video(
            frames=result.frames,
            output_path=output_path,
            fps=result.fps,
        )
        
        # Save metadata
        metadata_path = clips_dir / f"{shot_id}.json"
        metadata = {
            "shot_id": shot_id,
            "model": job.assignment.assigned_model,
            "prompt": job.assignment.prompt,
            "seed": result.seed_used,
            "frames": result.num_frames,
            "resolution": result.resolution,
            "fps": result.fps,
            "generation_time": result.generation_time_seconds,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2))
        
        logger.info(f"Saved clip to {output_path}")
        return output_path
    
    def get_progress(self) -> Dict[str, Any]:
        """Get current generation progress."""
        total = len(self.jobs)
        completed = sum(1 for j in self.jobs.values() if j.status == GenerationStatus.COMPLETED)
        failed = sum(1 for j in self.jobs.values() if j.status == GenerationStatus.FAILED)
        pending = sum(1 for j in self.jobs.values() if j.status == GenerationStatus.PENDING)
        generating = sum(1 for j in self.jobs.values() if j.status == GenerationStatus.GENERATING)
        
        return {
            "total": total,
            "completed": completed,
            "failed": failed,
            "pending": pending,
            "generating": generating,
            "percent_complete": (completed / total * 100) if total > 0 else 0,
        }
    
    def save_state(self, path: Path) -> None:
        """Save generation state for resume capability."""
        state = {
            "jobs": {shot_id: job.to_dict() for shot_id, job in self.jobs.items()},
            "current_model": self.current_model,
        }
        path.write_text(json.dumps(state, indent=2))
        logger.info(f"Saved generation state to {path}")
    
    def load_state(self, path: Path, plan: ShotPlan) -> None:
        """Load generation state for resuming."""
        if not path.exists():
            return
        
        state = json.loads(path.read_text())
        
        for shot_id, job_data in state.get("jobs", {}).items():
            assignment = plan.get_assignment(shot_id)
            if assignment:
                job = GenerationJob(
                    assignment=assignment,
                    status=GenerationStatus(job_data.get("status", "pending")),
                    attempts=job_data.get("attempts", 0),
                    output_path=Path(job_data["output_path"]) if job_data.get("output_path") else None,
                    error_message=job_data.get("error_message"),
                )
                self.jobs[shot_id] = job
        
        logger.info(f"Loaded generation state from {path}")
    
    def cleanup(self) -> None:
        """Clean up resources."""
        self.registry.unload_all()
        self.current_model = None
