"""
Shot Planner
Creates detailed shot plans with model assignments.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .parser import ParsedScript, Scene, Shot

logger = logging.getLogger(__name__)


@dataclass
class ShotAssignment:
    """A shot with its assigned model and generation parameters."""
    shot: Shot
    assigned_model: str
    prompt: str
    negative_prompt: str
    generation_params: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)  # Shot IDs this depends on
    priority: int = 0  # Higher = generate first
    status: str = "pending"  # pending, generating, completed, failed
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "shot": self.shot.to_dict(),
            "assigned_model": self.assigned_model,
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "generation_params": self.generation_params,
            "dependencies": self.dependencies,
            "priority": self.priority,
            "status": self.status,
        }


@dataclass
class ShotPlan:
    """Complete plan for generating all shots."""
    script: ParsedScript
    assignments: List[ShotAssignment] = field(default_factory=list)
    generation_order: List[str] = field(default_factory=list)  # Ordered shot IDs
    
    @property
    def total_shots(self) -> int:
        return len(self.assignments)
    
    @property
    def completed_shots(self) -> int:
        return sum(1 for a in self.assignments if a.status == "completed")
    
    @property
    def failed_shots(self) -> int:
        return sum(1 for a in self.assignments if a.status == "failed")
    
    def get_assignment(self, shot_id: str) -> Optional[ShotAssignment]:
        """Get assignment by shot ID."""
        for assignment in self.assignments:
            if assignment.shot.shot_id == shot_id:
                return assignment
        return None
    
    def get_next_pending(self) -> Optional[ShotAssignment]:
        """Get next shot to generate based on order and dependencies."""
        for shot_id in self.generation_order:
            assignment = self.get_assignment(shot_id)
            if assignment and assignment.status == "pending":
                # Check if dependencies are met
                deps_met = all(
                    self.get_assignment(dep_id) and 
                    self.get_assignment(dep_id).status == "completed"
                    for dep_id in assignment.dependencies
                )
                if deps_met:
                    return assignment
        return None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "script": self.script.to_dict(),
            "assignments": [a.to_dict() for a in self.assignments],
            "generation_order": self.generation_order,
        }
    
    def save(self, path: Path) -> None:
        """Save plan to JSON file."""
        path.write_text(json.dumps(self.to_dict(), indent=2))
        logger.info(f"Shot plan saved to {path}")
    
    @classmethod
    def load(cls, path: Path, parser) -> "ShotPlan":
        """Load plan from JSON file."""
        data = json.loads(path.read_text())
        script = parser._parse_dict(data["script"])
        
        assignments = []
        for a_data in data.get("assignments", []):
            shot_data = a_data["shot"]
            shot = Shot(
                shot_id=shot_data["shot_id"],
                duration_seconds=shot_data["duration_seconds"],
                description=shot_data["description"],
                visual_elements=shot_data.get("visual_elements", []),
                camera_motion=shot_data.get("camera_motion", "static"),
                emotional_tone=shot_data.get("emotional_tone", "neutral"),
                shot_type=shot_data.get("shot_type", "standard"),
                model_override=shot_data.get("model_override"),
                reference_frame=shot_data.get("reference_frame"),
                reference_image=shot_data.get("reference_image"),
                seed=shot_data.get("seed"),
            )
            assignments.append(ShotAssignment(
                shot=shot,
                assigned_model=a_data["assigned_model"],
                prompt=a_data["prompt"],
                negative_prompt=a_data["negative_prompt"],
                generation_params=a_data.get("generation_params", {}),
                dependencies=a_data.get("dependencies", []),
                priority=a_data.get("priority", 0),
                status=a_data.get("status", "pending"),
            ))
        
        return cls(
            script=script,
            assignments=assignments,
            generation_order=data.get("generation_order", []),
        )


class ShotPlanner:
    """
    Creates shot plans with model assignments.
    
    Analyzes each shot and assigns the most appropriate model
    based on shot characteristics and model strengths.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the planner.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config
        self.routing_weights = config.get("routing", {}).get("weights", {})
        self.model_configs = config.get("models", {})
        self.fallback_order = config.get("routing", {}).get("fallback_order", [
            "ltx_video", "cogvideox", "mochi_1", "hunyuan", "text2video_zero"
        ])
    
    def create_plan(self, script: ParsedScript) -> ShotPlan:
        """
        Create a complete shot plan from parsed script.
        
        Args:
            script: Parsed script
            
        Returns:
            ShotPlan with all assignments
        """
        logger.info(f"Creating shot plan for {script.total_shots} shots")
        
        assignments = []
        
        for scene in script.scenes:
            for shot in scene.shots:
                assignment = self._create_assignment(shot, scene, script)
                assignments.append(assignment)
        
        # Determine generation order (respecting dependencies)
        generation_order = self._determine_generation_order(assignments)
        
        plan = ShotPlan(
            script=script,
            assignments=assignments,
            generation_order=generation_order,
        )
        
        logger.info(f"Created plan with {len(assignments)} assignments")
        return plan
    
    def _create_assignment(
        self, 
        shot: Shot, 
        scene: Scene, 
        script: ParsedScript
    ) -> ShotAssignment:
        """Create assignment for a single shot."""
        
        # Determine model
        if shot.model_override:
            model = shot.model_override
        else:
            model = self._select_model(shot, scene)
        
        # Build prompt
        prompt, negative_prompt = self._build_prompts(shot, scene, script)
        
        # Determine dependencies
        dependencies = []
        if shot.reference_frame:
            dependencies.append(shot.reference_frame)
        
        # Calculate priority (shots with dependencies go later)
        priority = 100 - len(dependencies)
        
        # Get model-specific generation params
        model_config = self.model_configs.get(model, {})
        generation_params = {
            "num_frames": self._calculate_frame_count(shot, model_config),
            "width": model_config.get("resolution", {}).get("width", 512),
            "height": model_config.get("resolution", {}).get("height", 512),
            "num_inference_steps": model_config.get("default_steps", 50),
            "guidance_scale": model_config.get("default_guidance", 7.5),
            "seed": shot.seed,
        }
        
        return ShotAssignment(
            shot=shot,
            assigned_model=model,
            prompt=prompt,
            negative_prompt=negative_prompt,
            generation_params=generation_params,
            dependencies=dependencies,
            priority=priority,
        )
    
    def _select_model(self, shot: Shot, scene: Scene) -> str:
        """
        Select the best model for a shot.
        
        Uses routing weights and shot characteristics.
        """
        scores = {model: 0.0 for model in self.model_configs.keys()}
        
        # Score based on shot characteristics
        characteristics = self._analyze_shot_characteristics(shot, scene)
        
        for characteristic, weight in characteristics.items():
            if characteristic in self.routing_weights:
                for model, model_weight in self.routing_weights[characteristic].items():
                    if model in scores:
                        scores[model] += weight * model_weight
        
        # Boost based on shot type
        shot_type_boosts = {
            "establishing": {"cogvideox": 0.2, "mochi_1": 0.1},
            "closeup": {"mochi_1": 0.3},
            "transition": {"ltx_video": 0.3},
            "branding": {"text2video_zero": 0.4},
            "detail": {"hunyuan": 0.2},
            "product": {"hunyuan": 0.2, "ltx_video": 0.1},
        }
        
        if shot.shot_type in shot_type_boosts:
            for model, boost in shot_type_boosts[shot.shot_type].items():
                if model in scores:
                    scores[model] += boost
        
        # Filter to enabled models only
        enabled_scores = {
            model: score 
            for model, score in scores.items()
            if self.model_configs.get(model, {}).get("enabled", True)
        }
        
        if not enabled_scores:
            # Fall back to first available
            for model in self.fallback_order:
                if self.model_configs.get(model, {}).get("enabled", True):
                    return model
            return "ltx_video"  # Ultimate fallback
        
        # Return highest scoring model
        best_model = max(enabled_scores, key=enabled_scores.get)
        logger.debug(f"Selected {best_model} for shot {shot.shot_id} (score: {scores[best_model]:.2f})")
        return best_model
    
    def _analyze_shot_characteristics(
        self, 
        shot: Shot, 
        scene: Scene
    ) -> Dict[str, float]:
        """Analyze shot to determine characteristics for routing."""
        characteristics = {}
        
        description_lower = shot.description.lower()
        
        # Cinematic realism
        cinematic_keywords = ['realistic', 'cinematic', 'film', 'dramatic', 'person', 'face', 'human']
        cinematic_score = sum(1 for k in cinematic_keywords if k in description_lower) / len(cinematic_keywords)
        if cinematic_score > 0:
            characteristics['cinematic_realism'] = cinematic_score
        
        # Continuous motion
        motion_keywords = ['continuous', 'smooth', 'flowing', 'long take', 'tracking']
        motion_score = sum(1 for k in motion_keywords if k in description_lower) / len(motion_keywords)
        if motion_score > 0 or shot.duration_seconds > 5:
            characteristics['continuous_motion'] = max(motion_score, shot.duration_seconds / 10)
        
        # Stylized/artistic
        stylized_keywords = ['stylized', 'artistic', 'abstract', 'surreal', 'animated', 'motion graphics']
        stylized_score = sum(1 for k in stylized_keywords if k in description_lower) / len(stylized_keywords)
        if stylized_score > 0:
            characteristics['stylized_artistic'] = stylized_score
        
        # UI/motion graphics
        ui_keywords = ['ui', 'interface', 'screen', 'data', 'visualization', 'hologram', 'graphic']
        ui_score = sum(1 for k in ui_keywords if k in description_lower) / len(ui_keywords)
        if ui_score > 0:
            characteristics['ui_motion_graphics'] = ui_score
        
        # Quick filler
        if shot.duration_seconds < 4 or shot.shot_type in ['transition', 'filler', 'b_roll']:
            characteristics['quick_filler'] = 0.8
        
        # Image-based (if reference image is provided)
        if shot.reference_image:
            characteristics['image_based'] = 1.0
        
        return characteristics
    
    def _build_prompts(
        self, 
        shot: Shot, 
        scene: Scene, 
        script: ParsedScript
    ) -> Tuple[str, str]:
        """Build optimized prompt and negative prompt for a shot."""
        prompt_config = self.config.get("prompt_engineering", {})
        
        # Start with base description
        prompt_parts = [shot.description]
        
        # Add camera motion
        camera_vocab = prompt_config.get("camera_motions", {})
        if shot.camera_motion in camera_vocab:
            prompt_parts.append(camera_vocab[shot.camera_motion])
        
        # Add lighting based on scene
        lighting_vocab = prompt_config.get("lighting_styles", {})
        scene_lighting = self._infer_lighting(scene)
        if scene_lighting in lighting_vocab:
            prompt_parts.append(lighting_vocab[scene_lighting])
        
        # Add visual elements
        if shot.visual_elements:
            prompt_parts.extend(shot.visual_elements[:3])
        
        # Add emotional tone
        tone_descriptors = {
            "dramatic": "dramatic, intense, high contrast",
            "mysterious": "mysterious, atmospheric, moody",
            "joyful": "bright, vibrant, cheerful",
            "tense": "tense, suspenseful, dark",
            "peaceful": "serene, calm, soft lighting",
            "energetic": "dynamic, fast-paced, vibrant",
        }
        if shot.emotional_tone in tone_descriptors:
            prompt_parts.append(tone_descriptors[shot.emotional_tone])
        
        # Add global style
        global_style = prompt_config.get("global_style", "")
        if global_style:
            prompt_parts.append(global_style)
        
        # Build final prompt
        prompt = ", ".join(filter(None, prompt_parts))
        
        # Add quality boosters
        prompt += ", high quality, detailed, professional"
        
        # Get negative prompt
        negative_prompts = prompt_config.get("negative_prompts", {})
        negative_prompt = negative_prompts.get("default", 
            "blurry, low quality, distorted, deformed, ugly, bad anatomy, watermark, text")
        
        return prompt, negative_prompt
    
    def _infer_lighting(self, scene: Scene) -> str:
        """Infer lighting style from scene properties."""
        time_mapping = {
            "dawn": "golden_hour",
            "sunrise": "golden_hour", 
            "morning": "natural",
            "day": "natural",
            "afternoon": "natural",
            "sunset": "golden_hour",
            "dusk": "blue_hour",
            "evening": "low_key",
            "night": "low_key",
        }
        
        if scene.time_of_day:
            return time_mapping.get(scene.time_of_day.lower(), "natural")
        
        # Infer from mood
        mood_mapping = {
            "dramatic": "dramatic",
            "mysterious": "low_key",
            "romantic": "soft",
            "energetic": "high_key",
            "peaceful": "soft",
        }
        
        if scene.mood:
            for mood_word, lighting in mood_mapping.items():
                if mood_word in scene.mood.lower():
                    return lighting
        
        return "natural"
    
    def _calculate_frame_count(self, shot: Shot, model_config: Dict[str, Any]) -> int:
        """Calculate optimal frame count for shot."""
        target_fps = model_config.get("fps", 24)
        max_frames = model_config.get("max_frames", 48)
        
        # Calculate based on duration
        target_frames = int(shot.duration_seconds * target_fps)
        
        # Clamp to model limits
        return min(target_frames, max_frames)
    
    def _determine_generation_order(
        self, 
        assignments: List[ShotAssignment]
    ) -> List[str]:
        """
        Determine optimal order for generating shots.
        
        Considers:
        - Dependencies (reference frames)
        - Priority scores
        - Consistency requirements
        """
        # Build dependency graph
        remaining = {a.shot.shot_id: a for a in assignments}
        order = []
        
        while remaining:
            # Find shots with no unmet dependencies
            ready = []
            for shot_id, assignment in remaining.items():
                deps_met = all(
                    dep_id in order or dep_id not in remaining
                    for dep_id in assignment.dependencies
                )
                if deps_met:
                    ready.append((shot_id, assignment.priority))
            
            if not ready:
                # Break circular dependency by taking any remaining
                ready = [(list(remaining.keys())[0], 0)]
                logger.warning("Breaking circular dependency in shot order")
            
            # Sort by priority (higher first)
            ready.sort(key=lambda x: x[1], reverse=True)
            
            # Add highest priority ready shot
            next_shot_id = ready[0][0]
            order.append(next_shot_id)
            del remaining[next_shot_id]
        
        return order
