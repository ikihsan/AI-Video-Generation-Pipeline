"""
Script Parser
Parses video scripts from various formats into structured data.
"""

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

logger = logging.getLogger(__name__)


@dataclass
class Shot:
    """Represents a single shot in a video."""
    shot_id: str
    duration_seconds: float
    description: str
    visual_elements: List[str] = field(default_factory=list)
    camera_motion: str = "static"
    emotional_tone: str = "neutral"
    shot_type: str = "standard"
    model_override: Optional[str] = None
    reference_frame: Optional[str] = None  # ID of shot to use as reference
    reference_image: Optional[str] = None  # Path to reference image
    seed: Optional[int] = None
    extra_params: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def estimated_frames(self) -> int:
        """Estimate frame count at 24fps."""
        return int(self.duration_seconds * 24)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "shot_id": self.shot_id,
            "duration_seconds": self.duration_seconds,
            "description": self.description,
            "visual_elements": self.visual_elements,
            "camera_motion": self.camera_motion,
            "emotional_tone": self.emotional_tone,
            "shot_type": self.shot_type,
            "model_override": self.model_override,
            "reference_frame": self.reference_frame,
            "reference_image": self.reference_image,
            "seed": self.seed,
            "extra_params": self.extra_params,
        }


@dataclass 
class Scene:
    """Represents a scene containing multiple shots."""
    scene_id: str
    title: str
    duration_seconds: float
    location: str = ""
    time_of_day: str = ""
    mood: str = ""
    narration: str = ""
    shots: List[Shot] = field(default_factory=list)
    
    @property
    def total_duration(self) -> float:
        """Calculate total duration from shots."""
        return sum(shot.duration_seconds for shot in self.shots)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "title": self.title,
            "duration_seconds": self.duration_seconds,
            "location": self.location,
            "time_of_day": self.time_of_day,
            "mood": self.mood,
            "narration": self.narration,
            "shots": [shot.to_dict() for shot in self.shots],
        }


@dataclass
class Character:
    """Represents a character for consistency tracking."""
    id: str
    name: str
    description: str
    appearance: str = ""
    reference_image: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "appearance": self.appearance,
            "reference_image": self.reference_image,
        }


@dataclass
class ParsedScript:
    """Complete parsed script with all metadata."""
    title: str
    duration_target_seconds: float
    style_preset: str
    scenes: List[Scene] = field(default_factory=list)
    characters: List[Character] = field(default_factory=list)
    global_settings: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def total_shots(self) -> int:
        return sum(len(scene.shots) for scene in self.scenes)
    
    @property
    def total_duration(self) -> float:
        return sum(scene.total_duration for scene in self.scenes)
    
    @property
    def all_shots(self) -> List[Shot]:
        """Get flat list of all shots across all scenes."""
        shots = []
        for scene in self.scenes:
            shots.extend(scene.shots)
        return shots
    
    def get_shot_by_id(self, shot_id: str) -> Optional[Shot]:
        """Find a shot by its ID."""
        for scene in self.scenes:
            for shot in scene.shots:
                if shot.shot_id == shot_id:
                    return shot
        return None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "metadata": {
                "title": self.title,
                "duration_target_seconds": self.duration_target_seconds,
                "style_preset": self.style_preset,
                **self.metadata,
            },
            "global_settings": self.global_settings,
            "characters": [char.to_dict() for char in self.characters],
            "scenes": [scene.to_dict() for scene in self.scenes],
        }


class ScriptParser:
    """
    Parses video scripts from various input formats.
    
    Supports:
    - JSON structured scripts
    - YAML structured scripts
    - Plain text scripts (with AI-assisted parsing)
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the parser.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config
    
    def parse(self, source: Union[str, Path, Dict]) -> ParsedScript:
        """
        Parse a script from various sources.
        
        Args:
            source: File path, raw string, or dict
            
        Returns:
            ParsedScript object
        """
        if isinstance(source, dict):
            return self._parse_dict(source)
        
        if isinstance(source, Path) or (isinstance(source, str) and Path(source).exists()):
            return self._parse_file(Path(source))
        
        if isinstance(source, str):
            # Try to parse as JSON/YAML first
            try:
                data = json.loads(source)
                return self._parse_dict(data)
            except json.JSONDecodeError:
                pass
            
            try:
                data = yaml.safe_load(source)
                if isinstance(data, dict):
                    return self._parse_dict(data)
            except yaml.YAMLError:
                pass
            
            # Fall back to plain text parsing
            return self._parse_plain_text(source)
        
        raise ValueError(f"Cannot parse source of type {type(source)}")
    
    def _parse_file(self, path: Path) -> ParsedScript:
        """Parse script from file."""
        logger.info(f"Parsing script from file: {path}")
        
        content = path.read_text(encoding='utf-8')
        
        if path.suffix.lower() == '.json':
            data = json.loads(content)
            return self._parse_dict(data)
        
        elif path.suffix.lower() in ['.yaml', '.yml']:
            data = yaml.safe_load(content)
            return self._parse_dict(data)
        
        else:
            # Try JSON first, then YAML, then plain text
            try:
                data = json.loads(content)
                return self._parse_dict(data)
            except json.JSONDecodeError:
                pass
            
            try:
                data = yaml.safe_load(content)
                if isinstance(data, dict):
                    return self._parse_dict(data)
            except yaml.YAMLError:
                pass
            
            return self._parse_plain_text(content)
    
    def _parse_dict(self, data: Dict[str, Any]) -> ParsedScript:
        """Parse script from dictionary structure."""
        metadata = data.get("metadata", {})
        
        # Parse characters
        characters = []
        for char_data in data.get("characters", []):
            characters.append(Character(
                id=char_data.get("id", ""),
                name=char_data.get("name", ""),
                description=char_data.get("description", ""),
                appearance=char_data.get("appearance", ""),
                reference_image=char_data.get("reference_image"),
            ))
        
        # Parse scenes and shots
        scenes = []
        for scene_data in data.get("scenes", []):
            shots = []
            for shot_data in scene_data.get("shots", []):
                shots.append(Shot(
                    shot_id=shot_data.get("shot_id", ""),
                    duration_seconds=shot_data.get("duration_seconds", 5.0),
                    description=shot_data.get("description", ""),
                    visual_elements=shot_data.get("visual_elements", []),
                    camera_motion=shot_data.get("camera_motion", "static"),
                    emotional_tone=shot_data.get("emotional_tone", "neutral"),
                    shot_type=shot_data.get("shot_type", "standard"),
                    model_override=shot_data.get("model_override"),
                    reference_frame=shot_data.get("reference_frame"),
                    reference_image=shot_data.get("reference_image"),
                    seed=shot_data.get("seed"),
                    extra_params=shot_data.get("extra_params", {}),
                ))
            
            scenes.append(Scene(
                scene_id=scene_data.get("scene_id", ""),
                title=scene_data.get("title", ""),
                duration_seconds=scene_data.get("duration_seconds", 30.0),
                location=scene_data.get("location", ""),
                time_of_day=scene_data.get("time_of_day", ""),
                mood=scene_data.get("mood", ""),
                narration=scene_data.get("narration", ""),
                shots=shots,
            ))
        
        return ParsedScript(
            title=metadata.get("title", "Untitled"),
            duration_target_seconds=metadata.get("duration_target_seconds", 120),
            style_preset=metadata.get("style_preset", "default"),
            scenes=scenes,
            characters=characters,
            global_settings=data.get("global_settings", {}),
            metadata=metadata,
        )
    
    def _parse_plain_text(self, text: str) -> ParsedScript:
        """
        Parse plain text script into structured format.
        
        Supports basic screenplay-like format:
        - Scene headers: SCENE 1: Title
        - Shot descriptions: [SHOT] Description
        - Narration: NARRATOR: Text
        """
        logger.info("Parsing plain text script")
        
        scenes = []
        current_scene = None
        current_shots = []
        
        lines = text.strip().split('\n')
        shot_counter = 0
        scene_counter = 0
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Scene header detection
            scene_match = re.match(r'^(?:SCENE|Scene|INT\.|EXT\.)\s*(\d+)?[:\s]*(.*)$', line, re.IGNORECASE)
            if scene_match:
                # Save previous scene
                if current_scene is not None:
                    current_scene.shots = current_shots
                    scenes.append(current_scene)
                    current_shots = []
                
                scene_counter += 1
                scene_id = f"scene_{scene_counter:03d}"
                title = scene_match.group(2) or f"Scene {scene_counter}"
                
                current_scene = Scene(
                    scene_id=scene_id,
                    title=title.strip(),
                    duration_seconds=30.0,  # Default, will be calculated
                )
                continue
            
            # Shot detection
            shot_match = re.match(r'^\[(?:SHOT|Shot)\]?\s*(.*)$', line, re.IGNORECASE)
            if shot_match:
                shot_counter += 1
                shot_desc = shot_match.group(1).strip()
                
                if current_scene is None:
                    scene_counter += 1
                    current_scene = Scene(
                        scene_id=f"scene_{scene_counter:03d}",
                        title="Opening",
                        duration_seconds=30.0,
                    )
                
                shot = self._create_shot_from_description(
                    shot_id=f"{current_scene.scene_id.split('_')[1]}_{shot_counter:03d}",
                    description=shot_desc,
                )
                current_shots.append(shot)
                continue
            
            # Narration detection
            narration_match = re.match(r'^(?:NARRATOR|V\.O\.|VO)[:\s]+(.*)$', line, re.IGNORECASE)
            if narration_match and current_scene is not None:
                current_scene.narration += narration_match.group(1).strip() + " "
                continue
            
            # If we have a current scene, treat unmatched lines as shot descriptions
            if current_scene is not None and len(line) > 20:
                shot_counter += 1
                shot = self._create_shot_from_description(
                    shot_id=f"{current_scene.scene_id.split('_')[1]}_{shot_counter:03d}",
                    description=line,
                )
                current_shots.append(shot)
        
        # Save last scene
        if current_scene is not None:
            current_scene.shots = current_shots
            scenes.append(current_scene)
        
        # Calculate durations
        total_duration = sum(
            sum(shot.duration_seconds for shot in scene.shots)
            for scene in scenes
        )
        
        return ParsedScript(
            title="Parsed Script",
            duration_target_seconds=total_duration,
            style_preset="default",
            scenes=scenes,
            characters=[],
            global_settings={},
            metadata={"source": "plain_text"},
        )
    
    def _create_shot_from_description(self, shot_id: str, description: str) -> Shot:
        """
        Create a Shot object from a text description.
        
        Analyzes the description to extract visual elements,
        camera motion hints, and emotional tone.
        """
        # Extract visual elements (nouns and key phrases)
        visual_elements = self._extract_visual_elements(description)
        
        # Detect camera motion from keywords
        camera_motion = self._detect_camera_motion(description)
        
        # Detect emotional tone
        emotional_tone = self._detect_emotional_tone(description)
        
        # Detect shot type
        shot_type = self._detect_shot_type(description)
        
        # Estimate duration based on description complexity
        duration = self._estimate_duration(description)
        
        return Shot(
            shot_id=shot_id,
            duration_seconds=duration,
            description=description,
            visual_elements=visual_elements,
            camera_motion=camera_motion,
            emotional_tone=emotional_tone,
            shot_type=shot_type,
        )
    
    def _extract_visual_elements(self, text: str) -> List[str]:
        """Extract visual elements from description."""
        # Simple extraction - in production, use NLP
        elements = []
        
        # Common visual keywords
        keywords = [
            'person', 'people', 'man', 'woman', 'child',
            'building', 'city', 'room', 'office', 'street',
            'car', 'vehicle', 'computer', 'screen', 'phone',
            'nature', 'tree', 'sky', 'water', 'mountain',
            'light', 'shadow', 'color', 'sunset', 'sunrise',
        ]
        
        text_lower = text.lower()
        for keyword in keywords:
            if keyword in text_lower:
                elements.append(keyword)
        
        return elements[:5]  # Limit to 5 elements
    
    def _detect_camera_motion(self, text: str) -> str:
        """Detect camera motion from description."""
        text_lower = text.lower()
        
        motion_keywords = {
            'pan': ['pan', 'panning', 'sweep'],
            'tilt_up': ['tilt up', 'looking up', 'crane up'],
            'tilt_down': ['tilt down', 'looking down', 'crane down'],
            'dolly_in': ['dolly in', 'push in', 'move closer', 'approaching'],
            'dolly_out': ['dolly out', 'pull out', 'pull back', 'moving away'],
            'zoom_in': ['zoom in', 'zooming'],
            'zoom_out': ['zoom out', 'wide'],
            'tracking': ['tracking', 'following', 'chase'],
            'orbit': ['orbit', 'circling', 'around'],
            'handheld': ['handheld', 'shaky', 'documentary'],
            'steadicam': ['steadicam', 'smooth', 'flowing'],
        }
        
        for motion, keywords in motion_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    return motion
        
        return 'static'
    
    def _detect_emotional_tone(self, text: str) -> str:
        """Detect emotional tone from description."""
        text_lower = text.lower()
        
        tone_keywords = {
            'dramatic': ['dramatic', 'intense', 'powerful', 'climax'],
            'mysterious': ['mysterious', 'eerie', 'dark', 'unknown'],
            'joyful': ['happy', 'joy', 'celebration', 'bright'],
            'sad': ['sad', 'melancholy', 'emotional', 'tear'],
            'tense': ['tense', 'suspense', 'thriller', 'anxious'],
            'peaceful': ['peaceful', 'calm', 'serene', 'tranquil'],
            'energetic': ['energetic', 'dynamic', 'fast', 'action'],
            'romantic': ['romantic', 'love', 'intimate', 'tender'],
        }
        
        for tone, keywords in tone_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    return tone
        
        return 'neutral'
    
    def _detect_shot_type(self, text: str) -> str:
        """Detect shot type from description."""
        text_lower = text.lower()
        
        type_keywords = {
            'establishing': ['establishing', 'wide shot', 'location', 'setting'],
            'closeup': ['close up', 'closeup', 'face', 'detail'],
            'medium': ['medium shot', 'waist up'],
            'wide': ['wide', 'full shot', 'landscape'],
            'pov': ['pov', 'point of view', 'first person'],
            'over_shoulder': ['over shoulder', 'ots'],
            'aerial': ['aerial', 'drone', 'bird eye', 'overhead'],
            'insert': ['insert', 'detail shot', 'cutaway'],
        }
        
        for shot_type, keywords in type_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    return shot_type
        
        return 'standard'
    
    def _estimate_duration(self, text: str) -> float:
        """Estimate shot duration based on description complexity."""
        # Base duration
        duration = 4.0
        
        # Longer for complex descriptions
        word_count = len(text.split())
        if word_count > 20:
            duration += 2.0
        if word_count > 40:
            duration += 2.0
        
        # Adjust for shot type hints
        text_lower = text.lower()
        if 'establishing' in text_lower or 'wide' in text_lower:
            duration += 2.0
        if 'quick' in text_lower or 'fast' in text_lower:
            duration -= 1.0
        if 'long take' in text_lower or 'extended' in text_lower:
            duration += 3.0
        
        return max(2.0, min(duration, 10.0))  # Clamp between 2 and 10 seconds
