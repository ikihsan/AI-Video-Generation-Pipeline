"""
Prompt Engine
Generates optimized prompts for different video models.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class PromptTemplate:
    """Template for model-specific prompt generation."""
    model_name: str
    structure: str  # Template string with {placeholders}
    max_length: int = 500
    separator: str = ", "
    quality_tokens: List[str] = field(default_factory=list)
    style_tokens: List[str] = field(default_factory=list)
    
    def format(self, **kwargs) -> str:
        """Format template with provided values."""
        try:
            return self.structure.format(**kwargs)
        except KeyError as e:
            logger.warning(f"Missing placeholder in template: {e}")
            return self.structure


@dataclass
class EnhancedPrompt:
    """Enhanced prompt with all components."""
    main_prompt: str
    negative_prompt: str
    model_name: str
    tokens_used: int = 0
    components: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class PromptEngine:
    """
    Generates optimized prompts for different video generation models.
    
    Each model has different prompt requirements:
    - Mochi-1: Prefers detailed, cinematic descriptions
    - CogVideoX: Works well with structured, clear prompts
    - Hunyuan: Supports style tags and artistic descriptions
    - LTX Video: Simple, direct descriptions work best
    - Text2Video-Zero: Stable Diffusion style prompts
    """
    
    # Model-specific templates
    TEMPLATES = {
        "mochi_1": PromptTemplate(
            model_name="mochi_1",
            structure="{description}, {camera}, {lighting}, {style}, {quality}",
            max_length=400,
            quality_tokens=["high quality", "cinematic", "film grain", "detailed"],
            style_tokens=["professional cinematography", "movie scene"],
        ),
        "cogvideox": PromptTemplate(
            model_name="cogvideox",
            structure="{description}. {camera}. {mood}. {style}",
            max_length=500,
            quality_tokens=["high quality", "smooth motion", "coherent"],
            style_tokens=["continuous shot", "professional video"],
        ),
        "hunyuan": PromptTemplate(
            model_name="hunyuan",
            structure="{style_tags} {description}, {camera}, {lighting}, {quality}",
            max_length=450,
            quality_tokens=["masterpiece", "best quality", "highly detailed"],
            style_tokens=["artistic", "stylized", "creative"],
        ),
        "ltx_video": PromptTemplate(
            model_name="ltx_video",
            structure="{description}, {camera}, {quality}",
            max_length=300,
            quality_tokens=["high quality", "detailed"],
            style_tokens=["clean", "professional"],
        ),
        "text2video_zero": PromptTemplate(
            model_name="text2video_zero",
            structure="{description}, {style}, {quality}",
            max_length=350,
            quality_tokens=["high quality", "detailed", "sharp focus"],
            style_tokens=["trending on artstation", "8k"],
        ),
    }
    
    # Default negative prompts per model
    DEFAULT_NEGATIVES = {
        "mochi_1": "blurry, low quality, distorted, deformed, ugly, static, no motion, watermark, text, logo",
        "cogvideox": "blurry, low quality, distorted, choppy motion, flickering, watermark, text",
        "hunyuan": "low quality, blurry, realistic, photorealistic, watermark, text, deformed",
        "ltx_video": "blurry, low quality, distorted, artifacts, watermark, text, logo",
        "text2video_zero": "blurry, low quality, distorted, deformed, ugly, watermark, text, out of frame",
    }
    
    # Camera motion vocabulary
    CAMERA_VOCABULARY = {
        "static": "static camera, locked off shot, still frame",
        "pan_left": "smooth camera pan to the left, horizontal movement",
        "pan_right": "smooth camera pan to the right, horizontal movement",
        "tilt_up": "camera tilts upward, vertical pan up",
        "tilt_down": "camera tilts downward, vertical pan down",
        "dolly_in": "camera dollies in, push in, moving closer to subject",
        "dolly_out": "camera dollies out, pull back, moving away from subject",
        "zoom_in": "slow zoom in, push in on subject",
        "zoom_out": "slow zoom out, revealing wider view",
        "tracking": "tracking shot, camera follows subject, parallel movement",
        "crane_up": "crane shot moving upward, rising shot",
        "crane_down": "crane shot moving downward, descending shot",
        "handheld": "handheld camera, slight organic movement, documentary style",
        "steadicam": "smooth steadicam shot, fluid movement, following action",
        "orbit": "camera orbits around subject, 360 degree movement",
        "aerial": "aerial view, drone shot, overhead perspective",
    }
    
    # Lighting vocabulary
    LIGHTING_VOCABULARY = {
        "natural": "natural lighting, daylight",
        "golden_hour": "golden hour lighting, warm sunset tones, soft shadows",
        "blue_hour": "blue hour lighting, cool twilight tones",
        "dramatic": "dramatic lighting, high contrast, chiaroscuro",
        "soft": "soft diffused lighting, even illumination",
        "hard": "hard lighting, sharp shadows, high contrast",
        "rim": "rim lighting, backlit, silhouette edges",
        "neon": "neon lighting, cyberpunk aesthetic, colorful glow",
        "studio": "professional studio lighting, three-point setup",
        "low_key": "low key lighting, dark mood, minimal fill",
        "high_key": "high key lighting, bright and airy, minimal shadows",
        "volumetric": "volumetric lighting, god rays, atmospheric",
    }
    
    # Emotional tone to visual descriptors
    TONE_VOCABULARY = {
        "dramatic": "dramatic, intense, powerful, high contrast",
        "mysterious": "mysterious, atmospheric, moody, enigmatic",
        "joyful": "bright, vibrant, cheerful, warm colors",
        "sad": "melancholic, muted colors, somber mood",
        "tense": "tense, suspenseful, dark undertones",
        "peaceful": "serene, calm, tranquil, soft tones",
        "energetic": "dynamic, vibrant, fast-paced, bold colors",
        "romantic": "soft, warm, intimate, dreamy",
        "epic": "epic, grand, sweeping, majestic",
        "nostalgic": "vintage, warm tones, soft focus, nostalgic",
    }
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the prompt engine.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config
        self.prompt_config = config.get("prompt_engineering", {})
        
        # Load custom camera/lighting vocabularies if provided
        if "camera_motions" in self.prompt_config:
            self.CAMERA_VOCABULARY.update(self.prompt_config["camera_motions"])
        if "lighting_styles" in self.prompt_config:
            self.LIGHTING_VOCABULARY.update(self.prompt_config["lighting_styles"])
        
        # Load negative prompts from config
        if "negative_prompts" in self.prompt_config:
            self.DEFAULT_NEGATIVES.update(self.prompt_config["negative_prompts"])
    
    def generate(
        self,
        model_name: str,
        description: str,
        camera_motion: str = "static",
        lighting: str = "natural",
        emotional_tone: str = "neutral",
        visual_elements: Optional[List[str]] = None,
        style_preset: Optional[str] = None,
        additional_tokens: Optional[List[str]] = None,
        negative_additions: Optional[List[str]] = None,
    ) -> EnhancedPrompt:
        """
        Generate an optimized prompt for a specific model.
        
        Args:
            model_name: Target model name
            description: Base description of the shot
            camera_motion: Camera motion type
            lighting: Lighting style
            emotional_tone: Emotional tone of the shot
            visual_elements: List of visual elements to include
            style_preset: Optional style preset name
            additional_tokens: Additional tokens to append
            negative_additions: Additional negative tokens
            
        Returns:
            EnhancedPrompt with main and negative prompts
        """
        template = self.TEMPLATES.get(model_name, self.TEMPLATES["ltx_video"])
        
        # Build components
        components = {}
        
        # Description (clean and enhance)
        components["description"] = self._enhance_description(description, model_name)
        
        # Camera motion
        components["camera"] = self.CAMERA_VOCABULARY.get(
            camera_motion, 
            self.CAMERA_VOCABULARY["static"]
        )
        
        # Lighting
        components["lighting"] = self.LIGHTING_VOCABULARY.get(
            lighting,
            self.LIGHTING_VOCABULARY["natural"]
        )
        
        # Mood/tone
        components["mood"] = self.TONE_VOCABULARY.get(
            emotional_tone,
            ""
        )
        
        # Style
        style_parts = list(template.style_tokens)
        if style_preset:
            preset_tokens = self._get_preset_tokens(style_preset)
            style_parts.extend(preset_tokens)
        if additional_tokens:
            style_parts.extend(additional_tokens)
        components["style"] = ", ".join(style_parts)
        
        # Style tags (for models like Hunyuan)
        components["style_tags"] = self._generate_style_tags(model_name, emotional_tone)
        
        # Quality tokens
        components["quality"] = ", ".join(template.quality_tokens)
        
        # Visual elements
        if visual_elements:
            components["elements"] = ", ".join(visual_elements[:5])
            components["description"] = f"{components['description']}, {components['elements']}"
        
        # Build main prompt
        main_prompt = template.format(**components)
        
        # Clean up prompt
        main_prompt = self._cleanup_prompt(main_prompt, template.max_length)
        
        # Build negative prompt
        base_negative = self.DEFAULT_NEGATIVES.get(
            model_name,
            self.DEFAULT_NEGATIVES["ltx_video"]
        )
        if negative_additions:
            negative_prompt = f"{base_negative}, {', '.join(negative_additions)}"
        else:
            negative_prompt = base_negative
        
        return EnhancedPrompt(
            main_prompt=main_prompt,
            negative_prompt=negative_prompt,
            model_name=model_name,
            tokens_used=len(main_prompt.split()),
            components=components,
            metadata={
                "camera_motion": camera_motion,
                "lighting": lighting,
                "emotional_tone": emotional_tone,
                "style_preset": style_preset,
            }
        )
    
    def _enhance_description(self, description: str, model_name: str) -> str:
        """
        Enhance description for specific model.
        
        Args:
            description: Original description
            model_name: Target model
            
        Returns:
            Enhanced description
        """
        # Remove common filler words
        filler_words = ["a", "an", "the", "is", "are", "was", "were", "be", "been"]
        words = description.split()
        enhanced_words = [w for w in words if w.lower() not in filler_words or len(words) < 10]
        
        enhanced = " ".join(enhanced_words)
        
        # Model-specific enhancements
        if model_name == "mochi_1":
            # Mochi prefers cinematic language
            enhanced = enhanced.replace("video of", "cinematic shot of")
            enhanced = enhanced.replace("showing", "revealing")
        
        elif model_name == "cogvideox":
            # CogVideoX likes clear, structured descriptions
            enhanced = enhanced.replace(",", ".")
            enhanced = re.sub(r'\s+', ' ', enhanced)
        
        elif model_name == "hunyuan":
            # Hunyuan responds well to artistic descriptors
            if "artistic" not in enhanced.lower():
                enhanced = f"artistic {enhanced}"
        
        return enhanced.strip()
    
    def _generate_style_tags(self, model_name: str, emotional_tone: str) -> str:
        """Generate style tags for models that support them."""
        if model_name != "hunyuan":
            return ""
        
        tags = []
        
        # Tone-based tags
        tone_tags = {
            "dramatic": ["cinematic", "dramatic lighting"],
            "mysterious": ["atmospheric", "moody"],
            "joyful": ["vibrant", "colorful"],
            "peaceful": ["serene", "soft"],
            "energetic": ["dynamic", "bold"],
        }
        
        if emotional_tone in tone_tags:
            tags.extend(tone_tags[emotional_tone])
        
        return ", ".join(tags)
    
    def _get_preset_tokens(self, preset_name: str) -> List[str]:
        """Get tokens from a style preset."""
        # Load presets from config if available
        presets_config = self.config.get("style_presets", {}).get("presets", {})
        
        if preset_name in presets_config:
            preset = presets_config[preset_name]
            tokens = preset.get("global_tokens", "").split(", ")
            return [t.strip() for t in tokens if t.strip()]
        
        return []
    
    def _cleanup_prompt(self, prompt: str, max_length: int) -> str:
        """Clean up and truncate prompt if necessary."""
        # Remove duplicate commas and spaces
        prompt = re.sub(r',\s*,', ',', prompt)
        prompt = re.sub(r'\s+', ' ', prompt)
        prompt = re.sub(r',\s*$', '', prompt)
        prompt = prompt.strip()
        
        # Remove empty segments
        parts = [p.strip() for p in prompt.split(',') if p.strip()]
        
        # Remove duplicates while preserving order
        seen = set()
        unique_parts = []
        for part in parts:
            part_lower = part.lower()
            if part_lower not in seen:
                seen.add(part_lower)
                unique_parts.append(part)
        
        prompt = ", ".join(unique_parts)
        
        # Truncate if too long
        if len(prompt) > max_length:
            # Try to cut at a comma
            truncated = prompt[:max_length]
            last_comma = truncated.rfind(',')
            if last_comma > max_length * 0.7:
                prompt = truncated[:last_comma]
            else:
                prompt = truncated
        
        return prompt
    
    def optimize_for_consistency(
        self,
        prompts: List[EnhancedPrompt],
        reference_prompt: Optional[EnhancedPrompt] = None,
    ) -> List[EnhancedPrompt]:
        """
        Optimize a list of prompts for visual consistency.
        
        Ensures common elements appear in all prompts.
        
        Args:
            prompts: List of prompts to optimize
            reference_prompt: Optional reference for style consistency
            
        Returns:
            Optimized prompts
        """
        if not prompts:
            return prompts
        
        # Find common elements across prompts
        all_components = [set(p.main_prompt.lower().split(", ")) for p in prompts]
        
        if len(all_components) > 1:
            # Find elements that appear in most prompts
            from collections import Counter
            all_elements = []
            for comp_set in all_components:
                all_elements.extend(comp_set)
            
            element_counts = Counter(all_elements)
            threshold = len(prompts) * 0.5
            
            common_elements = [
                elem for elem, count in element_counts.items()
                if count >= threshold
            ]
            
            # Add common elements to prompts that are missing them
            consistency_tokens = ", ".join(common_elements[:5])
        else:
            consistency_tokens = ""
        
        # If we have a reference, extract its style
        if reference_prompt:
            ref_style = reference_prompt.components.get("style", "")
            ref_quality = reference_prompt.components.get("quality", "")
        else:
            ref_style = ""
            ref_quality = ""
        
        # Optimize each prompt
        optimized = []
        for prompt in prompts:
            # Add consistency tokens if not present
            main = prompt.main_prompt
            
            if consistency_tokens and consistency_tokens not in main.lower():
                main = f"{main}, {consistency_tokens}"
            
            if ref_style and ref_style not in main.lower():
                main = f"{main}, {ref_style}"
            
            optimized.append(EnhancedPrompt(
                main_prompt=self._cleanup_prompt(main, 500),
                negative_prompt=prompt.negative_prompt,
                model_name=prompt.model_name,
                tokens_used=len(main.split()),
                components=prompt.components,
                metadata={**prompt.metadata, "consistency_optimized": True}
            ))
        
        return optimized
