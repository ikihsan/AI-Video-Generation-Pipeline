# AI Video Generation Pipeline

A production-grade, modular system for generating long-form AI videos from scripts.

## Features

- **Multi-Model Support**: Mochi-1, CogVideoX, Hunyuan, LTX Video, Text2Video-Zero
- **Intelligent Routing**: Automatic model selection based on shot characteristics
- **Visual Consistency**: Seed reuse, reference frames, color matching
- **Script-to-Video**: Parse scripts into shots with duration, camera motion, tone
- **Post-Processing**: Frame interpolation, upscaling, color correction, stitching
- **Resume Support**: Continue from any point after interruption
- **Config-Driven**: All parameters adjustable via YAML

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Preview shot plan
python main.py preview scripts/example_script.json

# Generate video
python main.py generate scripts/example_script.json
```

## Project Structure

```
video_pipeline/
├── main.py                    # Entry point
├── requirements.txt           # Dependencies
├── configs/
│   ├── default_config.yaml   # Main configuration
│   └── style_presets.yaml    # Visual style presets
├── scripts/
│   ├── parser.py             # Script parsing
│   ├── shot_planner.py       # Shot planning & model routing
│   └── example_script.json   # Example script
├── models/
│   ├── base_model.py         # Base model interface
│   ├── model_registry.py     # Model management
│   ├── mochi_model.py        # Mochi-1 implementation
│   ├── cogvideo_model.py     # CogVideoX implementation
│   ├── hunyuan_model.py      # Hunyuan implementation
│   ├── ltx_model.py          # LTX Video implementation
│   └── text2video_zero_model.py  # Text2Video-Zero
├── prompts/
│   ├── prompt_engine.py      # Prompt optimization
│   └── consistency.py        # Visual consistency
├── generators/
│   ├── generator.py          # Generation orchestration
│   └── clip_manager.py       # Clip handling
└── outputs/
    ├── processor.py          # Post-processing orchestration
    ├── stitcher.py           # Video concatenation
    ├── color_correction.py   # Color matching
    ├── upscaler.py           # Resolution enhancement
    └── frame_interpolation.py # FPS enhancement
```

## Configuration

Edit `configs/default_config.yaml` to customize:

- **Video Settings**: Resolution, FPS, codec, quality
- **Model Settings**: Enable/disable models, inference steps, guidance
- **Routing Weights**: How models are selected per shot type
- **Post-Processing**: Upscaling, interpolation, color correction
- **Memory**: CPU offload, attention slicing, VAE slicing

## Script Format

Scripts can be JSON or YAML:

```json
{
  "metadata": {
    "title": "My Video",
    "duration_target_seconds": 120,
    "style_preset": "cinematic_drama"
  },
  "scenes": [
    {
      "scene_id": "scene_001",
      "title": "Opening",
      "shots": [
        {
          "shot_id": "001_001",
          "duration_seconds": 5,
          "description": "Dramatic sunset over the city",
          "camera_motion": "dolly_in",
          "emotional_tone": "dramatic",
          "model_override": null
        }
      ]
    }
  ]
}
```

## Model Selection

Models are automatically selected based on:

| Model | Best For |
|-------|----------|
| Mochi-1 | Cinematic realism, character closeups |
| CogVideoX | Long continuous shots, landscapes |
| Hunyuan | Stylized content, UI animations |
| LTX Video | Quick filler shots, transitions |
| Text2Video-Zero | Logo animation, image-to-video |

Override per shot with `"model_override": "model_name"`.

## Consistency Features

1. **Seed Reuse**: Same seed generates similar visuals
2. **Reference Frames**: Use previous shot's last frame as reference
3. **Color Matching**: Histogram matching across clips
4. **Character Consistency**: IP-Adapter support for character appearance

## Post-Processing

1. **Frame Interpolation**: RIFE or FFmpeg minterpolate
2. **Upscaling**: Real-ESRGAN or Lanczos
3. **Color Correction**: Histogram matching, LUT application
4. **Stitching**: FFmpeg concat with optional transitions

## Requirements

- Python 3.10+
- CUDA-capable GPU (24GB+ VRAM recommended)
- FFmpeg installed and in PATH
- ~100GB storage for models

## Resume from Failure

The pipeline saves state automatically. To resume:

```bash
python main.py generate scripts/my_script.json --resume
```

## License

MIT License - See LICENSE file
