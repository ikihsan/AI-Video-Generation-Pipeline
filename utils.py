"""
Video Pipeline Utilities
Common operations for maintenance and debugging.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def get_gpu_info() -> Dict[str, Any]:
    """Get GPU information."""
    try:
        import torch
        if not torch.cuda.is_available():
            return {"available": False, "reason": "CUDA not available"}
        
        return {
            "available": True,
            "device_count": torch.cuda.device_count(),
            "current_device": torch.cuda.current_device(),
            "device_name": torch.cuda.get_device_name(0),
            "total_memory_gb": torch.cuda.get_device_properties(0).total_memory / (1024**3),
            "allocated_memory_gb": torch.cuda.memory_allocated(0) / (1024**3),
            "cached_memory_gb": torch.cuda.memory_reserved(0) / (1024**3),
        }
    except ImportError:
        return {"available": False, "reason": "PyTorch not installed"}


def clear_gpu_cache() -> bool:
    """Clear GPU cache."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            print("GPU cache cleared")
            return True
        return False
    except Exception as e:
        print(f"Error clearing cache: {e}")
        return False


def list_outputs(output_dir: Path) -> List[Dict[str, Any]]:
    """List all generation outputs."""
    outputs = []
    
    for item in output_dir.iterdir():
        if item.is_dir() and not item.name.startswith('.'):
            report_file = item / "generation_report.json"
            final_video = None
            
            # Find final video
            for f in item.glob("*.mp4"):
                if not f.name.startswith("clip_"):
                    final_video = f
                    break
            
            info = {
                "name": item.name,
                "path": str(item),
                "has_report": report_file.exists(),
                "final_video": str(final_video) if final_video else None,
            }
            
            if report_file.exists():
                try:
                    report = json.loads(report_file.read_text())
                    info.update({
                        "completed_at": report.get("generated_at"),
                        "total_shots": report.get("statistics", {}).get("total_shots"),
                        "successful": report.get("statistics", {}).get("successful"),
                        "failed": report.get("statistics", {}).get("failed"),
                    })
                except Exception:
                    pass
            
            outputs.append(info)
    
    return sorted(outputs, key=lambda x: x.get("completed_at", ""), reverse=True)


def clean_temp_files(output_dir: Path, dry_run: bool = True) -> int:
    """Clean temporary files from output directory."""
    temp_patterns = [".temp_*", "temp", ".state"]
    cleaned = 0
    
    for pattern in temp_patterns:
        for item in output_dir.rglob(pattern):
            if item.is_dir():
                if dry_run:
                    print(f"Would remove: {item}")
                else:
                    shutil.rmtree(item)
                    print(f"Removed: {item}")
                cleaned += 1
    
    return cleaned


def verify_ffmpeg() -> Dict[str, Any]:
    """Verify FFmpeg installation and capabilities."""
    result = {
        "ffmpeg": False,
        "ffprobe": False,
        "encoders": [],
        "decoders": [],
    }
    
    # Check ffmpeg
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        result["ffmpeg"] = True
        result["ffmpeg_path"] = ffmpeg_path
        
        # Get encoders
        try:
            output = subprocess.run(
                ["ffmpeg", "-encoders"],
                capture_output=True, text=True, timeout=10
            )
            for line in output.stdout.split('\n'):
                if 'libx264' in line:
                    result["encoders"].append("libx264")
                if 'libx265' in line:
                    result["encoders"].append("libx265")
                if 'libvpx' in line:
                    result["encoders"].append("libvpx")
        except Exception:
            pass
    
    # Check ffprobe
    ffprobe_path = shutil.which("ffprobe")
    if ffprobe_path:
        result["ffprobe"] = True
        result["ffprobe_path"] = ffprobe_path
    
    return result


def estimate_generation_time(
    num_shots: int,
    avg_duration_per_shot: float = 60.0,  # seconds
    post_processing_factor: float = 0.2,
) -> Dict[str, float]:
    """Estimate total generation time."""
    generation_time = num_shots * avg_duration_per_shot
    post_time = generation_time * post_processing_factor
    total = generation_time + post_time
    
    return {
        "generation_minutes": generation_time / 60,
        "post_processing_minutes": post_time / 60,
        "total_minutes": total / 60,
        "total_hours": total / 3600,
    }


def main():
    parser = argparse.ArgumentParser(description="Video Pipeline Utilities")
    subparsers = parser.add_subparsers(dest="command")
    
    # GPU info
    subparsers.add_parser("gpu-info", help="Show GPU information")
    
    # Clear cache
    subparsers.add_parser("clear-cache", help="Clear GPU cache")
    
    # List outputs
    list_parser = subparsers.add_parser("list-outputs", help="List generation outputs")
    list_parser.add_argument("--dir", type=Path, default=Path("outputs"), help="Output directory")
    
    # Clean temp
    clean_parser = subparsers.add_parser("clean-temp", help="Clean temporary files")
    clean_parser.add_argument("--dir", type=Path, default=Path("outputs"), help="Output directory")
    clean_parser.add_argument("--execute", action="store_true", help="Actually delete (default is dry run)")
    
    # Verify FFmpeg
    subparsers.add_parser("verify-ffmpeg", help="Verify FFmpeg installation")
    
    # Estimate time
    est_parser = subparsers.add_parser("estimate-time", help="Estimate generation time")
    est_parser.add_argument("shots", type=int, help="Number of shots")
    est_parser.add_argument("--avg-time", type=float, default=60, help="Avg seconds per shot")
    
    args = parser.parse_args()
    
    if args.command == "gpu-info":
        info = get_gpu_info()
        print(json.dumps(info, indent=2))
        
    elif args.command == "clear-cache":
        clear_gpu_cache()
        
    elif args.command == "list-outputs":
        outputs = list_outputs(args.dir)
        for out in outputs:
            status = "✓" if out.get("final_video") else "○"
            print(f"{status} {out['name']}")
            if out.get("completed_at"):
                print(f"  Completed: {out['completed_at']}")
            if out.get("total_shots"):
                print(f"  Shots: {out['successful']}/{out['total_shots']} successful")
            if out.get("final_video"):
                print(f"  Output: {out['final_video']}")
            print()
            
    elif args.command == "clean-temp":
        count = clean_temp_files(args.dir, dry_run=not args.execute)
        if args.execute:
            print(f"Cleaned {count} temporary items")
        else:
            print(f"Would clean {count} items. Use --execute to actually delete.")
            
    elif args.command == "verify-ffmpeg":
        result = verify_ffmpeg()
        print(json.dumps(result, indent=2))
        
    elif args.command == "estimate-time":
        estimate = estimate_generation_time(args.shots, args.avg_time)
        print(f"Estimated time for {args.shots} shots:")
        print(f"  Generation: {estimate['generation_minutes']:.1f} minutes")
        print(f"  Post-processing: {estimate['post_processing_minutes']:.1f} minutes")
        print(f"  Total: {estimate['total_minutes']:.1f} minutes ({estimate['total_hours']:.1f} hours)")
        
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
