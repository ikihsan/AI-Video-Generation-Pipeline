# Shots Output Directory

This directory stores generated video clips during pipeline execution.

## Structure

Each generation run creates a subdirectory:

```
shots/
├── project_20240115_143022/
│   ├── .state/
│   │   ├── shot_plan.json
│   │   ├── generation_state.json
│   │   └── consistency_state.json
│   ├── 001_001.mp4
│   ├── 001_002.mp4
│   ├── ...
│   ├── generation_report.json
│   └── final_output.mp4
```

## State Files

- `shot_plan.json`: Complete shot plan with model assignments
- `generation_state.json`: Progress state for resume capability
- `consistency_state.json`: Seed/reference tracking for visual consistency

## Cleanup

Intermediate clips are preserved for debugging. 
To clean up, delete project subdirectories after verifying final output.
