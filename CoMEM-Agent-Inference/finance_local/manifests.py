"""Workflow manifest normalization for finance demos and video capture."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


@dataclass
class WorkflowManifestStep:
    index: int
    timestamp: str
    screenshot_path: str
    candidate_action: str
    extracted_visible_text: str
    review_status: str = "pending"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WorkflowManifest:
    task_id: str
    source_type: str
    review_status: str
    steps: List[WorkflowManifestStep]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "source_type": self.source_type,
            "review_status": self.review_status,
            "metadata": self.metadata,
            "steps": [step.to_dict() for step in self.steps],
        }


def normalize_structured_replay(replay_payload: Dict[str, Any]) -> WorkflowManifest:
    steps = []
    for index, step in enumerate(replay_payload.get("steps", []), start=1):
        steps.append(
            WorkflowManifestStep(
                index=index,
                timestamp=step.get("timestamp", ""),
                screenshot_path=step.get("screenshot_path", ""),
                candidate_action=step.get("candidate_action") or step.get("action", "observe"),
                extracted_visible_text=step.get("extracted_visible_text") or step.get("visible_text", ""),
                review_status="approved",
                metadata={
                    "source_action": step.get("action"),
                    "raw_step": step,
                },
            )
        )
    return WorkflowManifest(
        task_id=replay_payload.get("task_id", "structured-replay"),
        source_type="structured_replay",
        review_status="approved",
        steps=steps,
        metadata={
            "raw_payload_type": type(replay_payload).__name__,
        },
    )


def save_workflow_manifest(manifest: WorkflowManifest, path: Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
    return path


def load_workflow_manifest(path: Path, require_review: bool = False) -> WorkflowManifest:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    manifest = WorkflowManifest(
        task_id=payload["task_id"],
        source_type=payload["source_type"],
        review_status=payload.get("review_status", "pending"),
        metadata=payload.get("metadata", {}),
        steps=[
            WorkflowManifestStep(
                index=step["index"],
                timestamp=step.get("timestamp", ""),
                screenshot_path=step.get("screenshot_path", ""),
                candidate_action=step.get("candidate_action", "observe"),
                extracted_visible_text=step.get("extracted_visible_text", ""),
                review_status=step.get("review_status", "pending"),
                metadata=step.get("metadata", {}),
            )
            for step in payload.get("steps", [])
        ],
    )
    if require_review and manifest.review_status != "approved":
        raise ValueError("Workflow manifest review is required before execution.")
    return manifest


def _list_frame_paths(video_input_path: Path) -> List[Path]:
    if video_input_path.is_dir():
        return sorted(
            [
                path
                for path in video_input_path.iterdir()
                if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
            ]
        )

    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise ValueError(
            "Video file extraction requires opencv-python-headless, or pass a directory of extracted frames."
        ) from exc

    capture = cv2.VideoCapture(str(video_input_path))
    if not capture.isOpened():
        raise ValueError("Could not open video input: {}".format(video_input_path))

    extracted_dir = video_input_path.parent / (video_input_path.stem + "_frames")
    extracted_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = []
    frame_index = 0
    success, frame = capture.read()
    while success:
        frame_index += 1
        if frame_index % 15 == 1:
            frame_path = extracted_dir / "{:04d}.png".format(frame_index)
            cv2.imwrite(str(frame_path), frame)
            frame_paths.append(frame_path)
        success, frame = capture.read()
    capture.release()
    return frame_paths


def extract_candidate_manifest_from_video(
    video_input_path: Path,
    provider: Optional[Any] = None,
) -> WorkflowManifest:
    video_input_path = Path(video_input_path)
    frame_paths = _list_frame_paths(video_input_path)
    if not frame_paths:
        raise ValueError("No frames were available for manifest extraction.")

    if provider is not None and hasattr(provider, "extract_video_steps"):
        candidate_steps = provider.extract_video_steps(frame_paths)
    else:
        candidate_steps = [
            {
                "candidate_action": "review_frame",
                "extracted_visible_text": frame_path.stem,
                "screenshot_path": str(frame_path),
                "timestamp": "",
            }
            for frame_path in frame_paths
        ]

    steps = []
    for index, step in enumerate(candidate_steps, start=1):
        steps.append(
            WorkflowManifestStep(
                index=index,
                timestamp=step.get("timestamp", ""),
                screenshot_path=step.get("screenshot_path", str(frame_paths[index - 1])),
                candidate_action=step.get("candidate_action", "review_frame"),
                extracted_visible_text=step.get("extracted_visible_text", ""),
                review_status="pending",
                metadata=step.get("metadata", {}),
            )
        )

    return WorkflowManifest(
        task_id=video_input_path.stem,
        source_type="video_capture",
        review_status="pending",
        steps=steps,
        metadata={
            "source_path": str(video_input_path),
            "frame_count": len(frame_paths),
        },
    )
