# Mikel Broström 🔥 BoxMOT 🧾 AGPL-3.0 license

from functools import partial
from math import isfinite
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from boxmot import TRACKERS
from boxmot.detectors import (default_imgsz, get_yolo_inferer,
                              is_ultralytics_model)
from boxmot.trackers.tracker_zoo import create_tracker
from boxmot.utils import TRACKER_CONFIGS
from boxmot.utils import logger as LOGGER
from boxmot.utils.checks import RequirementsChecker
from boxmot.utils.timing import TimingStats, wrap_tracker_reid

checker = RequirementsChecker()
checker.check_packages(("ultralytics", ))  # install

from ultralytics import YOLO
from boxmot.addons.occlusion.occlusion_state import OcclusionState

from boxmot.addons.occlusion.occlusion_logger import write_occlusion_log

from boxmot.addons.occlusion.occlusion_state import OcclusionState
from boxmot.addons.occlusion.occlusion_visuals import (
    draw_trajectory,
    draw_occlusion_text,
)
from boxmot.addons.occlusion.occlusion_config import (
    MIN_OCCLUSION_FRAMES,
    MAX_OCCLUSION_FRAMES,
    MAX_OCCLUSIONS_TO_DRAW,
)

from boxmot.addons.occlusion.occlusion_visuals import draw_occlusion_panel

from boxmot.addons.prediction.behavior_predictor import BehaviorPredictor
from boxmot.addons.prediction.prediction_logger import PredictionLogger
from boxmot.addons.prediction.prediction_config import (
    PREDICTION_INTERVAL,
    ENABLE_PREDICTION,
)

from boxmot.addons.planning.risk_assessor import RiskAssessor
from boxmot.addons.planning.planning_logger import PlanningLogger
from boxmot.addons.planning.planning_config import ENABLE_PLANNING
from boxmot.addons.visual.telemetry_hud import (
    draw_lane_guides,
    draw_vehicle_badges,
    draw_telemetry_panel,
)


def resolve_export_fps(source: str, override: Optional[float], stride: int) -> float:
    """Keep the exported duration for constant-rate local source videos."""
    if override is not None:
        if not isfinite(override) or override <= 0:
            raise ValueError("Export FPS must be finite and greater than zero.")
        return override
    if stride < 1:
        raise ValueError("Video stride must be at least 1.")
    if Path(source).is_file():
        capture = cv2.VideoCapture(source)
        try:
            if capture.isOpened():
                fps = capture.get(cv2.CAP_PROP_FPS)
                if isfinite(fps) and fps > 0:
                    return fps / stride
        finally:
            capture.release()
    LOGGER.warning("Source FPS unavailable; using 30 FPS for export. Set --fps to override.")
    return 30.0


class VideoWriter:
    """Handles video writing for tracking results."""
    
    def __init__(self, output_path, fps=30):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.writer = None
        self.frame_size = None
    
    def write(self, frame):
        """Write a frame to the video."""
        if self.writer is None:
            h, w = frame.shape[:2]
            self.frame_size = (w, h)
            # Try native Windows Media Foundation H264 first for browser compatibility
            fourcc = cv2.VideoWriter_fourcc(*'H264')
            self.writer = cv2.VideoWriter(
                str(self.output_path), cv2.CAP_MSMF, fourcc, self.fps, self.frame_size
            )
            if not self.writer.isOpened():
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                self.writer = cv2.VideoWriter(
                    str(self.output_path), fourcc, self.fps, self.frame_size
                )
            LOGGER.opt(colors=True).info(f"<bold>Saving video to:</bold> <cyan>{self.output_path}</cyan>")
        
        self.writer.write(frame)
    
    def release(self):
        """Release the video writer."""
        if self.writer is not None:
            self.writer.release()
            LOGGER.opt(colors=True).info(f"<bold>Video saved:</bold> <cyan>{self.output_path}</cyan>")


def on_predict_start(predictor, args, timing_stats=None):
    """
    Initialize trackers for object tracking during prediction.
    
    Args:
        predictor (object): The predictor object to initialize trackers for.
        args: CLI arguments containing tracking configuration.
        timing_stats: Optional TimingStats for ReID timing instrumentation.
    """
    assert args.tracking_method in TRACKERS, \
        f"'{args.tracking_method}' is not supported. Supported ones are {TRACKERS}"

    tracking_config = TRACKER_CONFIGS / (args.tracking_method + '.yaml')
    trackers = []
    # Ensure at least 1 tracker is created (bs might be 0 for some sources)
    batch_size = max(1, predictor.dataset.bs)
    for i in range(batch_size):
        tracker = create_tracker(
            args.tracking_method,
            tracking_config,
            args.reid_model,
            predictor.device,
            args.half,
            args.per_class,
        )
        # set target_id if user passed it
        if args.target_id is not None:
            tracker.target_id = args.target_id
        
        # Wrap ReID model for timing instrumentation
        if timing_stats is not None:
            wrap_tracker_reid(tracker, timing_stats)
        
        trackers.append(tracker)

    predictor.trackers = trackers
    predictor.custom_args = args  # Store for later use
    predictor.occlusion_events = []
    predictor.track_risk_info = {}
    # Initialize occlusion state if addon enabled
    if getattr(args, "enable_occlusion_addon", False):
        predictor.occlusion_state = OcclusionState(
            missing_threshold=MIN_OCCLUSION_FRAMES,
            max_occlusion_frames=MAX_OCCLUSION_FRAMES,
        )

    # Lane state is required by lane validation and the behavior predictor.
    from boxmot.addons.lane_validation.lane_state import LaneState
    predictor.lane_state = LaneState()

    # ----------------------------------------------------
     


def plot_trajectories(predictor, timing_stats=None, video_writer=None):
    """
    Callback to run tracking update, behavior prediction, risk planning,
    and plot rich telemetry HUD overlays on each frame.
    """

    # frame counter
    if not hasattr(predictor, "_frame_index"):
        predictor._frame_index = 0

    # Initialize prediction modules (once)
    if ENABLE_PREDICTION and not hasattr(predictor, "behavior_predictor"):
        predictor.behavior_predictor = BehaviorPredictor()
        predictor.prediction_logger = PredictionLogger(predictor.save_dir)

    # Initialize planning modules (once)
    if ENABLE_PLANNING and not hasattr(predictor, "risk_assessor"):
        predictor.risk_assessor = RiskAssessor()
        predictor.planning_logger = PlanningLogger(predictor.save_dir)

    # Ensure tracking state dicts exist
    if not hasattr(predictor, "track_risk_info"):
        predictor.track_risk_info = {}
    if not hasattr(predictor, "occlusion_events"):
        predictor.occlusion_events = []

    # safety check
    if not hasattr(predictor, "trackers") or not predictor.trackers:
        return

    for i, result in enumerate(predictor.results):
        if i >= len(predictor.trackers):
            continue

        tracker = predictor.trackers[i]
        img = result.orig_img
        dets = result.boxes.data.cpu().numpy() if result.boxes is not None else []

        # timing
        if timing_stats:
            timing_stats.reset_frame_reid()
            timing_stats.start_tracking()

        tracks = tracker.update(dets, img)

        current_vehicle_states = {}

        # -------- LANE ASSIGNMENT & VALIDATION --------
        from boxmot.addons.lane_validation.lane_assigner import assign_lane_id
        from boxmot.addons.lane_validation.lane_validator import validate_lane_transition

        lane_jump_tracks = set()
        if tracks is not None and len(tracks) > 0 and hasattr(predictor, "lane_state"):
            img_h, img_w = img.shape[:2]
            frame_idx = predictor._frame_index

            for t in tracks:
                x1, y1, x2, y2, track_id = map(int, t[:5])
                cx = (x1 + x2) // 2

                lane_id = assign_lane_id(cx, img_w)
                predictor.lane_state.update(
                    track_id=track_id,
                    lane_id=lane_id,
                    frame_idx=frame_idx
                )

                prev_lane = predictor.lane_state.get_previous_lane(track_id)
                curr_lane = predictor.lane_state.get_current_lane(track_id)

                event = validate_lane_transition(track_id, prev_lane, curr_lane)
                if event == "LANE_JUMP":
                    lane_jump_tracks.add(track_id)

                # Lazy init logger
                if not hasattr(predictor, "lane_logger"):
                    from boxmot.addons.lane_validation.lane_logger import LaneEventLogger
                    predictor.lane_logger = LaneEventLogger(predictor.save_dir)

                predictor.lane_logger.log(
                    frame=predictor._frame_index,
                    track_id=track_id,
                    prev_lane=prev_lane,
                    curr_lane=curr_lane,
                    event_type=event
                )

        # -------- BEHAVIOR PREDICTION & RISK PLANNING --------
        if tracks is not None and len(tracks) > 0:
            frame_idx = predictor._frame_index

            for t in tracks:
                x1, y1, x2, y2, track_id = map(int, t[:5])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                # Compute speed
                speed = 0.0
                if hasattr(predictor, "occlusion_state"):
                    prev_pos = predictor.occlusion_state.last_positions.get(track_id)
                    if prev_pos is not None:
                        px, py = prev_pos
                        speed = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5

                curr_lane = predictor.lane_state.get_current_lane(track_id) if hasattr(predictor, "lane_state") else 0
                prev_lane = predictor.lane_state.get_previous_lane(track_id) if hasattr(predictor, "lane_state") else None

                # Compute prediction if interval met or not yet cached
                run_pred = (frame_idx % PREDICTION_INTERVAL == 0) or (track_id not in predictor.track_risk_info)
                if ENABLE_PREDICTION and hasattr(predictor, "behavior_predictor") and run_pred:
                    probs = predictor.behavior_predictor.predict(
                        track_id=track_id,
                        curr_lane=curr_lane,
                        prev_lane=prev_lane,
                        speed=speed,
                    )
                    predictor.prediction_logger.log(
                        frame=frame_idx,
                        track_id=track_id,
                        probs=probs,
                    )

                    behavior = max(probs, key=probs.get)
                    risk_level = "LOW"
                    advisory = "Maintain speed"

                    if ENABLE_PLANNING and hasattr(predictor, "risk_assessor"):
                        risk_level, advisory = predictor.risk_assessor.assess(probs)
                        predictor.planning_logger.log(
                            frame=frame_idx,
                            track_id=track_id,
                            risk_level=risk_level,
                            advisory=advisory,
                        )

                    predictor.track_risk_info[track_id] = {
                        "behavior": behavior,
                        "risk_level": risk_level,
                        "advisory": advisory,
                    }

                # Retrieve active risk info
                risk_info = predictor.track_risk_info.get(
                    track_id,
                    {"behavior": "KEEP_LANE", "risk_level": "LOW", "advisory": "Maintain speed"}
                )

                current_vehicle_states[track_id] = {
                    "bbox": (x1, y1, x2, y2),
                    "lane": curr_lane if curr_lane is not None else 0,
                    "speed": round(speed, 1),
                    "behavior": risk_info["behavior"],
                    "risk_level": risk_info["risk_level"],
                    "advisory": risk_info["advisory"],
                    "is_jump": (track_id in lane_jump_tracks),
                }

        # ---- FRAME-WISE LOGGING ----
        n_tracks = len(tracks) if tracks is not None else 0
        LOGGER.info(
            f"Frame {predictor._frame_index} | Active IDs: {n_tracks}"
        )

        # ---------------- OCCLUSION ADDON (BUFFERED IN MEMORY) ----------------
        if predictor.custom_args.enable_occlusion_addon:
            visible_ids = set()

            if tracks is not None:
                for t in tracks:
                    x1, y1, x2, y2, tid = map(int, t[:5])
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                    reappeared = predictor.occlusion_state.update_visible(tid, (cx, cy))
                    if reappeared:
                        predictor.occlusion_events.append({
                            "frame": predictor._frame_index,
                            "track_id": tid,
                            "status": "reappeared",
                        })

                    visible_ids.add(tid)

                    # draw trajectory
                    draw_trajectory(
                        img,
                        predictor.occlusion_state.trajectories[tid]
                    )

            # mark missed
            for tid in list(predictor.occlusion_state.last_positions.keys()):
                if tid not in visible_ids:
                    occlusion_started = predictor.occlusion_state.mark_missed(tid)
                    if occlusion_started:
                        predictor.occlusion_events.append({
                            "frame": predictor._frame_index,
                            "track_id": tid,
                            "status": "occluded",
                        })

            for tid in predictor.occlusion_state.expire_stale_tracks():
                predictor.occlusion_events.append({
                    "frame": predictor._frame_index,
                    "track_id": tid,
                    "status": "expired",
                })

        if timing_stats:
            timing_stats.end_tracking()

        # base plotting (disable default trajs if occlusion addon is drawing them)
        show_traj = False if predictor.custom_args.enable_occlusion_addon else predictor.custom_args.show_trajectories

        # Save cropped detections
        if predictor.custom_args.save_crop:
            save_path = Path(predictor.save_dir) / "crops"
            for t in tracks:
                x1, y1, x2, y2, track_id = map(int, t[:5])
                crop = img[y1:y2, x1:x2]
                cv2.imwrite(str(save_path / f"{predictor._frame_index}_{track_id}.jpg"), crop)

        result.orig_img = tracker.plot_results(
            img,
            show_traj,
            show_lost=predictor.custom_args.show_lost
        )

        # -------- TELEMETRY & HUD OVERLAYS --------
        if predictor.custom_args.enable_occlusion_addon:
            # 1. Subtle Lane Guide Lines
            from boxmot.addons.lane_validation.lane_config import NUM_LANES
            draw_lane_guides(result.orig_img, num_lanes=NUM_LANES)

            # 2. Risk Color-Coded Vehicle Badges
            draw_vehicle_badges(result.orig_img, current_vehicle_states)

            # 3. Telemetry Glassmorphism Panel
            MAX_PANEL_MISSING_FRAMES = 30
            active_occluded = [
                tid for tid, missed in predictor.occlusion_state.missed_counts.items()
                if predictor.occlusion_state.is_occluded(tid) and missed <= MAX_PANEL_MISSING_FRAMES
            ]
            high_risk_count = sum(1 for s in current_vehicle_states.values() if s.get("risk_level") == "HIGH")

            draw_telemetry_panel(
                result.orig_img,
                frame_idx=predictor._frame_index,
                active_count=n_tracks,
                occluded_ids=active_occluded,
                high_risk_count=high_risk_count,
            )

        if video_writer:
            video_writer.write(result.orig_img)

        if predictor.custom_args.show:
            cv2.imshow("BoxMOT", result.orig_img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                predictor.custom_args._user_quit = True

    predictor._frame_index += 1




def setup_yolox_model(predictor, args, yolo_model_instance):
    """
    Setup YOLOX model by replacing the predictor's model with our custom inferer.
    Called via on_predict_start callback.
    
    Args:
        predictor: The Ultralytics predictor object.
        args: CLI arguments.
        yolo_model_instance: The YoloXStrategy instance to use.
    """
    # Replace the YOLO model with our custom inferer
    predictor.model = yolo_model_instance

    # Override preprocess and postprocess for non-ultralytics models
    predictor.preprocess = lambda imgs: yolo_model_instance.preprocess(im=imgs)
    predictor.postprocess = lambda preds, im, im0s: yolo_model_instance.postprocess(
        preds=preds, im=im, im0s=im0s
    )


@torch.no_grad()
def main(args):
    """
    Run tracking using the integrated Ultralytics workflow.
    
    Args:
        args: Arguments from CLI (SimpleNamespace from cli.py)
    """
    # Print tracking pipeline header (blue palette)
    LOGGER.info("")
    LOGGER.opt(colors=True).info("<blue>" + "="*60 + "</blue>")
    LOGGER.opt(colors=True).info("<bold><cyan>🎯 BoxMOT Tracking Pipeline</cyan></bold>")
    LOGGER.opt(colors=True).info("<blue>" + "="*60 + "</blue>")
    LOGGER.opt(colors=True).info(f"<bold>Detector:</bold>  <cyan>{args.yolo_model}</cyan>")
    LOGGER.opt(colors=True).info(f"<bold>ReID:</bold>      <cyan>{args.reid_model}</cyan>")
    LOGGER.opt(colors=True).info(f"<bold>Tracker:</bold>   <cyan>{args.tracking_method}</cyan>")
    LOGGER.opt(colors=True).info(f"<bold>Source:</bold>    <cyan>{args.source}</cyan>")
    LOGGER.opt(colors=True).info("<blue>" + "="*60 + "</blue>")
    
    # Set default image size based on model type
    if args.imgsz is None:
        args.imgsz = default_imgsz(args.yolo_model)
    
    # Initialize timing stats
    timing_stats = TimingStats()
    
    # Initialize video writer if saving is enabled
    args.save_dir = Path(args.project) / args.name if args.project else Path("runs/track/exp")
    if args.save_crop:
        (args.save_dir / "crops").mkdir(parents=True, exist_ok=True)

    video_writer = None
    if getattr(args, "save", False):
        args.save_dir.mkdir(parents=True, exist_ok=True)
        source_stem = Path(args.source).stem if args.source else "tracked"
        save_video_path = args.save_dir / f"{source_stem}_tracked.mp4"
        export_fps = resolve_export_fps(args.source, args.fps, args.vid_stride)
        video_writer = VideoWriter(save_video_path, fps=export_fps)

    
    # Initialize YOLO model (use placeholder if non-ultralytics model)
    yolo = YOLO(
        args.yolo_model if is_ultralytics_model(args.yolo_model) else "yolov8n.pt",
    )

    # Add callbacks for tracker initialization and trajectory plotting
    # Pass args, timing_stats and video_writer through partial to make them available in callbacks
    yolo.add_callback("on_predict_start", partial(on_predict_start, args=args, timing_stats=timing_stats))
    yolo.add_callback("on_predict_postprocess_end", partial(plot_trajectories, timing_stats=timing_stats, video_writer=video_writer))
    
    # Add callback to start frame timing
    yolo.add_callback("on_predict_batch_start", lambda p: timing_stats.start_frame())

    # Handle non-ultralytics models (e.g., YOLOX)
    # We need to setup the model replacement via callback since predictor
    # doesn't exist until predict() is called
    yolox_model = None
    if not is_ultralytics_model(args.yolo_model):
        # Create the YOLOX model inferer - will be setup in callback
        m = get_yolo_inferer(args.yolo_model)
        
        # Define a callback that will setup YOLOX when predictor is ready
        def setup_yolox_callback(predictor):
            nonlocal yolox_model
            yolox_model = m(
                model=args.yolo_model,
                device=predictor.device,
                args=predictor.args,
            )
            setup_yolox_model(predictor, args, yolox_model)
        
        # Add the setup callback - it will run on_predict_start
        yolo.add_callback("on_predict_start", setup_yolox_callback)
        
        # Add callback to save image paths for further processing
        def update_paths_callback(predictor):
            if yolox_model is not None:
                yolox_model.update_im_paths(predictor)
        yolo.add_callback("on_predict_batch_start", update_paths_callback)

    # Use predict() instead of track() to avoid Ultralytics' default tracking callbacks
    results = yolo.predict(
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        agnostic_nms=args.agnostic_nms,
        show=False,
        stream=True,
        device=args.device,
        show_conf=args.show_conf,
        save_txt=args.save_txt,
        show_labels=args.show_labels,
        save=False,  # We handle video saving ourselves with tracking overlays
        verbose=args.verbose,
        exist_ok=args.exist_ok,
        project=args.project,
        name=args.name,
        classes=args.classes,
        imgsz=args.imgsz,
        vid_stride=args.vid_stride,
        line_width=args.line_width,
        save_crop=args.save_crop,
    )

    # Initialize quit flag
    args._user_quit = False
    
    # Iterate through results to run the tracking pipeline
    try:
        for result in results:
            # Check if user requested quit
            if args._user_quit:
                break
                
            # Record Ultralytics timing from result.speed (populated after yield)
            if hasattr(result, 'speed') and result.speed:
                timing_stats.totals['preprocess'] += result.speed.get('preprocess', 0) or 0
                timing_stats.totals['inference'] += result.speed.get('inference', 0) or 0
                timing_stats.totals['postprocess'] += result.speed.get('postprocess', 0) or 0
    except KeyboardInterrupt:
        pass  # Handle Ctrl+C gracefully
    finally:
        # Release video writer
        if video_writer is not None:
            video_writer.release()
        # Keep occlusion events beside this run's prediction and planning logs.
        predictor = yolo.predictor
        if (args.enable_occlusion_addon and predictor is not None
                and hasattr(predictor, "occlusion_events")):
            path = write_occlusion_log(Path(predictor.save_dir), predictor.occlusion_events)
            LOGGER.info(f"Saved {len(predictor.occlusion_events)} occlusion events to {path}")
        # Always print timing summary when done
        timing_stats.print_summary()
        # Clean up windows
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit("Run via CLI: boxmot track [options]")
