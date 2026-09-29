# boxmot/boxmot/addons/occlusion/occlusion_state.py

from collections import defaultdict, deque


class OcclusionState:
    """Track explicit occlusion state transitions for each tracker ID."""

    def __init__(self, missing_threshold=8, max_occlusion_frames=30, trajectory_len=15):
        self.missing_threshold = missing_threshold
        self.max_occlusion_frames = max_occlusion_frames

        # track_id -> consecutive missed frames
        self.missed_counts = defaultdict(int)

        # track_id -> last visible center (cx, cy)
        self.last_positions = {}

        # track_id -> trajectory deque
        self.trajectories = defaultdict(lambda: deque(maxlen=trajectory_len))

        # IDs that have crossed the missing threshold and are awaiting a return.
        self.occluded_ids = set()

    def update_visible(self, track_id, center):
        """Record a visible track and return whether it just reappeared."""
        reappeared = track_id in self.occluded_ids
        self.occluded_ids.discard(track_id)
        self.missed_counts[track_id] = 0
        self.last_positions[track_id] = center
        self.trajectories[track_id].append(center)
        return reappeared

    def mark_missed(self, track_id):
        """Record a missing track and return whether occlusion just began."""
        self.missed_counts[track_id] += 1
        if self.missed_counts[track_id] == self.missing_threshold:
            self.occluded_ids.add(track_id)
            return True
        return False

    def is_occluded(self, track_id):
        """Return whether a track is currently in an active occlusion."""
        return track_id in self.occluded_ids

    def expire_stale_tracks(self):
        """Drop tracks that never returned within the configured time window."""
        expired = []
        for track_id, missed in list(self.missed_counts.items()):
            if missed > self.max_occlusion_frames:
                if track_id in self.occluded_ids:
                    expired.append(track_id)
                self.occluded_ids.discard(track_id)
                self.missed_counts.pop(track_id, None)
                self.last_positions.pop(track_id, None)
                self.trajectories.pop(track_id, None)
        return expired


