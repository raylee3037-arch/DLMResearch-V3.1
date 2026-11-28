"""Shared integer time grid. No decoder, tokenizer, tensor library, or wall clock."""
from dataclasses import asdict, dataclass


def _integer(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class PatchClock:
    frame_width_ms: int = 250
    horizon: int = 8
    slots_per_frame: int = 32

    def __post_init__(self):
        for name, value in asdict(self).items():
            _integer(value, name, 1)

    @property
    def canvas_length(self):
        return self.horizon * self.slots_per_frame

    @classmethod
    def from_dict(cls, data):
        if type(data) is not dict or set(data) != {"frame_width_ms", "horizon", "slots_per_frame"}:
            raise ValueError("clock needs explicit frame_width_ms, horizon, slots_per_frame")
        return cls(**data)

    def as_dict(self):
        return asdict(self)

    def frame_at(self, timestamp_ms, origin_ms):
        """Sample time in the half-open cell [left,right); a gridline belongs to the next cell."""
        _integer(origin_ms, "origin_ms", 0)
        _integer(timestamp_ms, "timestamp_ms", origin_ms)
        return (timestamp_ms - origin_ms) // self.frame_width_ms

    def bounds(self, frame, origin_ms):
        _integer(frame, "frame", 0)
        _integer(origin_ms, "origin_ms", 0)
        start = origin_ms + frame * self.frame_width_ms
        return start, start + self.frame_width_ms

    def frame_ending_at(self, close_ms, origin_ms):
        """Digital publication stamped exactly at a cell's closing boundary (not a sampled onset)."""
        _integer(origin_ms, "origin_ms", 0)
        _integer(close_ms, "close_ms", origin_ms + 1)
        n, remainder = divmod(close_ms - origin_ms, self.frame_width_ms)
        if remainder:
            raise ValueError("observed publication must be stamped at a frame boundary")
        return n - 1

    @staticmethod
    def visible(commit_frame, query_frame):
        _integer(commit_frame, "commit_frame", 0)
        _integer(query_frame, "query_frame", 0)
        return commit_frame < query_frame
