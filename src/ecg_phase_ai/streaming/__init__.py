"""Module 'streaming' (see docs/ARCHITECTURE.md, section 3).

Phase 7, step 7.1 (TD-57): signal sources (`ArraySource`, Dataset Replay, File Playback, Synthetic Live) and the ring buffer. Step 7.2 (TD-58): `StreamingScorer`, chunks in,
a model score per cycle out. Detection and events follow in steps 7.3-7.4; `_prototype` is the technical prototype of Phase 1 and is not part of this interface.
"""

from .ring_buffer import RingBuffer
from .scorer import CycleScore, StreamingScorer
from .sources import ArraySource, Chunk, StreamError, dataset_replay, file_playback, synthetic_live

__all__ = ["ArraySource", "Chunk", "CycleScore", "StreamingScorer", "RingBuffer", "StreamError", "dataset_replay", "file_playback", "synthetic_live"]
