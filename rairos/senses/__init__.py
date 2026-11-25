"""The robot's senses. Touch, smell and taste are intentionally not included.

    sight    - camera + vision detectors (motion, faces, colour blobs)
    hearing  - microphone, loudness, pitch, voice-activity detection
    balance  - IMU attitude (the vestibular sense; feeds the dynamic gait)
"""
from .balance import Balance
from .hearing import Hearing
from .sight import Sight

__all__ = ["Sight", "Hearing", "Balance"]
