"""rAIros - a sense-oriented robotics framework for the Raspberry Pi.

Package layout (one sub-package per capability):

    rairos.core        event bus, Module base class, Robot orchestrator
    rairos.senses      sight (camera), hearing (microphone), balance (IMU)
    rairos.voice       speech-to-text, text-to-speech, wake word + commands
    rairos.locomotion  leg kinematics, static & dynamic walking gaits
    rairos.hardware    servo drivers (PCA9685 / simulated)

Everything has a simulated backend, so the whole stack runs on a laptop.
"""
from .core import Event, EventBus, Module, Robot

__version__ = "0.1.0"
__all__ = ["Event", "EventBus", "Module", "Robot", "__version__"]
