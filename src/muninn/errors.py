"""Exception hierarchy for muninn."""

from __future__ import annotations


class MuninnError(Exception):
    """Base class."""


class ConfigError(MuninnError):
    """Missing or invalid configuration."""


class PipelineError(MuninnError):
    """A pipeline stage failed; the message is shown in the UI."""


class StageNotFoundError(MuninnError):
    """Unknown stage name in a retry request."""


class JobAborted(MuninnError):
    """The job was canceled by the user."""


class ShutdownRequested(MuninnError):
    """The worker is stopping; put the job back in the queue."""


class GatewayError(MuninnError):
    """The LiteLLM gateway answered wrongly or not at all."""
