"""Exceptions raised by SkinnyRAG.

Every error the library raises on purpose is a :class:`SkinnyRAGError`, except
``ValueError`` and ``TypeError`` for invalid arguments.
"""

__all__ = [
    "CacheMissError",
    "ConfigurationError",
    "GpuMemoryError",
    "ServiceError",
    "SkinnyRAGError",
    "StoreError",
]


class SkinnyRAGError(Exception):
    """Base class of the errors raised by SkinnyRAG."""


class ConfigurationError(SkinnyRAGError):
    """A setting is missing or wrong, for example an unset API key variable or a server in the wrong mode."""


class ServiceError(SkinnyRAGError):
    """An HTTP service failed after its retries, or answered with a status that cannot be retried.

    The message names the route and the status. It never contains the response body or an API key.
    """

    def __init__(self, message: str, *, route: str, status: int | None) -> None:
        """Keep the route and the HTTP status for callers that inspect them.

        :param message: What failed and how to fix it.
        :param route: Short name of the service, for example ``"embeddings/nim"`` or ``"decider"``.
        :param status: HTTP status of the last attempt, or ``None`` for a network error.
        """
        super().__init__(message)
        self.route = route
        self.status = status


class GpuMemoryError(SkinnyRAGError):
    """The GPU ran out of memory during one model call. Another call may succeed once memory is free again."""


class CacheMissError(SkinnyRAGError):
    """A cache is read-only (cache-only mode) and has no entry for this request."""


class StoreError(SkinnyRAGError):
    """An index is missing, incomplete, or was built with other settings than the ones requested."""
