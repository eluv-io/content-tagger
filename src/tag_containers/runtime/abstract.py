from typing import Protocol

from src.common.model import SystemResources
from src.tag_containers.model import ContainerInfo
from src.tag_containers.runtime.model import MediaItem, MessagePage, ModelInfo, SessionSpec


class SessionAPI(Protocol):
    """
    One session (tagging job) on a ContainerRuntime, created by ContainerRuntime.create_session.

    A stateless client for the container session protocol (robot-context/container-protocol.md), scoped to
    one session. Media paths are host paths in both directions: the runtime maps them to and from the
    container's filesystem.
    """

    session_id: str

    def add_media(self, items: list[MediaItem]) -> None:
        ...

    def finish(self) -> None:
        """No more media will be sent."""
        ...

    def messages(self, offset: int) -> MessagePage:
        """Messages from offset on."""
        ...

    def delete(self) -> None:
        """Cancel the session if it isn't done and free its slot. Ignored if it's already gone."""
        ...


class ContainerRuntime(Protocol):
    """
    One running model container, serving up to ModelInfo.max_sessions sessions at once.

    The lifecycle methods are what a scheduler uses to start and stop it.
    """

    # --- lifecycle ---

    def start(self, gpuidx: int | None) -> None:
        ...

    def stop(self) -> None:
        ...

    def is_running(self) -> bool:
        ...

    def exit_code(self) -> int | None:
        """The container's exit code once it has exited, otherwise None."""
        ...

    def required_resources(self) -> SystemResources:
        ...

    def name(self) -> str:
        ...

    def log_tail(self, n: int) -> list[str]:
        """Last n lines of the container's logs, shared by all its sessions."""
        ...

    def container_info(self) -> ContainerInfo:
        ...

    # --- sessions ---

    def info(self) -> ModelInfo:
        """Blocks until the container answers, up to a startup timeout."""
        ...

    def create_session(self, spec: SessionSpec) -> SessionAPI:
        """
        Create a session on the container. If creating fails, the runtime deletes the session before
        raising, in case the container made it anyway.
        """
        ...
