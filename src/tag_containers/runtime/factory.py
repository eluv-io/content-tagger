import os
import uuid
from datetime import datetime

import requests
from cachetools.func import ttl_cache
from podman import PodmanClient

from src.common.http import raise_for_status
from src.common.logging import logger
from src.common.model import SystemResources
from src.tag_containers.model import RegistryConfig
from src.tag_containers.runtime.abstract import ContainerRuntime
from src.tag_containers.runtime.stdin import StdinRuntime

logger = logger.bind(name="RuntimeFactory")

class RuntimeFactory:
    """Builds ContainerRuntimes. Each runtime gets its own run directory."""

    def __init__(self, cfg: RegistryConfig, media_root: str):
        self.pclient = PodmanClient()
        self.cfg = cfg
        self.media_root = media_root
        os.makedirs(self.cfg.base_dir, exist_ok=True)
        os.makedirs(self.cfg.cache_dir, exist_ok=True)

    def create(self, image: str, resources: SystemResources) -> ContainerRuntime:
        run_id = f"{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
        return StdinRuntime(
            pclient=self.pclient,
            image=image,
            resources=resources,
            media_root=self.media_root,
            run_dir=os.path.join(self.cfg.base_dir, run_id),
            cache_dir=self.cfg.cache_dir,
            env=self._env(),
        )

    def _env(self) -> dict[str, str]:
        env = dict(self.cfg.env)
        if "VERTICALIZE_URL" not in env:
            try:
                env["VERTICALIZE_URL"] = discover_verticalize_service()
            except Exception as e:
                logger.opt(exception=e).warning("Failed to discover verticalize service")
        return env

@ttl_cache(maxsize=1, ttl=20)
def discover_verticalize_service() -> str:
    """First vertical service node in the main net config, cached for 20 seconds."""
    NETWORK_CONFIG_URL = "https://main.net955305.contentfabric.io/config"
    resp = requests.get(NETWORK_CONFIG_URL, timeout=10)
    raise_for_status(resp)
    urls = resp.json()["network"]["services"].get("vertical")
    if not urls:
        raise ValueError(f"No vertical service nodes in {NETWORK_CONFIG_URL}")
    return urls[0]
