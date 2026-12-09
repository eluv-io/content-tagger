from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any
import base64
import dacite
import json
import requests

from cachetools.func import ttl_cache
from elv_client_py import ElvClient

from src.common.errors import BadRequestError, ExternalServiceError, MissingResourceError
from src.common.logging import logger
from src.common.http import raise_for_status

CONFIG_TTL = 300

@ttl_cache(maxsize=1024, ttl=CONFIG_TTL)
def create_client(config_url: str, token: str) -> ElvClient:
    """Same as ElvClient.from_configuration_url, but cached for CONFIG_TTL seconds so the fabric config isn't refetched."""
    return ElvClient.from_configuration_url(config_url, static_token=token)

@dataclass(frozen=True)
class Content:
    qid: str
    # avoid logging
    token: str = field(repr=False)

@dataclass
class ContentConfig:
    config_url: str
    parts_url: str
    live_media_url: str

@dataclass
class LiveMediaSegment(ElvClient.LiveMediaSegment):
    # segment start pts relative to the period start, in the stream's timescale
    seg_offset_ts: int | None
    actual_duration_millis: int | None

class QAPI:
    """Content object representation and API wrapper.

    Serves the following uses:
        - Caches qinfo call (qid, qhash, qlib) so that they don't need to be requeried
        - Bridges the the parts and regular fabric APIs into one interface
        - Helps reduce parameter counts in functions by not requiring the qid & the ElvClient to
            be passed separately
    """

    def __init__(
        self, 
        q: Content,
        cfg: ContentConfig
    ):
        try:
            client = create_client(cfg.config_url, q.token)
        except Exception as e:
            raise ExternalServiceError("Failed to create content client") from e
        
        try:
            parts_client = create_client(cfg.parts_url, q.token)
        except Exception as e:
            logger.opt(exception=e).error("Failed to create parts client")
            parts_client = None
        
        try:
            live_client = create_client(cfg.live_media_url, q.token)
        except Exception as e:
            logger.opt(exception=e).error("Failed to create live media client")
            live_client = None

        # will raise HTTPError if auth is invalid or qid is not found
        qinfo = client.content_object(**parse_qhit(q.qid))

        self.qid = qinfo["id"]
        self.qhash = qinfo.get("hash", None)
        self.qwt = qinfo.get("write_token", None)

        assert self.qhash or self.qwt, f"Content object must have either a hash or a write token. {qinfo}"

        self.qlib = qinfo["qlib_id"]
        self.qid = q.qid
        self._client = client
        self._parts_client = parts_client
        self._live_client = live_client

        self.cfg = cfg

    def id(self) -> str:
        return self.qid

    def token(self) -> str:
        return self._client.token

    def content_object_versions(self) -> dict[str, Any]:
        """Get all versions of the content object."""
        return self._client.content_object_versions(object_id=self.qid, library_id=self.qlib)
    
    def download_part(self, **kwargs) -> None:
        """Download a part of the content object."""
        if self._parts_client is None:
            raise RuntimeError("Parts client is not initialized")
        if self.qwt:
            kwargs["write_token"] = self.qwt
        else:
            kwargs["version_hash"] = self.qhash
        return self._parts_client.download_part(library_id=self.qlib, **kwargs)
    
    def live_media_segment(
        self,
        object_id: str,
        dest_path: str,
        segment_idx: int | None = None, 
        segment_length: int = 4,
        stream: str = ""
    ) -> LiveMediaSegment:
        if self._live_client is None:
            raise RuntimeError("Live media client is not initialized")
        url = self._live_client.fabric_uris[0]
        url = '/'.join([url, 'q', object_id, 'rep', 'media', 'segment'])
        resp = requests.get(
            url,
            params={
                "authorization": self._client.token,
                "num": segment_idx,
                "duration": segment_length,
                "stream": stream
            },
            stream=True
        )
        if resp.status_code == 200:
            with open(dest_path, "wb") as file:
                for chunk in resp.iter_content(chunk_size=8192):
                    file.write(chunk)
        else:
            raise_for_status(resp)
        info = resp.headers.get('X-Content-Fabric-Segment-Info')
        # base64 decode
        if info is None:
            raise ValueError("No segment info in response")
        info = base64.b64decode(info).decode('utf-8')
        segment_info = dacite.from_dict(
            data_class=LiveMediaSegment,
            data=json.loads(info)
        )
        return segment_info

    def live_status(self) -> dict[str, Any]:
        url = '/'.join([self._client.fabric_uris[0], 'q', self.qid, 'call', 'live', 'status'])
        resp = requests.get(url, params={"authorization": self._client.token})
        raise_for_status(resp)
        return resp.json()

    def playout_options(self) -> dict[str, Any]:
        url = '/'.join([self._client.fabric_uris[0], 'q', self.qid, 'rep', 'playout', 'options.json'])
        resp = requests.get(url, params={"authorization": self._client.token})
        raise_for_status(resp)
        return resp.json()

    def is_live(self) -> bool:
        """True if the content is a livestream object, whether or not the stream is currently running."""
        try:
            options = self.playout_options()
        except (requests.HTTPError, ValueError):
            return False
        return any(o.get("properties", {}).get("live", False) for o in options.values() if isinstance(o, dict))

    def live_audio_stream(self) -> str:
        """Name of the live recording's default audio stream."""
        try:
            ladder = self.content_object_metadata(
                metadata_subtree="live_recording/recording_config/recording_params/ladder_specs",
                resolve_links=False,
            )
        except requests.HTTPError:
            ladder = None
        # ladder spec media_type 2 = audio
        specs = [spec for spec in ladder or [] if spec.get("media_type") == 2]
        if specs:
            return next((spec for spec in specs if spec.get("default")), specs[0])["stream_name"]
        raise MissingResourceError(f"Could not determine the audio stream of {self.qid}, please specify scope.stream")

    def is_live_running(self) -> bool:
        """True if the livestream is currently running (has an edge write token)."""
        try:
            edge_write_token = self.content_object_metadata(
                metadata_subtree="live_recording/status/edge_write_token",
                resolve_links=False,
            )
        except requests.HTTPError:
            return False
        return isinstance(edge_write_token, str) and edge_write_token.startswith("tqw__")

    def __getattr__(self, name):
        attr = getattr(self._client, name)
        if not callable(attr):
            raise AttributeError(
                f"'{name}' Content type does not have this attribute.")
        if callable(attr):
            def wrapper(*args, **kwargs):
                if self.qwt:
                    kwargs["write_token"] = self.qwt
                else:
                    kwargs["object_id"] = self.qid
                return attr(*args, library_id=self.qlib, **kwargs)
            return wrapper
        return attr

    def __str__(self):
        return f"Content(qid={self.qid}, qwt={self.qwt}, qhash={self.qhash}, qlib={self.qlib})"

class QAPIFactory:
    def __init__(self, cfg: ContentConfig):
        self.cfg = cfg

    @lru_cache(maxsize=1024)
    def create(self, q: Content) -> QAPI:
        return QAPI(q, self.cfg)

def parse_qhit(qid: str) -> dict[str, str]:
    """Parse a qid into a dictionary so it can be passed to elv_client_py functions 
    and use the correct argument."""
    if not isinstance(qid, str):
        raise BadRequestError(f"qid must be a string, got {type(qid)}")

    if qid.startswith("hq__"):
        return {"version_hash": qid}
    elif qid.startswith("tqw__"):
        return {"write_token": qid}
    elif qid.startswith("iq__"):
        return {"object_id": qid}

    raise BadRequestError(f"Invalid qid: {qid}")

