from dataclasses import dataclass

from src.tags.datastore.model import TagData, is_vector
from src.common.model import ModelConfig

@dataclass(frozen=True)
class ContainerInfo:
    image_name: str
    annotations: dict

@dataclass
class RegistryConfig:
    base_dir: str
    cache_dir: str
    # env vars passed to every container, e.g. ELV_GROUND_TRUTH_URL
    env: dict[str, str]

@dataclass(frozen=True)
class Progress:
    source_media: str

@dataclass(frozen=True)
class Error:
    message: str
    source_media: str | None = None

def make_hashable(obj):
    if isinstance(obj, dict):
        return frozenset((k, make_hashable(v)) for k, v in obj.items())
    elif isinstance(obj, list):
        return tuple(make_hashable(i) for i in obj)
    return obj

@dataclass(frozen=True)
class ModelTag:
    """
    Represents a tag produced at the model level.

    `data` is the model's output for the time range: either text or an embedding.
    """
    start_time: int
    end_time: int
    data: TagData
    source_media: str
    model_track: str
    frame_info: dict | None = None
    additional_info: dict | None = None

    def is_vector(self) -> bool:
        return is_vector(self.data)

    def __hash__(self) -> int:
        return hash((self.start_time, self.end_time, make_hashable(self.data), self.source_media, self.model_track, make_hashable(self.frame_info), make_hashable(self.additional_info)))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ModelTag):
            return False

        return (self.start_time, self.end_time, self.data, self.source_media, self.model_track, self.frame_info, self.additional_info) == (other.start_time, other.end_time, other.data, other.source_media, other.model_track, other.frame_info, other.additional_info)
