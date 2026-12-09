
from concurrent.futures import ThreadPoolExecutor
import contextvars
from functools import lru_cache
from copy import deepcopy
import dataclasses

from common_ml.utils.dictionary import nested_update
from marshmallow import ValidationError

from src.common.content import Content, QAPIFactory
from src.common.model import ModelConfigStore
from src.fetch.model import *
from src.api.tagging.request_format import *
from src.tagging.fabric_tagging.model import TagArgs, Scope
from src.common.errors import BadRequestError, MissingResourceError
from src.api.tenant_defaults import TenantDefaultsResolver

class ArgsResolver:
    """Class to resolve arguments for tagging features."""

    def __init__(
        self,
        model_configs: ModelConfigStore,
        api_factory: QAPIFactory,
        tenant_defaults: TenantDefaultsResolver
    ):
        self.model_configs = model_configs
        self.api_factory = api_factory
        self.tenant_defaults = tenant_defaults
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="args-prefetch")

    def validate(self, args: StartJobsRequest) -> None:
        """Cheap checks which don't need the fabric."""
        if len(args.jobs) == 0:
            raise BadRequestError("Please specify at least one job to run.")
        model_configs = self.model_configs.snapshot()
        for job in args.jobs:
            if job.model not in model_configs:
                raise BadRequestError(f"Model {job.model} not found.")

    def resolve(self, args: StartJobsRequest, q: Content) -> list[TagArgs]:
        """
        Resolve API arguments to internal TagArgs structures.
        """
        self.validate(args)
        # tenant defaults and the content lookups are independent fabric round trips, so run them concurrently
        prefetch = self._pool.submit(contextvars.copy_context().run, self._prefetch_content_info, q, args)
        tenant_defaults = self.tenant_defaults.get(q)
        prefetch.result()
        res = []
        for job in args.jobs:
            job = self._apply_tenant_defaults(job, args.options, tenant_defaults.get(job.model, {}))
            tag_arg = self._set_defaults(q, TaggerOptions(), job)
            res.append(tag_arg)
        return res

    def _prefetch_content_info(self, q: Content, args: StartJobsRequest) -> None:
        """Warm the is_live_content and find_default_audio_stream caches. Errors are left for the real call to raise."""
        try:
            if self.is_live_content(q):
                return
            model_configs = self.model_configs.snapshot()
            if any(model_configs[job.model].type == "audio" for job in args.jobs if job.model in model_configs):
                self.find_default_audio_stream(q)
        except Exception:
            pass

    def _apply_tenant_defaults(
        self,
        job: JobSpec,
        options: TaggerOptions,
        tenant_job: dict[str, Any]
    ) -> JobSpec:
        TENANT_EXCLUDED_FIELDS = {"model", "caller_info"}

        tenant_job = {k: v for k, v in tenant_job.items() if k not in TENANT_EXCLUDED_FIELDS}
        merged = nested_update(tenant_job, {"overrides": _explicit(options)})
        merged = nested_update(merged, _explicit(job))

        try:
            res: JobSpec = JobSpecSchema().load(merged)  # type: ignore
            return res
        except ValidationError as e:
            raise BadRequestError(f"Invalid job parameters for {job.model} after applying tenant defaults: {e.messages}") from e
    
    @lru_cache(maxsize=1024)
    def find_default_audio_stream(self, q: Content) -> str:
        qapi = self.api_factory.create(q)
        streams = qapi.content_object_metadata(
            metadata_subtree="offerings/default/media_struct/streams",
            resolve_links=False,
        )

        assert isinstance(streams, dict)

        # First pass: filter to only audio streams
        audio_streams = {
            name: info for name, info in streams.items()
            if info.get("codec_type") == "audio"
        }
        
        if not audio_streams:
            raise MissingResourceError("No audio streams found")
        
        for stream_name, stream_info in audio_streams.items():
            if stream_info.get("language") == "en" and stream_info.get("channels") == 2:
                return stream_name
        
        for stream_name, stream_info in audio_streams.items():
            if stream_info.get("language") == "en":
                return stream_name
        
        for stream_name, stream_info in audio_streams.items():
            if stream_info.get("channels") == 2:
                return stream_name
        
        return list(audio_streams.keys())[0]

    @lru_cache(maxsize=1024)
    def is_live_content(self, q: Content) -> bool:
        return self.api_factory.create(q).is_live()

    def _set_defaults(
        self,
        q: Content,
        defaults: TaggerOptions,
        job: JobSpec,
    ) -> TagArgs:
        feature = job.model
        run_config = job.model_params
        overrides = job.overrides

        destination_qid = overrides.destination_qid if overrides.destination_qid \
            is not None else defaults.destination_qid
        index_qid = overrides.index_qid if overrides.index_qid \
            is not None else defaults.index_qid
        replace = overrides.replace if overrides.replace \
            is not None else defaults.replace
        max_fetch_retries = overrides.max_fetch_retries if overrides.max_fetch_retries \
            is not None else defaults.max_fetch_retries

        # set defaults for options that are not provided in request
        if destination_qid is None:
            destination_qid = ""
        if index_qid is None:
            index_qid = ""
        if replace is None:
            replace = False
        if max_fetch_retries is None:
            max_fetch_retries = 3

        model_cfg = self.model_configs.snapshot().get(feature)
        if model_cfg is None:
            raise BadRequestError(f"Model {feature} not found.")
        
        model_type = model_cfg.type

        default_scope = self._get_default_scope_dict(model_type, model_cfg.scope or {}, q)
        
        # override with options provided in request
        scope_dict = nested_update(default_scope, defaults.scope)
        # override with per-model options provided in request
        scope_dict = nested_update(scope_dict, overrides.scope)

        if scope_dict.get("type") == "livestream":
            self._set_live_defaults(scope_dict, q)
        
        try:
            scope = self._map_scope(scope_dict)
        except Exception as e:
            raise BadRequestError(f"Invalid scope configuration: {e}") from e

        return TagArgs(
            feature=feature,
            run_config=run_config,
            scope=scope,
            replace=replace,
            track_suffix=job.track_suffix or "",
            destination_qid=destination_qid,
            index_qid=index_qid,
            max_fetch_retries=max_fetch_retries,
            caller_info=job.caller_info
        )

    def _map_scope(self, scope_arg: dict[str, Any]) -> Scope:
        scope_type = scope_arg.get("type")    
        if scope_type == "video":
            return VideoScope(**scope_arg)
        elif scope_type == "processor":
            return TimeRangeScope(**scope_arg)
        elif scope_type == "assets":
            del scope_arg["stream"]
            return AssetScope(**scope_arg)
        elif scope_type == "livestream":
            if scope_arg.get("audio_video") and scope_arg.get("stream") == LIVE_VIDEO_STREAM:
                raise BadRequestError("With audio_video, stream must be an audio stream")
            return LiveScope(**scope_arg)
        elif scope_type == "tag-aligned":
            return TagAlignedScope(**scope_arg)
        else:
            raise BadRequestError(f"Invalid scope type: {scope_type}")

    def _get_default_scope_dict(self, model_type: str, model_scope: dict, q: Content) -> dict[str, Any]:
        res = {}
        is_live = self.is_live_content(q)
        if is_live and model_type == "processor":
            raise BadRequestError("Processor models are not currently supported for live content.")

        res = deepcopy(model_scope)

        # set type
        if "type" not in res:
            if is_live:
                res["type"] = "livestream"
            elif model_type == "processor":
                res["type"] = "processor"
            else:
                res["type"] = "video"

        # live stream depends on audio_video, which the request can override, so it's set after merging
        if "stream" not in res and not is_live:
            if model_type == "audio":
                res["stream"] = self.find_default_audio_stream(q)
            else:
                res["stream"] = "video"

        return res

    def _set_live_defaults(self, scope: dict[str, Any], q: Content) -> None:
        if "stream" in scope:
            return
        if scope.get("audio_video"):
            scope["stream"] = self.api_factory.create(q).live_audio_stream()
        else:
            scope["stream"] = LIVE_VIDEO_STREAM

def _explicit(obj: Any) -> dict[str, Any]:
    """Fields of a request dataclass which were explicitly set (i.e. not None). Recurses into
    nested request dataclasses but leaves plain dict values (e.g. model_params) untouched."""
    res = {}
    for f in dataclasses.fields(obj):
        value = getattr(obj, f.name)
        if value is None:
            continue
        res[f.name] = _explicit(value) if dataclasses.is_dataclass(value) else deepcopy(value)
    return res