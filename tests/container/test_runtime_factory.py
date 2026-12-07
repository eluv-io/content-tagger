import os

from src.common.model import SystemResources
from src.tag_containers.model import RegistryConfig
from src.tag_containers.runtime.factory import RuntimeFactory
from src.tag_containers.runtime.stdin import StdinRuntime

def test_create_builds_stdin_runtime(temp_dir):
    cfg = RegistryConfig(
        base_dir=os.path.join(temp_dir, "containers"),
        cache_dir=os.path.join(temp_dir, "cache"),
        env={"VERTICALIZE_URL": "http://vertical", "ELV_GROUND_TRUTH_URL": "http://gt"},
    )
    factory = RuntimeFactory(cfg, media_root=os.path.join(temp_dir, "media"))
    resources = SystemResources()

    a = factory.create("localhost/test_model:latest", resources)
    b = factory.create("localhost/test_model:latest", resources)

    assert isinstance(a, StdinRuntime)
    assert isinstance(b, StdinRuntime)
    assert os.path.dirname(a.output_path) != os.path.dirname(b.output_path)
    assert os.path.dirname(os.path.dirname(a.output_path)) == cfg.base_dir
    assert a.media_root == os.path.abspath(os.path.join(temp_dir, "media"))
    assert a.cache_dir == cfg.cache_dir
    assert a.env == cfg.env
    assert a.image == "localhost/test_model:latest"
    assert a.required_resources() == resources

