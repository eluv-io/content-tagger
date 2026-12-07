from src.tag_containers.runtime.factory import discover_verticalize_service

def test_discover_verticalize_service():
    url = discover_verticalize_service()
    assert url.startswith("https://")
