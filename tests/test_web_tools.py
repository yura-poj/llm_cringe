from kislis_agent.config import WebConfig
from kislis_agent.tools.web import SearchBundle, SearchResult, WebTools


def test_normalize_url_blocks_localhost() -> None:
    tools = WebTools(WebConfig())
    assert tools.normalize_url("http://localhost:8080/admin") == ""


def test_dedupe_by_domain() -> None:
    cfg = WebConfig(max_results=5, dedupe_by_domain=True)
    tools = WebTools(cfg)
    items = [
        SearchResult("A", "https://a.com/x", "s1", "a.com"),
        SearchResult("B", "https://a.com/y", "s2", "a.com"),
        SearchResult("C", "https://b.com/z", "s3", "b.com"),
    ]
    deduped = tools._dedupe(items)  # noqa: SLF001 - intentional unit test on utility
    assert len(deduped) == 2


def test_search_to_context_offline() -> None:
    context, citations = WebTools.search_to_context(
        SearchBundle(results=[], offline=True, error="dns failed")
    )
    assert "Интернет недоступен" in context
    assert citations == []

