from src.utils.paths import PROJECT_ROOT, resolve_path


def test_project_root_is_capstone_project():
    assert PROJECT_ROOT.name == "Capstone-project"


def test_resolve_path_returns_absolute():
    assert resolve_path("data/raw/data.csv").is_absolute()


def test_resolve_path_anchors_to_project_root():
    result = resolve_path("data/raw/data.csv")
    assert str(result).startswith(str(PROJECT_ROOT))


def test_resolve_path_handles_nested_directories():
    result = resolve_path("a/b/c/file.txt")
    assert result == PROJECT_ROOT / "a" / "b" / "c" / "file.txt"
