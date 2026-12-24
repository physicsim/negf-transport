import pathlib, py_compile

def test_scripts_compile():
    for p in (pathlib.Path(__file__).resolve().parents[1] / "scripts").glob("*.py"):
        py_compile.compile(str(p), doraise=True)
