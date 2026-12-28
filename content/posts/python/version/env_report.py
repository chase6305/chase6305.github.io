"""Compare Python entry points without installing packages or activating an environment."""
import argparse
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import venv


def locate(module):
    if not module.isidentifier():
        raise ValueError("Use a top-level import name such as numpy or cv2")
    spec = find_spec(module)
    if spec is None:
        return None
    if spec.origin is not None:
        return spec.origin
    return list(spec.submodule_search_locations or [])


def snapshot(module):
    return {
        "module": module,
        "version": sys.version.split()[0],
        "executable": sys.executable,
        "resolved": str(Path(sys.executable).resolve()),
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "python_on_path": shutil.which("python"),
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
        "venv_hint": os.environ.get("VIRTUAL_ENV"),
        "directory": os.getcwd(),
        "first_path": sys.path[0] if sys.path else None,
        "pip_origin": locate("pip"),
        "module_origin": locate(module),
    }


def changes(a, b):
    if not isinstance(a, dict) or not isinstance(b, dict) or set(a) != set(b) or "module" not in a:
        raise ValueError("Expected two snapshots with matching fields")
    if a["module"] != b["module"]:
        raise ValueError("Compare the same top-level import")
    return {key: [a[key], b[key]] for key in a if a[key] != b[key]}


def demo():
    """Create two disposable environments, one dummy module and a shadowing file."""
    if os.name != "posix":
        raise ValueError("The symbolic-link demo targets Linux")
    with TemporaryDirectory(prefix="env-report-") as tmp:
        work = Path(tmp)
        app = work / "env_report.py"
        shutil.copyfile(__file__, app)
        module = "article_demo_module"
        filename = module + ".py"

        def run(python, *args):
            return subprocess.check_output([python, "-E", "-s", "-B", *args], cwd=work,
                                           text=True, timeout=20)

        def inspect(python):
            return json.loads(run(python, app, "snapshot", module))

        interpreters = []
        for name in ("a", "b"):
            root = work / name
            venv.EnvBuilder(with_pip=False, symlinks=True).create(root)
            interpreters.append(root / "bin" / "python")
        a, b = interpreters
        folder = run(a, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))").strip()
        library = Path(folder).resolve() / filename
        if (work / "a").resolve() not in library.parents:
            raise RuntimeError("The demo directory must be inside the disposable environment")
        # If imported, the fixture fails. A top-level spec lookup needs only its path.
        library.write_text("raise RuntimeError('fixture was imported')\n", encoding="utf-8")
        first, second = inspect(a), inspect(b)
        if (first["version"] != second["version"] or first["prefix"] == second["prefix"]
                or first["resolved"] != second["resolved"] or first["module_origin"] != str(library)
                or second["module_origin"] is not None):
            raise AssertionError("Expected separate environments sharing the same interpreter")
        local = work / filename
        local.write_text("raise RuntimeError('local file was imported')\n", encoding="utf-8")
        third = inspect(a)
        if changes(first, third) != {"module_origin": [str(library), str(local)]}:
            raise AssertionError("Only the lookup target should change")
        return {
            "same_version": first["version"],
            "same_resolved_interpreter": True,
            "different_fields": list(changes(first, second)),
            "A": str(library.relative_to(work)),
            "B": second["module_origin"],
            "A_with_local_file": local.name,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    record = commands.add_parser("snapshot")
    record.add_argument("module")
    record.add_argument("--save", type=Path, help="Create a new JSON file without replacing an old one")
    compare = commands.add_parser("compare")
    compare.add_argument("files", nargs=2, type=Path)
    commands.add_parser("demo")
    args = parser.parse_args()
    try:
        if args.action == "demo":
            result = demo()
        elif args.action == "compare":
            result = changes(*(json.loads(p.read_text(encoding="utf-8")) for p in args.files))
        else:
            result = snapshot(args.module)
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.action == "snapshot" and args.save:
            with args.save.open("x", encoding="utf-8") as stream:
                stream.write(text + "\n")
        print(text)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
