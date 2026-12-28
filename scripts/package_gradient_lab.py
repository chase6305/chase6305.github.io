"""Build the same gradient lab for both page bundles or test the offline downloads."""
import argparse
import base64
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DYNAMICS = ROOT / "content/posts/robotics/dynamics"
SIM = DYNAMICS / "differentiable-simulation"
APG = DYNAMICS / "analytic-policy-gradient"
FILES = [ROOT / "docs/site-reviews/2026-12-24-gradient-labs/README.txt",
         SIM / "gradient_check.py", APG / "apg_check.py", APG / "compare_updates.py",
         APG / "sample_period.py", APG / "velocity.csv", APG / "train_velocity.py",
         SIM / "cart.py", ROOT / "docs/site-reviews/2026-12-28-stopping/comparison.html",
         ROOT / "docs/site-reviews/2026-12-28-stopping/first-steps.html"]


def contents(path):
    """Embed the same two article illustrations for the offline introduction."""
    data = path.read_bytes()
    if path.name == "first-steps.html":
        for image in (SIM / "assets/cart-speed.webp", APG / "assets/cart-feedback.webp"):
            src = ("../../../" + image.relative_to(ROOT).as_posix()).encode()
            if data.count(src) != 1:
                raise ValueError(f"Expected one image reference to {image}")
            data = data.replace(src, b"data:image/webp;base64," + base64.b64encode(image.read_bytes()))
    return data


def build():
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as bundle:
        for path in FILES:
            info = zipfile.ZipInfo("gradient-lab/" + path.name, (2026, 12, 24, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            bundle.writestr(info, contents(path), compress_type=zipfile.ZIP_DEFLATED)
    return data.getvalue()


def test(archive, torch):
    with tempfile.TemporaryDirectory(prefix="gradient-lab-") as tmp:
        archive.extractall(tmp)
        work = Path(tmp) / "gradient-lab"

        def run(*cmd, use_torch=False, reject=False):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            flags = ["-I", "-B"] if use_torch else ["-I", "-B", "-S"]
            result = subprocess.run([sys.executable, *flags, *cmd], cwd=work,
                                    env=env, capture_output=True, text=True, timeout=65)
            if (result.returncode != 0) != reject or (reject and "ValueError" not in result.stderr):
                raise RuntimeError((cmd, result.stderr))
            return result.stdout

        rates = run("cart.py", "--rates")
        if "speed rate=0.25 value=1.5000" not in rates or "gain  rate=0.60 value=1.8500" not in rates:
            raise RuntimeError("Missing cart learning-rate results")
        frame = run("cart.py", "--frame")
        for method, extra in (("old", "0.25000"), ("average", "0.50000"), ("new", "0.75000")):
            if f"steps=2 force=1 {method} cm=10.00000 extra_cm={extra}" not in frame:
                raise RuntimeError("Missing frame sensitivity results")
        stopping = run("cart.py", "--stop")
        if ("arrival a=3 b=-3 x=3.000000 v=0.000000" not in stopping or
                "brake r=0.8 x=2.200000 v=0.400000 loss=0.400000" not in stopping):
            raise RuntimeError("Missing arrival and braking examples")
        run("gradient_check.py", "--check", "--sweep", "--bounce", "--impact")
        run("apg_check.py", "--check", "--ppo")
        run("compare_updates.py", "--check", "--seeds", "--paired")
        run("sample_period.py", "--check")
        source = (work / "velocity.csv").read_text().splitlines()
        for line in ("", source[1].replace("-0.3", "nan"), source[2],
                     source[1].rsplit(",", 1)[0]+",999"):
            rows = [source[0]] + ([line] if line else []) + source[2:]
            (work / "bad.csv").write_text("\n".join(rows))
            run("sample_period.py", "--check", "bad.csv", reject=True)
        if torch:
            run("cart.py", "--torch", use_torch=True)
            run("apg_check.py", "--check", "--torch", use_torch=True)
            run("train_velocity.py", "--check", "--segments", "--trace", "new.csv", use_torch=True)
            run("sample_period.py", "--check", "new.csv")
        print("Extracted examples and CSV rejection checks passed", "+ CPU training" if torch else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify without rebuilding")
    parser.add_argument("--test", action="store_true", help="run the extracted standard-library examples")
    parser.add_argument("--torch", action="store_true", help="also run CPU training")
    args = parser.parse_args()
    expected = None if args.check else build()
    for directory in (SIM, APG):
        dest = directory / "gradient-lab.zip"
        if not args.check:
            dest.write_bytes(expected)
        with zipfile.ZipFile(dest) as archive:
            if archive.namelist() != ["gradient-lab/" + path.name for path in FILES]:
                raise SystemExit(f"Unexpected members: {dest}")
            for path, member in zip(FILES, archive.namelist()):
                if archive.read(member) != contents(path):
                    raise SystemExit(f"Stale {member} in {dest}")
    if dest.read_bytes() != (SIM / dest.name).read_bytes():
        raise SystemExit("Downloads differ")
    print(f"Both archives match the {len(FILES)} source files")
    if args.test or args.torch:
        with zipfile.ZipFile(dest) as archive:
            test(archive, args.torch)


if __name__ == "__main__":
    main()
