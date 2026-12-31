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
         APG / "target_width.py", APG / "sample_period.py", APG / "velocity.csv", APG / "train_velocity.py",
         SIM / "cart.py", APG / "force_loop.py", SIM / "reach.py", SIM / "contact_step.py",
         ROOT / "docs/site-reviews/2026-12-28-stopping/comparison.html",
         ROOT / "assets/lessons/first-steps.html"]


def contents(path):
    """Embed web styles, controls and images so both exercises work offline."""
    data = path.read_bytes()

    def embed(old, new):
        nonlocal data
        if data.count(old) != 1:
            raise ValueError(f"Expected one reference to {old!r} in {path.name}")
        data = data.replace(old, new)

    if path.name == "comparison.html":
        css = (ROOT / "assets/css/shot-scale.css").read_bytes()
        embed(b'<link rel="stylesheet" href="../../../assets/css/shot-scale.css">',
              b"<style>" + css + b"</style>")
    if path.name == "first-steps.html":
        css = (ROOT / "assets/css/cart-primer.css").read_bytes()
        js = (ROOT / "assets/js/cart-primer.js").read_bytes()
        embed(b'<link rel="stylesheet" href="../css/cart-primer.css">', b"<style>" + css + b"</style>")
        embed(b'<script defer src="../js/cart-primer.js"></script>', b"")
        embed(b"</body>", b"<script>" + js + b"</script>\n</body>")
        embed(b"../../docs/site-reviews/2026-12-28-stopping/comparison.html", b"comparison.html")
        for image in (SIM / "assets/cart-speed.webp", APG / "assets/cart-feedback.webp"):
            src = ("../../" + image.relative_to(ROOT).as_posix()).encode()
            embed(src, b"data:image/webp;base64," + base64.b64encode(image.read_bytes()))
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


def test(archive, torch, mjx=False):
    with tempfile.TemporaryDirectory(prefix="gradient-lab-") as tmp:
        archive.extractall(tmp)
        work = Path(tmp) / "gradient-lab"

        def run(*cmd, dependencies=False, reject=False, diagnostic="ValueError"):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            flags = ["-I", "-B"] if dependencies else ["-I", "-B", "-S"]
            result = subprocess.run([sys.executable, *flags, *cmd], cwd=work,
                                    env=env, capture_output=True, text=True, timeout=65)
            if (result.returncode != 0) != reject or (reject and diagnostic not in result.stderr):
                raise RuntimeError((cmd, result.stderr))
            return result.stdout

        trace = run("cart.py", "--trace")
        for label in ("dL/dx=-1.000000 dL/dv=-2.000000", "dx=-0.02 dv=+0.01 first=0.99 end=2.00",
                      "linear=-0.020000 actual=-0.019800"):
            if label not in trace:
                raise RuntimeError("Missing cart derivative comparison: " + label)
        rates = run("cart.py", "--rates")
        if "speed rate=0.25 value=1.5000" not in rates or "gain  rate=0.60 value=1.8500" not in rates:
            raise RuntimeError("Missing cart learning-rate results")
        cue = run("cart.py", "--cue")
        if ("cue dial=5.0000 stop_s=2.10000 predicted_cm=110.000 actual_cm=110.250 beyond_mm=+2.500" not in cue
                or "cue dial=4.8809 stop_s=2.09762 predicted_cm=109.762 actual_cm=110.000" not in cue):
            raise RuntimeError("Missing cue-ball prediction and replay")
        frame = run("cart.py", "--frame")
        for method, extra in (("old", "0.25000"), ("average", "0.50000"), ("new", "0.75000")):
            if f"steps=2 force=1 {method} cm=10.00000 extra_cm={extra}" not in frame:
                raise RuntimeError("Missing frame sensitivity results")
        stopping = run("cart.py", "--stop")
        if ("arrival a=3 b=-3 x=3.000000 v=0.000000" not in stopping or
                "brake r=0.8 x=2.200000 v=0.400000 loss=0.400000" not in stopping):
            raise RuntimeError("Missing arrival and braking examples")
        forces = run("force_loop.py", "--check", "--trace", "--steps", "5", "6")
        if not all(row in forces for row in (
                "x1=0.900000 F2=1.050000 fixed_x=3.075000 excess_cm=26.250000 offset_cm=4.500000 net_cm=21.750000",
                "x1=0.875000 F2=1.062500 fixed_x=3.031250 excess_cm=21.875000 offset_cm=3.645833 net_cm=18.229167")):
            raise RuntimeError("Missing before-training command replay")
        if ("grad=+0.16560000 gain=0.49834400" not in forces or
                "grad=-0.02853733 gain=0.50028537" not in forces):
            raise RuntimeError("Missing physics-substep comparison")
        for invalid in ("0", "101"):
            run("force_loop.py", "--steps", invalid, reject=True)
        reach = run("reach.py", "--check")
        if not all(expected in reach for expected in (
                "dL_dshoulder=-0.004000 dL_delbow=+0.008000",
                "gap_mm=55.9911", "gap_mm=58.0069", "gap_mm=53.0555",
                "straight_mm=40.00000 bent_mm=39.85001", "Python poses checked: 36",
                "gap_mm=49.810836", "new_gap_mm=48.173420")):
            raise RuntimeError("Missing two-joint reach checks")
        contact = run("contact_step.py", "--check")
        if not all(expected in contact for expected in (
                "0.9 0 1 -2.243768 0.000000 -1.121884",
                "0.9 -1 1 -94739.096399 0.000000 -47369.548200",
                "0 -1 1 -10.726295 0.000000 -5.363147")):
            raise RuntimeError("Missing one-step contact checks")
        run("gradient_check.py", "--check", "--sweep", "--bounce", "--impact")
        photos = run("gradient_check.py", "--shutter", "0.7", "0.7223", "1.1")
        if not all(value in photos for value in ("-0.080504", "-0.000240", "+0.000280", "+1.359208")):
            raise RuntimeError("Missing camera trigger comparison")
        run("gradient_check.py", "--shutter", "nan", reject=True)
        run("apg_check.py", "--check", "--ppo")
        run("compare_updates.py", "--check", "--seeds", "--paired")
        moved = run("compare_updates.py", "--move", "2")
        if not all(term in moved for term in ("score_change=-0.01005000", "density_ratio=1.02015033",
                                              "policy_change=+0.01007517", "expected_score_change=+0.00995000")):
            raise RuntimeError("Incorrect finite changes after a shift in aim")
        gate = run("compare_updates.py", "--gate")
        if not all(term in gate for term in (
                "+22.2449", "+0.222449", "+0.222539", "+0.222548",
                "-0.1760", "-22.2632", "-0.222548")):
            raise RuntimeError("Incorrect gate crossing counts or probability gradients")
        widths = run("target_width.py", "--check")
        if ("mean=+0.161862 APG_SE=0.026099 PPO_SE=0.045405" not in widths or
                "mean=+0.060051 APG_SE=0.258647 PPO_SE=0.033290" not in widths):
            raise RuntimeError("Incorrect target-width standard errors")
        periods = run("sample_period.py", "--check", "--steps", "2")
        if not all(row in periods for row in (
                "h=0.4 steps=2 held=-0.93874 exact=-0.77546 refreshed=+0.00594 exact=+0.00057",
                "h=0.5 steps=2 held=-1.35611 exact=-1.11899 refreshed=+0.11996 exact=+0.03657")):
            raise RuntimeError("Incorrect control-period replay")
        for invalid in ("0", "65"):
            run("sample_period.py", "--steps", invalid, reject=True, diagnostic="steps must be between 1 and 64")
        run("sample_period.py", "--steps", "1.5", reject=True, diagnostic="argument --steps:")
        source = (work / "velocity.csv").read_text().splitlines()
        for line in ("", source[1].replace("-0.3", "nan"), source[2],
                     source[1].rsplit(",", 1)[0]+",999"):
            rows = [source[0]] + ([line] if line else []) + source[2:]
            (work / "bad.csv").write_text("\n".join(rows))
            run("sample_period.py", "--check", "bad.csv", reject=True)
        if mjx:
            paths = run("force_loop.py", "--mjx", "--steps", "5", "6", dependencies=True)
            if ("first=+0.12780000 second=+0.03780000" not in paths or
                    "first=-0.02208116 second=-0.00645616" not in paths):
                raise RuntimeError("Missing MJX-JAX policy contributions")
        if torch:
            run("cart.py", "--trace", "--torch", dependencies=True)
            run("force_loop.py", "--torch", dependencies=True)
            run("target_width.py", "--torch", dependencies=True)
            run("reach.py", "--feedback", "--torch", dependencies=True)
            run("apg_check.py", "--check", "--torch", dependencies=True)
            run("train_velocity.py", "--check", "--segments", "--trace", "new.csv", dependencies=True)
            run("sample_period.py", "--check", "new.csv")
        print("Extracted examples and CSV rejection checks passed",
              "+ CPU training" if torch else "", "+ MJX-JAX" if mjx else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify without rebuilding")
    parser.add_argument("--test", action="store_true", help="run the extracted standard-library examples")
    parser.add_argument("--torch", action="store_true", help="also run CPU training")
    parser.add_argument("--mjx", action="store_true", help="also run the CPU MJX-JAX example")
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
    if args.test or args.torch or args.mjx:
        with zipfile.ZipFile(dest) as archive:
            test(archive, args.torch, args.mjx)


if __name__ == "__main__":
    main()
