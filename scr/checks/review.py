"""No-weight regression checks for study orchestration and reporting."""

import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from scr.evaluation.challenge import analyze, grid_counts, train_grid, validate
from scr.paths import DATA, ROOT, checks_dir
from scr.run import logged_job, revision
from scr.task import load


def call(*args):
    return subprocess.check_output(
        [sys.executable, "-m", *map(str, args)], cwd=ROOT, text=True
    ).strip()


def review():
    validate()
    r = analyze()
    assert json.loads(json.dumps(r)) == json.loads((DATA / "challenge.json").read_bytes())
    grid = json.loads((DATA / "grid.json").read_bytes())
    for s in ("val", "test"):
        assert len(grid[s]["options"]) == 480 and len(grid[s]["days"]) == 10
        assert all(
            d["baseline_max"] <= 1.04851 and d["rejected"] < 243 for d in grid[s]["days"].values()
        )
    assert len(revision()) == 64
    with tempfile.TemporaryDirectory(dir=checks_dir()) as tmp:
        root = Path(tmp)
        for rc in (0, 7):
            cmd = [
                sys.executable,
                "-c",
                f"import sys; print('worker'); print('diagnostic',file=sys.stderr); sys.exit({rc})",
                "--out",
                str(root / f"job{rc}"),
            ]
            try:
                logged_job(cmd, check=True, env=os.environ.copy())
                assert rc == 0
            except subprocess.CalledProcessError as e:
                assert e.returncode == rc == 7
            (log,) = (root / "logs").glob(f"job{rc}-*.log")
            lines = log.read_text(encoding="utf-8").splitlines()
            assert "worker" in lines and "diagnostic" in lines
            assert json.loads(lines[-1])["exit_code"] == rc
        for stage, core, fit, ev in [
            ("compare", True, 39, 3),
            ("compare", False, 51, 3),
            ("test", True, 0, 42),
            ("test", False, 0, 54),
        ]:
            cmd = ["scr.run", stage, "mock", "--seeds", 17, 27, 37, "--root", root, "--plan"]
            got = call(*cmd, *(["--core"] if core else []))
            assert got == f"training {fit} evaluation only {ev}"
        for name in ("local", "reroll", "grid_safe", "grid_raw"):
            p = root / "17" / ("test_" + name)
            p.mkdir(parents=True)
            metrics = dict(
                **r["original"]["normal"],
                grid=r["original"]["grid"],
                language=r["language"]["normal"],
                combined=r["language"]["grid"],
                single=r["single"],
                training_budget={},
            )
            (p / "metrics.json").write_text(json.dumps(metrics))
        call("scr.evaluation.report", root, "--test")
        compare = json.loads((root / "test_paired.json").read_bytes())
        assert len(compare) == 32 and all(v["average"] == 0 for v in compare.values())
        with (root / "test_summary.csv").open() as stream:
            assert len(list(csv.DictReader(stream))) == 48
    rows = load("train")
    safe, raw = (train_grid(rows, m) for m in ("grid_safe", "grid_raw"))
    assert all(
        dict(a, table=e["table"]) == dict(b, table=e["table"]) == e
        for e, a, b in zip(rows, safe, raw)
    )
    print("train", grid_counts(rows, dict(filtered=safe, unfiltered=raw)))
    print("Paired tests, frozen inputs, arm counts and reporting passed")


if __name__ == "__main__":
    review()
