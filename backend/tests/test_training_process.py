"""Real Linux process-group signal tests for Training Orchestrator primitives."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from orbit_backend.db.engine import make_engine, make_session_factory, session_scope
from orbit_backend.db.migrate import upgrade_to_head
from orbit_backend.db.repository import Repository
from orbit_backend.db.seed import seed_reference_data
from orbit_backend.domain import ExperimentRun, ExperimentSpec, Project
from orbit_backend.storage.artifacts import ArtifactStore
from orbit_backend.training.orchestrator import TrainingOrchestrator
from orbit_backend.training.process import ManagedProcess

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Linux process-group signals only")


def _progress_script(progress_path: Path) -> str:
    return f"""
import os, time, signal
path = {str(progress_path)!r}
# Ignore SIGTERM briefly so stop() must escalate? No — honor SIGTERM for cleanup test.
count = 0
while True:
    count += 1
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(str(count))
    time.sleep(0.05)
"""


def _read_progress(path: Path) -> int:
    for _ in range(50):
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text.isdigit():
                return int(text)
        time.sleep(0.05)
    raise AssertionError(f"progress file not ready: {path}")


def test_sigstop_freezes_progress_and_sigcont_resumes(tmp_path: Path) -> None:
    progress = tmp_path / "progress.txt"
    script = tmp_path / "worker.py"
    script.write_text(_progress_script(progress), encoding="utf-8")
    proc = ManagedProcess(argv=[sys.executable, str(script)])
    proc.start()
    try:
        before = _read_progress(progress)
        time.sleep(0.2)
        mid = _read_progress(progress)
        assert mid > before

        proc.pause()
        frozen = _read_progress(progress)
        time.sleep(0.3)
        still = _read_progress(progress)
        assert still == frozen

        proc.resume()
        time.sleep(0.25)
        after = _read_progress(progress)
        assert after > frozen
    finally:
        proc.stop(term_timeout_s=1.0, kill_timeout_s=1.0)


def test_stop_cleans_process_group(tmp_path: Path) -> None:
    progress = tmp_path / "progress.txt"
    script = tmp_path / "worker.py"
    script.write_text(_progress_script(progress), encoding="utf-8")
    # Child also spawns a grandchild in the same session.
    launcher = tmp_path / "launcher.py"
    launcher.write_text(
        f"""
import subprocess, sys
subprocess.Popen([sys.executable, {str(script)!r}])
import time
time.sleep(30)
""",
        encoding="utf-8",
    )
    proc = ManagedProcess(argv=[sys.executable, str(launcher)])
    pid = proc.start()
    pgid = proc.pgid
    assert pgid is not None
    _read_progress(progress)
    code = proc.stop(term_timeout_s=1.0, kill_timeout_s=1.0)
    assert code is not None
    # Entire process group should be gone.
    with pytest.raises(ProcessLookupError):
        os.killpg(pgid, 0)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_orchestrator_pause_freezes_fake_worker(tmp_path: Path, settings, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    settings.workspace.mkdir(parents=True, exist_ok=True)
    upgrade_to_head(settings.db_url)
    engine = make_engine(settings.db_url)
    factory = make_session_factory(engine)
    store = ArtifactStore(settings.artifacts_root)
    with session_scope(factory) as session:
        seed_reference_data(session)
        # Minimal run row so watcher status updates succeed.
        from orbit_backend import domain

        sha = "a" * 64
        project = Repository(session, Project).add(Project(name="orch-pause"))
        bundle = Repository(session, domain.Artifact).add(
            domain.Artifact(kind="mjcf_bundle", relative_path="o/robot.xml", size_bytes=1, sha256=sha)
        )
        art = Repository(session, domain.Artifact).add(
            domain.Artifact(kind="compiled_mjcf", relative_path="o/compiled.xml", size_bytes=1, sha256=sha)
        )
        robot = Repository(session, domain.RobotModel).add(
            domain.RobotModel(project_id=project.id, name="bot", base_asset_bundle_id=bundle.id)
        )
        mrev = Repository(session, domain.ModelRevision).add(
            domain.ModelRevision(
                model_id=robot.id,
                revision_number=1,
                compiled_mjcf_artifact_id=art.id,
                content_sha256=sha,
                created_by="gui",
            )
        )
        task = Repository(session, domain.TaskDefinition).add(
            domain.TaskDefinition(project_id=project.id, name="walk")
        )
        trev = Repository(session, domain.TaskRevision).add(
            domain.TaskRevision(
                task_id=task.id,
                revision_number=1,
                control_dt=0.02,
                decimation=4,
                content_sha256=sha,
            )
        )
        spec = Repository(session, ExperimentSpec).add(
            ExperimentSpec(
                project_id=project.id,
                name="exp",
                model_revision_id=mrev.id,
                task_revision_id=trev.id,
                backend_id="mjlab_warp",
                algorithm_profile_id="ppo_default",
                num_envs=64,
                max_iterations=5,
                save_interval=5,
            )
        )
        run = Repository(session, ExperimentRun).add(
            ExperimentRun(
                experiment_spec_id=spec.id,
                kind="smoke",
                status="starting",
                spec_snapshot={"project_id": project.id},
                dependency_versions={},
                created_by="gui",
            )
        )
        run_id = run.id

    out = tmp_path / "out"
    out.mkdir()
    progress = out / "progress.txt"
    script = tmp_path / "worker.py"
    script.write_text(_progress_script(progress), encoding="utf-8")
    orch = TrainingOrchestrator(session_factory=factory, artifact_store=store)
    import threading
    from orbit_backend.training import orchestrator as module

    sampling = threading.Event()
    release = threading.Event()

    def slow_sample():
        sampling.set()
        release.wait(10)
        return {}

    monkeypatch.setattr(module, "sample_resources", slow_sample)
    orch.start_process(
        run_id=run_id,
        kind="smoke",
        argv=[sys.executable, str(script)],
        output_dir=out,
    )
    try:
        assert sampling.wait(3)
        start = time.monotonic()
        assert orch.get_live_state(run_id) is not None
        assert time.monotonic() - start < 2
        before = _read_progress(progress)
        time.sleep(0.15)
        assert _read_progress(progress) > before
        orch.pause(run_id)
        frozen = _read_progress(progress)
        time.sleep(0.3)
        assert _read_progress(progress) == frozen
        orch.resume(run_id)
        time.sleep(0.2)
        assert _read_progress(progress) > frozen
    finally:
        started = time.monotonic()
        try:
            orch.stop(run_id)
            assert time.monotonic() - started < 3
        finally:
            release.set()
            engine.dispose()


def test_service_restart_marks_active_runs_interrupted(tmp_path: Path, settings) -> None:  # type: ignore[no-untyped-def]
    settings.workspace.mkdir(parents=True, exist_ok=True)
    upgrade_to_head(settings.db_url)
    engine = make_engine(settings.db_url)
    factory = make_session_factory(engine)
    store = ArtifactStore(settings.artifacts_root)
    with session_scope(factory) as session:
        seed_reference_data(session)
        project = Repository(session, Project).add(Project(name="train-test"))
        # Minimal FK chain for ExperimentSpec requires model/task/algo — use raw SQL-free stubs via domain
        # by inserting only what Repository needs through existing test helpers is heavy.
        # Instead insert ExperimentRun against a synthetic spec row using valid seeded algo + fake IDs
        # is blocked by FKs. Create full chain lightly:
        from orbit_backend import domain

        sha = "a" * 64
        bundle = Repository(session, domain.Artifact).add(
            domain.Artifact(kind="mjcf_bundle", relative_path="p/robot.xml", size_bytes=1, sha256=sha)
        )
        art = Repository(session, domain.Artifact).add(
            domain.Artifact(kind="compiled_mjcf", relative_path="p/compiled.xml", size_bytes=1, sha256=sha)
        )
        store.root.mkdir(parents=True, exist_ok=True)
        (store.root / "p").mkdir(parents=True, exist_ok=True)
        (store.root / "p" / "compiled.xml").write_text("<mujoco/>", encoding="utf-8")
        robot = Repository(session, domain.RobotModel).add(
            domain.RobotModel(project_id=project.id, name="bot", base_asset_bundle_id=bundle.id)
        )
        mrev = Repository(session, domain.ModelRevision).add(
            domain.ModelRevision(
                model_id=robot.id,
                revision_number=1,
                compiled_mjcf_artifact_id=art.id,
                content_sha256=sha,
                created_by="gui",
            )
        )
        task = Repository(session, domain.TaskDefinition).add(
            domain.TaskDefinition(project_id=project.id, name="walk")
        )
        trev = Repository(session, domain.TaskRevision).add(
            domain.TaskRevision(
                task_id=task.id,
                revision_number=1,
                control_dt=0.02,
                decimation=4,
                content_sha256=sha,
            )
        )
        spec = Repository(session, ExperimentSpec).add(
            ExperimentSpec(
                project_id=project.id,
                name="exp",
                model_revision_id=mrev.id,
                task_revision_id=trev.id,
                backend_id="mjlab_warp",
                algorithm_profile_id="ppo_default",
                num_envs=64,
                max_iterations=5,
                save_interval=5,
            )
        )
        run = Repository(session, ExperimentRun).add(
            ExperimentRun(
                experiment_spec_id=spec.id,
                kind="train",
                status="running",
                spec_snapshot={"project_id": project.id},
                dependency_versions={"python": "3.12"},
                created_by="gui",
            )
        )
        run_id = run.id

    orch = TrainingOrchestrator(session_factory=factory, artifact_store=store)
    assert orch.mark_interrupted_on_startup() >= 1
    with session_scope(factory) as session:
        loaded = Repository(session, ExperimentRun).get(run_id)
        assert loaded is not None
        assert loaded.status == "interrupted"
    engine.dispose()
