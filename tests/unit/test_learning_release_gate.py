"""Execute the publication condition against branch, test and release outcomes."""
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import yaml


WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/ci-build-release.yml"


def job_allowed(job, event, ref, publish=False, *, verify_packages=False, reuse=False, recurrent_reuse=False, cuda_reuse=False, already_published=False, failure=None, skipped=None):
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    required = jobs[job]["needs"]
    results = {name: SimpleNamespace(result="failure" if name == failure else "skipped" if name == skipped else "success") for name in required}
    results["preflight"].outputs = SimpleNamespace(
        reuse_green="true" if reuse else "false",
        recurrent_reuse_run_id="12345" if recurrent_reuse else "",
        recurrent_text_reuse_run_id="12345" if recurrent_reuse else "",
        cuda_reuse_run_id="67890" if cuda_reuse else "",
        release_already_published="true" if already_published else "false",
    )
    expression = jobs[job]["if"].replace("&&", " and ").replace("||", " or ")
    expression = re.sub(r"needs\.([\w-]+)", lambda m: f'needs["{m[1]}"]', expression)
    return eval("(" + expression + ")", {"__builtins__": {}}, {
        "always": lambda: True, "startsWith": lambda value, prefix: value.startswith(prefix),
        "needs": results, "github": SimpleNamespace(event_name=event, ref=ref),
        "inputs": SimpleNamespace(publish_release=publish, verify_packages=verify_packages),
    })


def release_allowed(event, ref, publish=False, **kwargs):
    return job_allowed("build-and-release", event, ref, publish, **kwargs)


@pytest.mark.parametrize("publish", [False, True])
def test_feature_ci_and_prs_cannot_publish_a_release(publish):
    assert not release_allowed("workflow_dispatch", "refs/heads/feature/persistent-context-learning", publish)
    assert not release_allowed("pull_request", "refs/pull/100/merge", publish)


def test_default_branch_auto_release_survives_and_manual_release_is_explicit():
    assert release_allowed("push", "refs/heads/master")
    assert release_allowed("push", "refs/tags/v1.2.3")
    assert not release_allowed("workflow_dispatch", "refs/heads/master")
    assert release_allowed("workflow_dispatch", "refs/heads/master", True)


@pytest.mark.parametrize("failure", ["test", "mlx-learning", "preflight", "package"])
def test_failed_required_learning_or_packaging_gate_prevents_release(failure):
    assert not release_allowed("workflow_dispatch", "refs/heads/master", True, failure=failure)


def test_exact_green_merge_reuse_is_preserved():
    assert release_allowed("push", "refs/heads/master", reuse=True, failure="test")
    assert not release_allowed("push", "refs/heads/master", reuse=True, failure="package")


def test_feature_branch_can_verify_packages_without_publishing():
    ref = "refs/heads/cross-platform-mlx"
    assert job_allowed("package", "workflow_dispatch", ref, verify_packages=True)
    assert not job_allowed("package", "workflow_dispatch", ref)
    assert not release_allowed("workflow_dispatch", ref, verify_packages=True)
    assert not release_allowed("workflow_dispatch", ref, True, verify_packages=True)
    assert not release_allowed("workflow_dispatch", "refs/heads/master", verify_packages=True)


def test_native_learning_lanes_fail_on_errors_and_require_both_devices():
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    mlx = jobs["mlx-learning"]
    assert {lane["device"] for lane in mlx["strategy"]["matrix"]["include"]} == {"cpu", "metal"}
    assert not mlx.get("continue-on-error")
    assert all(not step.get("continue-on-error") for step in mlx["steps"])
    commands = "\n".join(step.get("run", "") for step in mlx["steps"])
    assert "assert mx.metal.is_available()" in commands
    assert "python tools/run_ci_tests.py native" in commands
    from tools.run_ci_tests import selected_tests
    assert "tests/unit/test_mlx_packed_terminal.py" in selected_tests("native")


@pytest.mark.parametrize("worker", ["recurrent-build", "recurrent-media-build"])
def test_recurrent_reuse_allows_packaging_but_never_bypasses_release_tests(worker):
    ref = "refs/heads/master"
    assert not job_allowed("package", "push", ref, failure=worker)
    assert job_allowed("package", "push", ref, recurrent_reuse=True, failure=worker)
    assert not release_allowed("push", ref, recurrent_reuse=True, failure="test")
    assert not release_allowed("push", ref, recurrent_reuse=True, failure="package")


def test_cuda_packager_checks_host_imports_before_expensive_build():
    job = yaml.safe_load(WORKFLOW.read_text())["jobs"]["package"]
    steps = job["steps"]
    check = next(i for i, step in enumerate(steps) if step.get("name") == "Verify CUDA package host dependencies before compiling")
    build = next(i for i, step in enumerate(steps) if step.get("name") == "Build bundled runtime and test relocated first launch")
    assert check < build
    assert steps[check]["if"] == "runner.os != 'macOS'"
    assert "python -m pip install -r tools/requirements-ci.txt" in steps[check]["run"]
    assert "from core.gguf_image_runtime import validate_runtime_bundle" in steps[check]["run"]
    assert not steps[check].get("continue-on-error")
    assert job["timeout-minutes"] == 360


def test_windows_ordinary_cuda_packager_uses_same_parallel_generator_as_pro():
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    pro = next(step for step in jobs["recurrent-media-build"]["steps"] if step.get("name") == "Compile pinned denoiser graph without model weights")
    package = next(step for step in jobs["package"]["steps"] if step.get("name") == "Build bundled runtime and test relocated first launch")
    assert pro["env"]["CMAKE_GENERATOR"] == "Ninja"
    assert 'if [ "${{ runner.os }}" = "Windows" ]; then\n  export CMAKE_GENERATOR=Ninja' in package["run"]
    assert package["env"]["SMARTAI_REQUIRE_CUDA_BUILD"] == "1"


def test_cuda_compiles_are_separate_parallel_required_jobs():
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    compile_job = jobs['package-cuda-build']
    assert {(row['target'], row['component']) for row in compile_job['strategy']['matrix']['include']} == {
        (target, component) for target in ('Windows-x86_64', 'Linux-x86_64') for component in ('media', 'wheels')}
    assert compile_job['strategy']['fail-fast'] is False
    assert compile_job['timeout-minutes'] == 360
    build = next(step for step in compile_job['steps'] if step.get('name') == 'Compile and hash the ordinary CUDA runtime component')
    assert '--backend cuda' in build['run'] and '--cuda-wheelhouses-only' in build['run']
    assert 'export CMAKE_GENERATOR=Ninja' in build['run']
    package = jobs['package']
    assert 'package-cuda-build' in package['needs']
    assert not job_allowed('package', 'push', 'refs/heads/master', failure='package-cuda-build')
    assert not job_allowed('package', 'push', 'refs/heads/master', reuse=True, failure='package-cuda-build')
    assert not job_allowed('package', 'push', 'refs/heads/master', recurrent_reuse=True, failure='package-cuda-build')
    build = next(step for step in package['steps'] if step.get('name') == 'Build bundled runtime and test relocated first launch')
    assert build['env']['SMARTAI_REQUIRE_PREBUILT_CUDA'] == '1'
    assert 'package-cuda-media-downloads' in build['env']['SMARTAI_PREBUILT_CUDA_MEDIA_DIR']
    assert 'package-cuda-wheel-downloads' in build['env']['SMARTAI_PREBUILT_CUDA_WHEELS_DIR']
    for component in ('media', 'wheels'):
        downloads = [step for step in package['steps'] if step.get('uses') == 'actions/download-artifact@v4' and step.get('with', {}).get('name', '').endswith('-' + component) and 'SmartAI-package-cuda-' in step['with']['name']]
        assert len(downloads) == 1 and downloads[0]['with']['run-id'] == '${{ needs.preflight.outputs.cuda_reuse_run_id || github.run_id }}'
    assert job_allowed('package','push','refs/heads/master',cuda_reuse=True,skipped='package-cuda-build')
    assert not job_allowed('package','push','refs/heads/master',skipped='package-cuda-build')
    assert not job_allowed('package','push','refs/heads/master',cuda_reuse=True,failure='package-cuda-build')


def test_already_published_source_commit_skips_packaging_without_bypassing_manual_verification():
    ref='refs/heads/master'
    assert not job_allowed('package','push',ref,already_published=True)
    assert not job_allowed('package-cuda-build','push',ref,already_published=True)
    assert job_allowed('package','workflow_dispatch',ref,verify_packages=True)
