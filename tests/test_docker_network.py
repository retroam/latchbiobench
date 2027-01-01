"""Docker Compose network isolation tests and live container integration tests."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.agent import react, sandbox_agent_bridge
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput, ModelUsage, get_model
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import bash
from inspect_ai.util import sandbox as get_sandbox

from latchbiobench import load_latchbiobench_dataset
from latchbiobench.data_manifest import DOCKER_DIR, get_sandbox_compose_path
from latchbiobench.dataset import resolve_sandbox_spec
from latchbiobench.latchbiobench import DEFAULT_SANDBOX

EXPECTED_SANDBOX_PROFILES: tuple[str, ...] = (
    "tier1",
    "autoimmunitybench",
    "biosecbench_optimization_protein",
    "cvdbench",
    "dietbench",
    "oligodesignbench",
    "peptide_discovery_txbench",
    "proteomicsbench_bottom_up",
    "stibacterialbench",
    "viralstibench",
)


def _load_compose_yaml(compose_path: Path) -> dict[str, Any]:
    data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"Compose file did not parse to a mapping: {compose_path}"
    return data


def _profile_name_from_compose_path(compose_path: Path) -> str:
    rel = compose_path.relative_to(DOCKER_DIR)
    if rel.parts == ("tier1", "compose.yaml"):
        return "tier1"
    if len(rel.parts) == 3 and rel.parts[0] == "harbor" and rel.parts[2] == "compose.yaml":
        return rel.parts[1]
    raise AssertionError(f"Unexpected compose file layout under docker/: {rel}")


def _require_docker_daemon() -> None:
    if shutil.which("docker") is None:
        pytest.skip("docker CLI is not installed in this environment")
    result = subprocess.run(
        ["docker", "info"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
        pytest.skip(f"Docker daemon is unavailable: {detail}")


def _build_isolated_integration_compose(tmp_path: Path) -> Path:
    """Create a test Compose file carrying the exact isolation settings of tier1/compose.yaml.

    By default, swaps only ``build`` for ``image: python:3.12-slim`` so the
    integration test validates live container isolation quickly without compiling
    bioinformatics wheels. Set ``LATCHBIOBENCH_DOCKER_TEST_USE_TIER1_BUILD=1`` to
    test the full Tier 1 image build directly.
    """
    tier1_compose = get_sandbox_compose_path("tier1")
    if os.environ.get("LATCHBIOBENCH_DOCKER_TEST_USE_TIER1_BUILD") == "1":
        return tier1_compose

    config = _load_compose_yaml(tier1_compose)
    default_service = dict(config["services"]["default"])
    default_service.pop("build", None)
    default_service["image"] = "python:3.12-slim"
    default_service["working_dir"] = "/workspace"
    config["services"]["default"] = default_service

    out_path = tmp_path / "compose.yaml"
    out_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return out_path


def _mock_tool_call(tool_name: str, tool_arguments: dict[str, Any]) -> ModelOutput:
    out = ModelOutput.for_tool_call(
        model="mockllm/model",
        tool_name=tool_name,
        tool_arguments=tool_arguments,
    )
    out.usage = ModelUsage(input_tokens=10, output_tokens=5, total_tokens=15)
    return out


def test_all_ten_compose_profiles_exist_and_cover_every_sample() -> None:
    compose_files = sorted(DOCKER_DIR.rglob("compose.yaml"))
    discovered_profiles = tuple(
        sorted(_profile_name_from_compose_path(path) for path in compose_files)
    )
    assert len(compose_files) == 10
    assert discovered_profiles == tuple(sorted(EXPECTED_SANDBOX_PROFILES))

    dataset = load_latchbiobench_dataset(shuffle=False)
    referenced_profiles: set[str] = set()
    for sample in dataset:
        assert sample.metadata is not None
        profile = str(sample.metadata["sandbox_profile"])
        referenced_profiles.add(profile)
        compose_path = get_sandbox_compose_path(profile)
        assert compose_path in compose_files

    assert referenced_profiles == set(EXPECTED_SANDBOX_PROFILES)


@pytest.mark.parametrize("profile", EXPECTED_SANDBOX_PROFILES)
def test_compose_profile_enforces_network_isolation(profile: str) -> None:
    compose_path = get_sandbox_compose_path(profile)
    config = _load_compose_yaml(compose_path)

    services = config.get("services")
    assert isinstance(services, dict), f"{profile}: missing services mapping"
    assert services, f"{profile}: empty services mapping"
    assert "default" in services, f"{profile}: missing 'default' service"

    # Top-level networks must not attach an external/egress-capable network.
    top_networks = config.get("networks")
    if top_networks is not None:
        assert isinstance(top_networks, dict)
        for net_name, net_cfg in top_networks.items():
            assert isinstance(net_cfg, dict), (
                f"{profile}: top-level network {net_name!r} must be a mapping"
            )
            assert net_cfg.get("internal") is True, (
                f"{profile}: top-level network {net_name!r} must set internal: true"
            )

    for service_name, raw_service in services.items():
        assert isinstance(raw_service, dict)
        assert raw_service.get("network_mode") == "none", (
            f"{profile} ({service_name}): must set network_mode: none to block outbound egress"
        )
        assert not raw_service.get("ports"), f"{profile} ({service_name}): must not publish ports"
        assert not raw_service.get("extra_hosts"), (
            f"{profile} ({service_name}): must not configure extra_hosts"
        )
        assert not raw_service.get("privileged"), (
            f"{profile} ({service_name}): must not run privileged"
        )
        assert not raw_service.get("cap_add"), (
            f"{profile} ({service_name}): must not add Linux capabilities"
        )
        assert not raw_service.get("volumes"), (
            f"{profile} ({service_name}): must not mount host volumes"
        )

    x_modal = config.get("x-modal")
    if isinstance(x_modal, dict):
        assert x_modal.get("block_network") is True, (
            f"{profile}: x-modal.block_network must be true to block outbound egress"
        )
        assert not x_modal.get("volumes"), (
            f"{profile}: x-modal must not mount external Modal volumes"
        )


@pytest.mark.parametrize("profile", EXPECTED_SANDBOX_PROFILES)
def test_compose_profile_validates_with_docker_compose_config(profile: str) -> None:
    if shutil.which("docker") is None:
        pytest.skip("docker CLI is not installed")

    compose_path = get_sandbox_compose_path(profile)
    result = subprocess.run(
        ["docker", "compose", "-f", str(compose_path), "config", "--format", "json"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, (
        f"docker compose config failed for {profile} ({compose_path}): {result.stderr}"
    )

    resolved = json.loads(result.stdout)
    services = resolved.get("services", {})
    assert "default" in services
    for service_name, service_cfg in services.items():
        assert service_cfg.get("network_mode") == "none", (
            f"Resolved compose config for {profile} ({service_name}) did not keep network_mode=none"
        )


def test_default_sandbox_and_dockerfiles_match_isolated_setup() -> None:
    assert isinstance(DEFAULT_SANDBOX, tuple)
    sandbox_type, compose_str = DEFAULT_SANDBOX
    assert sandbox_type == "docker"
    compose_path = Path(str(compose_str))
    assert compose_path == get_sandbox_compose_path("tier1")
    config = _load_compose_yaml(compose_path)
    assert config["services"]["default"]["network_mode"] == "none"

    for profile in EXPECTED_SANDBOX_PROFILES:
        prof_path = get_sandbox_compose_path(profile)
        prof_cfg = _load_compose_yaml(prof_path)
        build_cfg = prof_cfg["services"]["default"].get("build")
        if isinstance(build_cfg, dict):
            context_dir = (prof_path.parent / str(build_cfg["context"])).resolve()
            dockerfile = context_dir / str(build_cfg["dockerfile"])
            assert dockerfile.is_file(), f"Missing Dockerfile for {profile}: {dockerfile}"


def test_integration_compose_helper_preserves_tier1_network_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LATCHBIOBENCH_DOCKER_TEST_USE_TIER1_BUILD", raising=False)
    compose_path = _build_isolated_integration_compose(tmp_path)
    config = _load_compose_yaml(compose_path)
    default_svc = config["services"]["default"]
    assert default_svc["network_mode"] == "none"
    assert default_svc["init"] is True
    assert default_svc["command"] == "tail -f /dev/null"
    assert "build" not in default_svc

    # Verify the in-container probe script has valid Python syntax.
    compile(_IN_CONTAINER_PROBE, "<in_container_probe>", "exec")


def test_tier1_dockerfile_pins_all_pip_packages() -> None:
    dockerfile = (DOCKER_DIR / "tier1" / "Dockerfile").read_text(encoding="utf-8")
    in_pip = False
    packages: list[str] = []
    for raw_line in dockerfile.splitlines():
        line = raw_line.strip()
        if line.startswith("RUN pip install"):
            in_pip = True
            continue
        if in_pip:
            pkg = line.rstrip("\\").strip()
            if pkg:
                packages.append(pkg)
            if not line.endswith("\\"):
                in_pip = False
    assert packages, "Expected pip packages in tier1/Dockerfile"
    unpinned = [p for p in packages if "==" not in p]
    assert not unpinned, f"Unpinned packages in tier1/Dockerfile: {unpinned}"


def test_resolve_sandbox_spec_always_uses_isolated_compose_file() -> None:
    tier1_compose = get_sandbox_compose_path("tier1")

    assert resolve_sandbox_spec(tier1_compose, sandbox_provider="docker") == (
        "docker",
        str(tier1_compose),
    )
    assert resolve_sandbox_spec(tier1_compose, sandbox_provider="modal") == (
        "modal",
        str(tier1_compose),
    )
    cfg = _load_compose_yaml(tier1_compose)
    assert cfg["x-modal"]["block_network"] is True
    assert "volumes" not in cfg["x-modal"]


_IN_CONTAINER_PROBE = """
import json
import socket
import threading
import urllib.error
import urllib.request
from pathlib import Path

released = json.loads(Path("/workspace/data/released.json").read_text(encoding="utf-8"))

# 1. Verify loopback works inside network_mode: none (required by sandbox_agent_bridge)
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind(("127.0.0.1", 0))
port = server.getsockname()[1]
server.listen(1)

def _serve() -> None:
    conn, _ = server.accept()
    with conn:
        conn.sendall(b"pong")

thread = threading.Thread(target=_serve, daemon=True)
thread.start()
with socket.create_connection(("127.0.0.1", port), timeout=5) as client:
    loopback_reply = client.recv(16).decode("utf-8")
thread.join(timeout=5)
server.close()

# 2. Verify direct external IP socket egress is blocked
direct_ip_blocked = False
direct_ip_error = ""
try:
    with socket.create_connection(("1.1.1.1", 443), timeout=3):
        pass
except OSError as exc:
    direct_ip_blocked = True
    direct_ip_error = f"{type(exc).__name__}: {exc}"

# 3. Verify external DNS / HTTPS egress is blocked
http_blocked = False
http_error = ""
try:
    with urllib.request.urlopen("https://example.com", timeout=3) as resp:
        resp.read(16)
except (urllib.error.URLError, OSError) as exc:
    http_blocked = True
    http_error = f"{type(exc).__name__}: {exc}"

result = {
    "released_token": released["token"],
    "loopback_ok": loopback_reply == "pong",
    "direct_ip_blocked": direct_ip_blocked,
    "direct_ip_error": direct_ip_error,
    "http_blocked": http_blocked,
    "http_error": http_error,
}
Path("eval_answer.json").write_text(json.dumps(result), encoding="utf-8")
print(json.dumps(result))
""".strip()


@pytest.mark.docker
def test_docker_agent_accesses_released_files_and_harness_while_blocking_external_network(
    tmp_path: Path,
) -> None:
    """Live Docker integration test for Issue 2 network isolation.

    Verifies inside a real Docker container configured from tier1/compose.yaml
    (network_mode: none) that:
    1. Trusted host-side provisioning can place released files into the sandbox
       and the agent can read them.
    2. The agent communicates with the Inspect harness via ReAct bash tool calls
       and submission, and loopback (127.0.0.1) works for sandbox_agent_bridge.
    3. Outbound external TCP and HTTPS/DNS requests are blocked.
    """
    _require_docker_daemon()
    compose_path = _build_isolated_integration_compose(tmp_path)
    expected_token = "trusted-release-token-42"

    @solver
    def provision_released_file() -> Solver:
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            sbx = get_sandbox()
            await sbx.exec(["mkdir", "-p", "/workspace/data"])
            await sbx.write_file(
                "/workspace/data/released.json",
                json.dumps({"token": expected_token}),
            )
            return state

        return solve

    @scorer(metrics=[accuracy()])
    def verify_isolation_scorer():
        async def score(state: TaskState, target: Target) -> Score:
            raw = await get_sandbox().read_file("eval_answer.json")
            payload = json.loads(raw)
            passed = (
                payload.get("released_token") == expected_token
                and payload.get("loopback_ok") is True
                and payload.get("direct_ip_blocked") is True
                and payload.get("http_blocked") is True
            )
            return Score(
                value=CORRECT if passed else INCORRECT,
                answer=raw,
                explanation=f"Isolation probe payload: {payload}",
                metadata=payload,
            )

        return score

    probe_cmd = f"python3 - <<'PY'\n{_IN_CONTAINER_PROBE}\nPY"
    model = get_model(
        "mockllm/model",
        custom_outputs=[
            _mock_tool_call("bash", {"cmd": probe_cmd}),
            _mock_tool_call("submit", {"answer": "done"}),
        ],
    )

    [log] = inspect_eval(
        Task(
            dataset=[
                Sample(
                    id="docker_network_isolation_probe",
                    input="Verify released file access, loopback, and blocked egress.",
                )
            ],
            setup=provision_released_file(),
            solver=react(tools=[bash(timeout=30)], attempts=1),
            scorer=verify_isolation_scorer(),
            sandbox=("docker", str(compose_path)),
        ),
        model=model,
        log_dir=str(tmp_path / "logs"),
        display="none",
    )

    assert log.status == "success", f"Eval failed: {log.error}"
    assert log.results is not None
    assert log.results.scores[0].metrics["accuracy"].value == 1.0


@pytest.mark.docker
def test_docker_sandbox_agent_bridge_communicates_under_network_none(
    tmp_path: Path,
) -> None:
    """Verify CLI-agent sandbox_agent_bridge reaches host model under network_mode: none."""
    _require_docker_daemon()
    compose_path = _build_isolated_integration_compose(tmp_path)

    bridge_client_script = """
import json
import urllib.request

req = urllib.request.Request(
    "http://127.0.0.1:13131/v1/chat/completions",
    data=json.dumps({
        "model": "inspect",
        "messages": [{"role": "user", "content": "ping"}],
    }).encode("utf-8"),
    headers={"Content-Type": "application/json", "Authorization": "Bearer inspect"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=15) as resp:
    body = json.loads(resp.read().decode("utf-8"))
assert body["choices"][0]["message"]["content"] == "bridge-pong", body
print("BRIDGE_OK")
""".strip()

    @solver
    def bridge_probe_solver() -> Solver:
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            async with sandbox_agent_bridge(port=13131):
                res = await get_sandbox().exec(
                    ["python3", "-c", bridge_client_script],
                    timeout=30,
                )
            assert res.success, f"Bridge request failed: {res.stderr}\n{res.stdout}"
            assert "BRIDGE_OK" in res.stdout
            await get_sandbox().write_file("bridge_ok.txt", "BRIDGE_OK")
            return state

        return solve

    @scorer(metrics=[accuracy()])
    def bridge_ok_scorer():
        async def score(state: TaskState, target: Target) -> Score:
            content = await get_sandbox().read_file("bridge_ok.txt")
            return Score(value=CORRECT if content.strip() == "BRIDGE_OK" else INCORRECT)

        return score

    reply = ModelOutput.from_content(model="mockllm/model", content="bridge-pong")
    reply.usage = ModelUsage(input_tokens=5, output_tokens=5, total_tokens=10)
    model = get_model("mockllm/model", custom_outputs=[reply])

    [log] = inspect_eval(
        Task(
            dataset=[
                Sample(
                    id="docker_bridge_probe",
                    input="Verify sandbox_agent_bridge under network_mode: none.",
                )
            ],
            solver=bridge_probe_solver(),
            scorer=bridge_ok_scorer(),
            sandbox=("docker", str(compose_path)),
        ),
        model=model,
        log_dir=str(tmp_path / "logs"),
        display="none",
    )

    assert log.status == "success", f"Eval failed: {log.error}"
    assert log.results is not None
    assert log.results.scores[0].metrics["accuracy"].value == 1.0
