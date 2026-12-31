import yaml
import subprocess
import re
import hashlib
import json
import time
import shutil
import os
from functools import lru_cache
from pathlib import Path


def net_url(sha, net_name):
    """
    The direct download URL of a published net; it goes live when the job
    that published it finishes and the runner uploads the artifacts.
    """

    return (
        f"{os.environ.get('CI_PROJECT_URL', '')}/-/jobs/"
        f"{os.environ.get('CI_JOB_ID', '?')}"
        f"/artifacts/raw/step_{sha}/{net_name}"
    )


def final_path(recorded, sha):
    """
    The file named by a path recorded in scratch/<sha>/final.yaml, as this run
    sees it. The path is absolute under the working directory of the run that
    finished the step, which may share the scratch through another mount or
    symlink and so use a different prefix. The part after /scratch/<sha>/ is
    resolved in this run's scratch; the recorded path is kept if that fails.
    """

    recorded = Path(recorded)
    _, marker, rel = str(recorded).rpartition(f"/scratch/{sha}/")
    if marker:
        local = Path.cwd() / "scratch" / sha / rel
        if local.exists():
            return local
    return recorded


def net_variants(step):
    """
    The nets a training step exports: "net", the trained weights, and "ema",
    their exponential moving average, if the step trains with an ema-decay.
    """

    ema_decay = step["run"].get("other_options", {}).get("ema-decay", 0)
    return ["net", "ema"] if float(ema_decay) > 0 else ["net"]


def load_final_net(sha, variant="net"):
    """
    The entry of a net (see net_variants) in scratch/<sha>/final.yaml, with
    the paths as this run sees them.
    """

    final_yaml_file = Path.cwd() / "scratch" / sha / "final.yaml"
    assert final_yaml_file.exists(), f"{final_yaml_file} does not exist"
    with open(final_yaml_file) as f:
        final = yaml.safe_load(f)

    if variant != "net":
        assert variant in final, f"Step {sha} did not export a net '{variant}'"
        # both nets come from the same checkpoint
        final = {"checkpoint": final["checkpoint"], **final[variant]}

    for key in ("std_nnue", "checkpoint"):
        final[key] = final_path(final[key], sha)
        assert final[key].exists(), f"{final[key]} does not exist"

    return final


def reroot_path(recorded, base=None):
    """
    The recorded absolute path, as this run sees it. The path was recorded
    under the working directory of the run that wrote it, which may share
    its scratch or data through another mount or symlink and so use a
    different prefix. The part after the run-dir markers is re-rooted onto
    this run's working directory, keeping the recorded path if that fails.
    """

    recorded = Path(recorded)

    if recorded.exists():
        return recorded

    base = Path(base) if base else Path.cwd()

    for marker in ("/scratch/", "/data/"):
        head, found, tail = str(recorded).rpartition(marker)
        if found and head:
            local = base / marker[1:] / tail
            if local.exists():
                return local

    return recorded


def reroot_config_paths(config_file, destination):
    """
    A copy of the fastchess config.json with the engine, net and book paths
    re-rooted onto this run, for resuming a match that was started under
    another mount or symlink. Returns the destination.
    """

    with open(config_file) as f:
        config = json.load(f)

    for engine in config.get("engines", []):
        for key in ("cmd", "dir"):
            if engine.get(key):
                engine[key] = str(reroot_path(engine[key]))

        for option in engine.get("options", []):
            if (
                isinstance(option, list)
                and len(option) == 2
                and option[0] == "EvalFile"
            ):
                option[1] = str(reroot_path(option[1]))

    if config.get("opening", {}).get("file"):
        config["opening"]["file"] = str(reroot_path(config["opening"]["file"]))

    with open(destination, mode="w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    return destination


def find_most_recent(root, file):
    last_files = list(root.rglob(file))
    if not last_files:
        return None

    # Sort by modification time
    last_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return last_files[0]


def sha256sum(filename):
    hash_sha256 = hashlib.sha256()
    with open(filename, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_sha256.update(chunk)
    return hash_sha256.hexdigest()


@lru_cache(maxsize=1)
def github_ssh_available() -> bool:
    if not shutil.which("ssh"):
        return False

    try:
        result = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-T",
                "git@github.com",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return False

    output = (result.stdout or "") + (result.stderr or "")
    return (
        result.returncode == 1
        and "successfully authenticated" in output
    )


def github_repo_url(owner: str, repo: str) -> str:
    if github_ssh_available():
        return f"git@github.com:{owner}/{repo}.git"
    return f"https://github.com/{owner}/{repo}.git"


class MyDumper(yaml.Dumper):
    """
    Adjust yaml output to what is expected in gitlab CI...
    """

    def increase_indent(self, flow=False, indentless=False):
        _ = indentless  # intentionally unused, kept for compatibility
        return super(MyDumper, self).increase_indent(flow, False)


def supports_numactl() -> bool:
    if not shutil.which("numactl"):
        return False
    try:
        result = subprocess.run(
            ["numactl", "--hardware"], capture_output=True, timeout=5
        )
        return result.returncode == 0
    except Exception:
        return False

def flatten_cmd(cmd):
    flattened_cmd = []
    if isinstance(cmd, str):
        # preserving quoted substrings as single arguments
        # only difference is preservation of whitespace
        flattened_cmd = [cmd]
    elif isinstance(cmd, dict):
        for k, v in cmd.items():
            if isinstance(v, bool):
                if v:
                    flattened_cmd += [f"--{k}"]
                else:
                    flattened_cmd += [f"--no-{k}"]
            else:
                flattened_cmd += [f"--{k}={v}"]
    elif isinstance(cmd, list):
        for item in cmd:
            flattened_cmd += flatten_cmd(item)
    else:
        raise ValueError(f"Unsupported command format: {cmd}")
    return flattened_cmd

def execute(name, cmd, cwd, fail_is_ok, filter_re=None, env=None, stdin_lines=None):
    """
    wrapper to execute a shell command
    """

    output = []

    if filter_re and isinstance(filter_re, str):
        filter_re = re.compile(filter_re)

    gmtime = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())

    print(f"\n➡️  [{gmtime}][{name}] {' '.join(cmd)} (cwd={cwd or '$(current)'})")
    print("-------------------------------------------------------------")

    cwd.mkdir(parents=True, exist_ok=True)

    process = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE if stdin_lines else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process is not None, f"Failed to start process for command: {cmd}"

    if stdin_lines:
        assert process.stdin is not None, f"Process {cmd} has no stdin"
        for line in stdin_lines:
            process.stdin.write(line + "\n")
        process.stdin.flush()
        process.stdin.close()

    assert process.stdout is not None, f"Process {cmd} has no stdout"

    while True:
        stdout_line = process.stdout.readline()

        if stdout_line:
            if not filter_re or not filter_re.search(stdout_line):
                print(stdout_line, end="", flush=True)
                output.append(stdout_line)

        if not stdout_line and process.poll() is not None:
            break

    gmtime = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    if process.returncode:
        fail_symbol = "⚠️" if fail_is_ok else "❌"
        print(
            f"{fail_symbol} [{gmtime}][{name}] failed with exit code {process.returncode}"
        )
        assert fail_is_ok
    else:
        print(f"✅ [{gmtime}][{name}] completed successfully.")

    return output
