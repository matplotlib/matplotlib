#!/usr/bin/env python3
"""
Optimize the performance of GitHub macOS runners by disabling unneeded services,
building GitHub Actions caches, and parallelizing tasks.

Run as ``python tools/macos_runner_tool.py <command>``.

Notes
-----
The following commands are available:

prepare-diff --manifest MANIFEST --input INPUT
    Records the state of every entry under INPUT to MANIFEST.

    MANIFEST
        Path of the manifest file to write.
    INPUT
        Directory whose entries are recorded.

create-diff --manifest MANIFEST --input INPUT --output OUTPUT
    Copies every entry under INPUT that was added or changed since MANIFEST
    was written into OUTPUT, along with any missing parent directories.

    MANIFEST
        Path of the manifest file written by prepare-diff.
    INPUT
        Directory to compare against MANIFEST.
    OUTPUT
        Directory that receives the changed entries. Replaced if it exists.

prune-homebrew --input INPUT
    Removes unneeded files such as documentation from every package directory under
    INPUT/Cellar, keeping the directories themselves.
    Intended to run on the output of create-diff.

    INPUT
        Homebrew directory to prune.

preserve-tools
    Copies gnu-tar, Zstandard, and associated libraries to /usr/local
    and modifies linker entries so the binaries can be run from this location.
    These binaries must be present in PATH for GitHub's 'actions/cache/restore' to work.

disable-services
    Disables various unneeded macOS system services which waste
    resources better spent installing packages or compiling.

prepare-for-install
    Applies workarounds related to pre-installed Homebrew packages.

install-packages
    Performs the following in parallel:
    - Uses `brew upgrade` or `brew install` to upgrade/install PACKAGES.
    - Manually installs each font specified by FONT_CASKS.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


# === Configuration =======================================

# Homebrew packages that will be installed on every run.
PACKAGES = {
    "ccache", "ffmpeg", "ghostscript",
    "gobject-introspection", "gtk4",
    "imagemagick", "ninja"
}

# Homebrew cask names of fonts to install
FONT_CASKS = {"font-noto-sans-cjk", "font-noto-sans-cjk-sc"}

# Globs of files/directories to prune in the "prune-homebrew" task.
PRUNE_HOMEBREW_GLOBS = (
    "Cellar/*/*/share/doc",  # Remove documentation/man entries/info
    "Cellar/*/*/share/man",
    "Cellar/*/*/share/info",
    "Cellar/*/*/lib/lib*.a",  # We only use dylibs, not static libraries
)

# System services to disable
SERVICES = (
    # Diagnostics sent to Apple
    ("system", "com.apple.SubmitDiagInfo"),

    # Marketing / Analytics / Telemetry
    ("gui", "com.apple.amsengagementd"),  # Apple Media Services "Engagement"
    ("gui", "com.apple.triald"),  # A/B testing, telemetry
    ("system", "com.apple.triald.system"),  # A/B testing, telemetry

    # Image file analysis / VisualIntelligence
    ("gui", "com.apple.mediaanalysisd"),
    ("gui", "com.apple.visualintelligenced"),

    # Siri Search / Knowledge Graph / Apple Intelligence / etc
    ("gui", "com.apple.duetexpertd"),
    ("gui", "com.apple.intelligencecontextd"),
    ("gui", "com.apple.intelligenceflowd"),
    ("gui", "com.apple.intelligenceplatformd"),
    ("gui", "com.apple.intelligencetasksd"),
    ("gui", "com.apple.knowledge-agent"),
    ("gui", "com.apple.knowledgeconstructiond"),
    ("gui", "com.apple.parsec-fbf"),
    ("gui", "com.apple.parsecd"),
    ("gui", "com.apple.proactived"),
    ("gui", "com.apple.proactiveeventtrackerd"),
    ("gui", "com.apple.siriactionsd"),
    ("gui", "com.apple.siriappintentsd"),
    ("gui", "com.apple.siriinferenced"),
    ("gui", "com.apple.siriknowledged"),
    ("gui", "com.apple.sirittsd"),
    ("gui", "com.apple.spotlightknowledged"),
    ("gui", "com.apple.suggestd"),
    ("system", "com.apple.coreduetd"),
    ("user", "com.apple.siri.context.service"),
    ("user", "com.apple.siri-distributed-evaluation"),
    ("user", "com.apple.routined"),
)

# Debug services will be disabled unless we are running with
# "Re-run jobs -> Enable debug logging" turned on. In the event of a crash or spin,
# these can further exacerbate the situation.
DEBUG_SERVICES = (
    ("system", "com.apple.spindump"),
    ("system", "com.apple.ReportCrash.Root"),
    ("system", "com.apple.CrashReporterSupportHelper"),
    ("gui", "com.apple.spindump_agent"),
    ("gui", "com.apple.ReportCrash")
)

# Lingering processes to kill after disabling system services.
# Exercise caution as `killall -9 -m` uses partial matching.
PROCESSES_TO_KILL = (
    r"^[Ss]iri.*",
    r"Intelligence",
    r"CrashReporter",
)


# === Implementation ======================================

def run_brew_info(*args: str) -> dict:
    """Return Homebrew package metadata for the requested formulae or casks."""
    result = subprocess.run(
        ["brew", "info", "--json=v2", *args],
        check=True,
        capture_output=True,
        text=True,
    )

    return json.loads(result.stdout)


def download_cask(name: str, destination: Path) -> None:
    """
    Download the named Homebrew cask to the specified destination.

    The URL and SHA-256 hash of the cask are looked up with `brew info`.
    """
    ATTEMPTS = 3
    TIMEOUT = 60

    info = run_brew_info("--cask", name)
    cask = info["casks"][0]
    url = cask["url"]
    expected_hash = cask["sha256"]

    for attempt in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT) as response:
                with destination.open("wb") as f:
                    shutil.copyfileobj(response, f)
            break
        except OSError as e:
            permanent = isinstance(e, urllib.error.HTTPError) and e.code < 500
            if permanent or attempt == ATTEMPTS - 1:
                raise
            time.sleep(2 ** attempt)

    with destination.open("rb") as f:
        actual_hash = hashlib.file_digest(f, "sha256").hexdigest()
    if (expected_hash != "no_check") and (actual_hash != expected_hash):
        raise RuntimeError(
            f"SHA-256 mismatch for {url}: expected {expected_hash}, got {actual_hash}"
        )


def make_manifest_dict(root: Path) -> dict[str, list]:
    """Return the type, mode, size, mtime, or link target of every entry under root."""
    entries = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            path = os.path.join(dirpath, name)
            try:
                st = os.lstat(path)
                if stat.S_ISLNK(st.st_mode):
                    entry = ["l", os.readlink(path)]
                elif stat.S_ISDIR(st.st_mode):
                    entry = ["d", st.st_mode]
                else:
                    entry = ["f", st.st_mode, st.st_size, st.st_mtime_ns]
            except FileNotFoundError:
                # File removed while scanning
                continue
            entries[os.path.relpath(path, root)] = entry
    return entries


def run_tasks(*tasks: Task) -> None:
    """
    Run the specified tasks in parallel using a ThreadPoolExecutor.

    The output of each task is printed using GitHub Actions grouping syntax.
    """
    exit_code = 0
    with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
        futures = [(task.name, executor.submit(task)) for task in tasks]
        for name, future in futures:
            code, out, elapsed = future.result()
            print(f"::group::{name} (exit {code}, {elapsed:.2f}s)")
            if out:
                print(out)
            print("::endgroup::")
            sys.stdout.flush()
            exit_code = exit_code or code
    if exit_code:
        sys.exit(exit_code)


class Task:
    """Represent an abstract task. Used with `run_tasks`."""
    name: str
    extra_env: Mapping[str, str] | None
    _log_lines: list[str]

    def __init__(self, name: str) -> None:
        self.name = name
        self.extra_env = None
        self._log_lines = []
        self._start = time.perf_counter()

    def execute(self, tmp_path: Path) -> None:
        """
        Perform the work of the task.

        Parameters
        ----------
        tmp_path : pathlib.Path
            A temporary directory available to the task.

        Raises
        ------
        NotImplementedError
            Always, unless overridden by a subclass.
        """
        raise NotImplementedError

    def log(self, line: str) -> None:
        """Add a timestamp and string to the output log."""
        self._log_lines.append(f"[{time.perf_counter() - self._start:8.2f}s] {line}")

    def run(self, cmd: str | Path, *args: str | Path, check: bool = True) -> int:
        """
        Run a subprocess and collect its output with timestamps.

        Parameters
        ----------
        cmd : str or pathlib.Path
            The command.
        *args : str or pathlib.Path
            The command's arguments.
        check : bool, default True
            If True, raise on a non-zero exit status.

        Returns
        -------
        int
            The subprocess's exit status.

        Raises
        ------
        subprocess.CalledProcessError
            If `check` is True and the subprocess exits with a non-zero status.
        """

        argv = (cmd, *args)
        env = {**os.environ, **self.extra_env} if self.extra_env else None
        with subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True
        ) as proc:
            for line in proc.stdout:
                self.log(line.rstrip("\n"))
        if check and proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, argv)
        return proc.returncode

    def run_bash(self, cmd: str, *args: str | Path, check: bool = True) -> int:
        """Pass the specified string into `bash -c`"""
        return self.run("bash", "-c", cmd, "bash", *args, check=check)

    def __call__(self) -> tuple[int, str, float]:
        try:
            with tempfile.TemporaryDirectory(delete=False) as tmp:
                tmp_path = Path(tmp)
                self.execute(tmp_path)
            code = 0
        except subprocess.CalledProcessError as e:
            if e.stderr:
                for line in e.stderr.splitlines():
                    self.log(line)
            cmd = shlex.join(str(arg) for arg in e.cmd)
            self.log(f"Command failed (exit {e.returncode}): {cmd}")
            code = e.returncode
        except Exception:
            for line in traceback.format_exc().splitlines():
                self.log(line)
            code = 1
        return (code, "\n".join(self._log_lines), time.perf_counter() - self._start)


class PrepareDiffTask(Task):
    """Record the contents of an input directory to a manifest file."""

    def __init__(self, manifest: Path, input: Path) -> None:
        super().__init__("PrepareDiffTask")
        self._manifest = manifest
        self._input = input

    def execute(self, tmp_path: Path) -> None:
        with open(self._manifest, "w") as f:
            json.dump(make_manifest_dict(self._input), f)


class CreateDiffTask(Task):
    """
    Compare the entries in a manifest file to an input directory and
    copy all changed files to an output directory.
    """

    def __init__(self, manifest: Path, input: Path, output: Path) -> None:
        super().__init__("CreateDiffTask")
        self._manifest = manifest
        self._input = input
        self._output = output

    @staticmethod
    def _copy(src: Path, dst: Path) -> None:
        """Copy a single file, symlink, or directory (without contents) to dst."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        if src.is_symlink():
            dst.symlink_to(src.readlink())
        elif src.is_dir():
            dst.mkdir(exist_ok=True)
        else:
            shutil.copy2(src, dst, follow_symlinks=False)

    def execute(self, tmp_path: Path) -> None:
        before = json.loads(self._manifest.read_text())
        after = make_manifest_dict(self._input)

        changed = sorted(p for p in after if before.get(p) != after[p])

        self._output.mkdir(parents=True, exist_ok=True)
        for entry in self._output.iterdir():
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()

        dirs = []
        prefix = self._input
        for rel in map(Path, changed):
            for parent in reversed(rel.parents):
                if parent.parts and not os.path.lexists(self._output / parent):
                    self._copy(prefix / parent, self._output / parent)
                    dirs.append(parent)
            src = prefix / rel
            self._copy(src, self._output / rel)
            if src.is_dir() and not src.is_symlink():
                dirs.append(rel)

        for rel in reversed(dirs):
            shutil.copystat(prefix / rel, self._output / rel, follow_symlinks=False)
        shutil.copystat(self._input, self._output)


class PruneHomebrewTask(Task):
    """
    Removes unneeded files such as documentation from the specified Homebrew directory.
    Intended to be used prior to saving a directory to the GitHub Actions cache.
    """

    def __init__(self, input: Path, globs: list[str]) -> None:
        super().__init__("PruneHomebrewTask")
        self._input = input
        self._globs = globs

    def execute(self, tmp_path: Path) -> None:
        for glob in self._globs:
            for target in self._input.glob(glob):
                if target.is_symlink() or target.is_file():
                    if target.is_file():
                        target.unlink()
                        self.log(f"Removed {target}")
                    continue
                if not target.is_dir():
                    continue
                for entry in target.iterdir():
                    if entry.is_dir() and not entry.is_symlink():
                        shutil.rmtree(entry)
                    else:
                        entry.unlink()
                    self.log(f"Removed {entry}")


class PreserveToolsTask(Task):
    """
    Preserve select tools by copying to /usr/local and rewriting linker entries.
    This is necessary as GitHub's actions/cache/restore needs both gtar and unzstd
    """

    def __init__(self) -> None:
        super().__init__("PreserveToolsTask")

    def execute(self, tmp_path: Path) -> None:
        HOMEBREW_PATH = Path("/opt/homebrew")
        OUT_BIN_DIR = Path("/usr/local/bin")
        OUT_LIB_DIR = Path("/usr/local/lib")
        BINS = ("zstd", "zstdmt", "unzstd", "gtar")
        LIBS = ("libzstd.1.dylib", "liblzma.5.dylib", "liblz4.1.dylib")

        def get_linker_entries_to_rewrite(path: Path):
            cmd = ("otool", "-L", str(path))
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            entries = [
                line.split(" (compatibility", 1)[0].strip()
                for line in result.stdout.splitlines()[1:]
            ]
            return [e for e in entries if e.startswith(str(HOMEBREW_PATH))]

        def rewrite_linker_entries(path: Path):
            to_rewrite = get_linker_entries_to_rewrite(path)

            if len(to_rewrite) == 0:
                return

            args: list[str | Path] = []
            for entry in to_rewrite:
                args += ["-change", entry, OUT_LIB_DIR / Path(entry).name]

            self.run("sudo", "install_name_tool", *args, path)
            self.run("sudo", "codesign", "--force", "--sign", "-", path)

        self.run("sudo", "mkdir", "-p", OUT_BIN_DIR, OUT_LIB_DIR)

        for bin in BINS:
            self.run("sudo", "cp", "-L", HOMEBREW_PATH / "bin" / bin, OUT_BIN_DIR)
            self.run("sudo", "chmod", "u+w", OUT_BIN_DIR / bin)

        for lib in LIBS:
            self.run("sudo", "cp", "-L", HOMEBREW_PATH / "lib" / lib, OUT_LIB_DIR)
            self.run("sudo", "chmod", "u+w", OUT_LIB_DIR / lib)

        for bin in BINS:
            rewrite_linker_entries(OUT_BIN_DIR / bin)

        for bin in BINS:
            self.run("file", OUT_BIN_DIR / bin)
            self.run(OUT_BIN_DIR / bin, "--version")
            self.run("otool", "-L", OUT_BIN_DIR / bin)


class DisableServicesTask(Task):
    """Disable various unneeded macOS system services."""

    def __init__(self, services: Sequence[tuple[str, str]]) -> None:
        super().__init__("DisableServicesTask")
        self._services = list(services)

    def execute(self, tmp_path: Path) -> None:
        for domain, name in self._services:
            if domain not in {"gui", "user", "system"}:
                raise ValueError(f"Unsupported domain: {domain}")

            uid = "" if domain == "system" else f"{os.getuid()}/"
            specifier = f"{domain}/{uid}{name}"

            self.run("sudo", "launchctl", "bootout", specifier, check=False)
            self.run("sudo", "launchctl", "disable", specifier, check=False)

        for pattern in PROCESSES_TO_KILL:
            self.run("sudo", "killall", "-9", "-m", pattern, check=False)


class PrepareForInstallTask(Task):
    """Perform various workarounds related to pre-installed Homebrew packages."""

    def __init__(self) -> None:
        super().__init__("PrepareForInstallTask")

    def execute(self, tmp_path: Path) -> None:
        # Periodically, Homebrew updates Python and fails to overwrite the
        # existing not-managed-by-Homebrew copy without explicitly being told
        # to do so. GitHub/Azure continues to avoid fixing their runner images:
        # https://github.com/actions/runner-images/issues/9966
        # so force an overwrite even if there are no Python updates.
        # We don't even care about Homebrew's Python because we use the one
        # from actions/setup-python.
        self.run_bash(r"""
            for python_package in $(brew list | grep python@); do
                brew unlink ${python_package}
                brew link --overwrite ${python_package}
            done
        """, check=False)

        # Remove the stale openssl@1.1 symlink present in the macOS 15 runner image
        self.run_bash(r"""
            openssl_link="$(brew --prefix)/bin/openssl"
            case "$(readlink "$openssl_link" 2>/dev/null)" in
                */openssl@1.1/*) rm -f "$openssl_link" ;;
            esac
        """, check=False)

        # Workaround for https://github.com/actions/runner-images/issues/10984
        self.run_bash(r"""
            brew uninstall --ignore-dependencies --force pkg-config@0.29.2
        """, check=False)


class InstallPackagesTask(Task):
    """
    Separate the specified packages based on their installed state. Run `brew upgrade`
    on those already-installed and `brew install` on those needing to be installed.
    """

    def __init__(self, packages: Sequence[str]) -> None:
        super().__init__("InstallPackagesTask")
        self.extra_env = {
            "HOMEBREW_NO_AUTO_UPDATE": "1",
            "HOMEBREW_NO_INSTALL_CLEANUP": "1",
        }
        self._packages = list(packages)

    def execute(self, tmp_path: Path) -> None:
        if len(self._packages) == 0:
            return

        info = run_brew_info("--formula", *self._packages)
        installed = []
        missing = []
        for formula in info["formulae"]:
            if formula["installed"]:
                installed.append(formula["full_name"])
            else:
                missing.append(formula["full_name"])

        if installed:
            self.run("brew", "upgrade", "--display-times", *installed)
        if missing:
            self.run("brew", "install", "--display-times", *missing)


class InstallFontTask(Task):
    """Download and install a font."""

    def __init__(self, package_name: str) -> None:
        super().__init__(f"InstallFontTask('{package_name}')")
        self._package_name = package_name

    def execute(self, tmp_path: Path) -> None:
        archive = tmp_path / "font.zip"
        download_cask(self._package_name, archive)

        extracted = tmp_path / "extracted"
        self.run("unzip", "-o", archive, "-d", extracted)

        font_dir = Path.home() / "Library" / "Fonts"
        font_dir.mkdir(parents=True, exist_ok=True)
        for path in extracted.rglob("*"):
            if path.suffix.lower() in {".ttc", ".ttf", ".otf"}:
                shutil.copy2(path, font_dir / path.name)
                self.log(f"Installed {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    parser_prepare_diff = subparsers.add_parser("prepare-diff")
    parser_prepare_diff.add_argument("--manifest", type=Path, required=True)
    parser_prepare_diff.add_argument("--input", type=Path, required=True)

    parser_create_diff = subparsers.add_parser("create-diff")
    parser_create_diff.add_argument("--manifest", type=Path, required=True)
    parser_create_diff.add_argument("--input", type=Path, required=True)
    parser_create_diff.add_argument("--output", type=Path, required=True)

    parser_prune_homebrew = subparsers.add_parser("prune-homebrew")
    parser_prune_homebrew.add_argument("--input", type=Path, required=True)

    subparsers.add_parser("preserve-tools")
    subparsers.add_parser("disable-services")
    subparsers.add_parser("prepare-for-install")
    subparsers.add_parser("install-packages")

    args = parser.parse_args()

    if args.command == "prepare-diff":
        run_tasks(PrepareDiffTask(args.manifest, args.input))

    elif args.command == "create-diff":
        run_tasks(CreateDiffTask(args.manifest, args.input, args.output))

    elif args.command == "prune-homebrew":
        run_tasks(PruneHomebrewTask(args.input, PRUNE_HOMEBREW_GLOBS))

    elif args.command == "preserve-tools":
        run_tasks(PreserveToolsTask())

    elif args.command == "disable-services":
        # By default, we will disable crash/spin services unless running in debug
        disable_debug_services = True
        if os.environ.get("ACTIONS_STEP_DEBUG", "") == "true":
            disable_debug_services = False
        if os.environ.get("ACTIONS_RUNNER_DEBUG", "") == "true":
            disable_debug_services = False

        services = list(SERVICES)
        if disable_debug_services:
            services += list(DEBUG_SERVICES)

        run_tasks(DisableServicesTask(services))

    elif args.command == "prepare-for-install":
        run_tasks(PrepareForInstallTask())

    elif args.command == "install-packages":
        run_tasks(
            InstallPackagesTask(PACKAGES),
            *(InstallFontTask(cask) for cask in FONT_CASKS),
        )


if __name__ == "__main__":
    main()
