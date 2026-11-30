#!/usr/bin/env python3
"""
Optimize the performance of GitHub macOS runners by disabling unneeded services,
building GitHub Actions caches, and parallelizing tasks.

Run as ``python tools/macos_runner_tool.py <command>``.

Notes
-----
The following commands are available.

preserve-tools
    Copies gnu-tar, Zstandard, and associated libraries to /usr/local
    and modifies linker entries so the binaries can be run from this location.
    These binaries must be present in PATH for GitHub's 'actions/cache/restore' to work.

disable-services
    Disables various unneeded macOS system services which waste
    resources better spent installing packages or compiling.

prepare-for-install
    Performs the following in parallel:
    - Applies workarounds related to pre-installed Homebrew packages.
    - Downloads some packages to the Homebrew bottle cache.

install-cache-only-packages
    Prepares our GitHub Actions cache by installing all dependencies
    of CACHE_INCLUDE_DEPENDENCIES except for those which would trigger the installation
    of those in CACHE_EXCLUDE_PACKAGES. Packages in CACHE_INCLUDE_PACKAGES
    are always included.

    This command is intended to be used by the macos-cache.yml Action.

install-all-packages
    Performs the following in parallel:
    - Uses `brew upgrade` or `brew install` to upgrade/install INSTALL_PACKAGES.
    - Manually installs each font specified by FONT_CASKS.

    This command is intended to be used by test runners.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


# === Configuration =======================================

# Homebrew packages that will be installed on every run.
INSTALL_PACKAGES = set([
    "ccache", "ffmpeg", "ghostscript",
    "gobject-introspection", "gtk4",
    "imagemagick", "ninja"
])

# The *dependencies* of the above packages will be included in the GitHub Actions cache.
CACHE_INCLUDE_DEPENDENCIES = INSTALL_PACKAGES

# Include select packages from INSTALL_PACKAGES in the cache
# as well as any additional packages.
CACHE_INCLUDE_PACKAGES = set([
    "ccache", "gobject-introspection", "ninja"
])

# Packages to explicitly exclude from the cache due to their size.
# An excluded package will also cause its dependent to be excluded.
CACHE_EXCLUDE_PACKAGES = set([])

# Homebrew cask names of fonts to install
FONT_CASKS = set(["font-noto-sans-cjk", "font-noto-sans-cjk-sc"])

# Packages to fetch during the prepare phase as an optimization
FETCH_PACKAGES = INSTALL_PACKAGES - CACHE_INCLUDE_PACKAGES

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


class PackageFilter:
    """
    Generate a filtered list of Homebrew dependencies.

    The list contains all dependencies of the specified base `packages`,
    minus the `excludes` and everything that depends on them.

    Consider the following dependency graph:

    A       B   C
    |           |
    +---+       +---+
    |   |       |   |
    D   E       F   G
                    |
                    +---+
                    |   |
                    H   I
                    |
                    J

    (A, B, C) will never be included in the result as they are base packages.

    If we exclude H: both H (the excluded package) and G (its dependent)
    will be excluded. The end result will be: (D, E, F, I, J)

    The goal of this class is to install as many Homebrew packages as possible
    in our cache without triggering the inclusion of large packages.

    Parameters
    ----------
    packages : sequence of str
        The base packages whose dependencies are considered.
    excludes : sequence of str
        The packages to exclude, along with any package that depends on them.
    """

    _packages: list[str]
    _excludes: set[str]
    _dependencies: dict[str, list[str]]
    _name_map: dict[str, str]

    def __init__(self, packages: Sequence[str], excludes: Sequence[str]) -> None:
        self._packages = list(packages)
        self._dependencies = {}
        self._name_map = {}

        self._fill_graph()

        self._excludes = {self._resolve_name(e) for e in excludes}

    def _fill_graph(self) -> None:
        """Populate ``_name_map`` and ``_dependencies`` using `brew info`."""
        requested_packages = set(self._packages)
        pending_packages = list(self._packages)

        # As an optimization, run `brew info` on one "layer" at a time
        # rather than per-formula.
        while pending_packages:
            info = run_brew_info("--formula", *pending_packages)

            for formula in info["formulae"]:
                dependencies = formula.get("dependencies", [])
                full_name = formula["full_name"]
                self._name_map[full_name] = full_name
                self._name_map[formula["name"]] = full_name
                for alias in formula["aliases"]:
                    self._name_map[alias] = full_name
                self._dependencies[full_name] = dependencies

            pending_packages = sorted({
                dep for deps in self._dependencies.values() for dep in deps
                if dep not in requested_packages
            })

            requested_packages.update(pending_packages)

    def _resolve_name(self, name: str) -> str:
        """Return the canonical full_name of the named package."""
        name = name.split("@")[0]
        return self._name_map.get(name, name)

    def is_excluded(self, name: str) -> bool:
        """Return whether the named package is in the exclude list."""
        return self._resolve_name(name) in self._excludes

    def has_excluded_dependency(self, name: str) -> bool:
        """Return whether the named package has a dependency in the exclude list."""
        name = self._resolve_name(name)
        seen = {name}
        stack = [name]

        while stack:
            for dep in self._dependencies.get(stack.pop(), []):
                if self.is_excluded(dep):
                    return True
                dep = self._resolve_name(dep)
                if dep not in seen:
                    seen.add(dep)
                    stack.append(dep)

        return False

    def get_filtered_packages(self) -> list[str]:
        """
        Return all packages installable without installing an excluded one.

        Returns
        -------
        list of str
            The sorted names of the packages that can be installed without
            triggering the installation of an excluded package.
        """
        result = set()
        seen = set()
        stack = list(self._packages)

        while stack:
            name = self._resolve_name(stack.pop())
            if name in seen:
                continue
            seen.add(name)
            for dep in self._dependencies.get(name, []):
                if dep in result:
                    continue
                if not self.is_excluded(dep) and not self.has_excluded_dependency(dep):
                    result.add(dep)
                stack.append(dep)

        return sorted(result)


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

    actual_hash = hashlib.sha256(destination.read_bytes()).hexdigest()
    if (expected_hash != "no_check") and (actual_hash != expected_hash):
        raise RuntimeError(
            f"SHA-256 mismatch for {url}: expected {expected_hash}, got {actual_hash}"
        )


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
    _output: list[str]

    def __init__(self, name: str) -> None:
        self.name = name
        self._output = []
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
        self._output.append(f"[{time.perf_counter() - self._start:8.2f}s] {line}")

    def run(self, cmd: str | Path, *args: str | Path) -> None:
        """
        Run a subprocess and collect its output with timestamps.

        Parameters
        ----------
        cmd : str or pathlib.Path
            The command.
        *args : str or pathlib.Path
            The command's arguments.

        Raises
        ------
        subprocess.CalledProcessError
            If the subprocess exits with a non-zero status.
        """
        argv = (cmd, *args)
        with subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as proc:
            for line in proc.stdout:
                self.log(line.rstrip("\n"))
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, argv)

    def run_ignoring_errors(self, cmd: str | Path, *args: str | Path) -> None:
        """Run a subprocess, ignoring a non-zero exit status."""
        try:
            self.run(cmd, *args)
        except subprocess.CalledProcessError:
            pass

    def run_string(self, cmd: str, *args: str | Path) -> None:
        """Pass the specified string into `bash -c`"""
        self.run("bash", "-c", cmd, "bash", *args)

    def run_string_ignoring_errors(self, cmd: str, *args: str | Path) -> None:
        """Pass the specified string into `bash -c`, ignoring a non-zero exit status."""
        self.run_ignoring_errors("bash", "-c", cmd, "bash", *args)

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
        return (code, "\n".join(self._output), time.perf_counter() - self._start)


class CleanHomebrewTask(Task):
    """Perform various workarounds related to pre-installed Homebrew packages."""

    def __init__(self) -> None:
        super().__init__("clean homebrew")

    def execute(self, tmp_path: Path) -> None:
        # Periodically, Homebrew updates Python and fails to overwrite the
        # existing not-managed-by-Homebrew copy without explicitly being told
        # to do so. GitHub/Azure continues to avoid fixing their runner images:
        # https://github.com/actions/runner-images/issues/9966
        # so force an overwrite even if there are no Python updates.
        # We don't even care about Homebrew's Python because we use the one
        # from actions/setup-python.
        self.run_string_ignoring_errors(r"""
            for python_package in $(brew list | grep python@); do
                brew unlink ${python_package}
                brew link --overwrite ${python_package}
            done
        """)

        # Remove the stale openssl@1.1 symlink present in the macOS 15 runner image
        self.run_string_ignoring_errors(r"""
            openssl_link="$(brew --prefix)/bin/openssl"
            case "$(readlink "$openssl_link" 2>/dev/null)" in
                */openssl@1.1/*) rm -f "$openssl_link" ;;
            esac
        """)

        # Workaround for https://github.com/actions/runner-images/issues/10984
        self.run_string_ignoring_errors(r"""
            brew uninstall --ignore-dependencies --force pkg-config@0.29.2
        """)


class PreserveToolsTask(Task):
    """
    Preserve select tools by copying to /usr/local and rewriting linker entries.
    This is necessary as GitHub's actions/cache/restore needs both gtar and unzstd
    """

    def __init__(self) -> None:
        super().__init__("preserve tools")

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
        super().__init__("disable services")
        self._services = list(services)

    def execute(self, tmp_path: Path) -> None:
        for domain, name in self._services:
            if domain not in {"gui", "user", "system"}:
                raise ValueError(f"Unsupported domain: {domain}")

            uid = "" if domain == "system" else f"{os.getuid()}/"
            specifier = f"{domain}/{uid}{name}"

            self.run_ignoring_errors("sudo", "launchctl", "bootout", specifier)
            self.run_ignoring_errors("sudo", "launchctl", "disable", specifier)

        for pattern in PROCESSES_TO_KILL:
            self.run_ignoring_errors("sudo", "killall", "-9", "-m", pattern)


class FetchPackagesTask(Task):
    """Perform a `brew fetch` of the specified packages."""

    def __init__(self, name: str, packages: Sequence[str]) -> None:
        super().__init__(name)
        self._packages = list(packages)

    def execute(self, tmp_path: Path) -> None:
        if len(self._packages) == 0:
            return

        self.run("brew", "fetch", *self._packages)


class InstallPackagesTask(Task):
    """
    Separate the specified packages based on their installed state. Run `brew upgrade`
    on those already-installed and `brew install` on those needing to be installed.
    """

    def __init__(self, name: str, packages: Sequence[str]) -> None:
        super().__init__(name)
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
        super().__init__(package_name)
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
    if len(sys.argv) < 2:
        sys.exit("No command(s) provided")

    for command in sys.argv[1:]:
        if command == "preserve-tools":
            run_tasks(PreserveToolsTask())

        elif command == "disable-services":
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

        elif command == "prepare-for-install":
            run_tasks(
                FetchPackagesTask("fetch packages", FETCH_PACKAGES),
                CleanHomebrewTask()
            )

        elif command == "install-cache-only-packages":
            package_filter = PackageFilter(CACHE_INCLUDE_DEPENDENCIES,
                                           CACHE_EXCLUDE_PACKAGES)

            filtered_packages = package_filter.get_filtered_packages()

            run_tasks(InstallPackagesTask("cache-only packages", (
                set(filtered_packages) | set(CACHE_INCLUDE_PACKAGES)
            )))

        elif command == "install-all-packages":
            run_tasks(
                InstallPackagesTask("all packages", INSTALL_PACKAGES),
                *(InstallFontTask(cask) for cask in FONT_CASKS),
            )

        else:
            sys.exit(f"Unknown command: {command}")


if __name__ == "__main__":
    main()
