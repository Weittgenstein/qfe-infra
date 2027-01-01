"""Build and check local QFE Infra distributions from a trusted Git HEAD."""
import argparse
import ast
from base64 import urlsafe_b64encode
import csv
from email.parser import BytesParser
from hashlib import sha256
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import tomllib
import zipfile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version
import yaml


ROOT = Path(__file__).resolve().parents[1]
LICENSE_FILES = ("LICENSE", "NOTICE.md")
LEGACY_FILES = ("src/quant_engine/__init__.py", "src/quant_engine/__main__.py", "src/quant_engine/_aliases.py")
PACKAGE_FILES = (*LEGACY_FILES, "src/qfe_infra/__init__.py", "src/qfe_infra/__main__.py",
                 "src/qfe_infra/_version.py", "src/qfe_infra/DEMO.csv",
                 "src/qfe_infra/lab/skills/qfe-lab/SKILL.md", "src/qfe_infra/lab/skills/quant-lab/SKILL.md",
                 "src/qfe_infra/datasets/migrations/001_initial.sql", "src/qfe_infra/economics/julia/batch.jl",
                 "src/qfe_infra/economics/julia/Project.toml", "src/qfe_infra/economics/julia/Manifest.toml")
FLAGSHIP = tuple("examples/monetary_policy_to_execution/" + name for name in (
    "README.md", "attribution.py", "builders.py", "experiments.py", "generate.py", "providers.py",
    "research.py", "run.py", "schema.py", "subscriptions.py", "verify.py",
))
RELEASE_FILES = (*FLAGSHIP, *LICENSE_FILES, "AGENTS.md", "CITATION.cff", "CONTRIBUTING.md", "SECURITY.md", "CHANGELOG.md",
                 *PACKAGE_FILES, "tools/check_dco.py", "tools/smoke_release.py",
                 "tools/check_testpypi.py", ".github/workflows/verify.yml", ".github/workflows/testpypi.yml",
                 "tools/check_pypi.py", "tools/check_publication.py", ".github/workflows/publish.yml",
                 "GOVERNANCE.md", "CODE_OF_CONDUCT.md", ".github/workflows/core.yml", ".github/main-rules.json",
                 ".github/ISSUE_TEMPLATE/bug_report.md", ".github/ISSUE_TEMPLATE/model_proposal.md",
                 ".github/ISSUE_TEMPLATE/engineering_proposal.md",
                 ".github/pull_request_template.md", "examples/policy_to_portfolio/README.md",
                 "examples/policy_to_portfolio/requirements.txt", "examples/policy_to_portfolio/run.py",
                 "examples/policy_to_portfolio/verify.py")
SOURCE = re.compile(
    r"(?:AGENTS|README|NOTICE|CONTRIBUTING|SECURITY|CHANGELOG|GOVERNANCE|CODE_OF_CONDUCT)\.md|LICENSE|CITATION\.cff"
    r"|MANIFEST\.in|pyproject\.toml|\.env\.example|\.gitignore"
    r"|docs/(?:[\w-]+/)*[\w-]+\.md|(?:examples|tests)/\w+\.py"
    r"|tools/(?:architecture|check_release|check_dco|check_testpypi|check_pypi|check_publication|smoke_release)\.py"
    r"|\.github/workflows/(?:core|verify|testpypi|publish)\.yml"
    r"|\.github/(?:main-rules\.json|pull_request_template\.md)"
    r"|\.github/ISSUE_TEMPLATE/(?:bug_report|model_proposal|engineering_proposal)\.md"
    r"|examples/data/(?:DEMO\.csv|(?:futures|instruments)\.json)"
    r"|examples/policy_to_portfolio/(?:README\.md|requirements\.txt|run\.py|verify\.py)"
    r"|" + "|".join(map(re.escape, FLAGSHIP)) +
    r"|native/(?:CMakeLists\.txt|check_(?:ticks|replay)\.cpp|(?:ticks|replay)\.(?:cpp|h))"
    r"|" + "|".join(map(re.escape, LEGACY_FILES)) +
    r"|src/qfe_infra/(?:\w+/)*\w+\.py|src/qfe_infra/DEMO\.csv"
    r"|src/qfe_infra/(?:datasets/migrations/\w+\.sql|lab/skills/(?:qfe|quant)-lab/SKILL\.md"
    r"|economics/julia/(?:\w+\.jl|(?:Project|Manifest)\.toml))"
)


def source_files(data, prefix=""):
    """Read regular files only. Never extract unreviewed archive members."""
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for member in archive:
            if member.isdir():
                continue
            name = member.name.removeprefix(prefix)
            if (not member.isfile() or not member.name.startswith(prefix) or name in files
                    or any(part in ("", ".", "..") for part in name.split("/")) or "\\" in name):
                raise ValueError(f"Unexpected archive member: {member.name}")
            files[name] = archive.extractfile(member).read()
    return files


def compare(actual, expected, generated):
    paths = set(expected) | generated
    if paths != set(actual):
        raise ValueError(f"Unexpected or missing files: {sorted(paths ^ set(actual))}")
    for name, content in expected.items():
        if actual[name] != content:
            raise ValueError(f"Content changed: {name}")


def check_project(files, expected_version=None):
    for name in RELEASE_FILES:
        if not files.get(name, b"").strip():
            raise ValueError(f"Missing or empty release file: {name}")
    project = tomllib.loads(files["pyproject.toml"].decode())["project"]
    if (project["name"] != "qfe-infra" or project.get("license") != "Apache-2.0"
            or sorted(project.get("license-files", [])) != sorted(LICENSE_FILES)):
        raise ValueError("Unexpected project identity or license")
    label = project["version"]
    parsed = Version(label)
    if str(parsed) != label or parsed.local is not None:
        raise ValueError("Use a canonical public version in pyproject.toml")
    if expected_version is not None and label != expected_version:
        raise ValueError(f"Expected version {expected_version}, found {label}")
    # Installing the standalone study's extras must keep the wheel under test.
    lines = files["examples/policy_to_portfolio/requirements.txt"].decode().splitlines()
    requirements = (Requirement(line) for line in lines if line.strip() and not line.lstrip().startswith("#"))
    study = [req for req in requirements if canonicalize_name(req.name) == project["name"]]
    if (len(study) != 1 or study[0].url or study[0].marker
            or not study[0].specifier.contains(parsed, prereleases=True)):
        raise ValueError(f"policy_to_portfolio must accept the local qfe-infra {label} wheel")
    # Read the archived literal without importing a possibly different editable install.
    tree = ast.parse(files["src/qfe_infra/_version.py"])
    versions = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)]
    if versions != [label]:
        raise ValueError("Replay version differs from pyproject.toml")
    citation = yaml.safe_load(files["CITATION.cff"])
    if (not isinstance(citation, dict) or citation.get("version") != label
            or citation.get("license") != project["license"]
            or citation.get("repository-code") != project["urls"]["Repository"]):
        raise ValueError("CITATION.cff differs from pyproject.toml")
    return project


def release_notes(changelog, project, commit):
    """Extract the current entry without leaking older releases or mutable links."""
    label = project["version"]
    entries = re.split(r"^##[ \t]+(.+?)[ \t]*\r?$", changelog.decode(), flags=re.MULTILINE)
    headings = entries[1::2]
    if not headings or headings[0] != label or headings.count(label) != 1 or not entries[2].strip():
        raise ValueError(f"Expected a unique, nonempty first CHANGELOG.md entry for {label}")
    versions = [Version(heading) for heading in headings]
    if any(current <= previous for current, previous in zip(versions, versions[1:])):
        raise ValueError("CHANGELOG.md versions must be in descending order")
    repository = project["urls"]["Repository"]
    return (f"# QFE Infra {label}\n\n{entries[2].strip()}\n\n"
            f"[Source at `{commit[:12]}`]({repository}/tree/{commit}) · "
            f"[Installation]({repository}/blob/{commit}/docs/getting_started.md) · "
            f"[Validation]({repository}/blob/{commit}/docs/validation.md)\n").encode()


def check_metadata(metadata, project):
    headers = BytesParser().parsebytes(metadata)
    for key, expected in (("Name", project["name"]), ("Version", project["version"]),
                          ("License-Expression", project["license"])):
        if headers.get_all(key) != [expected]:
            raise ValueError(f"Unexpected package metadata: {key}")
    if sorted(headers.get_all("License-File", [])) != sorted(LICENSE_FILES) or "License" in headers:
        raise ValueError("Unexpected license metadata")


def check_wheel(path, reference, dist, metadata):
    with zipfile.ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
        if len(files) != len(archive.namelist()):
            raise ValueError("Duplicate wheel member")
    info = dist + ".dist-info/"
    payload = {p[4:]: data for p, data in reference.items() if p.startswith("src/")}
    payload[info + "METADATA"] = metadata
    for name in LICENSE_FILES:
        payload[info + "licenses/" + name] = reference[name]
    record = info + "RECORD"
    compare(files, payload, {record, info + "WHEEL", info + "entry_points.txt", info + "top_level.txt"})
    if sorted(files[info + "top_level.txt"].splitlines()) != [b"qfe_infra", b"quant_engine"]:
        raise ValueError("Unexpected top-level packages")
    if b"qfe = qfe_infra.__main__:main" not in files[info + "entry_points.txt"].splitlines():
        raise ValueError("Missing qfe command")
    expected = [(record, "", "")]
    for name, content in files.items():
        if name != record:
            digest = urlsafe_b64encode(sha256(content).digest()).decode().rstrip("=")
            expected.append((name, "sha256=" + digest, str(len(content))))
    rows = csv.reader(io.StringIO(files[record].decode()))
    if sorted(map(tuple, rows)) != sorted(expected):
        raise ValueError("Wheel RECORD does not match payload")
    return len(files)


def build(source, destination, kind, epoch):
    command = f"from setuptools.build_meta import build_{kind} as build; build({str(destination)!r})"
    subprocess.run([sys.executable, "-I", "-c", command], cwd=source, check=True,
                   env=dict(os.environ, SOURCE_DATE_EPOCH=epoch), stdout=subprocess.DEVNULL)
    path, = destination.glob("*.whl" if kind == "wheel" else "*.tar.gz")
    return path


def materialize(folder, files):
    for name, data in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def check_release(output, expected_version=None):
    """Compare a direct wheel with one rebuilt from the verified source distribution."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    commit, epoch = git("show", "-s", "--format=%H %ct", "HEAD").decode().split()
    files = source_files(git("archive", "--format=tar", commit))
    for name in files:
        if not SOURCE.fullmatch(name):
            raise ValueError(f"Review unrecognized source path: {name}")
    project = check_project(files, expected_version)
    notes = release_notes(files["CHANGELOG.md"], project, commit)
    dist = "qfe_infra-" + project["version"]
    with TemporaryDirectory() as work:
        root = Path(work)
        materialize(root / "checkout", files)
        sdist = build(root / "checkout", root / "dist", "sdist", epoch)
        source = source_files(sdist.read_bytes(), dist + "/")
        egg = "src/qfe_infra.egg-info/"
        generated = {egg + n for n in ("PKG-INFO", "SOURCES.txt", "dependency_links.txt",
                                        "entry_points.txt", "requires.txt", "top_level.txt")}
        compare(source, files, generated | {"PKG-INFO", "setup.cfg"})
        metadata = source["PKG-INFO"]
        check_metadata(metadata, project)
        check_metadata(source[egg + "PKG-INFO"], project)
        materialize(root / "unpacked", source)
        wheel = build(root / "unpacked", root / "dist", "wheel", epoch)
        count = check_wheel(wheel, files, dist, metadata)
        direct = build(root / "checkout", root / "direct", "wheel", epoch)
        if wheel.read_bytes() != direct.read_bytes():
            raise ValueError("Direct wheel differs from wheel built from sdist")
        if sdist.name != dist + ".tar.gz" or wheel.name != dist + "-py3-none-any.whl":
            raise ValueError("Unexpected distribution filenames")
        assets = {sdist.name: sdist.read_bytes(), wheel.name: wheel.read_bytes(), "release-notes.md": notes}
        digests = {name: sha256(data).hexdigest() for name, data in assets.items()}
        report = dict(commit=commit, version=project["version"], license=project["license"],
                      python=platform.python_version(), setuptools=version("setuptools"),
                      source_files=len(files), sdist_files=len(source), wheel_files=count, sha256=digests)
        assets["build.json"] = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
        checksums = {**digests, "build.json": sha256(assets["build.json"]).hexdigest()}
        assets["SHA256SUMS"] = "".join(f"{checksums[n]}  {n}\n" for n in sorted(checksums)).encode()
        output.mkdir(parents=True, exist_ok=False)
        materialize(output, assets)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for verified local builds")
    parser.add_argument("--expect-version", help="Require this exact distribution version at HEAD")
    args = parser.parse_args()
    try:
        print(json.dumps(check_release(args.output, args.expect_version), indent=2))
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
