"""Local release checks must reject changed payloads and unreviewed files."""
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import tarfile
from types import SimpleNamespace
import zipfile

import pytest
import yaml

import qfe_infra
import quant_engine
from tools.check_release import (
    LICENSE_FILES, RELEASE_FILES, SOURCE, check_metadata, check_project, check_wheel, compare, release_notes,
    source_files,
)
from tools.smoke_release import verify_install


@pytest.fixture
def release_files():
    root = Path(__file__).resolve().parents[1]
    return {name: (root / name).read_bytes() for name in (*RELEASE_FILES, "pyproject.toml")}


def test_license_citation_and_replay_identity(release_files):
    assert all(SOURCE.fullmatch(name) for name in release_files)
    project = check_project(release_files)
    # Pin the unmodified Apache 2.0 text, allowing for checkout line endings.
    assert sha256(release_files["LICENSE"].replace(b"\r\n", b"\n")).hexdigest() == (
        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30")
    citation = yaml.safe_load(release_files["CITATION.cff"])
    assert citation["cff-version"] == "1.2.0" and citation["type"] == "software"
    assert citation["title"] == "QFE Infra" and citation["message"]
    assert citation["authors"] == project["authors"] == [{"name": "Weittgenstein"}]
    assert citation["repository-code"] == project["urls"]["Repository"]
    assert citation["license"] == project["license"] == "Apache-2.0"
    config = qfe_infra.BacktestConfig(Path(qfe_infra.__file__).parent, ("DEMO",))
    result = qfe_infra.Backtest(config).simulate_trading()
    assert result.metadata["engine_version"] == qfe_infra.__version__ == quant_engine.__version__
    assert qfe_infra.__version__ == project["version"] == citation["version"]
    assert release_notes(release_files["CHANGELOG.md"], project, "a" * 40).startswith(
        f"# QFE Infra {project['version']}\n".encode())


def test_issue_templates_offer_distinct_choices(release_files):
    names = set()
    for stem in ("bug_report", "model_proposal", "engineering_proposal"):
        template = release_files[f".github/ISSUE_TEMPLATE/{stem}.md"].decode().replace("\r\n", "\n")
        start, header, body = template.split("---\n", maxsplit=2)
        assert not start and body.strip()
        fields = yaml.safe_load(header)
        assert fields["name"].strip() and fields["about"].strip()
        assert fields["name"] not in names
        names.add(fields["name"])


def test_package_description_has_standalone_links(release_files):
    project = check_project(release_files)
    root = Path(__file__).resolve().parents[1]
    description = (root / project["readme"]).read_text(encoding="utf-8")
    assert "python -m pip install qfe-infra" in description and "qfe demo" in description
    links = re.findall(r"\]\(([^)]+)\)", description)
    assert links and all(link.startswith("https://") for link in links)
    for kind in ("blob", "tree"):
        prefix = f"{project['urls']['Repository']}/{kind}/main/"
        for link in links:
            if link.startswith(prefix):
                assert (root / link.removeprefix(prefix).split("#")[0]).exists()


def test_version_and_expected_build_must_agree(release_files):
    label = check_project(release_files)["version"]
    assert check_project(release_files, label)["version"] == label
    with pytest.raises(ValueError, match="Expected version"):
        check_project(release_files, "v" + label)
    for path, message in (("CITATION.cff", "CITATION"), ("src/qfe_infra/_version.py", "Replay")):
        with pytest.raises(ValueError, match=message):
            check_project({**release_files, path: release_files[path].replace(label.encode(), b"0.0.0")})
    for bad in (b"v1.0.0", b"1.0.0-rc.1", b"1.0.0+local"):
        changed = release_files["pyproject.toml"].replace(label.encode(), bad)
        with pytest.raises(ValueError, match="canonical public version"):
            check_project({**release_files, "pyproject.toml": changed})


def test_policy_study_must_accept_the_checked_wheel(release_files):
    path = "examples/policy_to_portfolio/requirements.txt"
    label = check_project(release_files)["version"]
    accepted = f"# Policy study\nother\nqfe_infra[econometrics,ml]=={label}\n".encode()
    assert check_project({**release_files, path: accepted})["version"] == label
    for requirement in (f"qfe-infra[econometrics,ml]<{label}", "other", "qfe-infra @ file:///other.whl",
                        "qfe-infra; python_version < '3.12'", "qfe-infra\nqfe-infra<0.1"):
        with pytest.raises(ValueError, match="policy_to_portfolio"):
            check_project({**release_files, path: requirement.encode()})


def test_release_notes_pin_source_and_exclude_prior_versions(release_files):
    project = {**check_project(release_files), "version": "1.2.0"}
    commit = "b" * 40
    notes = release_notes(b"# Notes\n## 1.2.0\n### Changes\nNew.\n## 1.2.0rc1\nOld.", project, commit)
    assert b"### Changes\nNew." in notes and b"Old." not in notes and b"rc1" not in notes
    assert f"/tree/{commit}".encode() in notes and f"/blob/{commit}/docs/".encode() in notes


@pytest.mark.parametrize("body", [
    b"# Notes", b"## 1.2.1\nWrong.", b"## 1.2.0\n\n## 1.0.0\nOld.",
    b"## 1.2.0\nText.\n## 1.2.0\nDuplicate.", b"## 1.2.0\nText.\n## 1.3.0\nNewer.",
])
def test_release_notes_reject_missing_or_ambiguous_entries(release_files, body):
    with pytest.raises(ValueError, match="CHANGELOG"):
        release_notes(body, {**check_project(release_files), "version": "1.2.0"}, "a" * 40)


def test_smoke_check_binds_same_version_to_the_installed_wheel(tmp_path):
    path = tmp_path / "qfe_infra-1.2.0-py3-none-any.whl"
    path.write_bytes(b"original")
    digest = sha256(path.read_bytes()).hexdigest()
    report = {"version": "1.2.0", "sha256": {path.name: digest}}
    (tmp_path / "build.json").write_text(json.dumps(report))
    origin = {"archive_info": {"hashes": {"sha256": digest}}}
    installed = SimpleNamespace(version="1.2.0", metadata={"License-Expression": "Apache-2.0"},
                                read_text=lambda name: json.dumps(origin))
    assert verify_install(tmp_path, installed) == "1.2.0"
    origin["archive_info"] = {"hash": "sha256=" + digest}
    assert verify_install(tmp_path, installed) == "1.2.0"
    path.write_bytes(b"rebuilt")
    with pytest.raises(ValueError, match="checked wheel"):
        verify_install(tmp_path, installed)
    report["sha256"][path.name] = sha256(path.read_bytes()).hexdigest()
    (tmp_path / "build.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="checked wheel"):
        verify_install(tmp_path, installed)
    installed.read_text = lambda name: None
    with pytest.raises(ValueError, match="checked wheel"):
        verify_install(tmp_path, installed)


@pytest.mark.parametrize("name", RELEASE_FILES)
def test_source_must_keep_release_files(release_files, name):
    del release_files[name]
    with pytest.raises(ValueError, match="Missing or empty"):
        check_project(release_files)


def test_metadata_requires_exact_spdx_and_file_list(release_files):
    project = check_project(release_files)
    metadata = (f"Name: qfe-infra\nVersion: {project['version']}\nLicense-Expression: Apache-2.0\n"
                "License-File: NOTICE.md\nLicense-File: LICENSE\n").encode()
    check_metadata(metadata, project)
    for invalid in (metadata.replace(b"Apache-2.0", b"MIT"), metadata + b"License: other\n",
                    metadata + b"License-Expression: Apache-2.0\n", metadata + b"License-File: LICENSE\n",
                    metadata.replace(b"License-File: LICENSE\n", b"")):
        with pytest.raises(ValueError, match="metadata"):
            check_metadata(invalid, project)


@pytest.mark.parametrize("path", [
    ".env", ".venv/bin/python", "AGENTS.override.md", "code_reference/event.py", "outputs/results.csv",
    "market_data/snapshot.json", "src/qfe_infra/weights.gguf", "examples/data/AAPL.csv",
    "src/qfe_infra/__pycache__/event.pyc", "src/qfe_infra/economics/julia/local.toml",
    "src/qfe_infra/lab/skills/unknown/SKILL.md", "src/quant_engine/lab/skills/quant-lab/SKILL.md",
    "src/quant_engine/event.py", "src/quant_engine/_version.py", "src/quant_engine/economics/__init__.py",
    ".github/workflows/unreviewed.yml", ".github/ISSUE_TEMPLATE/draft.md", ".github/settings.json",
    "examples/policy_to_portfolio/outputs/summary.json", "examples/policy_to_portfolio/.env",
    "tools/unreviewed.py", "dist/checked/SHA256SUMS",
])
def test_exclude_local_material(path):
    assert not SOURCE.fullmatch(path)


def test_compare_requires_exact_source_bytes_and_file_set():
    reference = {"tests/conftest.py": b"fixtures", "NOTICE.md": b"notice"}
    archive = {**reference, "PKG-INFO": b"generated"}
    compare(archive, reference, {"PKG-INFO"})
    for change in ({"NOTICE.md": b"modified"}, {"account.sqlite": b"extra"}):
        with pytest.raises(ValueError):
            compare({**archive, **change}, reference, {"PKG-INFO"})
    del archive["tests/conftest.py"]
    with pytest.raises(ValueError, match="conftest"):
        compare(archive, reference, {"PKG-INFO"})


@pytest.mark.parametrize("name,kind", [
    ("other/file", tarfile.REGTYPE), ("dist/../outside", tarfile.REGTYPE),
    ("dist/link", tarfile.SYMTYPE), ("dist/repeated", tarfile.REGTYPE),
])
def test_reject_ambiguous_or_indirect_source_members(name, kind):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        archive.addfile(tarfile.TarInfo("dist/repeated"))
        member = tarfile.TarInfo(name)
        member.type = kind
        archive.addfile(member)
    with pytest.raises(ValueError, match="archive member"):
        source_files(data.getvalue(), "dist/")


@pytest.mark.parametrize("missing", [None, *LICENSE_FILES, "top-level", "qfe command"])
def test_reject_incomplete_wheel_or_wrong_namespace(tmp_path, missing):
    wheel = tmp_path / "example.whl"
    reference = {"NOTICE.md": b"origin", "LICENSE": b"terms"}
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, data in reference.items():
            if missing != name:
                archive.writestr("example.dist-info/licenses/" + name, data)
        command = b"qfe = qfe_infra.__main__:main"
        archive.writestr("example.dist-info/entry_points.txt", b"old_" + command if missing == "qfe command" else command)
        extra = b"economics\n" if missing == "top-level" else b""
        archive.writestr("example.dist-info/top_level.txt", b"qfe_infra\nquant_engine\n" + extra)
        for key in ("METADATA", "WHEEL", "RECORD"):
            archive.writestr("example.dist-info/" + key, b"")
    with pytest.raises(ValueError, match=missing or "RECORD"):
        check_wheel(wheel, reference, "example", b"")
