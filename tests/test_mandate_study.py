from collections import Counter
from datetime import timedelta
import json
import sys

import pytest

from examples import paper_management as cli
from qfe_infra import mandate_study as study
from qfe_infra.paper.account import Account
from qfe_infra.paper_management import Rule


def test_annual_supervision_revocation_recovery_and_handover(tmp_path):
    report = study.run_study(tmp_path, Rule(), paper_account="drill", paper_orders=True)
    assert report["sessions"] == 252 and report["symbol"] == "A"
    assert report["steps"] == report["correct"] == 47 and report["tokens"] == 0
    assert 0 < report["drift"] < 47 and report["external_confirmations"] == 0
    days = [i for i in range(10, 251, 5) if i not in (65, 155)]
    assert report["review_days"] == days and report["skipped_days"] == [65, 155]
    assert [d["close_seq"] for d in report["decisions"]] == [2*i for i in days]
    assert Counter(d["task"] for d in report["decisions"]) == {1: 11, 2: 17, 3: 19}
    assert report["handover_checks"] == [68, 156] and report["denied_reviews"] == 4
    assert report["reconciled"] == report["outcomes"]["recovered"] == 1
    assert report["supervision"]["missed"] > 0 and report["supervision"]["breaches"] == 1
    audit = report["audit"]
    assert audit["stopped"] and audit["ticks"] == 504 and audit["orders"] == audit["fills"]+2
    assert audit["cancellation_reasons"] == {"supervisor_gap": 1, "revoked": 1}
    assert audit["counts"]["authorize"] == 3 and audit["counts"]["renew"] == 10

    account = Account(tmp_path, "drill", expected_checksum=audit["checksum"])
    assert not account.status().working and not account.status().mandate
    history = account.history()
    encoded = json.dumps(report, allow_nan=False)
    for old, new in zip(history, history[1:]):
        before, after = old.receipt.state, new.receipt.state
        if new.kind in ("authorize", "renew"):
            assert after.mandate.key not in encoded
            assert after.mandate.expires_at-after.watermark == timedelta(days=35)
            if new.kind == "renew":
                assert after.mandate.expires_at-before.mandate.expires_at == timedelta(days=28)
                assert after.used == before.used and before.working == after.working
        if new.kind == "tick" and (121 <= after.last.seq <= 134 or 301 <= after.last.seq <= 310):
            assert not after.mandate and not after.working
    assert history[-1].checksum == audit["checksum"]


def test_authorization_and_tape_validation_precede_account_creation(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "replay_ticks", lambda *_: ())
    for permission in (False, 1):
        with pytest.raises(PermissionError):
            study.run_study(tmp_path, Rule(), paper_account="drill", paper_orders=permission)
    with pytest.raises(ValueError, match="252"):
        study.run_study(tmp_path, Rule(), paper_account="drill", paper_orders=True)
    assert not list(tmp_path.iterdir())


def test_failed_review_still_fences_account(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(study, "review", unavailable)
    with pytest.raises(RuntimeError, match="offline"):
        study.run_study(tmp_path, Rule(), paper_account="drill", paper_orders=True)
    state = Account(tmp_path, "drill").status()
    assert state.stopped and state.last.seq == 20 and not state.mandate and not state.working


def test_cli_requires_permission_and_keeps_only_comparable_hashes(monkeypatch, capsys):
    args = ["paper_management.py", "--paper-account", "drill", "--model", "first", "--model", "second"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    roots, identities = [], []

    def arm(root, model, *, paper_account, paper_orders, snapshot):
        assert paper_account == "drill" and paper_orders is True and snapshot is None
        assert root.is_dir() and not any(folder.exists() for folder in roots)
        roots.append(root)
        identities.append(model if isinstance(model, str) else type(model).__name__)
        return dict(tape_sha256="same", audit=dict(checksum="volatile", ledger_sha256="rollup"))

    monkeypatch.setattr(cli, "run_study", arm)
    monkeypatch.setattr(cli, "LocalModel", lambda path: path.name)
    monkeypatch.setattr(sys, "argv", [*args, "--authorize-paper-agent"])
    cli.main()
    results = json.loads(capsys.readouterr().out)
    assert identities == ["Rule", "Normal", "first", "second"]
    assert [r["arm"] for r in results] == ["rule", "normal", "local_1", "local_2"]
    assert all(r["audit"] == {"ledger_sha256": "rollup"} for r in results)
    assert not any(folder.exists() for folder in roots)
