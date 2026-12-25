"""What must hold before validators.json is replaced. No network, no Solana CLI."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fetch_validators
import merge_selfstake

VALIDATOR_INFO = """
Validator Identity: Identity1
  Info Address: Info1
  Name: Example One
"""
VALIDATORS = {
    "validators": [
        {
            "identityPubkey": "Identity1", "voteAccountPubkey": "Vote1",
            "commission": 10, "lastVote": 990, "rootSlot": 959, "credits": 500,
            "epochCredits": 50, "activatedStake": 3_000_000_000,
            "version": "4.1.3", "delinquent": False, "skipRate": None,
        },
        {
            "identityPubkey": "Identity2", "voteAccountPubkey": "Vote2",
            "commission": 5, "lastVote": 100, "rootSlot": 69, "credits": 0,
            "epochCredits": 0, "activatedStake": 1_000_000_000,
            "version": "unknown", "delinquent": True, "skipRate": None,
        },
    ]
}


class FetchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "out" / "validators.json"
        self.commands = []
        self.answers = {
            "validator-info": VALIDATOR_INFO,
            "validators": json.dumps(VALIDATORS),
            "gossip": "[]",
            "block-production": json.dumps({"leaders": []}),
            "slot": "1000\n",
        }
        for name, value in {
            "OUTPUT_DIR": str(self.output.parent),
            "CACHE_DIR": str(Path(tmp.name) / "cache"),
            "IN_GITHUB_ACTIONS": True,
            "run_solana_command": self.answer,
        }.items():
            patcher = mock.patch.object(fetch_validators, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(fetch_validators.subprocess, "run")  # solana --version
        patcher.start()
        self.addCleanup(patcher.stop)
        fetch_validators.logger.disabled = True
        self.addCleanup(setattr, fetch_validators.logger, "disabled", False)

    def answer(self, args, timeout=30):
        self.commands.append(args[0])
        answer = self.answers[args[0]]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def publish_last_good(self):
        self.output.parent.mkdir(parents=True)
        self.output.write_text('{"validators": ["last good"]}')

    def assert_last_good_kept(self):
        self.assertEqual(json.loads(self.output.read_text()), {"validators": ["last good"]})
        self.assertEqual(os.listdir(self.output.parent), ["validators.json"])

    def test_publishes_every_validator(self):
        self.assertEqual(fetch_validators.main(), 0)
        data = json.loads(self.output.read_text())
        self.assertEqual([v["votePubkey"] for v in data["validators"]], ["Vote1", "Vote2"])
        self.assertEqual(data["validators"][0]["name"], "Example One")
        self.assertEqual(data["validators"][0]["slotsBehind"], 10)
        self.assertEqual(data["metadata"]["delinquentValidators"], 1)
        self.assertEqual(data["performance"]["clusterStats"], {})

    def test_failed_validator_call_keeps_last_good_file(self):
        self.publish_last_good()
        self.answers["validators"] = RuntimeError("rpc down")
        self.assertEqual(fetch_validators.main(), 1)
        self.assert_last_good_kept()

    def test_empty_validator_list_keeps_last_good_file(self):
        self.publish_last_good()
        self.answers["validators"] = '{"validators": []}'
        self.assertEqual(fetch_validators.main(), 1)
        self.assert_last_good_kept()

    def test_interrupted_write_keeps_last_good_file(self):
        self.publish_last_good()
        with mock.patch.object(fetch_validators.json, "dump", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                fetch_validators.write_json_atomic(str(self.output), {})
        self.assert_last_good_kept()

    def test_only_read_only_commands_run(self):
        fetch_validators.main()
        self.assertLessEqual(set(self.commands), set(self.answers))
        self.assertNotIn("ping", self.commands)


class MergeSelfStakeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "validators.json"
        self.path.write_text(json.dumps({"validators": [{"votePubkey": "Vote1"}, {"votePubkey": "Vote2"}]}))
        patcher = mock.patch.object(merge_selfstake, "VALIDATORS_PATH", self.path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def merge(self, **fetch):
        out = io.StringIO()
        with mock.patch.object(merge_selfstake, "fetch_selfstake", **fetch), \
                mock.patch.dict(os.environ, GITHUB_ACTIONS="true"), \
                redirect_stdout(out), redirect_stderr(io.StringIO()):
            self.assertEqual(merge_selfstake.merge(), 0)
        return out.getvalue()

    def test_adds_self_stake_where_known(self):
        self.merge(return_value={"selfStake": {"Vote1": "123"}})
        first, second = json.loads(self.path.read_text())["validators"]
        self.assertEqual(first["selfStake"], 123)
        self.assertNotIn("selfStake", second)

    def test_outage_warns_and_leaves_the_file_alone(self):
        before = self.path.read_text()
        for error in (TimeoutError("timed out"), ValueError("not JSON"), RuntimeError("HTTP 503")):
            with self.subTest(error=error):
                self.assertIn("::warning", self.merge(side_effect=error))
                self.assertEqual(self.path.read_text(), before)


if __name__ == "__main__":
    unittest.main()
