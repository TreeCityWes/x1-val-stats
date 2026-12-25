"""What must hold before validators.json is replaced. No network, no Solana CLI."""

import http.client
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

import feed
import fetch_validators
import merge_selfstake

COUNT = 10
SLOT = 1000


def cli_answers(count=COUNT, infos=COUNT, nodes=COUNT, slot=SLOT):
    """Made-up CLI output. The last validator isn't voting."""
    return {
        "validator-info": "".join(
            f"\nValidator Identity: Identity{i}\n  Info Address: Info{i}\n  Name: Name {i}\n" for i in range(infos)
        ),
        "validators": json.dumps({"validators": [
            {
                "identityPubkey": f"Identity{i}", "voteAccountPubkey": f"Vote{i}", "commission": 10,
                "lastVote": SLOT - 10, "rootSlot": SLOT - 41, "credits": 500, "epochCredits": 50,
                "activatedStake": 1_000_000_000 * (count - i), "version": "4.1.3",
                "delinquent": i == count - 1, "skipRate": None,
            }
            for i in range(count)
        ]}),
        "gossip": json.dumps([
            {"identityPubkey": f"Identity{i}", "version": "4.1.3", "featureSet": 11} for i in range(nodes)
        ]),
        "block-production": json.dumps({"leaders": []}),
        "slot": f"{slot}\n",
    }


class PublishTest(unittest.TestCase):
    """Runs both scripts the way the workflow does, one update after another."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "out" / "validators.json"
        self.commands = []
        for target, name, value in [
            (fetch_validators, "OUTPUT_DIR", str(self.output.parent)),
            (fetch_validators, "CACHE_DIR", str(Path(tmp.name) / "cache")),
            (fetch_validators, "IN_GITHUB_ACTIONS", True),
            (fetch_validators, "run_solana_command", self.answer),
            (fetch_validators.subprocess, "run", mock.Mock()),  # solana --version
            (fetch_validators.logger, "disabled", True),
            (feed.logger, "disabled", True),
            (merge_selfstake, "VALIDATORS_PATH", self.output),
        ]:
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def answer(self, args, timeout=30):
        self.commands.append(args[0])
        answer = self.answers[args[0]]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def fetch(self, **answers):
        self.answers = {**cli_answers(), **answers}
        return fetch_validators.main()

    def merge(self, reply):
        out = io.StringIO()
        with mock.patch.object(merge_selfstake, "fetch_selfstake", side_effect=[reply]), \
                mock.patch.dict(os.environ, GITHUB_ACTIONS="true"), \
                redirect_stdout(out), redirect_stderr(io.StringIO()):
            self.assertEqual(merge_selfstake.merge(), 0)
        return out.getvalue()

    def self_stake(self, count=COUNT, amount=7):
        return {"selfStake": {f"Vote{i}": str(amount) for i in range(count)}, "source": "example"}

    def read(self):
        data = json.loads(self.output.read_text())
        return data, {v["votePubkey"]: v for v in data["validators"]}

    def publish_good(self):
        self.assertEqual(self.fetch(), 0)
        self.merge(self.self_stake())
        return self.read()

    def assert_kept(self, before, after, fields):
        for vote, validator in after.items():
            self.assertEqual({f: validator.get(f) for f in fields}, {f: before[vote].get(f) for f in fields})

    def test_good_run(self):
        data, by_vote = self.publish_good()
        self.assertEqual(len(by_vote), COUNT)
        first = by_vote["Vote0"]
        self.assertEqual((first["name"], first["featureSet"], first["slotsBehind"], first["selfStake"]),
                         ("Name 0", 11, 10, 7))
        self.assertEqual(data["metadata"]["delinquentValidators"], 1)
        self.assertEqual(data["performance"]["clusterStats"], {})
        self.assertEqual({k: v["stale"] for k, v in data["metadata"]["sources"].items()},
                         {"validatorInfo": False, "nodes": False, "slot": False, "selfStake": False})

    def test_suspect_validator_list_publishes_nothing(self):
        self.publish_good()
        published = self.output.read_text()
        none_voting = json.loads(cli_answers()["validators"])
        for validator in none_voting["validators"]:
            validator["delinquent"] = True
        for name, reply in {
            "failed": RuntimeError("rpc down"),
            "empty": '{"validators": []}',
            "short": cli_answers(count=7)["validators"],
            "none voting": json.dumps(none_voting),
        }.items():
            with self.subTest(name):
                self.assertEqual(self.fetch(validators=reply), 1)
                self.assertEqual(self.output.read_text(), published)

    def test_gradual_drop_is_published(self):
        self.publish_good()
        for count in (8, 7, 6, 5, 4):  # Never less than 80% of the one before
            self.assertEqual(self.fetch(validators=cli_answers(count=count)["validators"]), 0)
            self.assertEqual(len(self.read()[1]), count)

    def test_large_drop_needs_accepting(self):
        self.publish_good()
        with mock.patch.dict(os.environ, {feed.ACCEPT_DROP_ENV: "1"}):
            self.assertEqual(self.fetch(validators=cli_answers(count=3)["validators"]), 0)
            self.assertEqual(self.fetch(validators='{"validators": []}'), 1)
        self.assertEqual(len(self.read()[1]), 3)

    def assert_source_kept(self, source, command, replies, fields):
        before_data, before = self.publish_good()
        updated = before_data["metadata"]["sources"][source]["lastUpdated"]
        for reply in replies:
            with self.subTest(reply=reply):
                self.assertEqual(self.fetch(**{command: reply}), 0)
                data, after = self.read()
                self.assert_kept(before, after, fields)
                self.assertEqual(data["metadata"]["sources"][source], {"stale": True, "lastUpdated": updated})
                self.assertGreater(data["metadata"]["lastUpdated"], updated)
        return before_data, data

    def test_bad_node_list_keeps_previous_details(self):
        self.assert_source_kept("nodes", "gossip", [RuntimeError("down"), "[]", cli_answers(nodes=7)["gossip"]],
                                ["version", "featureSet"])

    def test_bad_validator_info_keeps_previous_names(self):
        self.assert_source_kept("validatorInfo", "validator-info",
                                [RuntimeError("down"), "", cli_answers(infos=7)["validator-info"]],
                                ["name", "infoAddress"])

    def test_bad_slot_keeps_previous_slots(self):
        before, after = self.assert_source_kept("slot", "slot", [RuntimeError("down"), "0\n", "500\n"],
                                                ["slotsBehind", "timeBehindSeconds"])
        self.assertEqual(after["metadata"]["currentSlot"], before["metadata"]["currentSlot"])

    def test_bad_self_stake_keeps_previous_amounts(self):
        before_data, before = self.publish_good()
        for reply in (TimeoutError("slow"), http.client.IncompleteRead(b""), ValueError("not JSON"), [],
                      {"selfStake": {}}, self.self_stake(count=7, amount=8), {"selfStake": {"Vote0": None}}):
            with self.subTest(reply=reply):
                self.assertEqual(self.fetch(), 0)
                self.assertIn("::warning", self.merge(reply))
                data, after = self.read()
                self.assert_kept(before, after, ["selfStake"])
                self.assertEqual(data["metadata"]["selfStake"], before_data["metadata"]["selfStake"])
                self.assertEqual(data["metadata"]["sources"]["selfStake"], {
                    "stale": True, "lastUpdated": before_data["metadata"]["sources"]["selfStake"]["lastUpdated"]})

    def test_good_self_stake_replaces_previous_amounts(self):
        self.publish_good()
        self.assertEqual(self.fetch(), 0)
        self.merge(self.self_stake(count=9, amount=8))
        data, by_vote = self.read()
        self.assertEqual(by_vote["Vote0"]["selfStake"], 8)
        self.assertNotIn("selfStake", by_vote["Vote9"])
        self.assertFalse(data["metadata"]["sources"]["selfStake"]["stale"])

    def test_previous_file_from_before_sources_existed(self):
        data, _ = self.publish_good()
        del data["metadata"]["sources"]
        data["metadata"]["lastUpdated"] = "2026-01-01"
        self.output.write_text(json.dumps(data))
        self.assertEqual(self.fetch(gossip="[]"), 0)
        self.assertEqual(self.read()[0]["metadata"]["sources"]["nodes"], {"stale": True, "lastUpdated": "2026-01-01"})

    def test_interrupted_write_keeps_the_last_good_file(self):
        self.publish_good()
        published = self.output.read_text()
        with mock.patch.object(feed.json, "dump", side_effect=OSError("disk full")):
            self.assertEqual(self.fetch(), 1)
        self.assertEqual(self.output.read_text(), published)
        self.assertEqual(os.listdir(self.output.parent), ["validators.json"])

    def test_only_read_only_commands_run(self):
        self.publish_good()
        self.assertEqual(set(self.commands), set(cli_answers()))


if __name__ == "__main__":
    unittest.main()
