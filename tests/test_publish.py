"""What must hold before validators.json is replaced. No network needed; all data is made up."""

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

EPOCH, SLOT, SLOTS_IN_EPOCH = 7, 5000, 1000


def vote(number, stake, last_vote, epoch_credits):
    return {
        "nodePubkey": f"Identity{number}", "votePubkey": f"Vote{number}",
        "activatedStake": stake, "commission": 10, "lastVote": last_vote,
        "rootSlot": last_vote - 31, "epochCredits": epoch_credits,
    }


def info_account(address, identity, signer=True, **published):
    return {"pubkey": address, "account": {"data": {"parsed": {"type": "validatorInfo", "info": {
        "keys": [{"pubkey": "Va1idator1nfo", "signer": False}, {"pubkey": identity, "signer": signer}],
        "configData": published,
    }}}}}


def node(number, gossip, **extra):
    return {"pubkey": f"Identity{number}", "gossip": gossip, "tpu": None, "tpuQuic": None,
            "rpc": None, "version": "4.1.3", "featureSet": 11, "shredVersion": 22, **extra}


def rpc_answers():
    """1: voting, skips blocks. 2: voting, had no leader slots. 3: not voting, not in gossip."""
    return {
        "getEpochInfo": {"epoch": EPOCH, "absoluteSlot": SLOT, "slotsInEpoch": SLOTS_IN_EPOCH},
        "getVoteAccounts": {
            "current": [
                vote(2, 1_000, SLOT - 5, [[EPOCH, 90, 40]]),
                vote(1, 6_000, SLOT, [[EPOCH - 1, 400, 100], [EPOCH, 500, 400]]),
            ],
            "delinquent": [vote(3, 1_000, 100, [[EPOCH - 1, 300, 200]])],
        },
        "getSlot": SLOT + 2,
        "getProgramAccounts": [
            info_account("Info1", "Identity1", name=" Example One ", website="https://example.com"),
            info_account("Info2", "Identity2", name=""),
            info_account("Forged", "Identity1", signer=False, name="Impostor"),
            {"pubkey": "Other", "account": {"data": ["AAAA", "base64"]}},
        ],
        "getClusterNodes": [
            node(1, "192.0.2.44:8001", tpuQuic="192.0.2.44:8009", rpc="192.0.2.44:8899"),
            node(2, "[2001:db8:aa:bb::1]:8001"),
        ],
        "getBlockProduction": {"value": {
            "byIdentity": {"Identity1": [200, 190]},
            "range": {"firstSlot": SLOT - SLOTS_IN_EPOCH + 1, "lastSlot": SLOT},
        }},
    }


class FetchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "out" / "validators.json"
        self.answers = rpc_answers()
        self.calls = {}
        patcher = mock.patch.object(fetch_validators, "rpc_call", self.answer)
        patcher.start()
        self.addCleanup(patcher.stop)
        fetch_validators.logger.disabled = True
        self.addCleanup(setattr, fetch_validators.logger, "disabled", False)

    def answer(self, method, params=None):
        self.calls[method] = params
        answer = self.answers[method]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def run_main(self):
        # The same arguments as the workflow, plus a place to write.
        return fetch_validators.main(["--fast", "--output-dir", str(self.output.parent)])

    def fetch(self):
        self.assertEqual(self.run_main(), 0)
        data = json.loads(self.output.read_text())
        return data, {v["identityPubkey"]: v for v in data["validators"]}

    def assert_values(self, validator, **expected):
        self.assertEqual({key: validator[key] for key in expected}, expected)

    def test_identity_stake_and_credits(self):
        data, by_id = self.fetch()
        self.assertEqual([v["activatedStake"] for v in data["validators"]], [6_000, 1_000, 1_000])
        self.assert_values(by_id["Identity1"], votePubkey="Vote1", stakePercent=75, commission=10,
                           credits=500, epochCredits=100, delinquent=False, slotsBehind=2, version="4.1.3")
        # No credits this epoch counts as 0, as it did with the Solana CLI.
        self.assert_values(by_id["Identity3"], credits=0, epochCredits=0, delinquent=True, version="unknown")
        self.assertEqual(data["metadata"]["delinquentValidators"], 1)
        self.assertEqual(data["performance"]["clusterStats"], {})

    def test_names_must_be_signed_by_the_validator(self):
        _, by_id = self.fetch()
        self.assert_values(by_id["Identity1"], name="Example One", website="https://example.com", infoAddress="Info1")
        self.assert_values(by_id["Identity2"], name="(not set)")
        self.assert_values(by_id["Identity3"], name="Validator Identity")

    def test_rates_are_percentages(self):
        data, by_id = self.fetch()
        self.assert_values(by_id["Identity1"], totalSlots=1000, leaderSlots=200, blocksProduced=190,
                           skippedSlots=10, skipRate=5, blockProductionRate=95, performanceScore=96)
        self.assertEqual(data["performance"]["averageSkipRate"], 5)
        self.assertEqual(self.calls["getBlockProduction"][0]["range"], {"firstSlot": 4001})

    def test_no_leader_slots_is_an_unknown_rate(self):
        _, by_id = self.fetch()
        self.assert_values(by_id["Identity2"], leaderSlots=0, blocksProduced=0, skipRate=-1,
                           blockProductionRate=-1, performanceScore=100)
        self.assertIn("skipRate", by_id["Identity2"]["unknownFields"])
        self.assertNotIn("leaderSlots", by_id["Identity2"]["unknownFields"])

    def test_failed_block_production_publishes_unknowns(self):
        self.answers["getBlockProduction"] = RuntimeError("rpc down")
        data, by_id = self.fetch()
        self.assert_values(by_id["Identity1"], leaderSlots=-1, blocksProduced=-1, skipRate=-1, performanceScore=100)
        self.assert_values(by_id["Identity3"], performanceScore=80)
        self.assertEqual(data["performance"]["averageSkipRate"], -1)
        self.assertEqual(data["metadata"]["sources"]["blockProduction"], {"ok": False})

    def test_only_censored_ips_are_published(self):
        data, by_id = self.fetch()
        self.assert_values(by_id["Identity1"], ipAddressCensored="192.0.2.XXX", gossipPort=8001, tpuPort=8009, rpcPort=8899)
        self.assert_values(by_id["Identity2"], ipAddressCensored="2001:db8:XXX", gossipPort=8001, rpcPort=0)
        self.assert_values(by_id["Identity3"], ipAddressCensored="", gossipPort=0)
        self.assertEqual({v["ipAddress"] for v in data["validators"]}, {""})
        for address in ("192.0.2.44", "2001:db8:aa"):
            self.assertNotIn(address, self.output.read_text())
        self.assertEqual(fetch_validators.censor_ip("node.example.com"), "")

    def test_never_publishes_null_or_drops_a_field(self):
        numbers = {
            "commission", "activatedStake", "stakePercent", "lastVote", "rootSlot", "credits", "epochCredits",
            "skipRate", "gossipPort", "tpuPort", "rpcPort", "slotsBehind", "timeBehindSeconds", "featureSet",
            "shredVersion", "totalSlots", "leaderSlots", "blocksProduced", "skippedSlots", "blockProductionRate",
            "upcomingLeaderSlots", "performanceScore", "uptimePercent",
        }
        text = {"identityPubkey", "votePubkey", "name", "website", "details", "iconUrl", "keybaseUsername",
                "version", "ipAddress", "ipAddressCensored"}
        for block_production in (self.answers["getBlockProduction"], RuntimeError("rpc down")):
            self.answers["getBlockProduction"] = block_production
            for validator in self.fetch()[1].values():
                for name in numbers:
                    self.assertIn(type(validator[name]), (int, float), name)
                for name in text:
                    self.assertIsInstance(validator[name], str, name)
                self.assertIsInstance(validator["delinquent"], bool)

    def test_failed_or_empty_calls_keep_the_last_good_file(self):
        self.output.parent.mkdir(parents=True)
        for method, answer in [
            ("getVoteAccounts", RuntimeError("rpc down")),
            ("getVoteAccounts", {"current": [], "delinquent": []}),
            ("getProgramAccounts", RuntimeError("rpc down")),
            ("getClusterNodes", RuntimeError("rpc down")),
        ]:
            with self.subTest(method=method, answer=answer):
                self.output.write_text("last good")
                self.answers = {**rpc_answers(), method: answer}
                self.assertEqual(self.run_main(), 1)
                self.assertEqual(self.output.read_text(), "last good")

    def test_interrupted_write_keeps_the_last_good_file(self):
        self.output.parent.mkdir(parents=True)
        self.output.write_text("last good")
        with mock.patch.object(fetch_validators.json, "dump", side_effect=OSError("disk full")):
            self.assertEqual(self.run_main(), 1)
        self.assertEqual(self.output.read_text(), "last good")
        self.assertEqual(os.listdir(self.output.parent), ["validators.json"])

    def test_only_calls_read_methods(self):
        self.fetch()
        self.assertTrue(all(method.startswith("get") for method in self.calls))


class RpcCallTest(unittest.TestCase):
    def setUp(self):
        fetch_validators.logger.disabled = True
        self.addCleanup(setattr, fetch_validators.logger, "disabled", False)

    def call(self, *responses):
        responses = [r if isinstance(r, Exception) else io.BytesIO(json.dumps(r).encode()) for r in responses]
        with mock.patch.object(fetch_validators.urllib.request, "urlopen", side_effect=responses) as urlopen, \
                mock.patch.object(fetch_validators.time, "sleep"), \
                mock.patch.object(fetch_validators, "MAX_RETRIES", 3):
            try:
                return fetch_validators.rpc_call("getSlot"), urlopen.call_count
            except RuntimeError as e:
                return str(e), urlopen.call_count

    def test_retries_then_succeeds(self):
        self.assertEqual(self.call(TimeoutError("slow"), {"error": {"message": "busy"}}, {"result": 5}), (5, 3))

    def test_gives_up_with_the_reason(self):
        message, attempts = self.call(*[TimeoutError("slow")] * 3)
        self.assertEqual(attempts, 3)
        self.assertIn("getSlot failed after 3 attempts: slow", message)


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
