"""What must hold before validators.json is replaced. No network needed; all data is made up."""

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


def rpc_answers(count=COUNT, infos=COUNT, nodes=COUNT, slot=SLOT):
    """A small network. The last validator isn't voting, and the one before it
    had no leader slots. The rest share the window equally."""
    leaders = COUNT - 2
    return {
        "getEpochInfo": {"epoch": 7, "absoluteSlot": SLOT, "slotsInEpoch": 800},
        "getVoteAccounts": {
            "current": [vote(i, count - i) for i in range(count - 1)],
            "delinquent": [vote(count - 1, 1)],
        },
        "getSlot": slot,
        "getProgramAccounts": [info_account(f"Info{i}", f"Identity{i}", name=f"Name {i}") for i in range(infos)],
        "getClusterNodes": [node(i, f"192.0.2.{i}:8001") for i in range(nodes)],
        "getBlockProduction": {"value": {
            "byIdentity": {f"Identity{i}": [800 // leaders, 800 // leaders - 5] for i in range(leaders)},
            "range": {"firstSlot": SLOT - 799, "lastSlot": SLOT},
        }},
    }


def vote(number, stake, **extra):
    return {
        "nodePubkey": f"Identity{number}", "votePubkey": f"Vote{number}", "activatedStake": stake, "commission": 10,
        "lastVote": SLOT - 10, "rootSlot": SLOT - 41, "epochCredits": [[6, 400, 100], [7, 500, 400]], **extra,
    }


def info_account(address, identity, signer=True, **published):
    return {"pubkey": address, "account": {"data": {"parsed": {"type": "validatorInfo", "info": {
        "keys": [{"pubkey": "Va1idator1nfo", "signer": False}, {"pubkey": identity, "signer": signer}],
        "configData": published,
    }}}}}


def node(number, gossip, **extra):
    return {"pubkey": f"Identity{number}", "gossip": gossip, "tpu": None, "tpuQuic": None,
            "rpc": None, "version": "4.1.3", "featureSet": 11, "shredVersion": 22, **extra}


class PublishTest(unittest.TestCase):
    """Runs both scripts the way the workflow does, one update after another."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "out" / "validators.json"
        self.calls = {}
        for target, name, value in [
            (fetch_validators, "rpc_call", self.answer),
            (fetch_validators.logger, "disabled", True),
            (feed.logger, "disabled", True),
            (merge_selfstake, "VALIDATORS_PATH", self.output),
        ]:
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def answer(self, method, params=None):
        self.calls[method] = params
        answer = self.answers[method]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def fetch(self, **answers):
        self.answers = {**rpc_answers(), **answers}
        # The same arguments as the workflow, plus a place to write.
        return fetch_validators.main(["--fast", "--output-dir", str(self.output.parent)])

    def fetch_vote(self, **changes):
        """Publish with changes to validator 0's vote account, and return its record."""
        votes = rpc_answers()["getVoteAccounts"]
        votes["current"][0].update(changes)
        self.assertEqual(self.fetch(getVoteAccounts=votes), 0)
        return self.read()[1]["Vote0"]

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
                         {"validatorInfo": False, "nodes": False, "slot": False, "selfStake": False,
                          "blockProduction": False})

    def test_suspect_validator_list_publishes_nothing(self):
        self.publish_good()
        published = self.output.read_text()
        good = rpc_answers()["getVoteAccounts"]
        for name, reply in {
            "failed": RuntimeError("rpc down"),
            "empty": {"current": [], "delinquent": []},
            "short": rpc_answers(count=7)["getVoteAccounts"],
            "none voting": {"current": [], "delinquent": good["current"] + good["delinquent"]},
            "odd layout": {},
        }.items():
            with self.subTest(name):
                self.assertEqual(self.fetch(getVoteAccounts=reply), 1)
                self.assertEqual(self.output.read_text(), published)

    def test_gradual_drop_is_published(self):
        self.publish_good()
        for count in (8, 7, 6, 5, 4):  # Never less than 80% of the one before
            self.assertEqual(self.fetch(getVoteAccounts=rpc_answers(count=count)["getVoteAccounts"]), 0)
            self.assertEqual(len(self.read()[1]), count)

    def test_large_drop_needs_accepting(self):
        self.publish_good()
        with mock.patch.dict(os.environ, {feed.ACCEPT_DROP_ENV: "1"}):
            self.assertEqual(self.fetch(getVoteAccounts=rpc_answers(count=3)["getVoteAccounts"]), 0)
            self.assertEqual(self.fetch(getVoteAccounts={"current": [], "delinquent": []}), 1)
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
        self.assert_source_kept("nodes", "getClusterNodes", [RuntimeError("down"), [], [{}], rpc_answers(nodes=7)["getClusterNodes"]],
                                fetch_validators.NODE_FIELDS)

    def test_bad_validator_info_keeps_previous_names(self):
        self.assert_source_kept("validatorInfo", "getProgramAccounts",
                                [RuntimeError("down"), [], [{}], rpc_answers(infos=7)["getProgramAccounts"]],
                                fetch_validators.INFO_FIELDS)

    def test_bad_slot_keeps_previous_slots(self):
        before, after = self.assert_source_kept("slot", "getSlot", [RuntimeError("down"), 0, 500],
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
        self.assertEqual(self.fetch(getClusterNodes=[]), 0)
        self.assertEqual(self.read()[0]["metadata"]["sources"]["nodes"], {"stale": True, "lastUpdated": "2026-01-01"})

    def test_interrupted_write_keeps_the_last_good_file(self):
        self.publish_good()
        published = self.output.read_text()
        with mock.patch.object(feed.json, "dump", side_effect=OSError("disk full")):
            self.assertEqual(self.fetch(), 1)
        self.assertEqual(self.output.read_text(), published)
        self.assertEqual(os.listdir(self.output.parent), ["validators.json"])

    def test_only_calls_read_methods(self):
        self.publish_good()
        self.assertTrue(all(method.startswith("get") for method in self.calls))

    # Block production

    def bad_block_production(self):
        """Replies that failed, are empty, or leave slots or validators out."""
        good = rpc_answers()["getBlockProduction"]["value"]
        missing_one = {k: v for k, v in good["byIdentity"].items() if k != "Identity0"}
        return [
            RuntimeError("down"),
            {},
            {"value": None},
            {"value": {**good, "byIdentity": None}},
            {"value": {**good, "byIdentity": {}}},
            {"value": {**good, "byIdentity": missing_one}},
            {"value": {"byIdentity": {"Identity0": [10, 10]}, "range": {"firstSlot": SLOT - 9, "lastSlot": SLOT}}},
            {"value": {"byIdentity": {"Identity0": [10, 10]}, "range": {"firstSlot": SLOT - 799, "lastSlot": SLOT - 790}}},
        ]

    def test_bad_block_production_keeps_previous_values(self):
        before_data, before = self.publish_good()
        self.assertGreater(before["Vote0"]["skipRate"], 0)
        for reply in self.bad_block_production():
            with self.subTest(reply=reply):
                self.assertEqual(self.fetch(getBlockProduction=reply), 0)
                data, after = self.read()
                self.assert_kept(before, after, [*fetch_validators.BLOCK_FIELDS, "performanceScore"])
                self.assertEqual(data["metadata"]["sources"]["blockProduction"],
                                 {**before_data["metadata"]["sources"]["blockProduction"], "stale": True})

    def test_bad_block_production_is_unknown_without_real_previous_values(self):
        for name in ("no file", "file with placeholder zeros"):
            with self.subTest(name):
                if name != "no file":
                    data, by_vote = self.publish_good()
                    del data["metadata"]["sources"]["blockProduction"]
                    for validator in data["validators"]:
                        validator.update(dict.fromkeys(fetch_validators.BLOCK_FIELDS, 0))
                    self.output.write_text(json.dumps(data))
                self.assertEqual(self.fetch(getBlockProduction={"value": None}), 0)
                data, by_vote = self.read()
                for vote_account, score in (("Vote0", 100), ("Vote9", 80)):
                    validator = by_vote[vote_account]
                    self.assertEqual({validator[f] for f in fetch_validators.BLOCK_FIELDS}, {-1})
                    self.assertLessEqual(set(fetch_validators.BLOCK_FIELDS), set(validator["unknownFields"]))
                    self.assertEqual(validator["performanceScore"], score)
                self.assertEqual(data["performance"]["averageSkipRate"], -1)
                self.assertEqual(data["performance"]["averageBlockProductionRate"], -1)
                self.assertEqual(data["metadata"]["sources"]["blockProduction"], {"stale": True, "lastUpdated": ""})

    def test_rates_are_percentages_and_unknown_without_leader_slots(self):
        data, by_vote = self.publish_good()
        self.assert_values(by_vote["Vote0"], totalSlots=800, leaderSlots=100, blocksProduced=95, skippedSlots=5,
                           skipRate=5, blockProductionRate=95, performanceScore=96)
        self.assert_values(by_vote["Vote8"], leaderSlots=0, blocksProduced=0, skipRate=-1, blockProductionRate=-1,
                           performanceScore=100)
        self.assertIn("skipRate", by_vote["Vote8"]["unknownFields"])
        self.assertNotIn("leaderSlots", by_vote["Vote8"]["unknownFields"])
        # Two validators have no rate. Counting their -1 would pull these down.
        self.assertEqual(data["performance"]["averageSkipRate"], 5)
        self.assertEqual(data["performance"]["averageBlockProductionRate"], 95)

    # Single fields

    def assert_values(self, validator, **expected):
        self.assertEqual({key: validator[key] for key in expected}, expected)

    def test_stake_and_credits(self):
        data, by_vote = self.publish_good()
        stakes = [v["activatedStake"] for v in data["validators"]]
        self.assertEqual(stakes, sorted(stakes, reverse=True))
        self.assertAlmostEqual(sum(v["stakePercent"] for v in by_vote.values()), 100)
        self.assert_values(by_vote["Vote0"], stakePercent=10 / 55 * 100, credits=500, epochCredits=100, commission=10)
        # No credits this epoch counts as 0, as it did with the Solana CLI.
        self.assert_values(self.fetch_vote(epochCredits=[[6, 400, 100]]), credits=0, epochCredits=0)

    def test_out_of_date_epoch_publishes_nothing(self):
        self.publish_good()
        published = self.output.read_text()
        for reply in (RuntimeError("down"), {"epoch": 6, "absoluteSlot": 0, "slotsInEpoch": 800}):
            with self.subTest(reply=reply):
                self.assertEqual(self.fetch(getEpochInfo=reply), 1)
                self.assertEqual(self.output.read_text(), published)

    def test_slot_a_moment_behind_is_corrected(self):
        self.assertEqual(self.fetch(getSlot=SLOT - 12), 0)
        data, by_vote = self.read()
        self.assertEqual(data["metadata"]["currentSlot"], SLOT - 10)  # The highest vote
        self.assertEqual(by_vote["Vote0"]["slotsBehind"], 0)

    def test_no_slot_and_no_previous_file_is_unknown(self):
        self.assertEqual(self.fetch(getSlot=0), 0)
        data, by_vote = self.read()
        self.assertEqual(data["metadata"]["currentSlot"], -1)
        self.assert_values(by_vote["Vote0"], slotsBehind=-1, timeBehindSeconds=-1)

    def test_missing_root_slot_and_no_votes_are_unknown(self):
        validator = self.fetch_vote(rootSlot=None, lastVote=0)
        self.assert_values(validator, rootSlot=-1, slotsBehind=-1, timeBehindSeconds=-1)
        self.assertLessEqual({"rootSlot", "slotsBehind", "timeBehindSeconds"}, set(validator["unknownFields"]))

    def test_validator_info_text(self):
        accounts = [
            info_account("Info0", "Identity0", name=" Example ", website="https://example.com"),
            info_account("Info1", "Identity1", name=""),
            info_account("Unsigned", "Identity0", signer=False, name="Other"),
            {"pubkey": "Raw", "account": {"data": ["AAAA", "base64"]}},
        ]
        self.assertEqual(self.fetch(getProgramAccounts=accounts), 0)
        _, by_vote = self.read()
        self.assert_values(by_vote["Vote0"], name="Example", website="https://example.com", infoAddress="Info0")
        self.assert_values(by_vote["Vote1"], name="(not set)")
        self.assert_values(by_vote["Vote2"], name="Validator Identity")

    def test_only_censored_ips_are_published(self):
        nodes = [
            node(0, "192.0.2.44:8001", tpuQuic="192.0.2.44:8009", rpc="192.0.2.44:8899"),
            node(1, "[2001:db8:aa:bb::1]:8001"),
        ]
        self.assertEqual(self.fetch(getClusterNodes=nodes), 0)
        data, by_vote = self.read()
        self.assert_values(by_vote["Vote0"], ipAddressCensored="192.0.2.XXX", gossipPort=8001, tpuPort=8009, rpcPort=8899)
        self.assert_values(by_vote["Vote1"], ipAddressCensored="2001:db8:XXX", gossipPort=8001, rpcPort=0)
        self.assert_values(by_vote["Vote2"], ipAddressCensored="", gossipPort=0, version="unknown")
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
        bad = {"getSlot": 0, "getProgramAccounts": [], "getClusterNodes": [], "getBlockProduction": {"value": None}}
        for answers in ({}, bad):
            self.output.unlink(missing_ok=True)
            self.assertEqual(self.fetch(**answers), 0)
            for validator in self.read()[1].values():
                for name in numbers:
                    self.assertIn(type(validator[name]), (int, float), name)
                for name in text:
                    self.assertIsInstance(validator[name], str, name)
                self.assertIsInstance(validator["delinquent"], bool)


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
        for failure in (TimeoutError("slow"), ConnectionResetError(), http.client.RemoteDisconnected(),
                        http.client.IncompleteRead(b"{"), {"error": {"message": "busy"}}, {"result": None}, []):
            with self.subTest(failure=failure):
                self.assertEqual(self.call(failure, failure, {"result": 5}), (5, 3))

    def test_gives_up_with_the_reason(self):
        message, attempts = self.call(*[TimeoutError("slow")] * 3)
        self.assertEqual(attempts, 3)
        self.assertIn("getSlot failed after 3 attempts: slow", message)


if __name__ == "__main__":
    unittest.main()
