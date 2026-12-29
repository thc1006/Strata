"""`"cache_salt"`: only cached state read under the same salt is reused for a request (vLLM's field of that name).

The rule itself is the engine's (engine/src/core/conversation_cache_salt_test.cpp).  Here: the server hands every
request's salt to the engine on each path (solo, batch slot, a read that gave way), keeps its own picture of the slots
apart by salt, and refuses a salt that the running engine would ignore."""
import json
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import responses
from serve import server
from serve import test_parallel
from serve import test_replicas
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, serve
from serve.replicas import BLOCK, ReplicaEngine
from serve.test_responses import TOOLS, codex_request, tools_of

A, B = "a" * 64, "b" * 64
ROOT = Path(__file__).resolve().parents[1]


def salted_engine(script: str, says: bool = True) -> str:
    """FAKE_BATCH that keeps what it read, per salt, as the engine does: a prompt reuses the longest held start that was
    read under its own salt (0 tokens when there is none), and every request's salt is logged."""
    def sub(old, new):
        nonlocal script
        assert script.count(old) == 1, (script.count(old), old)
        script = script.replace(old, new)
    if says:
        sub('print("INFO engine=0.1.39"', 'print("INFO engine=0.1.39 cache_salt=1"')
    sub("def reused(ids):", '''kept = []
cur = [0]
def took(f, ids):
    salt = next((w[5:] for w in f if w.startswith("salt=")), "-")
    ids = [int(x) for x in ids]
    cur[0] = max((len(h) for s, h in kept if s == salt and len(h) < len(ids) and ids[:len(h)] == h), default=0)
    kept.append((salt, ids[:-1]))
    if log:
        log.write(f"SALT {f[0]} {salt} {cur[0]}\\n"); log.flush()
def reused(ids):
    return cur[0]
def unused(ids):''')
    sub('''        ids = f[-1].split(",")
''', '''        ids = f[-1].split(",")
        took(f, ids)
''')
    return script


class SaltId(unittest.TestCase):
    def test_same_string_same_id_and_every_other_string_another(self):
        ids = [StrataEngine.cache_salt_id({"cache_salt": s}) for s in (A, B, "a", "é", " ")]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(ids[0], StrataEngine.cache_salt_id({"cache_salt": A}))
        self.assertTrue(all(0 < i < 1 << 63 for i in ids))

    def test_absent_and_null_are_no_salt(self):
        for sampling in (None, {}, {"cache_salt": None}):
            self.assertEqual(StrataEngine.cache_salt_id(sampling), 0)

    def test_anything_else_is_refused_not_read_as_no_salt(self):
        for bad in ("", 0, 1, True, False, [], {}, ["a"]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "cache_salt"):
                StrataEngine.cache_salt_id({"cache_salt": bad})

    def test_the_engine_key(self):
        base = {"temperature": 0.7, "top_p": 0.9}
        plain, salted = StrataEngine.sampling_keys(base), StrataEngine.sampling_keys({**base, "cache_salt": A})
        self.assertNotIn("salt", plain)
        self.assertEqual(salted, plain + f" salt={StrataEngine.cache_salt_id({'cache_salt': A}):016x}")
        self.assertNotIn(A, salted)


class SlotsBySalt(unittest.TestCase):
    engine = test_parallel.PickSlot.engine

    def held(self, held, salts):
        e = self.engine(len(held))
        e.slot_held, e.slot_salt = held, salts
        return e

    def test_only_the_same_salt_goes_back_to_the_slot(self):
        e = self.held([[1, 2, 3], []], [7, 0])
        self.assertEqual(e.pick_slot([1, 2, 3, 4], salt=7), 0)
        self.assertEqual(e.pick_slot([1, 2, 3, 4], salt=8), 1)
        self.assertEqual(e.pick_slot([1, 2, 3, 4]), 1)

    def test_no_salt_is_a_group_of_its_own(self):
        e = self.held([[1, 2, 3], []], [0, 0])
        self.assertEqual(e.pick_slot([1, 2, 3, 4]), 0)
        self.assertEqual(e.pick_slot([1, 2, 3, 4], salt=7), 1)

    def test_the_choice_does_not_depend_on_what_another_salts_slot_holds(self):
        for theirs in ([1, 2, 3], [9, 9, 9]):
            with self.subTest(theirs=theirs):
                e = self.held([theirs, [5, 5, 5], [6, 6, 6]], [7, 8, 8])
                e.slot_used = [3.0, 2.0, 1.0]
                self.assertEqual(e.pick_slot([1, 2, 3, 4], salt=8), 2)

    def test_a_start_shared_only_with_another_salt_does_not_claim_its_slot(self):
        """One client's system prompt says nothing about whose chat a slot holds: a new chat of the same salt takes
        the empty slot, whatever another salt's slot holds."""
        system, turn = [1] * (StrataEngine.BRANCH_BOUNDARY_MIN + 100), StrataEngine.TURN_ID
        chat = system + [turn] + [2] * 50 + [turn] + [3] * 50
        new = system + [turn] + [4] * 60
        e = self.held([chat, [9] * 400, []], [7, 8, 0])
        self.assertEqual(e.pick_slot(new, salt=7), 2)

    def test_a_fixture_or_engine_without_the_list_is_as_before(self):
        e = self.engine(2)
        if hasattr(e, "slot_salt"):
            del e.slot_salt
        e.slot_held = [[], [1, 2, 3]]
        self.assertEqual(e.pick_slot([1, 2, 3, 4]), 1)

    def coalesced(self, salt):
        """The waiting requests a leader with `salt` took along, and the lines sent for them."""
        e = self.held([[], [], [], []], [0] * 4)
        e.arrivals, sent = [time.monotonic()] * 8, []
        e.slot_cv, e.slot_claims = threading.Condition(), set()
        e._send = sent.append
        lead = threading.Event()
        waiting = []
        for own in (7, 8, 0, 7):
            rq = threading.Event()
            rq._strata_cache_salt = own
            waiting.append(rq)
        e.wait_lens = [[64, 0.0, True, [n + 1] * 64, rq] for n, rq in enumerate(waiting)]
        with mock.patch.multiple(server, COALESCE_PREFILL=8, COALESCE_MIN_REQS=1, COALESCE_WAIT_MS=0, COALESCE_BURST_MS=60000,
                                 COALESCE_TOKENS=100000):
            e._coalesce(lead, [9] * 64, salt)
        return [getattr(rq, "_strata_preslot", None) is not None for rq in waiting], sent

    def test_a_coalesced_read_takes_only_the_leaders_salt(self):
        taken, sent = self.coalesced(7)
        self.assertEqual(taken, [True, False, False, True])
        # each line names the salt: the engine labels the slot with it, also when another request's BGEN reads the line
        self.assertEqual([line.split(" ")[2:] for line in sent],
                         [["salt=0000000000000007", ",".join([str(n)] * 64)] for n in (1, 4)])

    def test_a_coalesced_read_without_a_salt_sends_the_line_as_before(self):
        taken, sent = self.coalesced(0)
        self.assertEqual(taken, [False, False, True, False])
        self.assertEqual([line.split(" ")[2:] for line in sent], [[",".join(["3"] * 64)]])


class OverHttp(test_parallel.FakeEngineCase):
    """The real StrataEngine and Service behind HTTP."""

    def start(self, slots, says=True, **kw):
        with mock.patch.object(test_parallel, "FAKE_BATCH", salted_engine(test_parallel.FAKE_BATCH, says)):
            super().start(slots, reuse=True, **kw)

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())

    TEXT = "the shared start " * 20
    CALLS = {
        "/v1/chat/completions": (lambda t: {"messages": [{"role": "user", "content": t}], "max_tokens": 16, "reasoning_effort": "none"},
                                 lambda r: r["usage"]["prompt_tokens_details"]["cached_tokens"]),
        "/v1/responses": (lambda t: {"input": t, "max_output_tokens": 16, "reasoning": {"effort": "none"}},
                          lambda r: r["usage"]["input_tokens_details"]["cached_tokens"]),
        "/v1/messages": (lambda t: {"model": "m", "messages": [{"role": "user", "content": t}], "max_tokens": 16},
                         lambda r: r["usage"]["cache_read_input_tokens"]),
    }

    def cached(self, path, text, salt=None):
        body, figure = self.CALLS[path]
        return figure(self.post(path, {**body(text), **({"cache_salt": salt} if salt else {})}))

    def salts(self):
        return [x.split()[1:3] for x in self.log.read_text().splitlines() if x.startswith("SALT ")]

    def test_reuse_is_within_one_salt_on_every_api(self):
        for path in self.CALLS:
            with self.subTest(path):
                self.start(2)
                try:
                    self.assertEqual(self.cached(path, self.TEXT, A), 0)
                    self.assertGreater(self.cached(path, self.TEXT, A), 300)      # the same person: as before
                    self.assertEqual(self.cached(path, self.TEXT, B), 0)          # somebody else, the very same prompt
                    self.assertEqual(self.cached(path, self.TEXT), 0)             # no salt: not the salted ones'
                    self.assertGreater(self.cached(path, self.TEXT), 300)         # ... but each other's, as before
                    self.assertEqual(len({s for _, s in self.salts()}), 3)
                finally:
                    self.tearDown()
                    self.httpd = self.engine = self.tmp = None

    def test_reuse_is_within_one_salt_on_the_legacy_completions_route(self):
        self.start(2)
        def reused(salt):
            self.post("/v1/completions", {"prompt": self.TEXT, "max_tokens": 4, **({"cache_salt": salt} if salt else {})})
            return int(self.log.read_text().split("SALT ")[-1].split()[2])      # (this route reports no cached_tokens)
        self.assertEqual(reused(A), 0)
        self.assertGreater(reused(A), 300)
        self.assertEqual(reused(B), 0)
        self.assertEqual(reused(None), 0)

    def test_two_at_once_keep_their_own_salts_in_the_slots(self):
        self.start(2, slot_cache=True)
        def go(text, salt):
            self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": 64,
                                               "reasoning_effort": "none", "cache_salt": salt})
        first = threading.Thread(target=go, args=("LONGREPLY alpha " + self.TEXT, A))
        first.start()
        time.sleep(0.15)
        go("LONGREPLY bravo " + self.TEXT, B)
        first.join(30)
        time.sleep(0.2)
        want = {f"{StrataEngine.cache_salt_id({'cache_salt': s}):016x}" for s in (A, B)}
        self.assertEqual({s for _, s in self.salts()}, want)
        self.assertIn("BGEN", {kind for kind, _ in self.salts()})
        owners = {word: StrataEngine.cache_salt_id({"cache_salt": s}) for word, s in (("alpha", A), ("bravo", B))}
        seen = []
        for b, held in enumerate(self.engine.slot_held):
            text = bytes(t for t in held if t < 256)
            for word in owners:
                if word.encode() in text:                     # a slot is labelled with the salt of what it holds
                    self.assertEqual(self.engine.slot_salt[b], owners[word], (b, word))
                    seen.append(word)
        self.assertTrue(seen)

    def test_a_read_that_gave_way_leaves_its_salt_on_the_slot(self):
        self.start(3)
        done = {}
        def go(name, text, salt):
            done[name] = self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": 16,
                                                            "reasoning_effort": "none", "cache_salt": salt})
        long = threading.Thread(target=go, args=("long", "x" * 3000, A))
        long.start()
        time.sleep(0.2)
        go("short", "hi", B)
        long.join(30)
        self.assertIn("YIELD", self.log.read_text())
        self.assertEqual({len(v["choices"][0]["message"]["content"]) > 0 for v in done.values()}, {True})
        a = f"{StrataEngine.cache_salt_id({'cache_salt': A}):016x}"
        self.assertGreaterEqual([s for _, s in self.salts()].count(a), 2)         # both legs of the long read name it
        longs = [b for b, held in enumerate(self.engine.slot_held) if len(held) > 2000]
        self.assertTrue(longs)
        self.assertEqual({self.engine.slot_salt[b] for b in longs}, {int(a, 16)})

    def test_an_engine_that_would_ignore_it_refuses_the_request(self):
        self.start(2, says=False)
        for path in self.CALLS:
            with self.subTest(path), self.assertRaises(urllib.error.HTTPError) as e:
                self.cached(path, self.TEXT, A)
            self.assertEqual(e.exception.code, 400)
            self.assertIn("cache_salt", e.exception.read().decode())
            self.cached(path, self.TEXT)                                          # without one: served as before
        self.assertEqual({s for _, s in self.salts()}, {"-"})

    def test_the_legacy_completions_route_refuses_before_it_streams(self):
        self.start(2, says=False)
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.post("/v1/completions", {"prompt": "hi", "max_tokens": 4, "stream": True, "cache_salt": A})
        self.assertEqual(e.exception.code, 400)
        self.assertIn("cache_salt", e.exception.read().decode())
        self.assertEqual(self.salts(), [])

    def test_an_engine_not_started_yet_is_started_before_it_is_asked(self):
        """--lazy: INFO cache_salt=1 comes with the start, which the first request does."""
        real = server.subprocess.Popen
        self.start(2)
        script = Path(self.tmp.name) / "fake_strata.py"
        for path in (*self.CALLS, "/v1/completions"):
            self.engine.unload()
            self.engine.info.clear()                     # as before the first start
            with self.subTest(path), mock.patch.object(server.subprocess, "Popen",
                                                       lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                if path in self.CALLS:
                    self.cached(path, self.TEXT, A)
                else:
                    self.post(path, {"prompt": self.TEXT, "max_tokens": 4, "cache_salt": A})
                self.assertTrue(self.engine.alive())

    def test_a_restart_with_an_engine_that_ignores_salt_refuses_it(self):
        """The binary at the same path may be another one by then: its own INFO decides, not the old process's."""
        self.start(2)
        script = Path(self.tmp.name) / "fake_strata.py"
        script.write_text(salted_engine(test_parallel.FAKE_BATCH, says=False), encoding="utf-8")
        real = server.subprocess.Popen
        self.engine.unload()
        with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            with self.assertRaises(urllib.error.HTTPError) as e:
                self.cached("/v1/chat/completions", self.TEXT, A)
        self.assertEqual(e.exception.code, 400)
        self.assertEqual(self.salts(), [])

    def test_a_malformed_salt_is_a_400(self):
        self.start(2)
        body = self.CALLS["/v1/chat/completions"][0]("hi")
        for bad in ("", 7, True, ["a"]):
            with self.subTest(bad=bad), self.assertRaises(urllib.error.HTTPError) as e:
                self.post("/v1/chat/completions", {**body, "cache_salt": bad})
            self.assertEqual(e.exception.code, 400)
        self.assertEqual(self.salts(), [])


class SaltedMock(MockEngine):
    """MockEngine behind an engine that honours salt= (what INFO cache_salt=1 says)."""
    info = {"cache_salt": "1"}
    cache_salt_id = staticmethod(StrataEngine.cache_salt_id)
    check_cache_salt = StrataEngine.check_cache_salt


class KeptThinkingBySalt(unittest.TestCase):
    """The thinking the server keeps for an answer (_restore_reasoning) goes back into a prompt of its own salt only:
    another salt that sends the same answer text back would otherwise read it through its model."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = SaltedMock(self.tok, ["<think>\nalpha plan\n</think>\n\nthe answer", "something else"],
                                 max_context=8192)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def prompt(self, messages, salt=None):
        body = {"messages": messages, **({"cache_salt": salt} if salt else {})}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
        return self.tok.decode(self.engine.last_prompt)

    HISTORY = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "the answer"},
               {"role": "user", "content": "q2"}]

    def test_it_goes_back_to_its_own_salt_only(self):
        self.prompt(self.HISTORY[:1], A)
        self.assertNotIn("alpha plan", self.prompt(self.HISTORY, B))
        self.assertNotIn("alpha plan", self.prompt(self.HISTORY))
        self.assertIn("alpha plan", self.prompt(self.HISTORY, A))

    def test_without_a_salt_it_is_as_before_and_not_given_to_a_salted_request(self):
        self.prompt(self.HISTORY[:1])
        self.assertNotIn("alpha plan", self.prompt(self.HISTORY, A))
        self.assertIn("alpha plan", self.prompt(self.HISTORY))


class ApiMonitorBySalt(unittest.TestCase):
    def test_the_monitor_does_not_keep_the_salt(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "Hello.", max_context=4096), tok, ChatTemplate(Path(server.__file__).parent / "chat_template.jinja"))
        svc.api_monitor = True
        req = {"messages": [], "cache_salt": A}
        record = svc.begin_request("/v1/chat/completions", req)
        self.assertNotIn(A, record["input"])
        self.assertIn("cache_salt", record["input"])
        self.assertEqual(req["cache_salt"], A)        # the request itself is as it came


class ReplicaRouteBySalt(unittest.TestCase):
    """Data-parallel replicas: a request goes to the replica that read its prompt under the same salt."""

    def replicas(self, *isolating):
        engines = [test_replicas.FakeEngine() for _ in isolating]
        for child, yes in zip(engines, isolating):
            child.info = {"cache_salt": "1"} if yes else {}
        return ReplicaEngine(engines, load_tokens=3000)

    def test_one_running_replica_that_isolates_is_enough(self):
        e = self.replicas(False, True)
        self.assertEqual(e.check_cache_salt({"cache_salt": A}), StrataEngine.cache_salt_id({"cache_salt": A}))
        e.engines[0].up = False                       # (engines[0] is what an HTTP thread's `current` is)
        e.check_cache_salt({"cache_salt": A})
        with self.assertRaisesRegex(ValueError, "cache_salt"):
            self.replicas(False, False).check_cache_salt({"cache_salt": A})

    def test_a_salted_prompt_goes_only_where_salts_are_kept_apart(self):
        e, salt = self.replicas(False, True), StrataEngine.cache_salt_id({"cache_salt": A})
        self.assertEqual({e.route([1] * BLOCK, salt) for _ in range(6)}, {1})
        unsalted = self.replicas(False, True)
        self.assertEqual({unsalted.route([2] * BLOCK) for _ in range(6)}, {0, 1})
        e.engines[1].up = False
        with mock.patch.object(e, "heal") as heal:
            self.assertEqual(e.route([1] * BLOCK, salt), -1)
        heal.assert_called()

    def test_the_router_follows_only_the_same_salt(self):
        e = self.replicas(True, True)
        ids = list(range(BLOCK * 200))
        list(e.generate(ids, 1, {"cache_salt": A}, threading.Event()))
        theirs = StrataEngine.cache_salt_id({"cache_salt": A})
        self.assertEqual(sorted(e.router.matched(ids, theirs)), [0, len(ids)])
        self.assertEqual(e.router.matched(ids, StrataEngine.cache_salt_id({"cache_salt": B})), [0, 0])
        self.assertEqual(e.router.matched(ids), [0, 0])


class CompactionToolsBySalt(unittest.TestCase):
    """#924's kept tools (codex_compaction_cache) are rendered into a compaction of the same salt only."""

    def setUp(self):
        responses._reset_kept_prompt_tools()

    def test_only_its_own_salt_gets_them(self):
        tools_of({**codex_request("turn", tools=TOOLS), "cache_salt": A})
        self.assertIsNone(tools_of({**codex_request("compaction"), "cache_salt": B})[1])
        self.assertIsNone(tools_of(codex_request("compaction"))[1])
        self.assertIsNotNone(tools_of({**codex_request("compaction"), "cache_salt": A})[1])


if __name__ == "__main__":
    unittest.main()
