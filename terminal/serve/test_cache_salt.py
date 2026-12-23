"""`"cache_salt"`: only cached state read under the same salt is reused for a request (vLLM's field of that name).

The rule itself is the engine's (engine/src/core/conversation_cache_salt_test.cpp).  Here: the server hands every
request's salt to the engine on each path (solo, batch slot, a read that gave way), keeps its own picture of the slots
apart by salt, and refuses a salt that the running engine would ignore."""
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

from serve import server
from serve import test_parallel
from serve.server import StrataEngine

A, B = "a" * 64, "b" * 64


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

    def test_two_at_once_keep_their_own_salts_in_the_slots(self):
        self.start(2, slot_cache=True)
        def go(text, salt):
            self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": 64,
                                               "reasoning_effort": "none", "cache_salt": salt})
        first = threading.Thread(target=go, args=("LONGREPLY " + self.TEXT, A))
        first.start()
        time.sleep(0.15)
        go("LONGREPLY " + self.TEXT, B)
        first.join(30)
        time.sleep(0.2)
        want = {f"{StrataEngine.cache_salt_id({'cache_salt': s}):016x}" for s in (A, B)}
        self.assertEqual({s for _, s in self.salts()}, want)
        self.assertIn("BGEN", {kind for kind, _ in self.salts()})
        held = {self.engine.slot_salt[b] for b in range(2) if self.engine.slot_held[b]}
        self.assertTrue(held and held <= {int(s, 16) for s in want}, held)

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
        for b, held in enumerate(self.engine.slot_held):
            if len(held) > 2000:
                self.assertEqual(self.engine.slot_salt[b], int(a, 16))

    def test_an_engine_that_would_ignore_it_refuses_the_request(self):
        self.start(2, says=False)
        for path in self.CALLS:
            with self.subTest(path), self.assertRaises(urllib.error.HTTPError) as e:
                self.cached(path, self.TEXT, A)
            self.assertEqual(e.exception.code, 400)
            self.assertIn("cache_salt", e.exception.read().decode())
            self.cached(path, self.TEXT)                                          # without one: served as before
        self.assertEqual({s for _, s in self.salts()}, {"-"})

    def test_a_malformed_salt_is_a_400(self):
        self.start(2)
        body = self.CALLS["/v1/chat/completions"][0]("hi")
        for bad in ("", 7, True, ["a"]):
            with self.subTest(bad=bad), self.assertRaises(urllib.error.HTTPError) as e:
                self.post("/v1/chat/completions", {**body, "cache_salt": bad})
            self.assertEqual(e.exception.code, 400)
        self.assertEqual(self.salts(), [])


if __name__ == "__main__":
    unittest.main()
