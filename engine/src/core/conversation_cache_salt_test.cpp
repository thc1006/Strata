// The cache salt (reuse_key.hpp): which cached states a request may continue from, over every tier that is not on a GPU.
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_spill.hpp"

#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
int checks = 0, failed = 0;
void check(bool value, const char* description) {
    ++checks;
    if (!value) { ++failed; std::fprintf(stderr, "FAIL: %s\n", description); }
}
using Ids = std::vector<int32_t>;
const ReuseKey A(true, 0xa11ce), B(true, 0xb0b), NONE(true);

SavedConversation image(const Ids& live, ReuseKey key, const std::vector<Ids>& checkpoints = {}) {
    SavedConversation s;
    s.live.ids = live;
    s.live.gdn.resize(64, 7);
    s.cvec = key;
    for (const Ids& c : checkpoints) {
        ConversationCheckpoint k;
        k.ids = c;
        k.gdn.resize(64, 9);
        s.checkpoints.push_back(k);
    }
    return s;
}
}  // namespace

int main() {
    const Ids chat{1, 2, 3, 4, 5, 6}, next{1, 2, 3, 4, 5, 6, 7, 8}, branch{1, 2, 3, 9, 9};
    {   // the key's text and its word in the session file
        uint64_t s = 5;
        check(parse_cache_salt("1", s) && s == 1, "one digit");
        check(parse_cache_salt("7fffffffffffffff", s) && s == ReuseKey::kSaltMask, "the largest salt");
        for (const char* bad : {"", "0", "0000", "8000000000000000", "ffffffffffffffff", "12345678901234567", "0x1", "-1", " 1", "1 ", "xyz", "12g"}) {
            s = 77;
            check(!parse_cache_salt(bad, s) && s == 77, bad);
        }
        check(ReuseKey(true).packed() == 1 && ReuseKey(false).packed() == 0, "without a salt: the flag as it was written before");
        for (const ReuseKey k : {A, B, NONE, ReuseKey(false, 0xa11ce), ReuseKey(false), ReuseKey(true, ReuseKey::kSaltMask)})
            check(ReuseKey::unpack(k.packed()) == k, "packed and back");
        check(A != B && A != NONE && A != ReuseKey(false, 0xa11ce) && A == ReuseKey(true, 0xa11ce), "both parts count");
    }
    for (const ReuseKey owner : {A, B, NONE})
        for (const ReuseKey asker : {A, B, NONE}) {   // the parked conversations: live state and checkpoints
            ConversationCache cache(1 << 20, 8);
            check(cache.put(image(chat, owner, {{1, 2, 3}})), "park");
            const bool same = owner == asker;
            const auto live = cache.best(next, {}, asker), ck = cache.best(branch, {}, asker);
            check(live.tokens == (same ? 6 : 0) && live.live == same, "the next turn: from the live state under the same salt only");
            check(ck.tokens == (same ? 3 : 0) && !ck.live, "a branch: from the checkpoint under the same salt only");
            check(cache.holds(chat, {}, asker) == same, "holds: under the same salt only");
            const std::vector<ConversationCheckpoint> none;
            const auto parked = image(chat, owner, {{1, 2, 3}});
            check((cache.parked_prefix_tokens(next, {}, none, asker) > 0) == same, "parked_prefix_tokens: under the same salt only");
            const auto direct = conversation_image_prefix(parked, next, {}, asker);
            check(direct.first == (same ? 6 : 0), "an image in the SSD writer's hands: under the same salt only");
        }
    for (const bool exchanged : {false, true}) {   // the same text sent by someone else never drops, replaces or hides a parked conversation
        ConversationCache cache(1 << 20, 8);
        check(cache.put(image(chat, A)), "A parks");
        auto put = [&](const Ids& ids, ReuseKey k) { return exchanged ? cache.put_exchanged(image(ids, k)) : cache.put(image(ids, k)); };
        check(put(chat, B) && cache.size() == 2, "B parks the same tokens: A's stays");
        check(put(next, B) && cache.size() == 2, "B's grown one replaces B's only");
        check(cache.best(next, {}, A).tokens == 6 && cache.best(Ids{1, 2, 3, 4, 5, 6, 7, 8, 9}, {}, B).tokens == 8, "each finds its own");
        check(put(next, NONE) && cache.size() == 3, "nor does one without a salt");
        check(put(next, A) && cache.size() == 3, "A's own grown one replaces A's");
        check(cache.best(Ids{1, 2, 3, 4, 5, 6, 7, 8, 9}, {}, A).tokens == 8, "... and serves A");
    }
    {   // supersedes_richer (a slot is not parked when that would drop a parked copy with more checkpoints): the same salt only
        ConversationCache cache(1 << 20, 8);
        check(cache.put(image(chat, A, {{1, 2}, {1, 2, 3, 4}})), "A parks with two checkpoints");
        std::vector<ConversationCheckpoint> one(1);
        one[0].ids = {1, 2, 3, 4};
        check(cache.supersedes_richer(next, {}, one, A), "A's slot: the parked copy is richer");
        check(!cache.supersedes_richer(next, {}, one, B) && !cache.supersedes_richer(next, {}, one, NONE), "someone else's is not concerned");
    }
    std::error_code ec;
    const fs::path root = fs::temp_directory_path() / ("strata-salt-test-" + std::to_string(std::random_device{}()));
    {   // the session file keeps the salt, so what is read back still belongs to it
        fs::create_directories(root);
        const SessionFileIdentity id{1, 2};
        for (const ReuseKey k : {A, NONE}) {
            std::string e;
            size_t n = 0;
            SavedConversation back;
            const std::string f = (root / "one.session").string();
            check(session_file_write(f, image(chat, k), id, n, e), "write");
            check(session_file_read(f, id, back, n, e) && back.cvec == k && back.live.ids == chat, "read back under its salt");
        }
    }
    {   // the SSD tier: found and superseded under the same salt; a salted entry does not outlive the process
        const SessionFileIdentity id{0xa1, 5};
        const uint64_t cap = uint64_t(64) << 20;
        std::string e;
        size_t adopted = 0;
        {
            ConversationSpill s;
            check(s.open(root / "spill", cap, e, nullptr, &id, &adopted) && s.persistent(), "open");
            check(s.put(image(chat, A), id, e) && s.put(image(chat, B), id, e) && s.put(image(chat, NONE), id, e) && s.size() == 3, "three owners, one text: three entries");
            for (const ReuseKey k : {A, B, NONE}) {
                const auto m = s.best(next, {}, k);
                check(m.tokens == 6 && s.find(m.serial)->cvec == k, "each finds its own");
            }
            check(s.best(next, {}, ReuseKey(true, 0xe5e)).tokens == 0, "a fourth finds nothing");
            check(s.drop_superseded(next, {}, B).size() == 1 && s.size() == 2 && s.best(next, {}, A).tokens == 6, "B's grown one drops B's only");
        }
        size_t files = 0;   // A's went with the process: no later one could adopt it
        for (const auto& f : fs::recursive_directory_iterator(root / "spill")) files += f.path().extension() == ".session";
        check(files == 1, "only the file without a salt stays");
        {
            ConversationSpill s;
            check(s.open(root / "spill", cap, e, nullptr, &id, &adopted) && adopted == 1, "a restart keeps the one without a salt");
            check(s.best(next, {}, NONE).tokens == 6 && s.best(next, {}, A).tokens == 0 && s.best(next, {}, B).tokens == 0, "... and nobody's else");
        }
    }
    fs::remove_all(root, ec);
    std::printf("conversation_cache_salt_test: %d checks, %d failed\n", checks, failed);
    return failed != 0;
}
