#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::core {

/// What a cached conversation state must share with a request besides its tokens and pictures: the control-vector mode it was read
/// with, and the request's cache salt.  The salt is opaque (GEN / BGEN salt=<hex>, 63 bits; 0: none).  It never reaches the model:
/// it only decides which cached states a request may continue from.  States of two different salts never serve each other, and a
/// request without a salt shares only with other requests without one.
struct ReuseKey {
    bool cvec = true;
    uint64_t salt = 0;

    ReuseKey() = default;
    ReuseKey(bool cvec_, uint64_t salt_ = 0) : cvec(cvec_), salt(salt_ & kSaltMask) {}   // (implicit: a bare control-vector flag is "no salt")

    static constexpr uint64_t kSaltMask = (uint64_t(1) << 63) - 1;

    friend bool operator==(const ReuseKey& a, const ReuseKey& b) { return a.cvec == b.cvec && a.salt == b.salt; }
    friend bool operator!=(const ReuseKey& a, const ReuseKey& b) { return !(a == b); }

    /// One word for the session file, where the flag had one: without a salt it is the 0 / 1 written before, and an engine that
    /// does not know salts refuses a salted file ("invalid cvec flag") instead of taking it as unsalted.
    uint64_t packed() const { return (salt << 1) | uint64_t(cvec); }
    static ReuseKey unpack(uint64_t v) { return ReuseKey((v & 1) != 0, v >> 1); }
};

/// The value of a salt= key: 1 to 16 hex digits, not zero and below 2^63.  False (and `salt` untouched) for anything else.
inline bool parse_cache_salt(const char* text, uint64_t& salt) {
    const size_t n = std::strlen(text);
    if (n < 1 || n > 16 || std::strspn(text, "0123456789abcdefABCDEF") != n) return false;
    const uint64_t v = std::strtoull(text, nullptr, 16);
    if (v == 0 || v > ReuseKey::kSaltMask) return false;
    salt = v;
    return true;
}

}  // namespace strata::core
