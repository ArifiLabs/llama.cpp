#pragma once

// ArifiLabs v1.3.1: Exact online Token Suffix Automaton (SAM) with Link-Cut Tree endpos maintenance.
// Clean-room C++ port inspired by zord-engine's Apache-2.0 sam.zig:
//   - Exact O(1)-lookup / O(log N)-amortized longest repeated suffix & latest prior occurrence
//     across arbitrary match lengths (no fixed 4-gram chain cap like MAX_CHAIN=24).
//   - Zero-mutation query_tail2(prev_tok, cur_tok) over SAM(hist[0..L-2]) guarantees every hit
//     ends at <= L-1 and therefore has >= 1 continuation token in hist[0..L-1].

#include <algorithm>
#include <cstdint>
#include <vector>

struct arifi_token_sam {
    static constexpr uint32_t ROOT = 1u; // 0 is null for both states and edges

    struct state_t {
        uint32_t len     = 0u;
        uint32_t link    = 0u;
        uint32_t edge    = 0u;
        uint32_t child[2] = { 0u, 0u };
        uint32_t parent  = 0u; // LCT aux-tree parent, or path parent if aux root
        uint32_t latest  = 0u; // 1-based end position in indexed tokens; 0 = none
        uint32_t pending = 0u; // lazy tag propagated down aux-tree children
    };

    struct edge_t {
        uint32_t token = 0u;
        uint32_t to    = 0u;
        uint32_t next  = 0u;
    };

    struct ht_slot {
        uint64_t key = 0u; // ((uint64_t) from << 32) | token; from >= 1 so key == 0 is empty
        uint32_t val = 0u; // edge index (1-based)
    };

    struct query_result {
        uint32_t match_len = 0u;
        uint32_t match_end = 0u; // 1-based end position in indexed tokens == 0-based continuation start
    };

    uint32_t             max_tokens = 262144u;
    std::vector<state_t> states;
    std::vector<edge_t>  edges;
    std::vector<ht_slot> ht;
    uint32_t             ht_mask = 0u;
    uint32_t             ht_size = 0u;
    uint32_t             n_tokens = 0u;
    uint32_t             last = ROOT;

    arifi_token_sam() = default;

    explicit arifi_token_sam(uint32_t cap) : max_tokens(cap) {}

    bool initialized() const {
        return states.size() >= 2u;
    }

    uint32_t size() const {
        return n_tokens;
    }

    void init_storage(uint32_t initial_tokens = 1024u) {
        if (states.size() < 2u) {
            states.reserve((size_t) initial_tokens * 2u + 16u);
            edges.reserve((size_t) initial_tokens * 3u + 16u);
            states.resize(2u);
            states[0] = state_t{};
            states[ROOT] = state_t{};
            edges.resize(1u);
            edges[0] = edge_t{};
            ht_rehash(4096u);
            n_tokens = 0u;
            last = ROOT;
        }
    }

    void reset() {
        if (!initialized()) {
            init_storage();
            return;
        }
        states.resize(2u);
        states[0] = state_t{};
        states[ROOT] = state_t{};
        edges.resize(1u);
        edges[0] = edge_t{};
        // Keep hash table allocation if reasonable; shrink cleanly if previously huge (> 256K slots)
        if (ht.size() > (1u << 18)) {
            std::vector<ht_slot>(4096u).swap(ht);
            ht_mask = 4095u;
            ht_size = 0u;
        } else {
            std::fill(ht.begin(), ht.end(), ht_slot{ 0u, 0u });
            ht_size = 0u;
        }
        n_tokens = 0u;
        last = ROOT;
    }

    void release() {
        std::vector<state_t>().swap(states);
        std::vector<edge_t>().swap(edges);
        std::vector<ht_slot>().swap(ht);
        ht_mask  = 0u;
        ht_size  = 0u;
        n_tokens = 0u;
        last     = ROOT;
    }

    static inline uint64_t make_key(uint32_t from, uint32_t token) {
        return ((uint64_t) from << 32) | (uint64_t) token;
    }

    static inline uint32_t hash_key(uint64_t k, uint32_t mask) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        return (uint32_t) k & mask;
    }

    void ht_rehash(uint32_t new_cap) {
        std::vector<ht_slot> next(new_cap);
        const uint32_t mask = new_cap - 1u;
        for (const auto & s : ht) {
            if (s.key != 0u) {
                uint32_t idx = hash_key(s.key, mask);
                while (next[idx].key != 0u) {
                    idx = (idx + 1u) & mask;
                }
                next[idx] = s;
            }
        }
        ht.swap(next);
        ht_mask = mask;
    }

    inline uint32_t ht_find(uint32_t from, uint32_t token) const {
        if (ht.empty()) {
            return 0u;
        }
        const uint64_t k = make_key(from, token);
        uint32_t idx = hash_key(k, ht_mask);
        while (true) {
            const auto & s = ht[idx];
            if (s.key == k) {
                return s.val;
            }
            if (s.key == 0u) {
                return 0u;
            }
            idx = (idx + 1u) & ht_mask;
        }
    }

    inline void ht_put(uint32_t from, uint32_t token, uint32_t edge_id) {
        if ((uint64_t) (ht_size + 1u) * 10u >= (uint64_t) ht.size() * 6u) {
            ht_rehash(ht.empty() ? 4096u : (uint32_t) (ht.size() << 1));
        }
        const uint64_t k = make_key(from, token);
        uint32_t idx = hash_key(k, ht_mask);
        while (ht[idx].key != 0u && ht[idx].key != k) {
            idx = (idx + 1u) & ht_mask;
        }
        if (ht[idx].key == 0u) {
            ht_size++;
        }
        ht[idx].key = k;
        ht[idx].val = edge_id;
    }

    inline void add_edge(uint32_t from, uint32_t token, uint32_t to) {
        const uint32_t id = (uint32_t) edges.size();
        edges.push_back(edge_t{ token, to, states[from].edge });
        ht_put(from, token, id);
        states[from].edge = id;
    }

    inline uint32_t add_state(uint32_t len, uint32_t link, uint32_t latest) {
        const uint32_t id = (uint32_t) states.size();
        state_t st;
        st.len    = len;
        st.link   = link;
        st.parent = link;
        st.latest = latest;
        states.push_back(st);
        return id;
    }

    static inline void lct_apply(state_t * st, uint32_t x, uint32_t pos) {
        if (x != 0u) {
            st[x].latest  = pos;
            st[x].pending = pos;
        }
    }

    static inline void lct_push(state_t * st, uint32_t x) {
        const uint32_t pend = st[x].pending;
        if (pend != 0u) {
            lct_apply(st, st[x].child[0], pend);
            lct_apply(st, st[x].child[1], pend);
            st[x].pending = 0u;
        }
    }

    static inline bool lct_is_aux_root(const state_t * st, uint32_t x) {
        const uint32_t p = st[x].parent;
        return p == 0u || (st[p].child[0] != x && st[p].child[1] != x);
    }

    static inline void lct_rotate(state_t * st, uint32_t x) {
        const uint32_t p     = st[x].parent;
        const uint32_t g     = st[p].parent;
        const uint32_t side  = (st[p].child[1] == x) ? 1u : 0u;
        const uint32_t inner = st[x].child[1u - side];
        if (!lct_is_aux_root(st, p)) {
            st[g].child[(st[g].child[1] == p) ? 1u : 0u] = x;
        }
        st[x].parent          = g;
        st[x].child[1u - side] = p;
        st[p].parent          = x;
        st[p].child[side]     = inner;
        if (inner != 0u) {
            st[inner].parent = p;
        }
    }

    static inline void lct_splay(state_t * st, uint32_t x) {
        while (!lct_is_aux_root(st, x)) {
            const uint32_t p = st[x].parent;
            if (!lct_is_aux_root(st, p)) {
                const uint32_t g = st[p].parent;
                lct_push(st, g);
                lct_push(st, p);
                lct_push(st, x);
                const bool zigzig = (st[g].child[0] == p) == (st[p].child[0] == x);
                lct_rotate(st, zigzig ? p : x);
            } else {
                lct_push(st, p);
                lct_push(st, x);
            }
            lct_rotate(st, x);
        }
        lct_push(st, x);
    }

    static inline void lct_expose(state_t * st, uint32_t x) {
        uint32_t below = 0u;
        uint32_t y     = x;
        while (y != 0u) {
            lct_splay(st, y);
            st[y].child[1] = below;
            below = y;
            y = st[y].parent;
        }
        lct_splay(st, x);
    }

    bool extend_one(uint32_t token) {
        if (!initialized()) {
            init_storage();
        }
        if (n_tokens >= max_tokens) {
            return false;
        }
        const uint32_t end = ++n_tokens;
        const uint32_t cur = add_state(end, ROOT, end);
        uint32_t p = last;
        uint32_t suffix = ROOT;
        while (p != 0u) {
            const uint32_t eid = ht_find(p, token);
            if (eid != 0u) {
                const uint32_t q   = edges[eid].to;
                const uint32_t len = states[p].len + 1u;
                if (len == states[q].len) {
                    suffix = q;
                } else {
                    lct_expose(states.data(), q);
                    const uint32_t clone = add_state(len, states[q].link, states[q].latest);
                    uint32_t copy_edge = states[q].edge;
                    while (copy_edge != 0u) {
                        const edge_t e = edges[copy_edge];
                        add_edge(clone, e.token, e.to);
                        copy_edge = e.next;
                    }
                    while (p != 0u) {
                        const uint32_t redir = ht_find(p, token);
                        if (redir == 0u || edges[redir].to != q) {
                            break;
                        }
                        edges[redir].to = clone;
                        p = states[p].link;
                    }
                    state_t * st = states.data();
                    st[st[q].child[0]].parent = 0u; // cut q's old suffix link in LCT
                    st[q].child[0] = 0u;
                    st[q].link     = clone;
                    st[q].parent   = clone;
                    suffix = clone;
                }
                break;
            }
            add_edge(p, token, cur);
            p = states[p].link;
        }
        state_t * st = states.data();
        if (suffix != ROOT) {
            lct_expose(st, suffix);
            lct_apply(st, suffix, end);
        }
        st[cur].link   = suffix;
        st[cur].parent = suffix;
        last = cur;
        return true;
    }

    // Zero-mutation query: finds the longest suffix of (indexed_tokens + tok_a + tok_b)
    // that occurs inside indexed_tokens, and its latest 1-based end position (<= n_tokens).
    // Note: lct_expose reorganizes auxiliary splay trees logically identically without altering SAM states.
    query_result query_tail2(uint32_t tok_a, uint32_t tok_b) {
        if (!initialized() || n_tokens == 0u) {
            return { 0u, 0u };
        }
        uint32_t p   = last;
        uint32_t len = states[p].len;

        auto step = [&](uint32_t tok) {
            while (p != 0u) {
                const uint32_t eid = ht_find(p, tok);
                if (eid != 0u) {
                    p = edges[eid].to;
                    len = len + 1u;
                    return;
                }
                p = states[p].link;
                len = (p != 0u) ? states[p].len : 0u;
            }
            p   = ROOT;
            len = 0u;
        };

        step(tok_a);
        step(tok_b);

        if (p == ROOT || len == 0u) {
            return { 0u, 0u };
        }
        lct_expose(states.data(), p);
        return { len, states[p].latest };
    }
};
