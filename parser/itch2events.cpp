// itch2events: stream a NASDAQ TotalView-ITCH 5.0 file (.gz) and either
//   --scan   : write per-stock activity (executed shares, VWAP) for universe selection, or
//   --events : rebuild the full order book for chosen stocks and write one fixed-size
//              record every time the top-5 book summary changes or an execution happens.
//
// Usage:
//   itch2events --scan   <file.gz> <out.csv>
//   itch2events --events <file.gz> <symbols.txt> <out_dir>
//
// Record layout (little-endian, 44 bytes, see research/io.py EVENT_DTYPE):
//   int64 ts_ns        nanoseconds since midnight (ITCH timestamp)
//   int32 bid_px       best bid, price * 10000 (0 if empty)
//   int32 bid_sz       shares at best bid
//   int32 ask_px       best ask, price * 10000 (0 if empty)
//   int32 ask_sz       shares at best ask
//   int32 bid_d25      shares on bid levels 2..5
//   int32 ask_d25      shares on ask levels 2..5
//   int32 trade_sz     signed executed shares (+ buyer-initiated, - seller-initiated, 0 none)
//   int32 trade_px     execution price * 10000 (0 if none)
//   int32 state        1 = trading, 0 = halted/paused/quotation-only
#include <zlib.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

#pragma pack(push, 1)
struct EventRec {
  int64_t ts_ns;
  int32_t bid_px, bid_sz, ask_px, ask_sz, bid_d25, ask_d25, trade_sz, trade_px, state;
};
#pragma pack(pop)
static_assert(sizeof(EventRec) == 44, "record must be 44 bytes");

inline uint16_t be16(const uint8_t* p) { return uint16_t(p[0]) << 8 | p[1]; }
inline uint32_t be32(const uint8_t* p) {
  return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3];
}
inline uint64_t be48(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 6; ++i) v = v << 8 | p[i];
  return v;
}
inline uint64_t be64(const uint8_t* p) { return uint64_t(be32(p)) << 32 | be32(p + 4); }

std::string trim_symbol(const uint8_t* p) {
  std::string s(reinterpret_cast<const char*>(p), 8);
  while (!s.empty() && s.back() == ' ') s.pop_back();
  return s;
}

// Buffered reader over a gzip stream. ITCH files are a sequence of
// [2-byte big-endian length][message] frames.
class GzFrames {
 public:
  explicit GzFrames(const char* path) {
    f_ = gzopen(path, "rb");
    if (!f_) {
      std::fprintf(stderr, "cannot open %s\n", path);
      std::exit(1);
    }
    gzbuffer(f_, 1 << 20);
    buf_.resize(1 << 22);
  }
  ~GzFrames() { gzclose(f_); }

  // True if the stream ended cleanly (no truncation or CRC error).
  bool clean_eof() {
    int err = Z_OK;
    const char* msg = gzerror(f_, &err);
    if (err != Z_OK && err != Z_STREAM_END) {
      std::fprintf(stderr, "gzip error: %s\n", msg);
      return false;
    }
    return pos_ == end_ && gzeof(f_);
  }

  // Returns pointer to the next message body and its length, or nullptr at EOF.
  const uint8_t* next(uint16_t& len) {
    if (!ensure(2)) return nullptr;
    len = be16(&buf_[pos_]);
    if (!ensure(2 + len)) return nullptr;
    const uint8_t* m = &buf_[pos_ + 2];
    pos_ += 2 + len;
    return m;
  }

 private:
  bool ensure(size_t n) {
    if (end_ - pos_ >= n) return true;
    std::memmove(buf_.data(), buf_.data() + pos_, end_ - pos_);
    end_ -= pos_;
    pos_ = 0;
    while (end_ < n) {
      int r = gzread(f_, buf_.data() + end_, unsigned(buf_.size() - end_));
      if (r <= 0) return false;
      end_ += size_t(r);
    }
    return true;
  }
  gzFile f_;
  std::vector<uint8_t> buf_;
  size_t pos_ = 0, end_ = 0;
};

struct Order {
  uint16_t locate;
  char side;  // 'B' or 'S'
  int32_t price;
  int32_t shares;
};

struct Book {
  std::map<int32_t, int64_t, std::greater<int32_t>> bids;
  std::map<int32_t, int64_t> asks;
  int32_t state = 1;
  EventRec last{};
  bool has_last = false;
  FILE* out = nullptr;
  uint64_t written = 0;

  void add(char side, int32_t px, int64_t qty) {
    if (side == 'B') {
      bids[px] += qty;
    } else {
      asks[px] += qty;
    }
  }
  void reduce(char side, int32_t px, int64_t qty) {
    if (side == 'B') {
      auto it = bids.find(px);
      if (it != bids.end() && (it->second -= qty) <= 0) bids.erase(it);
    } else {
      auto it = asks.find(px);
      if (it != asks.end() && (it->second -= qty) <= 0) asks.erase(it);
    }
  }

  template <class M>
  static void top(const M& side, int32_t& px, int32_t& sz, int32_t& d25) {
    px = sz = d25 = 0;
    int lvl = 0;
    for (auto it = side.begin(); it != side.end() && lvl < 5; ++it, ++lvl) {
      if (lvl == 0) {
        px = it->first;
        sz = int32_t(it->second);
      } else {
        d25 += int32_t(it->second);
      }
    }
  }

  // Emit a record if the book summary changed or a trade happened.
  void emit(int64_t ts, int32_t trade_sz, int32_t trade_px) {
    EventRec r{};
    r.ts_ns = ts;
    top(bids, r.bid_px, r.bid_sz, r.bid_d25);
    top(asks, r.ask_px, r.ask_sz, r.ask_d25);
    r.trade_sz = trade_sz;
    r.trade_px = trade_px;
    r.state = state;
    if (trade_sz == 0 && has_last && std::memcmp(&r.bid_px, &last.bid_px, 6 * 4) == 0 &&
        r.state == last.state)
      return;
    last = r;
    has_last = true;
    std::fwrite(&r, sizeof r, 1, out);
    ++written;
  }
};

struct ScanStat {
  std::string sym;
  uint64_t exec_shares = 0;
  double exec_notional = 0;
  uint64_t adds = 0;
  char market = ' ', issue = ' ', etp = ' ';
};

int run(bool scan, const char* gz, const char* symbols_path, const std::string& out) {
  std::vector<ScanStat> stats(65536);
  std::vector<Book*> books(65536, nullptr);  // by stock locate; only tracked stocks
  std::unordered_map<std::string, bool> wanted;
  if (!scan) {
    std::ifstream in(symbols_path);
    std::string s;
    while (in >> s) wanted[s] = true;
  }
  std::unordered_map<uint64_t, Order> orders;
  orders.reserve(16'000'000);

  GzFrames fr(gz);
  uint16_t len;
  uint64_t n = 0, by_type[256] = {};
  const uint8_t* m;
  while ((m = fr.next(len))) {
    ++n;
    const char t = char(m[0]);
    ++by_type[uint8_t(t)];
    const uint16_t loc = be16(m + 1);
    const int64_t ts = int64_t(be48(m + 5));
    switch (t) {
      case 'R': {  // stock directory
        std::string sym = trim_symbol(m + 11);
        stats[loc].sym = sym;
        stats[loc].market = char(m[19]);  // Q = Global Select, G = Global Market, S = Capital
        stats[loc].issue = char(m[26]);   // C = common stock
        stats[loc].etp = char(m[33]);     // Y = exchange-traded product
        if (!scan && wanted.count(sym)) {
          auto* b = new Book();
          std::string path = out + "/" + sym + ".bin";
          b->out = std::fopen(path.c_str(), "wb");
          if (!b->out) {
            std::fprintf(stderr, "cannot write %s\n", path.c_str());
            return 1;
          }
          books[loc] = b;
        }
        break;
      }
      case 'H': {  // trading action
        if (Book* b = books[loc]) {
          b->state = (m[19] == 'T') ? 1 : 0;
          b->emit(ts, 0, 0);
        }
        break;
      }
      case 'A':
      case 'F': {  // add order
        uint64_t ref = be64(m + 11);
        char side = char(m[19]);
        int32_t sh = int32_t(be32(m + 20));
        int32_t px = int32_t(be32(m + 32));
        orders[ref] = Order{loc, side, px, sh};
        ++stats[loc].adds;
        if (Book* b = books[loc]) {
          b->add(side, px, sh);
          b->emit(ts, 0, 0);
        }
        break;
      }
      case 'E':
      case 'C': {  // order executed (C: at a different price)
        uint64_t ref = be64(m + 11);
        int32_t sh = int32_t(be32(m + 19));
        auto it = orders.find(ref);
        if (it == orders.end()) break;
        Order& o = it->second;
        int32_t exec_px = (t == 'C') ? int32_t(be32(m + 32)) : o.price;
        stats[loc].exec_shares += uint64_t(sh);
        stats[loc].exec_notional += double(sh) * exec_px / 10000.0;
        if (Book* b = books[loc]) {
          b->reduce(o.side, o.price, sh);
          // resting buy order hit => seller-initiated trade
          b->emit(ts, o.side == 'B' ? -sh : sh, exec_px);
        }
        o.shares -= sh;
        if (o.shares <= 0) orders.erase(it);
        break;
      }
      case 'X': {  // partial cancel
        uint64_t ref = be64(m + 11);
        int32_t sh = int32_t(be32(m + 19));
        auto it = orders.find(ref);
        if (it == orders.end()) break;
        Order& o = it->second;
        if (Book* b = books[loc]) {
          b->reduce(o.side, o.price, sh);
          b->emit(ts, 0, 0);
        }
        o.shares -= sh;
        if (o.shares <= 0) orders.erase(it);
        break;
      }
      case 'D': {  // delete
        uint64_t ref = be64(m + 11);
        auto it = orders.find(ref);
        if (it == orders.end()) break;
        Order& o = it->second;
        if (Book* b = books[loc]) {
          b->reduce(o.side, o.price, o.shares);
          b->emit(ts, 0, 0);
        }
        orders.erase(it);
        break;
      }
      case 'U': {  // replace: delete old, add new (same side)
        uint64_t old_ref = be64(m + 11), new_ref = be64(m + 19);
        int32_t sh = int32_t(be32(m + 27));
        int32_t px = int32_t(be32(m + 31));
        auto it = orders.find(old_ref);
        if (it == orders.end()) break;
        Order o = it->second;
        orders.erase(it);
        orders[new_ref] = Order{o.locate, o.side, px, sh};
        if (Book* b = books[loc]) {
          b->reduce(o.side, o.price, o.shares);
          b->add(o.side, px, sh);
          b->emit(ts, 0, 0);
        }
        break;
      }
      case 'P': {  // hidden (non-displayed) execution: counts toward volume only.
        // The side field is always 'B' since 2014, so it cannot sign the trade.
        int32_t sh = int32_t(be32(m + 20));
        int32_t px = int32_t(be32(m + 32));
        stats[loc].exec_shares += uint64_t(sh);
        stats[loc].exec_notional += double(sh) * px / 10000.0;
        break;
      }
      default:
        break;
    }
  }

  std::fprintf(stderr, "messages: %llu  live orders at end: %zu\n", (unsigned long long)n,
               orders.size());
  if (!fr.clean_eof()) {
    std::fprintf(stderr, "ERROR: input truncated or corrupt\n");
    return 3;
  }
  for (char c : std::string("SRHAFECXDUP")) {
    std::fprintf(stderr, "  %c: %llu\n", c, (unsigned long long)by_type[uint8_t(c)]);
  }

  if (scan) {
    FILE* f = std::fopen(out.c_str(), "w");
    std::fprintf(f, "symbol,market,issue,etp,exec_shares,vwap,adds\n");
    for (auto& s : stats) {
      if (s.sym.empty() || s.exec_shares == 0) continue;
      std::fprintf(f, "%s,%c,%c,%c,%llu,%.4f,%llu\n", s.sym.c_str(), s.market, s.issue, s.etp,
                   (unsigned long long)s.exec_shares,
                   s.exec_notional / double(s.exec_shares), (unsigned long long)s.adds);
    }
    std::fclose(f);
  } else {
    for (Book* b : books) {
      if (!b) continue;
      std::fclose(b->out);
      delete b;
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 4 && std::string(argv[1]) == "--scan") return run(true, argv[2], nullptr, argv[3]);
  if (argc == 5 && std::string(argv[1]) == "--events") return run(false, argv[2], argv[3], argv[4]);
  std::fprintf(stderr,
               "usage:\n  itch2events --scan <file.gz> <out.csv>\n"
               "  itch2events --events <file.gz> <symbols.txt> <out_dir>\n");
  return 2;
}
