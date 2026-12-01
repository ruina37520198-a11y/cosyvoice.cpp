#pragma once

#ifdef _WIN32
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <winsock2.h>
  #include <ws2tcpip.h>
  #include <process.h>
#endif

#include "rdna_cv3_engine.cuh"

#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ============================================================================
// Self-Contained Official-Parity OpenAI + AiTable HTTP/1.1 Speech Server
// Endpoints:
//   OPTIONS /*
//   GET  /
//   GET  /healthz
//   GET  /v1/models
//   GET  /aitable/progress/<32hex>
//   POST /v1/audio/speech  (streaming chunked WAV/PCM & non-streaming WAV/PCM)
// ============================================================================
namespace cv3_http {

// ---- Minimal strict RFC 8259 JSON parser & serializer (zero external deps) ----
struct JVal {
    enum Type { JNull, JBool, JInt, JDouble, JStr, JArr, JObj } type = JNull;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

    bool is_null() const { return type == JNull; }
    bool is_bool() const { return type == JBool; }
    bool is_int()  const { return type == JInt; }
    bool is_num()  const { return type == JInt || type == JDouble; }
    bool is_str()  const { return type == JStr; }
    bool is_obj()  const { return type == JObj; }
    double as_double() const { return type == JInt ? (double)i : d; }
    bool contains(const std::string& k) const { return type == JObj && obj.count(k) != 0; }
    const JVal& at(const std::string& k) const { return obj.at(k); }
};

inline std::string json_escape(const std::string& in) {
    std::string o;
    o.reserve(in.size() + 8);
    o.push_back('"');
    for (unsigned char c : in) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    o += buf;
                } else {
                    o.push_back(static_cast<char>(c));
                }
        }
    }
    o.push_back('"');
    return o;
}

class JsonParser {
    const char* p;
    const char* end;
    JsonParser(const char* a, const char* b) : p(a), end(b) {}
    void ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) out.push_back((char)cp);
        else if (cp <= 0x7FF) { out.push_back((char)(0xC0 | (cp >> 6))); out.push_back((char)(0x80 | (cp & 0x3F))); }
        else if (cp <= 0xFFFF) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }
    bool parse_hex4(uint32_t& out) {
        if (p + 4 > end) return false;
        out = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p++;
            out <<= 4;
            if (c >= '0' && c <= '9') out |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') out |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') out |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        return true;
    }
    bool parse_str(std::string& out) {
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end) {
            unsigned char uc = static_cast<unsigned char>(*p++);
            char c = static_cast<char>(uc);
            if (c == '"') return true;
            if (uc < 0x20u) return false; // RFC 8259: unescaped control chars U+0000..U+001F forbidden
            if (c == '\\') {
                if (p >= end) return false;
                char e = *p++;
                switch (e) {
                    case '"': case '\\': case '/': out.push_back(e); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t u1 = 0;
                        if (!parse_hex4(u1)) return false;
                        if (u1 >= 0xDC00u && u1 <= 0xDFFFu) return false; // lone low surrogate
                        if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                            if (end - p < 6 || p[0] != '\\' || p[1] != 'u') return false; // unpaired high surrogate
                            p += 2;
                            uint32_t u2 = 0;
                            if (!parse_hex4(u2) || u2 < 0xDC00u || u2 > 0xDFFFu) return false;
                            u1 = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                        }
                        append_utf8(out, u1);
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parse_val(JVal& v, int depth = 0) {
        if (depth > 32) return false;
        ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '"') { v.type = JVal::JStr; return parse_str(v.s); }
        if (c == '{') {
            v.type = JVal::JObj;
            ++p; ws();
            if (p < end && *p == '}') { ++p; return true; }
            while (p < end) {
                ws();
                std::string k;
                if (!parse_str(k)) return false;
                ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JVal val;
                if (!parse_val(val, depth + 1)) return false;
                v.obj[std::move(k)] = std::move(val);
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            v.type = JVal::JArr;
            ++p; ws();
            if (p < end && *p == ']') { ++p; return true; }
            while (p < end) {
                JVal el;
                if (!parse_val(el, depth + 1)) return false;
                v.arr.push_back(std::move(el));
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0)  { v.type = JVal::JBool; v.b = true;  p += 4; return true; }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) { v.type = JVal::JBool; v.b = false; p += 5; return true; }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0)  { v.type = JVal::JNull; p += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* s0 = p;
            if (*p == '-') ++p;
            const char* d0 = p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
            if (p == d0) return false;
            bool is_float = false;
            if (p < end && *p == '.') {
                is_float = true; ++p;
                const char* f0 = p;
                while (p < end && *p >= '0' && *p <= '9') ++p;
                if (p == f0) return false;
            }
            if (p < end && (*p == 'e' || *p == 'E')) {
                is_float = true; ++p;
                if (p < end && (*p == '+' || *p == '-')) ++p;
                const char* e0 = p;
                while (p < end && *p >= '0' && *p <= '9') ++p;
                if (p == e0) return false;
            }
            std::string num(s0, p);
            char* ep = nullptr;
            if (!is_float) {
                errno = 0;
                long long iv = std::strtoll(num.c_str(), &ep, 10);
                if (errno == ERANGE || ep != num.c_str() + num.size()) return false;
                v.type = JVal::JInt; v.i = iv; v.d = (double)iv;
            } else {
                errno = 0;
                double dv = std::strtod(num.c_str(), &ep);
                if (errno == ERANGE || ep != num.c_str() + num.size() || !std::isfinite(dv)) return false;
                v.type = JVal::JDouble; v.d = dv;
            }
            return true;
        }
        return false;
    }
public:
    static bool parse(const std::string& text, JVal& out) {
        JsonParser jp{text.data(), text.data() + text.size()};
        if (!jp.parse_val(out)) return false;
        jp.ws();
        return jp.p == jp.end;
    }
};

// ---- Progress Tracker (aitable.cosy_progress@1 — strict parity with Modules/CosyVoice_Diagnostics/progress.py) ----
struct ProgressRecord {
    std::string token;
    uint32_t pid = 0;
    uint32_t seed = 0;
    uint32_t thread_id = 0;
    std::atomic<bool> active{true};
    std::mutex mu;
    std::string stage = "request_ready";
    std::string phase = "llm";
    uint64_t samples = 0;
    uint64_t accepted = 0;
    uint64_t rejected_streak = 0;
    uint64_t kv_len = 0;
    uint64_t last_ms = 0;
    uint64_t seq = 0;
    bool cancelled = false;

    static uint64_t now_ms() {
        return (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void update(const char* stg, const char* ph, uint64_t samp, uint64_t acc, uint64_t kv, bool canc = false) {
        std::lock_guard<std::mutex> lk(mu);
        stage = stg; phase = ph; samples = samp; accepted = acc; kv_len = kv; cancelled = canc;
        last_ms = now_ms(); seq += 2;
    }
    std::string to_json() {
        std::lock_guard<std::mutex> lk(mu);
        uint64_t age = last_ms ? (now_ms() - last_ms) : 0;
        std::ostringstream os;
        os << "{\"schema\":\"aitable.cosy_progress@1\""
           << ",\"request_token\":" << json_escape(token)
           << ",\"pid\":" << pid << ",\"seed\":" << seed
           << ",\"active\":" << (active.load() ? "true" : "false")
           << ",\"stage\":" << json_escape(stage)
           << ",\"phase\":" << json_escape(phase)
           << ",\"worker\":0,\"native_seed\":" << seed
           << ",\"thread_id\":" << thread_id
           << ",\"samples\":" << samples
           << ",\"accepted\":" << accepted
           << ",\"rejected_streak\":" << rejected_streak
           << ",\"kv_length\":" << kv_len
           << ",\"last_progress_ms\":" << last_ms << ",\"age_ms\":" << age
           << ",\"cancelled\":" << (cancelled ? "true" : "false")
           << ",\"sequence\":" << seq << "}";
        return os.str();
    }
};

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t    port = 8080;
    std::string api_key;
    std::string served_model_name = "cosyvoice3-2512";
    bool        default_stream = false;
    uint32_t    default_chunk_tokens = 125;
    bool        has_default_seed = false;
    uint32_t    default_seed = 0;
    bool        fade_in = true;
    bool        split_text = true;
    bool        fast_split = true;
    bool        quiet = false;
    bool        verbose = false;
    std::string asmr_lora_cli_path;
};

struct ServerContext {
    RdnaCosyVoiceEngine* engine = nullptr;
    ServerConfig cfg;
    std::unordered_map<std::string, PromptSpeechData> voices;
    std::vector<std::string> voice_names;

    std::mutex synth_mu;
    std::atomic<int> active_slots{0};
    std::mutex rng_mu;
    std::mt19937 seed_rng{static_cast<uint32_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count())};

    std::mutex prog_mu;
    std::deque<std::shared_ptr<ProgressRecord>> progress_records;

    std::atomic<bool>* stop_flag = nullptr;
    std::mutex conn_mu;
    std::unordered_set<SOCKET> active_sockets;
};

inline bool constant_time_eq(const std::string& a, const std::string& b) {
    const size_t max_len = std::max(a.size(), b.size());
    unsigned char diff = (a.size() == b.size()) ? 0u : 1u;
    for (size_t i = 0; i < max_len; ++i) {
        unsigned char ca = (i < a.size()) ? static_cast<unsigned char>(a[i]) : 0u;
        unsigned char cb = (i < b.size()) ? static_cast<unsigned char>(b[i]) : 0u;
        diff |= static_cast<unsigned char>(ca ^ cb);
    }
    return diff == 0u;
}

class DisconnectMonitor {
    SOCKET sock_;
    std::atomic<bool>& cancel_flag_;
    std::atomic<bool>* server_stop_;
    std::atomic<bool> done_{false};
    std::thread th_;
public:
    DisconnectMonitor(SOCKET s, std::atomic<bool>& cancel_flag, std::atomic<bool>* server_stop)
        : sock_(s), cancel_flag_(cancel_flag), server_stop_(server_stop) {
        th_ = std::thread([this]() {
            while (!done_.load(std::memory_order_acquire) && !cancel_flag_.load(std::memory_order_acquire)) {
                if (server_stop_ && server_stop_->load(std::memory_order_acquire)) {
                    cancel_flag_.store(true, std::memory_order_release);
                    break;
                }
                fd_set rfds;
                FD_ZERO(&rfds);
                FD_SET(sock_, &rfds);
                timeval tv{0, 2000}; // 2ms poll: ~0% CPU during synth, <=2ms stop() latency without mutating socket blocking mode
                int sel = ::select(0, &rfds, nullptr, nullptr, &tv);
                if (done_.load(std::memory_order_acquire)) break;
                if (sel < 0) {
                    cancel_flag_.store(true, std::memory_order_release);
                    break;
                }
                if (sel > 0) {
                    char peek_b = 0;
                    int n = ::recv(sock_, &peek_b, 1, MSG_PEEK);
                    if (n == 0) {
                        cancel_flag_.store(true, std::memory_order_release);
                        break;
                    }
                    if (n == SOCKET_ERROR) {
                        int err = WSAGetLastError();
                        if (err != WSAEWOULDBLOCK && err != WSAETIMEDOUT) {
                            cancel_flag_.store(true, std::memory_order_release);
                            break;
                        }
                    } else if (n > 0) {
                        // Avoid 100% CPU busy-spin if client pipelined trailing bytes after Content-Length
                        std::this_thread::sleep_for(std::chrono::milliseconds(40));
                    }
                }
            }
        });
    }
    void stop() {
        done_.store(true, std::memory_order_release);
        if (th_.joinable()) th_.join();
    }
    ~DisconnectMonitor() { stop(); }
};

inline bool send_all(SOCKET s, const char* data, size_t len, size_t* out_sent = nullptr) {
    size_t sent = 0;
    while (sent < len) {
        int n = ::send(s, data + sent, static_cast<int>(std::min<size_t>(len - sent, 65536)), 0);
        if (n <= 0) {
            if (out_sent) *out_sent = sent;
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    if (out_sent) *out_sent = sent;
    return true;
}

inline bool send_chunk(SOCKET s, const char* data, size_t len, size_t* out_payload_sent = nullptr) {
    if (out_payload_sent) *out_payload_sent = 0;
    if (len == 0) return true;
    char hdr[32];
    int hl = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", len);
    // Coalesce chunk framing + payload into a single send() to avoid TCP Nagle/Delayed-ACK stalls.
    std::string frame;
    frame.reserve(static_cast<size_t>(hl) + len + 2);
    frame.append(hdr, static_cast<size_t>(hl));
    frame.append(data, len);
    frame.append("\r\n", 2);
    size_t wire_sent = 0;
    bool ok = send_all(s, frame.data(), frame.size(), &wire_sent);
    if (out_payload_sent) {
        size_t p_sent = (wire_sent > static_cast<size_t>(hl))
            ? std::min<size_t>(len, wire_sent - static_cast<size_t>(hl))
            : 0;
        *out_payload_sent = p_sent;
    }
    return ok;
}

inline std::string openai_error_json(const std::string& msg, const std::string& type, const char* param, const char* code) {
    std::ostringstream os;
    os << "{\"error\":{\"message\":" << json_escape(msg)
       << ",\"type\":" << json_escape(type)
       << ",\"param\":" << (param ? json_escape(param) : "null")
       << ",\"code\":" << (code ? json_escape(code) : "null") << "}}";
    return os.str();
}

inline const char* status_text(int st) {
    switch (st) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 409: return "Conflict";
        case 413: return "Payload Too Large";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "OK";
    }
}

inline void send_response(SOCKET s, int status, const std::string& content_type, const std::string& body,
                          const std::vector<std::pair<std::string, std::string>>& extra_hdrs = {}) {
    std::ostringstream os;
    os << "HTTP/1.1 " << status << " " << status_text(status) << "\r\n"
       << "Access-Control-Allow-Origin: *\r\n"
       << "Connection: close\r\n";
    for (const auto& [k, v] : extra_hdrs) os << k << ": " << v << "\r\n";
    if (!content_type.empty()) os << "Content-Type: " << content_type << "\r\n";
    os << "Content-Length: " << body.size() << "\r\n\r\n";
    std::string head = os.str();
    if (body.size() <= (4ull * 1024 * 1024)) {
        head.append(body);
        (void)send_all(s, head.data(), head.size());
    } else {
        (void)send_all(s, head.data(), head.size());
        (void)send_all(s, body.data(), body.size());
    }
}

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

inline std::string trim_ascii(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

inline bool valid_hex32(const std::string& s) {
    if (s.size() != 32) return false;
    for (char c : s) if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    return true;
}

inline void handle_client(SOCKET sock, std::string remote_ip, ServerContext* ctx, std::shared_ptr<std::atomic<bool>> done_flag) {
    struct SockClose {
        SOCKET s;
        ServerContext* c;
        std::shared_ptr<std::atomic<bool>> done;
        ~SockClose() {
            // Graceful TCP half-close + brief unread drain prevents Windows Winsock RST
            // from wiping out early 400/413/431 responses when client still had bytes in flight!
            ::shutdown(s, SD_SEND);
            char drain_buf[4096];
            for (int iter = 0; iter < 32; ++iter) {
                fd_set rfds;
                FD_ZERO(&rfds);
                FD_SET(s, &rfds);
                timeval tv{0, 10000}; // 10ms max wait per chunk
                if (::select(0, &rfds, nullptr, nullptr, &tv) <= 0) break;
                int r = ::recv(s, drain_buf, sizeof(drain_buf), 0);
                if (r <= 0) break;
            }
            if (c) {
                std::lock_guard<std::mutex> lk(c->conn_mu);
                c->active_sockets.erase(s);
            }
            ::closesocket(s);
            if (done) done->store(true, std::memory_order_release);
        }
    } closer{sock, ctx, std::move(done_flag)};

    // Set reasonable read & write timeouts (30s)
    DWORD sock_to = 30000;
    ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&sock_to), sizeof(sock_to));
    ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&sock_to), sizeof(sock_to));

    // Read headers
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos && raw.size() < 65536) {
        int n = ::recv(sock, buf, sizeof(buf), 0);
        if (n <= 0) return;
        raw.append(buf, n);
        hdr_end = raw.find("\r\n\r\n");
    }
    if (hdr_end == std::string::npos) {
        if (raw.size() >= 65536) {
            send_response(sock, 431, "application/json",
                openai_error_json("Request headers exceed maximum size of 64 KiB.", "invalid_request_error", nullptr, "headers_too_large"));
        }
        return;
    }
    if (hdr_end + 4 > 65536) {
        send_response(sock, 431, "application/json",
            openai_error_json("Request headers exceed maximum size of 64 KiB.", "invalid_request_error", nullptr, "headers_too_large"));
        return;
    }

    std::string head_part = raw.substr(0, hdr_end);
    std::string body = raw.substr(hdr_end + 4);

    size_t line_end = head_part.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? head_part : head_part.substr(0, line_end);
    std::istringstream rl(req_line);
    std::string method, target, version;
    rl >> method >> target >> version;
    if (method.empty() || target.empty()) {
        send_response(sock, 400, "application/json", openai_error_json("Malformed HTTP request line.", "invalid_request_error", nullptr, "invalid_request"));
        return;
    }
    std::string path = target;
    size_t qpos = path.find('?');
    if (qpos != std::string::npos) path.resize(qpos);

    std::unordered_map<std::string, std::string> headers;
    bool duplicate_cl_conflict = false;
    if (line_end != std::string::npos) {
        size_t cur = line_end + 2;
        while (cur < head_part.size()) {
            size_t nxt = head_part.find("\r\n", cur);
            std::string ln = (nxt == std::string::npos) ? head_part.substr(cur) : head_part.substr(cur, nxt - cur);
            size_t col = ln.find(':');
            if (col != std::string::npos) {
                std::string hk = to_lower_ascii(trim_ascii(ln.substr(0, col)));
                std::string hv = trim_ascii(ln.substr(col + 1));
                if (hk == "content-length") {
                    auto prev = headers.find(hk);
                    if (prev != headers.end() && prev->second != hv) duplicate_cl_conflict = true;
                }
                headers[std::move(hk)] = std::move(hv);
            }
            if (nxt == std::string::npos) break;
            cur = nxt + 2;
        }
    }
    if (duplicate_cl_conflict) {
        send_response(sock, 400, "application/json",
            openai_error_json("Conflicting duplicate Content-Length headers.", "invalid_request_error", nullptr, "invalid_content_length"));
        return;
    }

    auto get_hdr = [&](const std::string& k) -> std::string {
        auto it = headers.find(to_lower_ascii(k));
        return (it == headers.end()) ? "" : it->second;
    };

    if (headers.find("transfer-encoding") != headers.end()) {
        send_response(sock, 400, "application/json",
            openai_error_json("Transfer-Encoding request bodies are not supported.", "invalid_request_error", nullptr, "unsupported_transfer_encoding"));
        return;
    }

    // Read remaining Content-Length body (distinguish absent vs empty; validate BEFORE sending 100 Continue!)
    auto cl_it = headers.find("content-length");
    if (cl_it != headers.end()) {
        const std::string& cl_s = cl_it->second;
        constexpr size_t MAX_BODY_BYTES = 4 * 1024 * 1024;
        bool all_digits = !cl_s.empty();
        bool too_large = false;
        size_t need = 0;
        for (char c : cl_s) {
            if (c < '0' || c > '9') { all_digits = false; break; }
            if (!too_large) {
                need = need * 10 + static_cast<size_t>(c - '0');
                if (need > MAX_BODY_BYTES) too_large = true;
            }
        }
        if (!all_digits) {
            send_response(sock, 400, "application/json", openai_error_json("Invalid Content-Length header.", "invalid_request_error", nullptr, "invalid_content_length"));
            return;
        }
        if (too_large) {
            send_response(sock, 413, "application/json", openai_error_json("Request body too large.", "invalid_request_error", nullptr, "body_too_large"));
            return;
        }
        if (to_lower_ascii(get_hdr("expect")) == "100-continue") {
            const char* c100 = "HTTP/1.1 100 Continue\r\n\r\n";
            (void)send_all(sock, c100, std::strlen(c100));
        }
        while (body.size() < need) {
            int n = ::recv(sock, buf, sizeof(buf), 0);
            if (n <= 0) return;
            body.append(buf, n);
        }
        if (body.size() > need) body.resize(need);
    } else {
        // Unframed request has zero body bytes regardless of TCP coalescing!
        body.clear();
    }

    // ---- OPTIONS CORS ----
    if (method == "OPTIONS") {
        send_response(sock, 204, "", "", {
            {"Access-Control-Allow-Methods", "GET, POST, DELETE, PUT, OPTIONS"},
            {"Access-Control-Allow-Headers", "Content-Type, Authorization, X-AiTable-Debug-Level, X-AiTable-Trace"},
            {"Access-Control-Max-Age", "86400"}
        });
        return;
    }

    // ---- GET / ----
    if (method == "GET" && path == "/") {
        send_response(sock, 200, "text/plain", "CosyVoice OpenAI Speech API Server is running.\n");
        return;
    }

    // ---- GET /healthz ----
    if (method == "GET" && path == "/healthz") {
        std::ostringstream os;
        os << "{\"status\":\"ok\",\"model\":" << json_escape(ctx->cfg.served_model_name)
           << ",\"voices\":[";
        for (size_t i = 0; i < ctx->voice_names.size(); ++i) {
            if (i) os << ",";
            os << json_escape(ctx->voice_names[i]);
        }
        os << "],\"active_synthesis_slots\":" << ctx->active_slots.load()
           << ",\"voice_adapter_loaded\":" << (ctx->engine->model.voice_adapter_loaded ? "true" : "false")
           << ",\"asmr_lora_protocol\":1,\"aitable_debug_policy\":1"
           << ",\"backend\":\"rdna-hip\""
           << ",\"sample_rate\":" << ctx->engine->output_sample_rate()
           << ",\"bwe_loaded\":" << (ctx->engine->bwe.loaded ? "true" : "false")
           << ",\"bwe_mode\":" << json_escape(ctx->engine->bwe.loaded ? (ctx->engine->bwe.lossless_low ? "lossless_low" : "raw") : "off")
           << ",\"quant_mode\":" << json_escape(ctx->engine->model.hdr.quant_mode == 0 ? "f16" : "q8i")
           << ",\"gpu\":" << json_escape(ctx->engine->gpu_name) << "}";
        send_response(sock, 200, "application/json", os.str());
        return;
    }

    // ---- GET /aitable/progress/<32hex> ----
    if (method == "GET" && path.rfind("/aitable/progress/", 0) == 0) {
        if (remote_ip != "127.0.0.1" && remote_ip != "::1") {
            send_response(sock, 403, "application/json",
                openai_error_json("Progress endpoint is restricted to loopback clients.", "invalid_request_error", nullptr, "forbidden"));
            return;
        }
        std::string tok = path.substr(18);
        if (!valid_hex32(tok)) {
            send_response(sock, 404, "application/json",
                openai_error_json("Progress trace not found.", "invalid_request_error", nullptr, "not_found"));
            return;
        }
        std::shared_ptr<ProgressRecord> rec;
        {
            std::lock_guard<std::mutex> lk(ctx->prog_mu);
            for (auto& r : ctx->progress_records) if (r->token == tok) { rec = r; break; }
        }
        if (!rec) {
            send_response(sock, 404, "application/json",
                openai_error_json("Progress trace not found.", "invalid_request_error", nullptr, "not_found"));
            return;
        }
        send_response(sock, 200, "application/json", rec->to_json(), {{"Cache-Control", "no-store"}});
        return;
    }

    // ---- Auth helper for /v1/* ----
    auto check_auth = [&]() -> bool {
        if (ctx->cfg.api_key.empty()) return true;
        std::string auth = get_hdr("authorization");
        if (auth.size() <= 7 || auth.compare(0, 7, "Bearer ") != 0 ||
            !constant_time_eq(trim_ascii(auth.substr(7)), ctx->cfg.api_key)) {
            send_response(sock, 401, "application/json",
                openai_error_json("Missing or invalid Authorization header.", "invalid_request_error", "Authorization", "invalid_api_key"),
                {{"WWW-Authenticate", "Bearer"}});
            return false;
        }
        return true;
    };

    // ---- GET /v1/models ----
    if (method == "GET" && path == "/v1/models") {
        if (!check_auth()) return;
        std::ostringstream os;
        os << "{\"object\":\"list\",\"data\":[{\"id\":" << json_escape(ctx->cfg.served_model_name)
           << ",\"object\":\"model\",\"created\":" << (int64_t)std::time(nullptr)
           << ",\"owned_by\":\"cosyvoice-server\"}]}";
        send_response(sock, 200, "application/json", os.str());
        return;
    }

    // ---- POST /v1/audio/speech ----
    if (method == "POST" && path == "/v1/audio/speech") {
        if (!check_auth()) return;

        if (!cv3_is_valid_utf8(body)) {
            send_response(sock, 400, "application/json",
                openai_error_json("Request body is not valid UTF-8.", "invalid_request_error", nullptr, "invalid_json"));
            return;
        }

        JVal jbody;
        if (!JsonParser::parse(body, jbody) || !jbody.is_obj()) {
            send_response(sock, 400, "application/json",
                openai_error_json("Malformed JSON body.", "invalid_request_error", nullptr, "invalid_json"));
            return;
        }

        auto req_str = [&](const char* k, std::string& out) -> bool {
            if (!jbody.contains(k)) {
                send_response(sock, 400, "application/json", openai_error_json(std::string("Missing required field: ") + k, "invalid_request_error", k, "missing_parameter"));
                return false;
            }
            const auto& v = jbody.at(k);
            if (!v.is_str()) {
                send_response(sock, 400, "application/json", openai_error_json(std::string("Field must be a string: ") + k, "invalid_request_error", k, "invalid_type"));
                return false;
            }
            if (v.s.empty()) {
                send_response(sock, 400, "application/json", openai_error_json(std::string("Field must be non-empty: ") + k, "invalid_request_error", k, "invalid_value"));
                return false;
            }
            out = v.s;
            return true;
        };

        std::string req_model, req_input, req_voice;
        if (!req_str("model", req_model) || !req_str("input", req_input) || !req_str("voice", req_voice)) return;

        // Reject whitespace-only or emoji-only input cleanly with 400 instead of generating silence / 500
        {
            std::string stripped_in = cv3_text::strip_emoji(req_input);
            if (stripped_in.empty() || cv3_is_all_whitespace_utf8(stripped_in)) {
                send_response(sock, 400, "application/json",
                    openai_error_json("Field must contain non-whitespace text: input",
                                      "invalid_request_error", "input", "invalid_value"));
                return;
            }
        }

        // OpenAI /v1/audio/speech standard character limit (4096 Unicode code points)
        {
            size_t n_cp = 0;
            for (unsigned char ch : req_input) {
                if ((ch & 0xC0u) != 0x80u) ++n_cp;
            }
            if (n_cp > 4096) {
                send_response(sock, 400, "application/json",
                    openai_error_json("Input text exceeds maximum length of 4096 characters.",
                                      "invalid_request_error", "input", "input_too_long"));
                return;
            }
        }

        if (req_model != ctx->cfg.served_model_name) {
            send_response(sock, 400, "application/json",
                openai_error_json("Model not found: " + req_model, "invalid_request_error", "model", "model_not_found"));
            return;
        }
        auto vit = ctx->voices.find(req_voice);
        if (vit == ctx->voices.end()) {
            send_response(sock, 400, "application/json",
                openai_error_json("Unknown voice \"" + req_voice + "\".", "invalid_request_error", "voice", "invalid_voice"));
            return;
        }

        std::string fmt = "wav";
        if (jbody.contains("response_format")) {
            if (!jbody.at("response_format").is_str()) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be a string: response_format", "invalid_request_error", "response_format", "invalid_type"));
                return;
            }
            fmt = to_lower_ascii(jbody.at("response_format").s);
        }
        if (fmt != "wav" && fmt != "pcm") {
            if (fmt != "mp3" && fmt != "opus" && fmt != "aac" && fmt != "flac" && fmt != "m4a" && fmt != "ogg") {
                send_response(sock, 400, "application/json",
                    openai_error_json("Unsupported response_format. Allowed standard values: mp3, opus, aac, flac, wav, pcm, m4a, ogg.",
                                      "invalid_request_error", "response_format", "invalid_value"));
            } else {
                send_response(sock, 400, "application/json",
                    openai_error_json("response_format \"" + fmt + "\" is not supported in this build/runtime. Supported formats: wav, pcm.",
                                      "invalid_request_error", "response_format", "unsupported_format"));
            }
            return;
        }

        SynthesizeOptions sopts;
        sopts.text = req_input;
        sopts.stream = ctx->cfg.default_stream;
        sopts.chunk_tokens = ctx->cfg.default_chunk_tokens;
        sopts.fade_in = ctx->cfg.fade_in;
        sopts.split_text = ctx->cfg.split_text;
        sopts.fast_split = ctx->cfg.fast_split;
        sopts.max_total_text_tokens = 2048;

        if (jbody.contains("speed")) {
            const auto& v = jbody.at("speed");
            if (!v.is_num()) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be a number: speed", "invalid_request_error", "speed", "invalid_type"));
                return;
            }
            double d = v.as_double();
            if (!std::isfinite(d) || d < 0.25 || d > 4.0) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be in [0.25, 4.0]: speed", "invalid_request_error", "speed", "invalid_value"));
                return;
            }
            sopts.speed = (float)d;
        }
        bool has_seed = false;
        if (jbody.contains("seed")) {
            const auto& v = jbody.at("seed");
            if (!v.is_int()) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be an integer: seed", "invalid_request_error", "seed", "invalid_type"));
                return;
            }
            if (v.i < 0 || (uint64_t)v.i > UINT32_MAX) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be in [0, 4294967295]: seed", "invalid_request_error", "seed", "invalid_value"));
                return;
            }
            sopts.seed = (uint32_t)v.i;
            has_seed = true;
        }
        if (!has_seed) {
            if (ctx->cfg.has_default_seed) sopts.seed = ctx->cfg.default_seed;
            else { std::lock_guard<std::mutex> lk(ctx->rng_mu); sopts.seed = ctx->seed_rng(); }
        }
        if (jbody.contains("stream")) {
            if (!jbody.at("stream").is_bool()) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be a boolean: stream", "invalid_request_error", "stream", "invalid_type"));
                return;
            }
            sopts.stream = jbody.at("stream").b;
        }
        if (jbody.contains("chunk_tokens")) {
            const auto& v = jbody.at("chunk_tokens");
            if (!v.is_int()) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be an integer: chunk_tokens", "invalid_request_error", "chunk_tokens", "invalid_type"));
                return;
            }
            if (v.i < 1 || (uint64_t)v.i > UINT32_MAX) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be in [1, 4294967295]: chunk_tokens", "invalid_request_error", "chunk_tokens", "invalid_value"));
                return;
            }
            sopts.chunk_tokens = (uint32_t)v.i;
        }
        if (jbody.contains("asmr_adapter")) {
            if (!jbody.at("asmr_adapter").is_bool()) {
                send_response(sock, 400, "application/json", openai_error_json("asmr_adapter must be boolean", "invalid_request_error", "asmr_adapter", "invalid_type"));
                return;
            }
            sopts.asmr_adapter = jbody.at("asmr_adapter").b;
        }
        const char* inst_key = jbody.contains("instructions") ? "instructions" : (jbody.contains("instruction") ? "instruction" : nullptr);
        if (inst_key) {
            const auto& v = jbody.at(inst_key);
            if (!v.is_null()) {
                if (!v.is_str()) {
                    send_response(sock, 400, "application/json", openai_error_json(std::string("Field must be a string: ") + inst_key, "invalid_request_error", inst_key, "invalid_type"));
                    return;
                }
                sopts.instruction = v.s;
            }
        }
        if (sopts.asmr_adapter && sopts.instruction != "Please say a sentence in a very soft voice.") {
            send_response(sock, 400, "application/json",
                openai_error_json("ASMR requires the bound soft-voice preset", "invalid_request_error", "instructions", "adapter_prompt_mismatch"));
            return;
        }

        // Strict validation of ALL optional per-request sampling overrides (official parity!)
        if (jbody.contains("temperature")) {
            const auto& v = jbody.at("temperature");
            if (!v.is_num()) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be a number: temperature", "invalid_request_error", "temperature", "invalid_type"));
                return;
            }
            float f = static_cast<float>(v.as_double());
            if (!std::isfinite(f) || f <= 0.0f) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be > 0: temperature", "invalid_request_error", "temperature", "invalid_value"));
                return;
            }
            sopts.temperature = f;
        }
        if (jbody.contains("top_k")) {
            const auto& v = jbody.at("top_k");
            if (!v.is_int()) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be an integer: top_k", "invalid_request_error", "top_k", "invalid_type"));
                return;
            }
            if (v.i < 0 || v.i > std::numeric_limits<int>::max()) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be >= 0: top_k", "invalid_request_error", "top_k", "invalid_value"));
                return;
            }
            sopts.top_k = static_cast<int>(v.i);
        }
        if (jbody.contains("top_p")) {
            const auto& v = jbody.at("top_p");
            if (!v.is_num()) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be a number: top_p", "invalid_request_error", "top_p", "invalid_type"));
                return;
            }
            float f = static_cast<float>(v.as_double());
            if (!std::isfinite(f) || f < 0.0f || f > 1.0f) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be in [0, 1]: top_p", "invalid_request_error", "top_p", "invalid_value"));
                return;
            }
            sopts.top_p = f;
        }
        if (jbody.contains("win_size")) {
            const auto& v = jbody.at("win_size");
            if (!v.is_int()) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be an integer: win_size", "invalid_request_error", "win_size", "invalid_type"));
                return;
            }
            if (v.i <= 0 || v.i > std::numeric_limits<int>::max()) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be > 0: win_size", "invalid_request_error", "win_size", "invalid_value"));
                return;
            }
            sopts.win_size = static_cast<int>(v.i);
        }
        if (jbody.contains("tau_r")) {
            const auto& v = jbody.at("tau_r");
            if (!v.is_num()) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be a number: tau_r", "invalid_request_error", "tau_r", "invalid_type"));
                return;
            }
            float f = static_cast<float>(v.as_double());
            if (!std::isfinite(f) || f < 0.0f) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be >= 0: tau_r", "invalid_request_error", "tau_r", "invalid_value"));
                return;
            }
            sopts.tau_r = f;
        }
        bool has_min_ratio = false, has_max_ratio = false;
        if (jbody.contains("min_token_text_ratio")) {
            const auto& v = jbody.at("min_token_text_ratio");
            if (!v.is_num()) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be a number: min_token_text_ratio", "invalid_request_error", "min_token_text_ratio", "invalid_type"));
                return;
            }
            float f = static_cast<float>(v.as_double());
            if (!std::isfinite(f) || f < 0.0f || f > 1000.0f) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be in [0, 1000]: min_token_text_ratio", "invalid_request_error", "min_token_text_ratio", "invalid_value"));
                return;
            }
            sopts.min_token_text_ratio = f;
            has_min_ratio = true;
        }
        if (jbody.contains("max_token_text_ratio")) {
            const auto& v = jbody.at("max_token_text_ratio");
            if (!v.is_num()) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be a number: max_token_text_ratio", "invalid_request_error", "max_token_text_ratio", "invalid_type"));
                return;
            }
            float f = static_cast<float>(v.as_double());
            if (!std::isfinite(f) || f <= 0.0f || f > 1000.0f) {
                send_response(sock, 400, "application/json", openai_error_json("Field must be in (0, 1000]: max_token_text_ratio", "invalid_request_error", "max_token_text_ratio", "invalid_value"));
                return;
            }
            sopts.max_token_text_ratio = f;
            has_max_ratio = true;
        }
        if (has_min_ratio && has_max_ratio && sopts.max_token_text_ratio < sopts.min_token_text_ratio) {
            send_response(sock, 400, "application/json", openai_error_json("max_token_text_ratio must be >= min_token_text_ratio", "invalid_request_error", "max_token_text_ratio", "invalid_value"));
            return;
        }

        // Validate X-AiTable-Debug-Level
        uint32_t debug_level = 0;
        std::string dbg_h = get_hdr("x-aitable-debug-level");
        if (!dbg_h.empty()) {
            if (dbg_h.size() != 1 || dbg_h[0] < '0' || dbg_h[0] > '3') {
                send_response(sock, 400, "application/json", openai_error_json("X-AiTable-Debug-Level must be 0..3", "invalid_request_error", nullptr, "invalid_debug_level"));
                return;
            }
            debug_level = (uint32_t)(dbg_h[0] - '0');
        }

        // Acquire single synthesis slot (serialize GPU access cleanly)
        std::unique_lock<std::mutex> synth_lock(ctx->synth_mu, std::try_to_lock);
        if (!synth_lock.owns_lock()) {
            send_response(sock, 503, "application/json", openai_error_json("Server is overloaded.", "server_error", nullptr, "server_overloaded"));
            return;
        }
        ctx->active_slots.store(1);
        struct SlotRelease { std::atomic<int>& s; ~SlotRelease() { s.store(0); } } slot_rel{ctx->active_slots};

        // Also validate effective min/max ratio against server defaults under synth_lock
        float eff_min = has_min_ratio ? sopts.min_token_text_ratio : ctx->engine->model.cfg.min_token_text_ratio;
        float eff_max = has_max_ratio ? sopts.max_token_text_ratio : ctx->engine->model.cfg.max_token_text_ratio;
        if (eff_max < eff_min) {
            send_response(sock, 400, "application/json", openai_error_json("max_token_text_ratio must be >= min_token_text_ratio", "invalid_request_error", "max_token_text_ratio", "invalid_value"));
            return;
        }

        // Prepare ASMR adapter (exact AITABLE_COSY_ASMR_F32 protocol; privacy-safe errors!)
        auto t_lora0 = std::chrono::steady_clock::now();
        if (sopts.asmr_adapter && ctx->engine->asmr_state_code == 0) {
            const char* env_p = std::getenv("AITABLE_COSY_ASMR_F32");
            std::string p_lora = (env_p && *env_p) ? std::string(env_p) : ctx->cfg.asmr_lora_cli_path;
            if (p_lora.empty()) {
                send_response(sock, 400, "application/json",
                    openai_error_json("No verified ASMR adapter configured", "invalid_request_error", "asmr_adapter", "adapter_unavailable"));
                return;
            }
            try {
                ctx->engine->load_asmr_lora(p_lora);
            } catch (const std::exception&) {
                if (!ctx->cfg.quiet) std::fprintf(stderr, "[HTTP] ASMR adapter load failed (error_code=adapter_load_failed)\n");
                send_response(sock, 500, "application/json",
                    openai_error_json("ASMR adapter load failed.", "server_error", "asmr_adapter", "adapter_load_failed"));
                return;
            }
        }
        if (sopts.asmr_adapter || ctx->engine->asmr_state_code != 0) {
            ctx->engine->set_asmr_enabled(sopts.asmr_adapter);
        }
        auto lora_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t_lora0).count();

        std::vector<std::pair<std::string, std::string>> resp_hdrs = {
            {"X-AiTable-Debug-Protocol", "1"},
            {"X-AiTable-Debug-Level", std::to_string(debug_level)},
            {"X-AiTable-LoRA-State", ctx->engine->asmr_state_code == 2 ? "enabled" : (ctx->engine->asmr_state_code == 1 ? "disabled" : "unloaded")},
            {"X-AiTable-LoRA-Generation", std::to_string(ctx->engine->asmr_generation)},
            {"X-AiTable-LoRA-Bytes", std::to_string(ctx->engine->asmr_bytes)},
            {"X-AiTable-LoRA-Switch-Microseconds", std::to_string(lora_us)}
        };

        // Optional AiTable progress trace (matches aitable-progress-server.h & progress.py::snapshot)
        std::shared_ptr<ProgressRecord> prog;
        if (debug_level >= 2) {
            std::string trace_tok = get_hdr("x-aitable-trace");
            if (valid_hex32(trace_tok)) {
                auto candidate = std::make_shared<ProgressRecord>();
                candidate->token = trace_tok;
                candidate->pid = static_cast<uint32_t>(_getpid());
                candidate->seed = sopts.seed;
#ifdef _WIN32
                candidate->thread_id = static_cast<uint32_t>(GetCurrentThreadId());
#endif
                bool registered = false;
                {
                    std::lock_guard<std::mutex> lk(ctx->prog_mu);
                    bool dup = false;
                    for (const auto& old : ctx->progress_records) {
                        if (old->token == trace_tok) { dup = true; break; }
                    }
                    if (!dup) {
                        if (ctx->progress_records.size() >= 32) {
                            auto it = std::find_if(ctx->progress_records.begin(), ctx->progress_records.end(),
                                [](const auto& row) { return !row->active.load(std::memory_order_acquire); });
                            if (it != ctx->progress_records.end()) {
                                ctx->progress_records.erase(it);
                                ctx->progress_records.push_back(candidate);
                                registered = true;
                            }
                        } else {
                            ctx->progress_records.push_back(candidate);
                            registered = true;
                        }
                    }
                }
                if (registered) {
                    prog = std::move(candidate);
                    resp_hdrs.push_back({"X-AiTable-Trace", trace_tok});
                    resp_hdrs.push_back({"X-AiTable-Pid", std::to_string(prog->pid)});
                    resp_hdrs.push_back({"X-AiTable-Seed", std::to_string(sopts.seed)});
                    resp_hdrs.push_back({"X-AiTable-Worker", "0"});
                    sopts.on_progress = [prog](const char* stg, const char* ph, uint64_t samp, uint64_t acc, uint64_t kv) {
                        prog->update(stg, ph, samp, acc, kv);
                    };
                }
            }
        }
        struct ProgDone { std::shared_ptr<ProgressRecord> r; ~ProgDone() { if (r) r->active.store(false); } } prog_done{prog};

        std::string content_type = (fmt == "wav") ? "audio/wav" : "audio/pcm";
        std::atomic<bool> cancel_flag{false};
        sopts.cancel = &cancel_flag;

        if (sopts.stream) {
            bool http_hdr_sent = false;
            bool wav_hdr_sent = false;
            bool write_failed = false;
            size_t sent_bytes = 0;
            uint32_t sr = (uint32_t)ctx->engine->output_sample_rate();

            // Defer HTTP 200 chunked headers until first valid PCM arrives so pre-audio errors (capacity,
            // token limit, OOM) return clean HTTP 400/500 JSON instead of a broken 0-byte 200 stream!
            // Sacred Invariant #7: Emit 44-byte streaming WAV header ATOMICALLY with first valid PCM chunk!
            auto on_pcm = [&](const float* pcm, size_t n) -> bool {
                if (!pcm || n == 0) return true;
                if (!http_hdr_sent) {
                    std::ostringstream ho;
                    ho << "HTTP/1.1 200 OK\r\n"
                       << "Access-Control-Allow-Origin: *\r\n"
                       << "Connection: close\r\n"
                       << "Content-Type: " << content_type << "\r\n"
                       << "Transfer-Encoding: chunked\r\n";
                    for (const auto& [k, v] : resp_hdrs) ho << k << ": " << v << "\r\n";
                    ho << "\r\n";
                    std::string hstr = ho.str();
                    if (!send_all(sock, hstr.data(), hstr.size())) {
                        write_failed = true;
                        cancel_flag.store(true, std::memory_order_release);
                        return false;
                    }
                    http_hdr_sent = true;
                }
                std::string chunk_buf;
                if (fmt == "wav" && !wav_hdr_sent) {
                    chunk_buf = cv3_build_wav_header(sr, 0x7FFFFFFFu);
                    wav_hdr_sent = true;
                }
                size_t off = chunk_buf.size();
                chunk_buf.resize(off + n * 2);
                for (size_t i = 0; i < n; ++i) {
                    int16_t v = cv3_float_to_pcm16(pcm[i]);
                    chunk_buf[off + 2 * i + 0] = static_cast<char>(v & 0xFF);
                    chunk_buf[off + 2 * i + 1] = static_cast<char>((v >> 8) & 0xFF);
                }
                size_t chunk_sent = 0;
                bool send_ok = send_chunk(sock, chunk_buf.data(), chunk_buf.size(), &chunk_sent);
                sent_bytes += chunk_sent;
                if (!send_ok) {
                    write_failed = true;
                    cancel_flag.store(true, std::memory_order_release);
                    return false;
                }
                return true;
            };

            SynthesizeStats st{};
            bool ok = false;
            int err_status = 500;
            std::string err_type = "server_error";
            const char* err_param = nullptr;
            const char* err_code = "generation_failed";
            std::string err_msg = "TTS generation failed.";
            std::string err_detail;
            {
                DisconnectMonitor disc_mon(sock, cancel_flag, ctx->stop_flag);
                try {
                    ok = ctx->engine->synthesize_stream(vit->second, sopts, on_pcm, &st);
                } catch (const Cv3EngineError& ce) {
                    err_status = ce.http_status;
                    err_type   = ce.error_type;
                    err_param  = ce.param;
                    err_code   = ce.error_code;
                    err_msg    = ce.what();
                    err_detail = ce.log_detail;
                    ok = false;
                } catch (const HipRuntimeError& he) {
                    err_code   = he.is_oom() ? "gpu_out_of_memory" : "generation_failed";
                    err_msg    = he.is_oom() ? "TTS generation failed: GPU out of memory." : "TTS generation failed.";
                    err_detail = "hip_error=" + std::to_string(static_cast<int>(he.code));
                    ok = false;
                } catch (const RocblasRuntimeError& re) {
                    err_detail = "rocblas_error=" + std::to_string(static_cast<int>(re.status));
                    ok = false;
                } catch (const std::exception&) {
                    err_detail = "exception";
                    ok = false;
                }
                disc_mon.stop();
            }
            if (prog && (cancel_flag.load(std::memory_order_acquire) || st.cancelled)) {
                prog->update("compute_end", "llm", st.llm_accepted_tokens, st.llm_emitted_tokens, (uint64_t)ctx->engine->llm.cur_kv_len, true);
            }
            bool term_sent = false;
            if (ok && http_hdr_sent && !write_failed && !cancel_flag.load(std::memory_order_acquire)) {
                // Exact RFC 7230 terminal chunk ONLY on clean completion!
                if (!send_all(sock, "0\r\n\r\n", 5)) {
                    write_failed = true;
                    ok = false;
                    err_detail = "terminal_chunk_send_failed";
                } else {
                    term_sent = true;
                }
            } else if (!http_hdr_sent && !write_failed && !cancel_flag.load(std::memory_order_acquire) && !st.cancelled) {
                ok = false;
                send_response(sock, err_status, "application/json",
                    openai_error_json(err_msg, err_type, err_param, err_code), resp_hdrs);
            }
            if (!ctx->cfg.quiet) {
                if (http_hdr_sent && !term_sent) {
                    const char* trunc_reason = write_failed ? "write_failed"
                        : ((cancel_flag.load(std::memory_order_acquire) || st.cancelled) ? "cancelled" : err_code);
                    std::fprintf(stderr, "[HTTP] stream synthesis failed mid-stream (wire_status=200 truncated=1 error_code=%s detail=%s)\n",
                                 trunc_reason, err_detail.empty() ? "none" : err_detail.c_str());
                } else if (!ok && !http_hdr_sent && !cancel_flag.load(std::memory_order_acquire) && !st.cancelled) {
                    std::fprintf(stderr, "[HTTP] stream synthesis failed (status=%d error_code=%s detail=%s)\n",
                                 err_status, err_code, err_detail.empty() ? "none" : err_detail.c_str());
                }
            }
            if (!ctx->cfg.quiet) {
                std::printf("[HTTP] POST /v1/audio/speech (stream %s) | voice=%s | %zu toks | bytes=%zu | llm=%.0fms flow=%.0fms hift=%.0fms bwe=%.0fms ttfa=%.0fms total=%.0fms ok=%d cancelled=%d\n",
                            fmt.c_str(), req_voice.c_str(), st.llm_emitted_tokens, sent_bytes,
                            st.llm_ms, st.flow_ms, st.hift_ms, st.bwe_ms, st.first_chunk_ms, st.total_ms, ok ? 1 : 0, st.cancelled ? 1 : 0);
                std::fflush(stdout);
            }
            return;
        } else {
            // Non-streaming blocking path
            std::vector<float> pcm;
            SynthesizeStats st{};
            bool ok = false;
            int err_status = 500;
            std::string err_type = "server_error";
            const char* err_param = nullptr;
            const char* err_code = "generation_failed";
            std::string err_msg = "TTS generation failed.";
            {
                DisconnectMonitor disc_mon(sock, cancel_flag, ctx->stop_flag);
                try {
                    ok = ctx->engine->synthesize(vit->second, sopts, pcm, &st);
                } catch (const Cv3EngineError& ce) {
                    err_status = ce.http_status;
                    err_type   = ce.error_type;
                    err_param  = ce.param;
                    err_code   = ce.error_code;
                    err_msg    = ce.what();
                    if (!ctx->cfg.quiet) {
                        std::fprintf(stderr, "[HTTP] sync synthesis failed (status=%d error_code=%s detail=%s)\n",
                                     ce.http_status, ce.error_code, ce.log_detail.empty() ? "none" : ce.log_detail.c_str());
                    }
                    ok = false;
                } catch (const HipRuntimeError& he) {
                    err_code = he.is_oom() ? "gpu_out_of_memory" : "generation_failed";
                    err_msg  = he.is_oom() ? "TTS generation failed: GPU out of memory." : "TTS generation failed.";
                    if (!ctx->cfg.quiet) std::fprintf(stderr, "[HTTP] sync synthesis failed (hip_error=%d error_code=%s)\n", (int)he.code, err_code);
                    ok = false;
                } catch (const RocblasRuntimeError& re) {
                    if (!ctx->cfg.quiet) std::fprintf(stderr, "[HTTP] sync synthesis failed (rocblas_error=%d error_code=generation_failed)\n", (int)re.status);
                    ok = false;
                } catch (const std::exception&) {
                    if (!ctx->cfg.quiet) std::fprintf(stderr, "[HTTP] sync synthesis failed (error_code=generation_failed)\n");
                    ok = false;
                }
                disc_mon.stop();
            }
            if (cancel_flag.load(std::memory_order_acquire) || st.cancelled) {
                if (prog) prog->update("compute_end", "llm", st.llm_accepted_tokens, st.llm_emitted_tokens, (uint64_t)ctx->engine->llm.cur_kv_len, true);
                return;
            }
            if (!ok || pcm.empty()) {
                send_response(sock, err_status, "application/json",
                    openai_error_json(err_msg, err_type, err_param, err_code), resp_hdrs);
                return;
            }
            std::string payload;
            uint32_t data_bytes = static_cast<uint32_t>(pcm.size() * 2);
            if (fmt == "wav") payload = cv3_build_wav_header((uint32_t)ctx->engine->output_sample_rate(), data_bytes);
            size_t off = payload.size();
            payload.resize(off + data_bytes);
            for (size_t i = 0; i < pcm.size(); ++i) {
                int16_t v = cv3_float_to_pcm16(pcm[i]);
                payload[off + 2 * i + 0] = static_cast<char>(v & 0xFF);
                payload[off + 2 * i + 1] = static_cast<char>((v >> 8) & 0xFF);
            }
            send_response(sock, 200, content_type, payload, resp_hdrs);
            if (!ctx->cfg.quiet) {
                std::printf("[HTTP] POST /v1/audio/speech (sync %s) | voice=%s | %zu toks | llm=%.0fms flow=%.0fms hift=%.0fms bwe=%.0fms total=%.0fms\n",
                            fmt.c_str(), req_voice.c_str(), st.llm_emitted_tokens,
                            st.llm_ms, st.flow_ms, st.hift_ms, st.bwe_ms, st.total_ms);
                std::fflush(stdout);
            }
            return;
        }
    }

    if (path.rfind("/v1/", 0) == 0) {
        send_response(sock, 404, "application/json",
            openai_error_json("Endpoint not found.", "invalid_request_error", nullptr, "not_found"));
    } else {
        send_response(sock, 404, "text/plain", "Not Found");
    }
}

inline int run_server(ServerContext& ctx, std::atomic<bool>* stop_flag = nullptr) {
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "Error: WSAStartup failed.\n");
        return 1;
    }

    addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    std::string port_s = std::to_string(ctx.cfg.port);
    if (getaddrinfo(ctx.cfg.host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
        std::fprintf(stderr, "Error: cannot resolve bind address %s:%u\n", ctx.cfg.host.c_str(), ctx.cfg.port);
        WSACleanup();
        return 1;
    }

    SOCKET listen_sock = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (listen_sock == INVALID_SOCKET) {
        freeaddrinfo(res); WSACleanup();
        std::fprintf(stderr, "Error: socket() failed.\n");
        return 1;
    }

    int opt = 1;
    ::setsockopt(listen_sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
    if (::bind(listen_sock, res->ai_addr, (int)res->ai_addrlen) == SOCKET_ERROR || ::listen(listen_sock, 16) == SOCKET_ERROR) {
        std::fprintf(stderr, "Error: failed to bind/listen on %s:%u\n", ctx.cfg.host.c_str(), ctx.cfg.port);
        ::closesocket(listen_sock); freeaddrinfo(res); WSACleanup();
        return 1;
    }
    freeaddrinfo(res);

    ctx.stop_flag = stop_flag;

    if (!ctx.cfg.quiet) {
        std::printf("\n================ rdna_cosyvoice server ================\n");
        std::printf("  gpu                : %s (RDNA HIP)\n", ctx.engine->gpu_name.c_str());
        std::printf("  quant_mode         : %s\n", ctx.engine->model.hdr.quant_mode == 0 ? "F16_F32 (Audio-Lossless)" : "Q8I_F32 (Wave32-SoA Q8I-G64)");
        std::printf("  served_model_name  : %s\n", ctx.cfg.served_model_name.c_str());
        std::printf("  bind               : http://%s:%u\n", ctx.cfg.host.c_str(), ctx.cfg.port);
        std::printf("  sample_rate        : %d%s\n", ctx.engine->output_sample_rate(),
                    ctx.engine->bwe.loaded ? (ctx.engine->bwe.lossless_low ? " (AP-BWE lossless_low)" : " (AP-BWE raw)") : "");
        std::printf("  vram_weights       : %.1f MB (shared_scratch=%.1f MB, total_init=%.1f MB)\n",
                    ctx.engine->model.vram_weight_bytes / 1048576.0,
                    ctx.engine->shared_scratch_bytes / 1048576.0,
                    ctx.engine->init_vram_used_bytes / 1048576.0);
        std::printf("  voices             : ");
        for (size_t i = 0; i < ctx.voice_names.size(); ++i)
            std::printf("%s%s", i ? ", " : "", ctx.voice_names[i].c_str());
        std::printf("\n  voice_adapter      : %s\n", ctx.engine->model.voice_adapter_loaded ? "loaded" : "none");
        std::printf("  stream_default     : %s (chunk_tokens=%u)\n", ctx.cfg.default_stream ? "enabled" : "disabled", ctx.cfg.default_chunk_tokens);
        std::printf("  endpoints          : GET /healthz | GET /v1/models | POST /v1/audio/speech | GET /aitable/progress/<32hex>\n");
        std::printf("-------------------------------------------------------\n\n");
        std::fflush(stdout);
    }

    struct WorkerEntry {
        std::thread th;
        std::shared_ptr<std::atomic<bool>> done;
    };
    std::vector<WorkerEntry> workers;
    constexpr size_t MAX_WORKERS = 64;

    auto reap_finished = [&]() {
        size_t w = 0;
        for (size_t i = 0; i < workers.size(); ++i) {
            if (workers[i].done->load(std::memory_order_acquire)) {
                if (workers[i].th.joinable()) workers[i].th.join();
            } else {
                if (w != i) workers[w] = std::move(workers[i]);
                ++w;
            }
        }
        workers.resize(w);
    };

    while (!stop_flag || !stop_flag->load(std::memory_order_acquire)) {
        reap_finished();

        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(listen_sock, &rfds);
        timeval tv{0, 200000}; // 200ms poll for responsive Ctrl-C
        int sel = ::select(0, &rfds, nullptr, nullptr, &tv);
        if (sel <= 0) continue;

        sockaddr_storage cli_addr{};
        int cli_len = sizeof(cli_addr);
        SOCKET cli = ::accept(listen_sock, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (cli == INVALID_SOCKET) continue;
        {
            int nodelay = 1;
            ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
        }

        reap_finished();
        if (workers.size() >= MAX_WORKERS) {
            send_response(cli, 503, "application/json",
                openai_error_json("Server is overloaded.", "server_error", nullptr, "server_overloaded"));
            ::closesocket(cli);
            continue;
        }

        char ip_buf[64] = {};
        if (cli_addr.ss_family == AF_INET) {
            inet_ntop(AF_INET, &reinterpret_cast<sockaddr_in*>(&cli_addr)->sin_addr, ip_buf, sizeof(ip_buf));
        } else if (cli_addr.ss_family == AF_INET6) {
            inet_ntop(AF_INET6, &reinterpret_cast<sockaddr_in6*>(&cli_addr)->sin6_addr, ip_buf, sizeof(ip_buf));
        }

        {
            std::lock_guard<std::mutex> lk(ctx.conn_mu);
            ctx.active_sockets.insert(cli);
        }
        auto done_flag = std::make_shared<std::atomic<bool>>(false);
        workers.push_back(WorkerEntry{
            std::thread(handle_client, cli, std::string(ip_buf), &ctx, done_flag),
            done_flag
        });
    }

    // Graceful bounded shutdown: close listener, unblock all active sockets, join ALL workers BEFORE WSACleanup!
    ::closesocket(listen_sock);
    {
        std::lock_guard<std::mutex> lk(ctx.conn_mu);
        for (SOCKET s : ctx.active_sockets) {
            ::shutdown(s, SD_BOTH);
        }
    }
    for (auto& w : workers) {
        if (w.th.joinable()) w.th.join();
    }
    workers.clear();
    ctx.stop_flag = nullptr;
    WSACleanup();
    return 0;
}

} // namespace cv3_http
