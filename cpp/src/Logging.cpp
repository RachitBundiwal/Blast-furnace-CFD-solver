#include "bf2d/Logging.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace bf2d {

namespace {

const char* levelName(LogLevel lv) {
    switch (lv) {
        case LogLevel::Debug:   return "DEBUG";
        case LogLevel::Info:    return "INFO";
        case LogLevel::Warning: return "WARNING";
        case LogLevel::Error:   return "ERROR";
        default:                return "SILENT";
    }
}

std::string isoTimestamp() {
    std::time_t t = std::time(nullptr);
    std::tm tm_buf;
#if defined(_WIN32)
    gmtime_s(&tm_buf, &t);
#else
    gmtime_r(&t, &tm_buf);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_buf);
    return std::string(buf);
}

}  // namespace

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", c);
                    out += b;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

namespace {

std::string numToJson(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream os;
    os << std::setprecision(10) << v;
    return os.str();
}

}  // namespace

Logger& Logger::instance() {
    static Logger inst;
    return inst;
}

void Logger::log(LogLevel lv, const std::string& message,
                 const std::map<std::string, double>& fields,
                 const std::map<std::string, std::string>& text) {
    if (lv < level_ || level_ == LogLevel::Silent) return;

    if (json_) {
        std::ostringstream os;
        os << "{\"time\":\"" << isoTimestamp() << "\""
           << ",\"severity\":\"" << levelName(lv) << "\""
           << ",\"logger\":\"bf2d\""
           << ",\"message\":\"" << jsonEscape(message) << "\"";
        for (std::map<std::string, std::string>::const_iterator it = text.begin();
             it != text.end(); ++it)
            os << ",\"" << jsonEscape(it->first) << "\":\""
               << jsonEscape(it->second) << "\"";
        for (std::map<std::string, double>::const_iterator it = fields.begin();
             it != fields.end(); ++it)
            os << ",\"" << jsonEscape(it->first) << "\":" << numToJson(it->second);
        os << "}";
        std::cout << os.str() << std::endl;
    } else {
        std::ostringstream os;
        os << "[" << levelName(lv) << "] " << message;
        for (std::map<std::string, double>::const_iterator it = fields.begin();
             it != fields.end(); ++it)
            os << "  " << it->first << "=" << numToJson(it->second);
        std::cout << os.str() << std::endl;
    }
}

LogLevel parseLogLevel(const std::string& s) {
    std::string u;
    for (std::size_t i = 0; i < s.size(); ++i)
        u += static_cast<char>(std::toupper(static_cast<unsigned char>(s[i])));
    if (u == "DEBUG")   return LogLevel::Debug;
    if (u == "INFO")    return LogLevel::Info;
    if (u == "WARNING" || u == "WARN") return LogLevel::Warning;
    if (u == "ERROR")   return LogLevel::Error;
    if (u == "SILENT" || u == "NONE")  return LogLevel::Silent;
    return LogLevel::Info;
}

}  // namespace bf2d
