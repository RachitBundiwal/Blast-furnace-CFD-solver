// -----------------------------------------------------------------------------
//  Logging.hpp -- structured (JSON-lines) logging on stdout.
//
//  Same contract as the Python logging_config: one JSON object per line,
//  suitable for ingestion by Cloud Logging / ELK / Datadog, with no exception
//  detail exposed unless debug mode is on.
// -----------------------------------------------------------------------------
#pragma once

#include <map>
#include <string>

namespace bf2d {

enum class LogLevel { Debug = 0, Info, Warning, Error, Silent };

class Logger {
public:
    static Logger& instance();

    void setLevel(LogLevel lv)      { level_ = lv; }
    void setDebug(bool d)           { debug_ = d; }
    void setJson(bool j)            { json_ = j; }
    LogLevel level() const          { return level_; }
    bool debug() const              { return debug_; }

    void log(LogLevel lv, const std::string& message,
             const std::map<std::string, double>& fields = {},
             const std::map<std::string, std::string>& text = {});

    void info (const std::string& m,
               const std::map<std::string, double>& f = {}) { log(LogLevel::Info, m, f); }
    void warn (const std::string& m,
               const std::map<std::string, double>& f = {}) { log(LogLevel::Warning, m, f); }
    void error(const std::string& m,
               const std::map<std::string, double>& f = {}) { log(LogLevel::Error, m, f); }

private:
    Logger() {}
    LogLevel level_ = LogLevel::Info;
    bool debug_ = false;
    bool json_  = true;
};

LogLevel parseLogLevel(const std::string& s);

// s escaped for use inside a JSON (or JavaScript) string literal.
std::string jsonEscape(const std::string& s);

}  // namespace bf2d
