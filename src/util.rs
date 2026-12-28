//! Shared helpers: Python-compatible JSON/string repr, .env loading, paths.

use std::path::PathBuf;

/// Escape non-ASCII characters as \uXXXX (Python json.dumps ensure_ascii=True).
pub fn escape_non_ascii_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if (c as u32) < 0x80 {
            out.push(c);
        } else {
            let mut buf = [0u16; 2];
            for unit in c.encode_utf16(&mut buf) {
                out.push_str(&format!("\\u{:04x}", unit));
            }
        }
    }
    out
}

/// Python `json.dumps(value, indent=2)` (ensure_ascii=True, ", " / ": " separators).
pub fn py_json_pretty(v: &serde_json::Value) -> String {
    let s = serde_json::to_string_pretty(v).unwrap_or_else(|_| "null".to_string());
    escape_non_ascii_json(&s)
}

/// Python `repr()` of a string (single quotes unless it contains ' and no ").
pub fn py_str_repr(s: &str) -> String {
    let use_double = s.contains('\'') && !s.contains('"');
    let quote = if use_double { '"' } else { '\'' };
    let mut out = String::new();
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python `repr()` of a list of strings: ['a', 'b'].
pub fn py_list_repr(items: &[String]) -> String {
    let inner: Vec<String> = items.iter().map(|s| py_str_repr(s)).collect();
    format!("[{}]", inner.join(", "))
}

/// Truncate to at most `n` characters (code points, like Python slicing).
pub fn truncate_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// HTML escape used by the reports (`&`, `<`, `>` only — same as Python `_escape`).
pub fn html_escape_basic(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Python `datetime.now(timezone.utc).isoformat()` → "YYYY-MM-DDTHH:MM:SS.ffffff+00:00".
pub fn utc_now_iso() -> String {
    let now = chrono::Utc::now();
    let micros = now.timestamp_subsec_micros();
    let base = now.format("%Y-%m-%dT%H:%M:%S").to_string();
    if micros == 0 {
        format!("{base}+00:00")
    } else {
        format!("{base}.{micros:06}+00:00")
    }
}

/// Home directory (USERPROFILE on Windows, HOME elsewhere).
pub fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
}

/// Minimal python-dotenv `load_dotenv()` port: load `KEY=VALUE` pairs from `.env`
/// in the current directory; existing environment variables are NOT overwritten.
/// Returns the number of variables set.
pub fn load_dotenv() -> usize {
    let mut loaded = 0;
    let candidates = [".env"];
    for cand in candidates {
        let Ok(text) = std::fs::read_to_string(cand) else {
            continue;
        };
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let line = line.strip_prefix("export ").unwrap_or(line).trim();
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            let key = key.trim();
            if key.is_empty() || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                continue;
            }
            let mut val = value.trim().to_string();
            // strip matching quotes
            if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
                || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
            {
                val = val[1..val.len() - 1].to_string();
            }
            // ignore inline comments for unquoted values
            if let Some(idx) = val.find(" #") {
                val = val[..idx].trim_end().to_string();
            }
            if std::env::var_os(key).is_none() {
                std::env::set_var(key, val);
                loaded += 1;
            }
        }
        break;
    }
    loaded
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_escape_non_ascii() {
        assert_eq!(escape_non_ascii_json("a\u{2014}b"), "a\\u2014b");
        assert_eq!(escape_non_ascii_json("plain"), "plain");
        // surrogate pair for U+1F600
        assert_eq!(escape_non_ascii_json("\u{1F600}"), "\\ud83d\\ude00");
    }

    #[test]
    fn test_py_json_pretty_matches_python_style() {
        let v = serde_json::json!([{"a": 1, "b": "x\u{2014}y"}]);
        let s = py_json_pretty(&v);
        assert!(s.contains("\n  {\n    \"a\": 1,"));
        assert!(s.contains("\"b\": \"x\\u2014y\""));
    }

    #[test]
    fn test_html_escape_basic() {
        assert_eq!(html_escape_basic("<a href=\"x\">&</a>"), "&lt;a href=\"x\"&gt;&amp;&lt;/a&gt;");
    }

    #[test]
    fn test_py_str_repr() {
        assert_eq!(py_str_repr("abc"), "'abc'");
        assert_eq!(py_str_repr("it's"), "\"it's\"");
        assert_eq!(py_str_repr("a'b\"c"), "'a\\'b\"c'");
        assert_eq!(py_str_repr("a\nb"), "'a\\nb'");
    }
}

/// Mask API-key-shaped secrets before persisting/printing transcripts.
pub fn redact_secrets(text: &str) -> String {
    let mut out = text.to_string();
    let patterns: [(&str, &str); 8] = [
        (r"\bsk-ant-[A-Za-z0-9_\-]{8,}\b", "[REDACTED_KEY]"),
        (r"\bsk-[A-Za-z0-9_\-]{20,}\b", "[REDACTED_KEY]"),
        (r"\bAKIA[0-9A-Z]{16}\b", "[REDACTED_KEY]"),
        (r"\bgh[pousr]_[A-Za-z0-9]{20,}\b", "[REDACTED_KEY]"),
        (r"\bAIza[0-9A-Za-z_\-]{30,}\b", "[REDACTED_KEY]"),
        (r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=\-]{8,}", "$1 [REDACTED]"),
        (r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b", "[REDACTED_JWT]"),
        (r"(?i)\b(api[_-]?key|token|password|secret)(\s*[:=]\s*)(\S{8,})", "$1$2[REDACTED]"),
    ];
    for (pat, rep) in patterns {
        if let Ok(re) = regex::Regex::new(pat) {
            if re.is_match(&out) {
                out = re.replace_all(&out, rep).into_owned();
            }
        }
    }
    out
}

/// Make a string safe as a single filename component.
pub fn sanitize_filename(s: &str) -> String {
    let cleaned: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let cleaned = cleaned.trim_matches('.').to_string();
    if cleaned.is_empty() {
        "item".to_string()
    } else {
        truncate_chars(&cleaned, 80)
    }
}

#[cfg(test)]
mod v2_util_tests {
    use super::*;

    #[test]
    fn redacts_key_shapes() {
        let s = redact_secrets("key=sk-ant-api03-abcdefgh12345678 bearer abcdefgh12345678 token: abcdefgh12345678");
        assert!(!s.contains("sk-ant-api03-abcdefgh12345678"));
        assert!(!s.contains("abcdefgh12345678"));
        assert!(s.contains("[REDACTED_KEY]"));
        assert_eq!(redact_secrets("nothing secret here"), "nothing secret here");
    }

    #[test]
    fn sanitizes_filenames() {
        assert_eq!(sanitize_filename("read_file/v1:.."), "read_file_v1_");
        assert_eq!(sanitize_filename(""), "item");
        assert_eq!(sanitize_filename("a b/c"), "a_b_c");
    }
}
