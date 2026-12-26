use std::sync::OnceLock;

use serde_json::Value;

static EN_BUNDLE: OnceLock<Value> = OnceLock::new();

fn bundle() -> &'static Value {
    EN_BUNDLE.get_or_init(|| {
        let raw = include_str!("../locales/en.json");
        serde_json::from_str(raw).expect("locales/en.json must be valid JSON")
    })
}

/// Resolve a dotted localization key (e.g. `"search.placeholder"`) from `locales/en.json`.
pub fn t(key: &str) -> &'static str {
    let mut cur = bundle();
    for part in key.split('.') {
        match cur.get(part) {
            Some(next) => cur = next,
            None => return "",
        }
    }
    cur.as_str().unwrap_or("")
}

/// Render the minimal preview page HTML with all user-facing strings resolved from `locales/en.json`.
pub fn t_count(key: &str, count: usize) -> String {
    t(key).replace("{count}", &count.to_string())
}
