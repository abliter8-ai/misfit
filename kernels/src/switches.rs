//! switches.rs - the MISFIT_ environment switches, with TORC_ compatibility, read once. The first use takes every
//! variable at process start. Later environment changes cannot alter the run.
//! A program that fixes a switch for the code under it (the tuner trying a split, a benchmark
//! pinning the GPU's share) says so with `set`, before that code runs. SWITCHES.md lists every switch, and a test
//! (model/tests/switches.rs) keeps that list and the code in step.

use std::collections::HashMap;
use std::str::FromStr;
use std::sync::{OnceLock, RwLock};

fn all() -> &'static RwLock<HashMap<String, String>> {
    static ALL: OnceLock<RwLock<HashMap<String, String>>> = OnceLock::new();
    ALL.get_or_init(|| {
        // a value that is not Unicode counts as not set, as it always has
        RwLock::new(read_environment())
    })
}

/// Read branded variables first, then legacy variables. Internally the engine keeps the upstream TORC_ names so
/// model code, saved profiles, and wire-compatible tools remain unchanged.
fn read_environment() -> HashMap<String, String> {
    let raw: HashMap<String, String> = std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .filter(|(k, _)| k.starts_with("MISFIT_") || k.starts_with("TORC_"))
        .collect();
    normalize(raw)
}

fn normalize(raw: HashMap<String, String>) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for (name, value) in &raw {
        if let Some(suffix) = name.strip_prefix("MISFIT_") {
            let torc = format!("TORC_{suffix}");
            if !valid_name(&torc) {
                continue;
            }
            if let Some(legacy) = raw.get(&torc)
                && legacy != value
                && said_once(&torc)
            {
                eprintln!("switch conflict for {torc}: MISFIT_ takes precedence");
            }
            out.insert(torc, value.clone());
        }
    }
    for (name, value) in raw {
        if name.starts_with("TORC_") {
            out.entry(name).or_insert(value);
        }
    }
    out
}

fn key(name: &str) -> std::borrow::Cow<'_, str> {
    match name.strip_prefix("MISFIT_") {
        Some(suffix) => std::borrow::Cow::Owned(format!("TORC_{suffix}")),
        None => std::borrow::Cow::Borrowed(name),
    }
}

/// A switch's value, when it is set.
pub fn get(name: &str) -> Option<String> {
    all().read().unwrap().get(key(name).as_ref()).cloned()
}

/// Whether the switch is set, to anything.
pub fn given(name: &str) -> bool {
    all().read().unwrap().contains_key(key(name).as_ref())
}

/// Whether the switch is set to exactly `value`.
pub fn is(name: &str, value: &str) -> bool {
    all().read().unwrap().get(key(name).as_ref()).is_some_and(|v| v == value)
}

/// Whether the switch is set to 1.
pub fn on(name: &str) -> bool {
    is(name, "1")
}

/// The switch as a number, when it is set and reads as one.
pub fn num<T: FromStr>(name: &str) -> Option<T> {
    all().read().unwrap().get(key(name).as_ref()).and_then(|v| v.parse().ok())
}

/// num, saying so on stderr (once a switch) when the switch is set but does not read as a number. Such a value counts
/// as not set either way; without the line, TORC_CACHE_MB=32GB would quietly give the default cache.
pub fn num_or_say<T: FromStr>(name: &str) -> Option<T> {
    let v = get(name)?;
    let n = v.parse().ok();
    if n.is_none() && said_once(name) {
        let shown = if secret(name) { "(set)" } else { v.as_str() };
        eprintln!("{name}={shown} is not a number: ignored, as if it were not set");
    }
    n
}

/// True the first time it is asked about `name`, false every time after.
fn said_once(name: &str) -> bool {
    static SAID: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.iter().any(|s| s == name) {
        return false;
    }
    said.push(name.to_string());
    true
}

/// Whether a switch holds a secret (TORC_API_KEY, and any switch with KEY, SECRET or PASSWORD as a word of its name):
/// its value never goes into a log, since logs get pasted into bug reports.
fn secret(name: &str) -> bool {
    name.split('_').any(|w| matches!(w, "KEY" | "SECRET" | "PASS" | "PASSWORD"))
}

/// Every switch set, as NAME=value in name order, or "none". The programs print it when they start, so a log or a
/// bug report says what the run was given. Secret switches are omitted.
pub fn listed() -> String {
    let all = all().read().unwrap();
    let mut v: Vec<String> =
        all.iter().filter(|(k, _)| !secret(k) && valid_name(k)).map(|(k, x)| format!("{k}={x}")).collect();
    if v.is_empty() {
        return "none".to_string();
    }
    v.sort();
    v.join(" ")
}

fn valid_name(name: &str) -> bool {
    let Some(suffix) = name.strip_prefix("TORC_") else { return false };
    !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

/// The normalized switch snapshot for settings/profile consumers.
pub fn entries() -> Vec<(String, String)> {
    all()
        .read()
        .unwrap()
        .iter()
        .filter(|(k, _)| valid_name(k))
        .map(|(k, v)| (k.clone(), if secret(k) { "<key>".into() } else { v.clone() }))
        .collect()
}

/// Sets a switch for the rest of the run. For a program that fixes one for the code under it; call it before that
/// code first runs, since much of it reads its switches once and keeps the answer.
pub fn set(name: &str, value: &str) {
    let name = name.strip_prefix("MISFIT_").map_or_else(|| name.to_string(), |s| format!("TORC_{s}"));
    all().write().unwrap().insert(name, value.to_string());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_switch_reads_as_what_it_was_set_to() {
        assert!(!given("TORC_TEST_SWITCH") && get("TORC_TEST_SWITCH").is_none() && !on("TORC_TEST_SWITCH"));
        assert_eq!(num::<usize>("TORC_TEST_SWITCH"), None);
        set("TORC_TEST_SWITCH", "1");
        assert!(
            given("TORC_TEST_SWITCH")
                && on("TORC_TEST_SWITCH")
                && is("TORC_TEST_SWITCH", "1")
                && !is("TORC_TEST_SWITCH", "0")
        );
        assert_eq!(get("TORC_TEST_SWITCH").as_deref(), Some("1"));
        assert_eq!(num::<usize>("TORC_TEST_SWITCH"), Some(1));
        assert_eq!(num_or_say::<usize>("TORC_TEST_SWITCH"), Some(1));
        set("TORC_TEST_SWITCH", "fast");
        assert_eq!(num::<usize>("TORC_TEST_SWITCH"), None);
        // a word where a number belongs: the same answer as num, and the line is said once only
        assert_eq!(num_or_say::<usize>("TORC_TEST_SWITCH"), None);
        assert!(!said_once("TORC_TEST_SWITCH"), "num_or_say said it already");
        assert!(!on("TORC_TEST_SWITCH"));
        assert!(listed().split(' ').any(|s| s == "TORC_TEST_SWITCH=fast"), "{}", listed());
        set("TORC_TEST_API_KEY", "hunter2");
        assert!(!listed().contains("TORC_TEST_API_KEY"), "{}", listed());
        assert!(!listed().contains("hunter2"), "{}", listed());
        assert!(!entries().iter().any(|(_, v)| v == "hunter2"));
    }

    #[test]
    fn branded_environment_wins_without_exposing_values() {
        let raw = HashMap::from([
            ("TORC_BLOCK".to_string(), "512".to_string()),
            ("MISFIT_BLOCK".to_string(), "1024".to_string()),
            ("MISFIT_PIN".to_string(), "1".to_string()),
        ]);
        let got = normalize(raw);
        assert_eq!(got.get("TORC_BLOCK").map(String::as_str), Some("1024"));
        assert_eq!(got.get("TORC_PIN").map(String::as_str), Some("1"));
    }
}
