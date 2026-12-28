//! MISFIT updater compatibility surface.
//!
//! Branded builds do not contact or install from the upstream ToRc release feed.
//! Keep these calls so legacy settings and renderer clients receive a clear result.

use serde_json::{Value, json};

const DISABLED: &str = "MISFIT updates are disabled until a signed MISFIT feed and rollback path are available";

pub fn disabled() -> Value {
    json!({"ok": false, "disabled": true, "error": DISABLED})
}

#[cfg(test)]
mod tests {
    #[test]
    fn upstream_update_is_never_enabled() {
        let r = super::disabled();
        assert_eq!(r["disabled"], true);
        assert_eq!(r["ok"], false);
    }
}
