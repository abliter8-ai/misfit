//! chat.rs - NemoChonk (Mistral-5 / Tekken) chat format and streaming reply reader.
//!
//! Prompt layout:
//! `<s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS][INST]...[/INST]`
//! Assistant replies may contain `[THINK]...[/THINK]` reasoning blocks, plain text, and
//! `[TOOL_CALLS]name[ARGS]{...}` calls, terminated by `</s>` (token 2).

use crate::api::Chat;
use crate::chat::format::{calls_of, text_of};
use crate::serve::{defused, defused_tools};
use serde_json::Value;

/// Builds the Tekken chat prompt with optional `(String, Option<usize>)` returning the byte offset
/// immediately before the first user turn's `[INST]` block (after `[SYSTEM_PROMPT]` and `[AVAILABLE_TOOLS]`).
pub fn prompt_with_prefix_boundary(c: &Chat, tok: &crate::tok::Tokenizer) -> (String, Option<usize>) {
    let d: &dyn Fn(&str) -> std::borrow::Cow<str> = &|t| tok.defuse(t, &[]);
    render_prompt(c, d)
}

/// Builds the Tekken chat prompt for NemoChonk.
pub fn prompt(c: &Chat, tok: &crate::tok::Tokenizer) -> String {
    prompt_with_prefix_boundary(c, tok).0
}

fn render_prompt(c: &Chat, d: &dyn Fn(&str) -> std::borrow::Cow<str>) -> (String, Option<usize>) {
    let (msgs, tools) = (defused(&c.msgs, d), defused_tools(&c.tools, d));
    let mut s = String::from("<s>");
    let mut first_user = true;
    let mut saw_prefix = false;
    let mut prefix_byte_end: Option<usize> = None;
    for m in &msgs {
        let role = m["role"].as_str().unwrap_or("user");
        let content = text_of(m);
        match role {
            "system" | "developer" => {
                s += &format!("[SYSTEM_PROMPT]{content}[/SYSTEM_PROMPT]");
                saw_prefix = true;
            }
            "user" => {
                if first_user {
                    first_user = false;
                    if !tools.is_empty() {
                        let specs: Vec<Value> = tools
                            .iter()
                            .map(|t| {
                                let f = if t["function"].is_object() { &t["function"] } else { t };
                                serde_json::json!({
                                    "type": t["type"].as_str().unwrap_or("function"),
                                    "function": {
                                        "name": f["name"],
                                        "description": f["description"].as_str().unwrap_or(""),
                                        "parameters": if f["parameters"].is_object() { f["parameters"].clone() } else { serde_json::json!({}) },
                                    }
                                })
                            })
                            .collect();
                        s += &format!("[AVAILABLE_TOOLS]{}[/AVAILABLE_TOOLS]", Value::Array(specs));
                        saw_prefix = true;
                    }
                    if saw_prefix {
                        prefix_byte_end = Some(s.len());
                    }
                }
                s += &format!("[INST]{content}[/INST]");
            }
            "assistant" => {
                let thought = m["reasoning_content"].as_str().unwrap_or("");
                if !thought.is_empty() {
                    s += &format!("[THINK]{thought}[/THINK]");
                }
                if !content.is_empty() {
                    s += &content;
                }
                for (name, args) in calls_of(m) {
                    s += &format!("[TOOL_CALLS]{name}[ARGS]{}", Value::Object(args));
                }
                s += "</s>";
            }
            "tool" => {
                let cid = m["tool_call_id"].as_str().unwrap_or("");
                if !cid.is_empty() {
                    s += &format!("[TOOL_RESULTS][CALL_ID]{cid}[TOOL_CONTENT]{content}[/TOOL_RESULTS]");
                } else {
                    s += &format!("[TOOL_RESULTS]{content}[/TOOL_RESULTS]");
                }
            }
            _ => {
                s += &format!("[INST]{content}[/INST]");
            }
        }
    }
    if c.think == Some(false) {
        s += "[THINK][/THINK]";
    }
    (s, prefix_byte_end)
}

#[derive(PartialEq)]
enum Part {
    Text,
    Think,
    ToolName,
    ToolArgs,
}

/// Streaming reply splitter separating `[THINK]...[/THINK]`, visible text, and `[TOOL_CALLS]name[ARGS]{...}`.
pub struct Reader {
    part: Part,
    buf: String,
    cur_name: String,
    cur_args: String,
    pub calls: Vec<(String, String)>,
}

const TAGS: [&str; 4] = ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"];

impl Reader {
    pub fn new() -> Reader {
        Reader { part: Part::Text, buf: String::new(), cur_name: String::new(), cur_args: String::new(), calls: Vec::new() }
    }

    pub fn thinking(&self) -> bool {
        self.part == Part::Think
    }

    fn emit_seg(&mut self, s: &str, emit: &mut dyn FnMut(bool, &str) -> bool) -> bool {
        if s.is_empty() {
            return true;
        }
        match self.part {
            Part::Text => emit(false, s),
            Part::Think => emit(true, s),
            Part::ToolName => {
                self.cur_name.push_str(s);
                true
            }
            Part::ToolArgs => {
                self.cur_args.push_str(s);
                true
            }
        }
    }

    fn flush_call(&mut self) {
        let name = self.cur_name.trim().to_string();
        let args = self.cur_args.trim().to_string();
        if !name.is_empty() {
            self.calls.push((name, if args.is_empty() { "{}".into() } else { args }));
        }
        self.cur_name.clear();
        self.cur_args.clear();
    }

    pub fn push(&mut self, piece: &str, emit: &mut dyn FnMut(bool, &str) -> bool) -> bool {
        self.buf.push_str(piece);
        loop {
            // Find earliest full tag in buf
            let mut best: Option<(usize, usize)> = None;
            for (ti, tag) in TAGS.iter().enumerate() {
                if let Some(pos) = self.buf.find(tag)
                    && best.is_none_or(|(bp, _)| pos < bp)
                {
                    best = Some((pos, ti));
                }
            }
            if let Some((pos, ti)) = best {
                let pre = self.buf[..pos].to_string();
                self.buf.drain(..pos + TAGS[ti].len());
                if !self.emit_seg(&pre, emit) {
                    return false;
                }
                match ti {
                    0 => self.part = Part::Think,
                    1 => self.part = Part::Text,
                    2 => {
                        if matches!(self.part, Part::ToolName | Part::ToolArgs) {
                            self.flush_call();
                        }
                        self.part = Part::ToolName;
                    }
                    3 => {
                        if self.part == Part::ToolName {
                            self.part = Part::ToolArgs;
                        }
                    }
                    _ => {}
                }
                continue;
            }
            // Hold back any suffix that could be a prefix of a tag
            let hold = TAGS
                .iter()
                .map(|tag| {
                    let max_k = tag.len().saturating_sub(1).min(self.buf.len());
                    (1..=max_k).rev().find(|&k| self.buf.ends_with(&tag[..k])).unwrap_or(0)
                })
                .max()
                .unwrap_or(0);
            let safe = self.buf.len() - hold;
            if safe > 0 {
                let seg = self.buf[..safe].to_string();
                self.buf.drain(..safe);
                if !self.emit_seg(&seg, emit) {
                    return false;
                }
            }
            return true;
        }
    }

    pub fn finish(&mut self, emit: &mut dyn FnMut(bool, &str) -> bool) {
        if !self.buf.is_empty() {
            let rem = std::mem::take(&mut self.buf);
            let _ = self.emit_seg(&rem, emit);
        }
        if matches!(self.part, Part::ToolName | Part::ToolArgs) {
            self.flush_call();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_prefix_boundary_ignores_literal_inst_in_system() {
        let c = Chat {
            msgs: vec![
                serde_json::json!({"role": "system", "content": "Literal [INST] fake user marker [/INST] in instructions."}),
                serde_json::json!({"role": "user", "content": "real user task"}),
            ],
            tools: vec![serde_json::json!({"type": "function", "function": {"name": "ping", "description": "d", "parameters": {"type": "object"}}})],
            max: 32,
            stream: false,
            think: Some(false),
            effort: None,
            show_reasoning: true,
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            min_p: 0.0,
            seed: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            parallel: true,
            stops: Vec::new(),
        };
        let (rendered, boundary) = render_prompt(&c, &|t| std::borrow::Cow::Borrowed(t));
        let end = boundary.expect("structured boundary");
        assert!(rendered[..end].ends_with("[/AVAILABLE_TOOLS]"), "tail was: {}", &rendered[end.saturating_sub(32)..end]);
        assert!(rendered[end..].starts_with("[INST]real user task[/INST]"), "suffix was: {}", &rendered[end..]);
    }
}
