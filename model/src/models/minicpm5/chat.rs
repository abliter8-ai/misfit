//! chat.rs - MiniCPM5 (`minicpm5_moe`) chat format: ChatML with XML `<function name="..."><param name="...">`
//! tool calls (including optional CDATA wrapping) and `<think>` preservation across turns.

use crate::chat::format::{props, text_of, text_of_pics, tojson, tool_answers, value};
use crate::serve::Call;
use serde_json::{Map, Value};

/// The special tokens a MiniCPM5 tool call sits between (`<function` = 18, `</function>` = 19).
pub const CALL_TAGS: (&str, &str) = ("<function", "</function>");

const TOOL_CALL_RULES: &str = "\n</tools>\n\nTool usage guidelines:\n\
- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any \
<function ... </function>.\n\
- When calling a function, return an XML object within <function ... </function> using:\n\
<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n\
- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: \
<param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";

/// Formats a MiniCPM5 tool call in the model's XML dialect.
fn fmt_call(c: &Value) -> String {
    let f = if c.get("function").is_some() { &c["function"] } else { c };
    let name = f["name"].as_str().unwrap_or("");
    let mut out = format!("<function name=\"{name}\">");
    let args = match &f["arguments"] {
        Value::String(a) => serde_json::from_str::<Value>(a).unwrap_or(Value::Null),
        v => v.clone(),
    };
    if let Value::Object(o) = args {
        for (k, v) in o {
            out += &format!("<param name=\"{k}\">");
            let s = match v {
                Value::String(x) => x,
                other => tojson(&other),
            };
            if s.contains('<') || s.contains('&') || s.contains('\n') {
                out += &format!("<![CDATA[{s}]]>");
            } else {
                out += &s;
            }
            out += "</param>";
        }
    }
    out += "</function>";
    out
}

/// Renders messages and tool definitions to MiniCPM5's ChatML prompt (without `<s>`, which `Tokenizer::bos` adds).
pub fn prompt(msgs: &[Value], tools: &[Value]) -> String {
    let mut s = String::new();
    let mut i = 0;
    if !tools.is_empty() {
        let mut defs = String::from(
            "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>",
        );
        for t in tools {
            defs += "\n";
            defs += &tojson(t);
        }
        defs += TOOL_CALL_RULES;
        s += "<|im_start|>system\n";
        if msgs.first().is_some_and(|m| matches!(m["role"].as_str(), Some("system" | "developer"))) {
            let sys = text_of(&msgs[0]);
            if sys.contains("<tool_def_sep>") {
                s += &sys.replace("<tool_def_sep>", &defs);
            } else if sys.is_empty() {
                s += &defs;
            } else {
                s += &sys;
                s += "\n\n";
                s += &defs;
            }
            i = 1;
        } else {
            s += &defs;
        }
        s += "<|im_end|>\n";
    } else if msgs.first().is_some_and(|m| matches!(m["role"].as_str(), Some("system" | "developer"))) {
        s += &format!("<|im_start|>system\n{}<|im_end|>\n", text_of(&msgs[0]));
        i = 1;
    }

    while i < msgs.len() {
        let m = &msgs[i];
        let role = match m["role"].as_str().unwrap_or("user") {
            "developer" => "system",
            r => r,
        };
        if role == "tool" {
            let body = tool_answers(msgs, &mut i, text_of_pics);
            s += &format!("<|im_start|>user\n{body}<|im_end|>\n");
            continue;
        }
        if role == "assistant" {
            let raw = text_of_pics(m);
            let mut reasoning = m["reasoning_content"]
                .as_str()
                .or_else(|| m["reasoning"].as_str())
                .unwrap_or("")
                .to_string();
            let mut content = raw.clone();
            if reasoning.is_empty()
                && let Some((head, tail)) = content.split_once("</think>")
            {
                reasoning = head.trim_end_matches('\n').rsplit("<think>").next().unwrap_or("").trim_start_matches('\n').to_string();
                content = tail.trim_start_matches('\n').to_string();
            }
            let body = if !reasoning.is_empty() {
                format!(
                    "<think>\n{}\n</think>\n\n{}",
                    reasoning.trim_matches('\n'),
                    content.trim_start_matches('\n')
                )
            } else if !content.contains("<think>") && !content.contains("</think>") {
                format!("<think>\n\n</think>\n\n{}", content.trim_start_matches('\n'))
            } else {
                content
            };
            let mut full = body;
            if let Some(tcs) = m["tool_calls"].as_array() {
                for (k, c) in tcs.iter().enumerate() {
                    if (k == 0 && !full.is_empty()) || k > 0 {
                        full += "\n";
                    }
                    full += &fmt_call(c);
                }
            }
            s += &format!("<|im_start|>assistant\n{full}<|im_end|>\n");
            i += 1;
            continue;
        }
        s += &format!("<|im_start|>{role}\n{}<|im_end|>\n", text_of_pics(m));
        i += 1;
    }
    s + "<|im_start|>assistant\n"
}

/// Parses MiniCPM5 `<function name="NAME"><param name="K">V</param></function>` bodies captured between `CALL_TAGS`.
pub fn read(bodies: &[String], tools: &[Value]) -> Vec<Call> {
    bodies
        .iter()
        .filter_map(|b| {
            let n0 = b.find("name=\"")? + 6;
            let n1 = n0 + b[n0..].find('"')?;
            let name = &b[n0..n1];
            let gt = n1 + b[n1..].find('>')?;
            let props = props(tools, name);
            let mut args = Map::new();
            let mut p = gt + 1;
            while let Some(off) = b[p..].find("<param") {
                let tag_start = p + off + 6;
                let Some(k0) = b[tag_start..].find("name=\"").map(|x| tag_start + x + 6) else { break };
                let Some(k1) = b[k0..].find('"').map(|x| k0 + x) else { break };
                let Some(pgt) = b[k1..].find('>').map(|x| k1 + x) else { break };
                let v0 = pgt + 1;
                let Some(ve) = b[v0..].find("</param>").map(|x| v0 + x) else { break };
                p = ve + 8;
                let raw = &b[v0..ve];
                let v = raw.strip_prefix("<![CDATA[").and_then(|x| x.strip_suffix("]]>")).unwrap_or(raw);
                let key = &b[k0..k1];
                args.insert(key.to_string(), value(props, key, v));
            }
            Some(Call { name: name.to_string(), args })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::format::fixtures::typed_tools;
    use crate::serve::tool_calls;
    use serde_json::json;

    #[test]
    fn minicpm5_xml_calls_and_cdata_parse() {
        let bodies = vec![
            r#" name="Read"><param name="path">a/b.txt</param>"#.to_string(),
            r#" name="Write"><param name="path">x.rs</param><param name="text"><![CDATA[fn main() {
    println!("a < b && c");
}]]></param>"#
                .to_string(),
            r#" name="calc"><param name="n">42</param><param name="opts">{"a":1}</param>"#.to_string(),
            r#" name="now">"#.to_string(),
        ];
        let got = tool_calls(&read(&bodies, &typed_tools()));
        assert_eq!(got.as_array().unwrap().len(), 4);
        assert_eq!(got[0]["function"]["name"], "Read");
        assert_eq!(got[0]["function"]["arguments"], r#"{"path":"a/b.txt"}"#);
        assert_eq!(got[1]["function"]["name"], "Write");
        assert_eq!(
            serde_json::from_str::<Value>(got[1]["function"]["arguments"].as_str().unwrap()).unwrap(),
            json!({"path": "x.rs", "text": "fn main() {\n    println!(\"a < b && c\");\n}"})
        );
        assert_eq!(got[2]["function"]["name"], "calc");
        assert_eq!(got[2]["function"]["arguments"], r#"{"n":42,"opts":{"a":1}}"#);
        assert_eq!(got[3]["function"]["name"], "now");
        assert_eq!(got[3]["function"]["arguments"], "{}");
    }
}
