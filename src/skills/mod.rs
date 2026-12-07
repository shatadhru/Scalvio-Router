use crate::planner::{slicer, strip_environment_details};
use serde_json::{json, Value};

pub const MAX_SELECTED_SKILLS: usize = 2;

/// Tiny ~60-token skill index exposed to Gemini Planner so it selects only 0-2 needed skills.
pub const SKILL_INDEX_PROMPT: &str = "Available skills (select 0-2 max in `skills`, or [] for trivial/CLI): \
impeccable (UI/UX hierarchy, typography, spacing, contrast, a11y, anti-slop polish), \
modern-web-guidance (HTML/CSS/DOM, <dialog>/Popover, Grid/Container Queries, CWV LCP/INP/CLS, native Web APIs), \
superpower (read-before-edit, root-cause debug, TDD/verify-first, surgical diffs), \
gstack (paranoid review, edge cases, race conditions, N+1, security/validation).";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Skill {
    Impeccable,
    ModernWebGuidance,
    Superpower,
    Gstack,
}

impl Skill {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Impeccable => "impeccable",
            Self::ModernWebGuidance => "modern-web-guidance",
            Self::Superpower => "superpower",
            Self::Gstack => "gstack",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "impeccable" => Some(Self::Impeccable),
            "modern-web-guidance" | "modern_web_guidance" | "modern-web" => {
                Some(Self::ModernWebGuidance)
            }
            "superpower" | "superpowers" => Some(Self::Superpower),
            "gstack" => Some(Self::Gstack),
            _ => None,
        }
    }

    pub fn card(self) -> &'static str {
        match self {
            Self::Impeccable => {
                "[Skill: impeccable]\n\
                 - Enforce clear visual hierarchy (1 primary focal point, restrained palette, consistent 4/8px spacing).\n\
                 - Typography: legible scale, >=1.45 body line-height, 45-75ch measure, tabular numerals for data.\n\
                 - Contrast & A11y: >=4.5:1 text contrast, visible :focus-visible rings, semantic landmarks, >=44px touch targets.\n\
                 - Anti-slop: avoid generic card grids, gratuitous gradients/glows, and placeholder copy; align edges and states (hover/focus/disabled/empty/error)."
            }
            Self::ModernWebGuidance => {
                "[Skill: modern-web-guidance]\n\
                 - Prefer native platform APIs over heavy deps: <dialog> for modals, Popover API (`popover`), <details>, native form validation & `autocomplete`.\n\
                 - Modern CSS: Grid/Subgrid, Container Queries (`@container`), `:has()`, logical properties, `dvh`/`svh`, CSS Scroll-driven or View Transitions where supported.\n\
                 - Core Web Vitals: reserve media aspect-ratio/dimensions (CLS=0), `fetchpriority=\"high\"` on LCP hero, `content-visibility: auto` for long lists, minimize main-thread JS (INP).\n\
                 - Security & Dates: sanitize untrusted HTML, `Intl`/timezone-aware formatting."
            }
            Self::Superpower => {
                "[Skill: superpower]\n\
                 - Read-before-edit: if target files are not in context, call `read_file`/`search_files`/`list_files` first; never guess symbols or paths.\n\
                 - Root-cause first: trace actual failure/call path before patching symptoms.\n\
                 - Surgical edits: prefer `apply_diff` over full-file rewrites; keep diffs minimal and convention-matched.\n\
                 - Verify-first: include/run tests, typecheck, or build checks; report concisely with concrete evidence."
            }
            Self::Gstack => {
                "[Skill: gstack]\n\
                 - Audit every boundary: empty/null inputs, UTF-8 char boundaries, integer overflow, off-by-one, and error paths.\n\
                 - Concurrency & perf: check race conditions, lock ordering, timeouts, resource leaks, and N+1 queries.\n\
                 - Security: validate/sanitize untrusted input, enforce auth/authz checks, prevent injection, never log or leak secrets.\n\
                 - Fail loudly or degrade safely with explicit context; never swallow errors silently."
            }
        }
    }
}

pub fn parse_skills_list(names: &[String]) -> Vec<Skill> {
    let mut out = Vec::with_capacity(MAX_SELECTED_SKILLS);
    for name in names {
        if let Some(skill) = Skill::from_name(name) {
            if !out.contains(&skill) {
                out.push(skill);
                if out.len() >= MAX_SELECTED_SKILLS {
                    break;
                }
            }
        }
    }
    out
}

/// Zero-token heuristic skill selector for Fast-Path.
/// Returns at most 2 skills, or `[]` for trivial/CLI/scaffold commands.
pub fn select_skills_heuristic(prompt: &str, file_hints: &[String]) -> Vec<Skill> {
    let lower = prompt.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return Vec::new();
    }

    let has_frontend_file = file_hints.iter().any(|f| {
        let lf = f.to_ascii_lowercase();
        lf.ends_with(".tsx")
            || lf.ends_with(".jsx")
            || lf.ends_with(".css")
            || lf.ends_with(".scss")
            || lf.ends_with(".html")
            || lf.ends_with(".vue")
            || lf.ends_with(".svelte")
    });

    let frontend_web_kw = contains_any(
        &lower,
        &[
            "html",
            "css",
            "tailwind",
            "react",
            "next.js",
            "nextjs",
            "modal",
            "dialog",
            "popover",
            "lcp",
            "cls",
            "inp",
            "web vitals",
            "grid",
            "container query",
            "view transition",
            "responsive",
            "landing page",
            "frontend",
            "component",
            "form",
            "dom",
        ],
    );

    let ui_polish_kw = contains_any(
        &lower,
        &[
            "ui",
            "ux",
            "design",
            "layout",
            "styling",
            "style",
            "typography",
            "contrast",
            "spacing",
            "accessibility",
            "a11y",
            "aria",
            "polish",
            "redesign",
            "dashboard",
            "button",
            "navbar",
            "hero",
        ],
    );

    let review_audit_kw = contains_any(
        &lower,
        &[
            "review",
            "audit",
            "security",
            "vulnerability",
            "race condition",
            "race conditions",
            "deadlock",
            "n+1",
            "injection",
            "xss",
            "csrf",
            "sanitize",
            "validation",
            "edge case",
            "edge cases",
            "concurrency",
            "paranoid",
        ],
    );

    let engineering_kw = contains_any(
        &lower,
        &[
            "debug",
            "fix",
            "bug",
            "bugs",
            "error",
            "errors",
            "panic",
            "panics",
            "crash",
            "crashes",
            "fail",
            "fails",
            "refactor",
            "implement",
            "test",
            "tests",
            "tdd",
            "trace",
            "investigate",
            "root cause",
        ],
    );

    // Trivial CLI / file-op / simple status commands need zero skill overhead.
    let trivial_cli_kw = contains_any(
        &lower,
        &[
            "git status",
            "git diff",
            "git log",
            "npm install",
            "pnpm install",
            "yarn install",
            "cargo check",
            "cargo build",
            "cargo test",
            "ls",
            "mkdir",
            "pwd",
            "typo",
            "rename",
        ],
    );

    if trivial_cli_kw && !has_frontend_file && !frontend_web_kw && !ui_polish_kw && !review_audit_kw
    {
        return Vec::new();
    }

    let mut selected = Vec::with_capacity(MAX_SELECTED_SKILLS);

    if has_frontend_file || frontend_web_kw {
        push_unique(&mut selected, Skill::ModernWebGuidance);
    }
    if ui_polish_kw || (has_frontend_file && selected.len() < MAX_SELECTED_SKILLS) {
        push_unique(&mut selected, Skill::Impeccable);
    }
    if review_audit_kw {
        push_unique(&mut selected, Skill::Gstack);
    }
    if engineering_kw && selected.len() < MAX_SELECTED_SKILLS {
        push_unique(&mut selected, Skill::Superpower);
    }

    selected.truncate(MAX_SELECTED_SKILLS);
    selected
}

pub fn select_skills_for_payload(payload: &Value) -> Vec<Skill> {
    let Some(messages) = payload.get("messages").and_then(Value::as_array) else {
        return Vec::new();
    };

    // Do not inject extra skill cards on tool-result continuation turns.
    if let Some(last) = messages.last() {
        let role = last.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "tool"
            || (role == "assistant"
                && last
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .is_some_and(|a| !a.is_empty()))
        {
            return Vec::new();
        }
    }

    let last_user_clean = messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .and_then(slicer::message_text)
        .map(|s| strip_environment_details(&s))
        .unwrap_or_default();

    let user_msg = [json!({ "role": "user", "content": last_user_clean })];
    let file_hints = slicer::extract_file_mentions(&user_msg);

    select_skills_heuristic(&last_user_clean, &file_hints)
}

pub fn render_selected_skills(skills: &[Skill]) -> String {
    if skills.is_empty() {
        return String::new();
    }
    let mut out = String::from("[KiloRouter Skills]\n");
    for (idx, skill) in skills.iter().take(MAX_SELECTED_SKILLS).enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(skill.card());
    }
    out
}

pub fn inject_skills_into_payload(payload: &mut Value, skills: &[Skill]) {
    let rendered = render_selected_skills(skills);
    if rendered.is_empty() {
        return;
    }
    let Some(messages) = payload.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };

    if let Some(sys_msg) = messages
        .iter_mut()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("system"))
    {
        if let Some(existing) = slicer::message_text(sys_msg) {
            if existing.contains("[KiloRouter Skills]") {
                return;
            }
            if let Some(obj) = sys_msg.as_object_mut() {
                obj.insert(
                    "content".to_string(),
                    Value::String(format!("{existing}\n\n{rendered}")),
                );
                return;
            }
        }
    }

    messages.insert(
        0,
        json!({
            "role": "system",
            "content": rendered
        }),
    );
}

fn push_unique(vec: &mut Vec<Skill>, skill: Skill) {
    if !vec.contains(&skill) && vec.len() < MAX_SELECTED_SKILLS {
        vec.push(skill);
    }
}

fn contains_any(haystack: &str, keywords: &[&str]) -> bool {
    keywords.iter().any(|kw| contains_word_phrase(haystack, kw))
}

fn contains_word_phrase(haystack: &str, phrase: &str) -> bool {
    if phrase.is_empty() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(rel_idx) = haystack[start..].find(phrase) {
        let idx = start + rel_idx;
        let end = idx + phrase.len();
        let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        let step = haystack[idx..].chars().next().map_or(1, char::len_utf8);
        start = idx + step;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heuristic_selects_frontend_skills_and_caps_at_two() {
        let skills = select_skills_heuristic(
            "Build a responsive modal dialog with better typography and contrast",
            &["src/components/Modal.tsx".to_string()],
        );
        assert_eq!(skills, vec![Skill::ModernWebGuidance, Skill::Impeccable]);
        assert!(skills.len() <= MAX_SELECTED_SKILLS);
    }

    #[test]
    fn heuristic_selects_backend_debug_and_review_skills() {
        let skills = select_skills_heuristic(
            "Audit src/auth.rs for race condition and security validation bugs",
            &["src/auth.rs".to_string()],
        );
        assert!(skills.contains(&Skill::Gstack));
        assert!(skills.contains(&Skill::Superpower));
        assert_eq!(skills.len(), 2);
    }

    #[test]
    fn heuristic_returns_empty_for_trivial_cli_commands() {
        assert!(select_skills_heuristic("run cargo test", &[]).is_empty());
        assert!(select_skills_heuristic("git status", &[]).is_empty());
        assert!(select_skills_heuristic("npm install", &[]).is_empty());
        assert!(select_skills_heuristic("ls", &[]).is_empty());
        assert!(select_skills_heuristic("mkdir dist", &[]).is_empty());
        assert!(select_skills_heuristic("fix typo in README.md", &["README.md".into()]).is_empty());
    }

    #[test]
    fn heuristic_avoids_substring_false_positives_on_backend_prompts() {
        // "random", "domain", "formatter", "build" must NOT trigger "dom", "form", or "ui".
        let skills = select_skills_heuristic(
            "Fix bug in random domain formatter and build input parser",
            &["src/formatter.rs".to_string()],
        );
        assert_eq!(skills, vec![Skill::Superpower]);
    }

    #[test]
    fn render_only_selected_skills_and_injects_into_payload() {
        let rendered = render_selected_skills(&[Skill::Superpower]);
        assert!(rendered.contains("[Skill: superpower]"));
        assert!(!rendered.contains("[Skill: impeccable]"));
        assert!(!rendered.contains("[Skill: gstack]"));
        assert!(!rendered.contains("[Skill: modern-web-guidance]"));

        let mut payload = json!({
            "model": "kilorouter-auto",
            "messages": [
                {"role": "system", "content": "Base prompt."},
                {"role": "user", "content": "Debug panic in src/main.rs"}
            ]
        });
        let selected = select_skills_for_payload(&payload);
        assert_eq!(selected, vec![Skill::Superpower]);
        inject_skills_into_payload(&mut payload, &selected);
        let sys = payload["messages"][0]["content"].as_str().unwrap();
        assert!(sys.contains("Base prompt."));
        assert!(sys.contains("[Skill: superpower]"));
        assert!(!sys.contains("[Skill: impeccable]"));
    }
}
