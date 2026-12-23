//! Putting names this tool did not choose into a terminal and into commands to paste.
//!
//! A file name on the hub is whatever its publisher typed: it can hold a quote, a `$(…)`,
//! an escape sequence that repaints the screen or a line break that forges a line of
//! output. [`shown`] is how such a name is printed, [`shell_arg`] how it goes in a command.

use std::borrow::Cow;

/// Whether a character changes how a terminal reads the text around it: control
/// characters, line separators, and the invisible ones that reorder or hide text.
fn is_unprintable(c: char) -> bool {
    c.is_control()
        || matches!(c,
            '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2060}'..='\u{2069}' | '\u{feff}')
}

/// `name` with every character a terminal would act on written as an escape.
pub fn shown(name: &str) -> Cow<'_, str> {
    if !name.contains(is_unprintable) {
        return Cow::Borrowed(name);
    }
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        if is_unprintable(c) {
            out.extend(c.escape_unicode());
        } else {
            out.push(c);
        }
    }
    Cow::Owned(out)
}

/// `arg` written as exactly one argument of a command the user will paste.
///
/// `None` when no quoting makes that safe: a control character acts on the terminal before
/// any shell reads the quotes around it.
pub fn shell_arg(arg: &str) -> Option<String> {
    quote(arg, cfg!(windows))
}

/// [`shell_arg`] for Windows shells or for the others.
///
/// Double quotes hold everywhere for text without a character one of the shells reads
/// inside them. Beyond that, POSIX shells and fish agree on single quotes with `'` and `\`
/// escaped outside. PowerShell and cmd agree on nothing, so there the name is refused.
fn quote(arg: &str, windows: bool) -> Option<String> {
    if arg.contains(is_unprintable) {
        return None;
    }
    let plain =
        |c: char| c.is_ascii_alphanumeric() || "_-./+:".contains(c) || (windows && c == '\\');
    if !arg.is_empty() && arg.chars().all(plain) {
        return Some(arg.to_string());
    }
    let read_inside = |c: char| match c {
        '\\' => !windows || arg.ends_with('\\'),
        '%' | '^' => windows,
        // PowerShell takes typographic quotes for quotes.
        '"' | '$' | '`' | '!' | '\u{201c}'..='\u{201f}' => true,
        _ => false,
    };
    if !arg.contains(read_inside) {
        return Some(format!("\"{arg}\""));
    }
    if windows {
        return None;
    }
    Some(format!(
        "'{}'",
        arg.replace('\\', "\u{0}")
            .replace('\'', "'\\''")
            .replace('\u{0}', "'\\\\'")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    const HOSTILE: [&str; 12] = [
        "café test; echo DEMO.gguf",
        "$(echo DEMO).gguf",
        "`echo DEMO`.gguf",
        "a\"; echo DEMO; \".gguf",
        "a'; echo DEMO; '.gguf",
        "a\\'; echo DEMO #.gguf",
        "ends with \\",
        "!echo && echo DEMO | cat > x",
        "~/x $HOME *?[a]{b,c}",
        "=ls",
        "",
        "“; echo DEMO; ”",
    ];

    #[cfg(unix)]
    #[test]
    fn a_quoted_name_reaches_the_program_as_one_unchanged_argument() {
        for arg in HOSTILE {
            let quoted = quote(arg, false).expect(arg);
            let out = std::process::Command::new("sh")
                .args(["-c", &format!("printf '[%s]' {quoted}")])
                .output()
                .expect("sh");
            assert_eq!(String::from_utf8_lossy(&out.stdout), format!("[{arg}]"));
        }
    }

    #[test]
    fn ordinary_names_are_left_as_they_are() {
        for name in ["org/Model-Q4_K_M.gguf", "refs/pr/1", "v1.0+b"] {
            assert_eq!(quote(name, false).as_deref(), Some(name));
            assert_eq!(quote(name, true).as_deref(), Some(name));
        }
        assert_eq!(quote("C:\\m\\x.gguf", true).unwrap(), "C:\\m\\x.gguf");
        assert_eq!(
            quote("C:\\m m\\x.gguf", true).unwrap(),
            "\"C:\\m m\\x.gguf\""
        );
    }

    #[test]
    fn where_windows_shells_disagree_the_name_is_refused() {
        for arg in ["a\"b", "$(id)", "a`b", "%PATH%", "a^b", "“x”", "a b\\"] {
            assert_eq!(quote(arg, true), None, "{arg}");
        }
        assert_eq!(quote("a & calc", true).unwrap(), "\"a & calc\"");
        assert_eq!(quote("it's", true).unwrap(), "\"it's\"");
    }

    #[test]
    fn a_control_character_is_refused_in_a_command_and_escaped_on_screen() {
        for arg in [
            "a\nb",
            "a\u{1b}[2Jb",
            "a\rb",
            "a\u{9b}b",
            "a\u{202e}b",
            "a\u{0}b",
        ] {
            assert_eq!(quote(arg, false), None, "{arg:?}");
            assert_eq!(quote(arg, true), None, "{arg:?}");
        }
        assert_eq!(shown("a\n\u{1b}[2Jé"), "a\\u{a}\\u{1b}[2Jé");
        assert_eq!(shown("café \"x\""), "café \"x\"");
    }
}
