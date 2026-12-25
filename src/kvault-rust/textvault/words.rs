//! How the text of a table is broken into words.
//!
//! The full-text tokenizer keeps a run of Chinese, Japanese or Korean characters as one
//! word. In a table with [`Words::Cjk`] the stored text carries a break beside each such
//! character, so that any part of a sentence is found; a query is broken the same way. A
//! text that has such breaks of its own keeps them: there, one more is stored.

use std::borrow::Cow;

const BREAK: char = '\u{200b}';

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Words {
    /// As the tokenizer has it: a run of CJK characters is one word.
    Plain,
    /// Each CJK character is a word of its own.
    Cjk,
}

fn is_cjk(c: char) -> bool {
    matches!(c,
        '\u{1100}'..='\u{11ff}'
        | '\u{3040}'..='\u{30ff}'
        | '\u{3130}'..='\u{318f}'
        | '\u{31f0}'..='\u{31ff}'
        | '\u{3400}'..='\u{4dbf}'
        | '\u{4e00}'..='\u{9fff}'
        | '\u{a960}'..='\u{a97f}'
        | '\u{ac00}'..='\u{d7ff}'
        | '\u{f900}'..='\u{faff}'
        | '\u{ff66}'..='\u{ff9f}'
        | '\u{20000}'..='\u{3ffff}')
}

impl Words {
    pub(crate) const DEFAULT: Self = Self::Cjk;

    pub(crate) fn from_name(name: &str) -> Option<Self> {
        match name {
            "plain" => Some(Self::Plain),
            "cjk" => Some(Self::Cjk),
            _ => None,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Cjk => "cjk",
        }
    }

    /// The stored form of a text or a query.
    pub(crate) fn split(self, text: &str) -> Cow<'_, str> {
        if self == Self::Plain || !text.contains(is_cjk) {
            return Cow::Borrowed(text);
        }
        Cow::Owned(with_breaks(text, Breaks::Add, |_| false))
    }

    /// The text behind its stored form.
    pub(crate) fn join(self, text: String) -> String {
        if self == Self::Plain || !text.contains(BREAK) {
            return text;
        }
        with_breaks(&text, Breaks::Remove, |_| false)
    }

    /// A piece of a stored text in which [`MARKS`] stand around what was found; `marks`
    /// take their place.
    #[cfg(feature = "python")]
    pub(crate) fn join_snippet(self, piece: String, marks: [&str; 2]) -> String {
        let piece = match self {
            Self::Plain => piece,
            Self::Cjk => with_breaks(&piece, Breaks::Remove, |c| MARKS.contains(&c)),
        };
        piece
            .replace(MARKS[0], marks[0])
            .replace(MARKS[1], marks[1])
    }
}

/// Characters that no text has, to tell the marks of a snippet from the text.
#[cfg(feature = "python")]
pub(crate) const MARKS: [char; 2] = ['\u{fdd0}', '\u{fdd1}'];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Breaks {
    Add,
    Remove,
}

/// `text` with one break more, or one less, beside each CJK character. What `is_mark`
/// tells does not count as a character.
fn with_breaks(text: &str, change: Breaks, is_mark: impl Fn(char) -> bool) -> String {
    let mut result = String::with_capacity(text.len() * 2);
    let mut after_cjk = false;
    let mut rest = text;
    loop {
        // Up to the next character: breaks, and marks among them.
        let end = rest
            .find(|c| c != BREAK && !is_mark(c))
            .unwrap_or(rest.len());
        let (between, left) = rest.split_at(end);
        let next = left.chars().next();
        let beside_cjk = after_cjk || next.is_some_and(is_cjk);
        let mut left_out = beside_cjk && change == Breaks::Remove;
        for c in between.chars() {
            if c == BREAK && left_out {
                left_out = false;
            } else {
                result.push(c);
            }
        }
        if beside_cjk && change == Breaks::Add {
            result.push(BREAK);
        }
        let Some(next) = next else { break };
        result.push(next);
        after_cjk = is_cjk(next);
        rest = &left[next.len_utf8()..];
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_comes_back_as_it_was() {
        for text in [
            "生態瓶裡的生物會自己合作",
            "KT 3.0 生態瓶, ok",
            "a生b物c",
            "カタカナ と 한국어",
            "zero\u{200b}width",
            "生\u{200b}態 a\u{200b}瓶",
            "\u{200b}\u{200b}生\u{200b}\u{200b}\u{200b}物\u{200b}",
            "\u{200b}",
            "",
        ] {
            let split = Words::Cjk.split(text).into_owned();
            assert_eq!(Words::Cjk.join(split.clone()), text);
            // A program that breaks its text up itself gets back what it wrote.
            assert_eq!(Words::Cjk.join(Words::Cjk.split(&split).into_owned()), split);
        }
    }

    #[test]
    fn every_character_stands_alone() {
        assert_eq!(Words::Cjk.split("a生態b"), "a\u{200b}生\u{200b}態\u{200b}b");
        assert_eq!(Words::Plain.split("a生態b"), "a生態b");
    }
}
