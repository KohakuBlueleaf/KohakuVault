//! How the text of a table is broken into words.
//!
//! The full-text tokenizer keeps a run of Chinese, Japanese or Korean characters as one
//! word. In a table with [`Words::Cjk`] the stored text carries a break beside each such
//! character, so that any part of a sentence is found; a query is broken the same way.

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

    /// The stored form of a text or a query. Breaks that are there are not doubled.
    pub(crate) fn split(self, text: &str) -> Cow<'_, str> {
        if self == Self::Plain || !text.contains(is_cjk) {
            return Cow::Borrowed(text);
        }
        let mut result = String::with_capacity(text.len() * 2);
        let mut ends_with_break = false;
        let mut rest = text.chars().peekable();
        while let Some(c) = rest.next() {
            let cjk = is_cjk(c);
            if cjk && !ends_with_break {
                result.push(BREAK);
            }
            result.push(c);
            ends_with_break = c == BREAK;
            if cjk && rest.peek() != Some(&BREAK) {
                result.push(BREAK);
                ends_with_break = true;
            }
        }
        Cow::Owned(result)
    }

    /// The text behind its stored form.
    pub(crate) fn join(self, text: String) -> String {
        if self == Self::Plain || !text.contains(BREAK) {
            return text;
        }
        let mut result = String::with_capacity(text.len());
        let mut after_cjk = false;
        let mut rest = text.chars().peekable();
        while let Some(c) = rest.next() {
            // A break elsewhere belongs to the text.
            if c == BREAK && (after_cjk || rest.peek().is_some_and(|next| is_cjk(*next))) {
                after_cjk = false;
                continue;
            }
            after_cjk = is_cjk(c);
            result.push(c);
        }
        result
    }

    /// A piece of a text with marks put into it, without any break.
    #[cfg(feature = "python")]
    pub(crate) fn join_snippet(self, text: String) -> String {
        if self == Self::Plain {
            return text;
        }
        text.replace(BREAK, "")
    }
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
            "",
        ] {
            let split = Words::Cjk.split(text).into_owned();
            assert_eq!(Words::Cjk.join(split.clone()), text);
            assert_eq!(Words::Cjk.split(&split), split, "split twice");
        }
    }

    #[test]
    fn every_character_stands_alone() {
        assert_eq!(Words::Cjk.split("a生態b"), "a\u{200b}生\u{200b}態\u{200b}b");
        assert_eq!(Words::Plain.split("a生態b"), "a生態b");
    }
}
