use std::cmp::Ordering;

use super::unicode_tables::{LETTERS, NUMBERS};

fn in_table(table: &[(u32, u32)], c: char) -> bool {
    let c = u32::from(c);
    table
        .binary_search_by(|&(lo, hi)| {
            if hi < c {
                Ordering::Less
            } else if lo > c {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        })
        .is_ok()
}

#[derive(Clone, Copy, Default)]
struct Class {
    end: bool,
    letter: bool,
    number: bool,
    space: bool,
}

fn class(c: Option<char>) -> Class {
    match c {
        None => Class {
            end: true,
            ..Class::default()
        },
        Some(c) => Class {
            end: false,
            letter: in_table(&LETTERS, c),
            number: in_table(&NUMBERS, c),
            space: c.is_whitespace(),
        },
    }
}

pub(super) fn split(text: &str) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let at = |i: usize| chars.get(i).map(|&(_, c)| c);
    let byte = |i: usize| chars.get(i).map_or(text.len(), |&(b, _)| b);
    let newline = |c: Option<char>| matches!(c, Some('\r' | '\n'));

    let mut words = Vec::new();
    let mut start = 0;
    let mut pos = 0;
    let mut emit = |end: usize, start: &mut usize| {
        if end > *start {
            words.push((byte(*start), byte(end)));
        }
        *start = end;
    };
    while pos < chars.len() {
        let c = at(pos);
        let f = class(c);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c == Some('\'') {
            let lower = |i| at(i).map(|c: char| c.to_ascii_lowercase());
            match (lower(pos + 1), lower(pos + 2)) {
                (Some('s' | 't' | 'm' | 'd'), _) => {
                    pos += 2;
                    emit(pos, &mut start);
                    continue;
                }
                (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l')) => {
                    pos += 3;
                    emit(pos, &mut start);
                    continue;
                }
                _ => {}
            }
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+
        if !(newline(c) || f.number) && (f.letter || class(at(pos + 1)).letter) {
            pos += 1;
            while class(at(pos)).letter {
                pos += 1;
            }
            emit(pos, &mut start);
            continue;
        }

        // \p{N}
        if f.number {
            pos += 1;
            emit(pos, &mut start);
            continue;
        }

        // " ?[^\s\p{L}\p{N}]+[\r\n]*"
        let symbol = |g: Class| !(g.end || g.space || g.letter || g.number);
        let g = if c == Some(' ') {
            class(at(pos + 1))
        } else {
            f
        };
        if symbol(g) {
            if c == Some(' ') {
                pos += 1;
            }
            while symbol(class(at(pos))) {
                pos += 1;
            }
            while newline(at(pos)) {
                pos += 1;
            }
            emit(pos, &mut start);
            continue;
        }

        let mut spaces = 0;
        let mut after_newline = 0;
        while class(at(pos + spaces)).space {
            if newline(at(pos + spaces)) {
                after_newline = pos + spaces + 1;
            }
            spaces += 1;
        }
        // \s*[\r\n]+
        if after_newline > 0 {
            pos = after_newline;
            emit(pos, &mut start);
            continue;
        }
        // \s+(?!\S): leave the last space to prefix the next word.
        if spaces > 1 && at(pos + spaces).is_some() {
            pos += spaces - 1;
            emit(pos, &mut start);
            continue;
        }
        // \s+
        if spaces > 0 {
            pos += spaces;
            emit(pos, &mut start);
            continue;
        }
        pos += 1;
        emit(pos, &mut start);
    }
    words
}
