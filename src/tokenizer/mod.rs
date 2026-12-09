mod pretokenize;
mod unicode_tables;

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::{error, fmt};

use crate::gguf::{Array, GgufFile, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl TokenKind {
    fn from_gguf(v: i32) -> Self {
        match v {
            2 => TokenKind::Unknown,
            3 => TokenKind::Control,
            4 => TokenKind::UserDefined,
            5 => TokenKind::Unused,
            6 => TokenKind::Byte,
            _ => TokenKind::Normal,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerError {
    MissingKey(&'static str),
    WrongType(&'static str),
    UnsupportedModel(String),
    UnsupportedPreTokenizer(String),
    TypeCount { tokens: usize, types: usize },
    BadMerge(usize),
    DuplicateToken(u32),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenizerError::MissingKey(k) => write!(f, "tokenizer: missing {k}"),
            TokenizerError::WrongType(k) => write!(f, "tokenizer: {k} has the wrong type"),
            TokenizerError::UnsupportedModel(m) => write!(f, "tokenizer: unsupported model {m:?}"),
            TokenizerError::UnsupportedPreTokenizer(p) => {
                write!(f, "tokenizer: unsupported pre-tokenizer {p:?}")
            }
            TokenizerError::TypeCount { tokens, types } => {
                write!(f, "tokenizer: {tokens} tokens but {types} token types")
            }
            TokenizerError::BadMerge(i) => write!(f, "tokenizer: merge {i} is not two tokens"),
            TokenizerError::DuplicateToken(id) => write!(f, "tokenizer: token {id} is a duplicate"),
        }
    }
}

impl error::Error for TokenizerError {}

const PRE_TOKENIZERS: [&str; 3] = ["qwen2", "qwen35", "qwen4"];

/// How plain text becomes BPE symbols.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Style {
    /// GPT-2: regex pre-split, bytes mapped to printable chars.
    Bytes,
    /// SentencePiece-like BPE (gemma4): spaces as `▁`, raw UTF-8 chars,
    /// `<0xXX>` byte fallback, only newline runs split words.
    Spm,
}

const SPACE: char = '\u{2581}';

pub struct Tokenizer {
    style: Style,
    /// A pre-split word that is itself a token skips the merges.
    whole_words: bool,
    pieces: Vec<String>,
    kinds: Vec<TokenKind>,
    index: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    byte_token: [Option<u32>; 256],
    char_byte: HashMap<char, u8>,
    byte_char: [char; 256],
    special: Vec<(String, u32, TokenKind)>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub add_bos: bool,
}

fn byte_alphabet() -> [char; 256] {
    let printable = |b: u32| {
        (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b)
    };
    let mut map = ['\0'; 256];
    let mut next = 256u32;
    for b in 0..256u32 {
        let c = if printable(b) {
            b
        } else {
            next += 1;
            next - 1
        };
        map[b as usize] = char::from_u32(c).unwrap_or('\u{FFFD}');
    }
    map
}

fn strings<'a>(g: &'a GgufFile, key: &'static str) -> Result<&'a [String], TokenizerError> {
    match g.get(key) {
        Some(Value::Array(Array::Str(v))) => Ok(v),
        Some(_) => Err(TokenizerError::WrongType(key)),
        None => Err(TokenizerError::MissingKey(key)),
    }
}

fn token_id(g: &GgufFile, key: &str) -> Option<u32> {
    g.get(key)?.as_u64().and_then(|v| u32::try_from(v).ok())
}

impl Tokenizer {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, TokenizerError> {
        let model = g
            .get("tokenizer.ggml.model")
            .and_then(Value::as_str)
            .ok_or(TokenizerError::MissingKey("tokenizer.ggml.model"))?;
        let style = match model {
            "gpt2" => Style::Bytes,
            "gemma4" => Style::Spm,
            _ => return Err(TokenizerError::UnsupportedModel(model.to_string())),
        };
        let pre = g
            .get("tokenizer.ggml.pre")
            .and_then(Value::as_str)
            .unwrap_or("default");
        if style == Style::Bytes && !PRE_TOKENIZERS.contains(&pre) {
            return Err(TokenizerError::UnsupportedPreTokenizer(pre.to_string()));
        }

        let pieces = strings(g, "tokenizer.ggml.tokens")?.to_vec();
        let kinds: Vec<TokenKind> = match g.get("tokenizer.ggml.token_type") {
            Some(Value::Array(Array::I32(v))) => {
                v.iter().map(|&t| TokenKind::from_gguf(t)).collect()
            }
            Some(_) => return Err(TokenizerError::WrongType("tokenizer.ggml.token_type")),
            None => vec![TokenKind::Normal; pieces.len()],
        };
        if kinds.len() != pieces.len() {
            return Err(TokenizerError::TypeCount {
                tokens: pieces.len(),
                types: kinds.len(),
            });
        }

        let mut index = HashMap::with_capacity(pieces.len());
        for (id, piece) in pieces.iter().enumerate() {
            if index.insert(piece.clone(), id as u32).is_some() {
                return Err(TokenizerError::DuplicateToken(id as u32));
            }
        }

        let mut merges = HashMap::new();
        for (rank, merge) in strings(g, "tokenizer.ggml.merges")?.iter().enumerate() {
            let bad = TokenizerError::BadMerge(rank);
            let split = merge
                .char_indices()
                .skip(1)
                .find(|&(_, c)| c == ' ')
                .ok_or(bad.clone())?
                .0;
            let (left, right) = (&merge[..split], &merge[split + 1..]);
            let (Some(&l), Some(&r)) = (index.get(left), index.get(right)) else {
                return Err(bad);
            };
            if let Some(&merged) = index.get(&format!("{left}{right}")) {
                merges.entry((l, r)).or_insert((rank as u32, merged));
            }
        }

        let byte_char = byte_alphabet();
        let mut byte_token = [None; 256];
        let mut char_byte = HashMap::with_capacity(256);
        for (b, &c) in byte_char.iter().enumerate() {
            byte_token[b] = match style {
                Style::Bytes => index.get(c.encode_utf8(&mut [0; 4]) as &str).copied(),
                Style::Spm => index.get(&format!("<0x{b:02X}>")).copied(),
            };
            char_byte.insert(c, b as u8);
        }

        let mut special: Vec<(String, u32, TokenKind)> = kinds
            .iter()
            .enumerate()
            .filter(|(_, k)| matches!(k, TokenKind::Control | TokenKind::UserDefined))
            .map(|(id, &k)| (pieces[id].clone(), id as u32, k))
            .filter(|(text, ..)| !text.is_empty())
            .collect();
        special.sort_by_key(|(text, ..)| Reverse(text.len()));

        Ok(Self {
            bos: token_id(g, "tokenizer.ggml.bos_token_id"),
            eos: token_id(g, "tokenizer.ggml.eos_token_id"),
            add_bos: style == Style::Spm
                || matches!(
                    g.get("tokenizer.ggml.add_bos_token"),
                    Some(Value::Bool(true))
                ),
            style,
            whole_words: pre == "qwen4",
            pieces,
            kinds,
            index,
            merges,
            byte_token,
            char_byte,
            byte_char,
            special,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    pub fn kind(&self, id: u32) -> Option<TokenKind> {
        self.kinds.get(id as usize).copied()
    }

    pub fn token(&self, text: &str) -> Option<u32> {
        self.index.get(text).copied()
    }

    /// Token ids of a whole prompt: BOS first when the model wants one and
    /// the text does not already open with it.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = self.encode_fragment(text, parse_special);
        if self.add_bos
            && let Some(bos) = self.bos
            && out.first() != Some(&bos)
        {
            out.insert(0, bos);
        }
        out
    }

    /// Token ids of text that continues a prompt, never adding BOS.
    pub fn encode_fragment(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            match self.find_special(rest, parse_special) {
                Some((at, len, id)) => {
                    self.encode_plain(&rest[..at], &mut out);
                    out.push(id);
                    rest = &rest[at + len..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn find_special(&self, text: &str, parse_special: bool) -> Option<(usize, usize, u32)> {
        let usable = |k: TokenKind| parse_special || k == TokenKind::UserDefined;
        text.char_indices().find_map(|(at, _)| {
            let tail = &text[at..];
            self.special
                .iter()
                .find(|(s, _, k)| usable(*k) && tail.starts_with(s.as_str()))
                .map(|(s, id, _)| (at, s.len(), *id))
        })
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if self.style == Style::Spm {
            let text = text.replace(' ', "\u{2581}");
            let mut rest = text.as_str();
            while let Some(c) = rest.chars().next() {
                let newline = c == '\n';
                let end = rest
                    .find(|ch: char| (ch == '\n') != newline)
                    .unwrap_or(rest.len());
                let word = &rest[..end];
                match self.index.get(word).filter(|_| newline) {
                    Some(&id) => out.push(id),
                    None => self.encode_chars(word, out),
                }
                rest = &rest[end..];
            }
            return;
        }
        for (a, b) in pretokenize::split(text) {
            self.encode_word(&text.as_bytes()[a..b], out);
        }
    }

    /// BPE over the UTF-8 chars of `word`; a char with no token falls back
    /// to its `<0xXX>` byte tokens and takes no part in merges.
    fn encode_chars(&self, word: &str, out: &mut Vec<u32>) {
        let mut sym: Vec<Option<u32>> = Vec::new();
        let mut raw: Vec<&str> = Vec::new();
        for (at, c) in word.char_indices() {
            let text = &word[at..at + c.len_utf8()];
            sym.push(self.index.get(text).copied());
            raw.push(text);
        }
        let n = sym.len();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let pair = |sym: &[Option<u32>], l: usize, r: usize| match (sym[l], sym[r]) {
            (Some(a), Some(b)) => self.merges.get(&(a, b)).copied(),
            _ => None,
        };
        for i in 0..n.saturating_sub(1) {
            if let Some((rank, id)) = pair(&sym, i, i + 1) {
                heap.push(Reverse((rank, i, i + 1, id)));
            }
        }
        while let Some(Reverse((_, l, r, id))) = heap.pop() {
            if next[l] != r || pair(&sym, l, r).map(|m| m.1) != Some(id) {
                continue;
            }
            sym[l] = Some(id);
            next[l] = next[r];
            if next[r] < n {
                prev[next[r]] = l;
            }
            sym[r] = None;
            raw[r] = "";
            if prev[l] < n
                && let Some((rank, id)) = pair(&sym, prev[l], l)
            {
                heap.push(Reverse((rank, prev[l], l, id)));
            }
            if next[l] < n
                && let Some((rank, id)) = pair(&sym, l, next[l])
            {
                heap.push(Reverse((rank, l, next[l], id)));
            }
        }
        let mut i = 0;
        while i < n {
            match sym[i] {
                Some(id) => out.push(id),
                None => out.extend(
                    raw[i]
                        .bytes()
                        .filter_map(|b| self.byte_token[usize::from(b)]),
                ),
            }
            i = next[i];
        }
    }

    fn encode_word(&self, word: &[u8], out: &mut Vec<u32>) {
        if self.whole_words {
            let text: String = word
                .iter()
                .map(|&b| self.byte_char[usize::from(b)])
                .collect();
            if let Some(&id) = self.index.get(&text) {
                out.push(id);
                return;
            }
        }
        let mut symbols: Vec<u32> = Vec::with_capacity(word.len());
        for &b in word {
            match self.byte_token[usize::from(b)] {
                Some(id) => symbols.push(id),
                None => return,
            }
        }
        loop {
            let best = symbols
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| {
                    self.merges
                        .get(&(w[0], w[1]))
                        .map(|&(rank, id)| (rank, i, id))
                })
                .min();
            let Some((_, i, id)) = best else { break };
            symbols[i] = id;
            symbols.remove(i + 1);
        }
        out.extend(symbols);
    }

    pub fn decode_token(&self, id: u32, out: &mut Vec<u8>) {
        let Some(piece) = self.pieces.get(id as usize) else {
            return;
        };
        match (self.style, self.kinds[id as usize]) {
            (Style::Spm, TokenKind::Normal) => {
                for c in piece.chars() {
                    let c = if c == SPACE { ' ' } else { c };
                    out.extend(c.encode_utf8(&mut [0; 4]).as_bytes());
                }
            }
            (Style::Spm, TokenKind::Byte) => {
                if let Some(b) = piece
                    .strip_prefix("<0x")
                    .and_then(|h| h.strip_suffix('>'))
                    .and_then(|h| u8::from_str_radix(h, 16).ok())
                {
                    out.push(b);
                }
            }
            (_, TokenKind::Normal | TokenKind::Byte) => {
                for c in piece.chars() {
                    match self.char_byte.get(&c) {
                        Some(&b) => out.push(b),
                        None => out.extend(c.encode_utf8(&mut [0; 4]).as_bytes()),
                    }
                }
            }
            (_, TokenKind::Control | TokenKind::UserDefined) => out.extend(piece.as_bytes()),
            (_, TokenKind::Unknown | TokenKind::Unused) => {}
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            self.decode_token(id, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn byte_char(&self, b: u8) -> char {
        self.byte_char[usize::from(b)]
    }
}

#[cfg(test)]
mod tests {
    use crate::gguf::test_model;
    use std::path::PathBuf;
    use std::{env, fs};

    use super::*;

    fn local(model: &str) -> Option<Tokenizer> {
        let path = test_model(model)?;
        let g = GgufFile::open(path).unwrap();
        Some(Tokenizer::from_gguf(&g).unwrap())
    }

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn qwen3() -> Option<Tokenizer> {
        local("lmstudio-community/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf")
    }

    fn check_fixture(tok: &Tokenizer, fixture: &str) {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tokenizer");
        let cases = fs::read_to_string(dir.join(fixture)).unwrap();
        for line in cases.lines() {
            let (text, ids) = line.split_once('\t').unwrap();
            let text = String::from_utf8(hex(text)).unwrap();
            let want: Vec<u32> = ids.split_whitespace().map(|s| s.parse().unwrap()).collect();
            let got = tok.encode(&text, true);
            assert_eq!(got, want, "{text:?}");
            let body = &got[usize::from(tok.add_bos)..];
            assert_eq!(tok.decode(body), text, "round trip {text:?}");
        }
    }

    #[test]
    fn matches_llama_cpp_on_qwen3() {
        if let Some(tok) = qwen3() {
            check_fixture(&tok, "qwen3.txt");
        }
    }

    #[test]
    fn matches_llama_cpp_on_gemma4() {
        if let Some(tok) =
            local("lmstudio-community/gemma-4-31B-it-GGUF/gemma-4-31B-it-Q4_K_M.gguf")
        {
            check_fixture(&tok, "gemma4.txt");
        }
    }

    #[test]
    fn matches_llama_cpp_on_qwen35() {
        if let Some(tok) = local("lmstudio-community/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf") {
            check_fixture(&tok, "qwen35.txt");
        }
    }

    #[test]
    fn matches_llama_cpp_on_qwen4() {
        if let Some(tok) = local("lmstudio-community/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf")
        {
            check_fixture(&tok, "qwen4.txt");
        }
    }
}
