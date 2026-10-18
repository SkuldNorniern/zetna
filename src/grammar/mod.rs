use std::sync::Arc;
use std::{error, fmt};

use llguidance::api::TopLevelGrammar;
use llguidance::{Matcher, ParserFactory};
use toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};

use crate::json::Json;
use crate::tokenizer::{TokenKind, Tokenizer};

#[derive(Debug)]
pub enum GrammarError {
    Schema(String),
}

impl fmt::Display for GrammarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GrammarError::Schema(e) => write!(f, "json schema: {e}"),
        }
    }
}

impl error::Error for GrammarError {}

struct Env {
    trie: TokTrie,
    tok: Arc<Tokenizer>,
}

impl TokenizerEnv for Env {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        self.tok.encode_fragment(&String::from_utf8_lossy(s), false)
    }
}

/// Compiles JSON schemas into token masks for one tokenizer.
pub struct Grammar {
    factory: ParserFactory,
}

impl Grammar {
    pub fn new(tok: Arc<Tokenizer>, eos: u32) -> Result<Self, GrammarError> {
        let words: Vec<Vec<u8>> = (0..tok.vocab_size() as u32)
            .map(|id| match tok.kind(id) {
                Some(TokenKind::Control) => {
                    let mut w = vec![TokTrie::SPECIAL_TOKEN_MARKER];
                    tok.decode_token(id, &mut w);
                    w
                }
                _ => {
                    let mut w = Vec::new();
                    tok.decode_token(id, &mut w);
                    w
                }
            })
            .collect();
        let info = TokRxInfo::new(words.len() as u32, eos);
        let env: TokEnv = Arc::new(Env {
            trie: TokTrie::from(&info, &words),
            tok,
        });
        let mut factory =
            ParserFactory::new_simple(&env).map_err(|e| GrammarError::Schema(e.to_string()))?;
        factory.quiet();
        Ok(Self { factory })
    }

    pub fn json_schema(&self, schema: &Json) -> Result<Matcher, GrammarError> {
        let value: serde_json::Value = serde_json::from_str(&schema.to_string())
            .map_err(|e| GrammarError::Schema(e.to_string()))?;
        let parser = self
            .factory
            .create_parser(TopLevelGrammar::from_json_schema(value))
            .map_err(|e| GrammarError::Schema(e.to_string()))?;
        Ok(Matcher::new(Ok(parser)))
    }
}
