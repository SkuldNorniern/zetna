//! Opt-in per-request statistics, one JSON line per finished request,
//! written by a background thread so the decode loop only sends a value.

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::mpsc::{Sender, channel};
use std::thread;

use crate::json::Json;

/// Token counts and timings of one finished request; never any text.
pub struct Stat {
    /// Seconds since the unix epoch when the request finished.
    pub unix: f64,
    pub seq: usize,
    pub prompt_tokens: usize,
    /// Prompt tokens not prefilled because the sequence already held them.
    pub cached_tokens: usize,
    /// Sequence whose kv pages the cached prefix was shared from, if any.
    pub shared_from: Option<usize>,
    pub completion_tokens: usize,
    pub finish: &'static str,
    pub draft_proposed: usize,
    pub draft_checked: usize,
    pub draft_accepted: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    /// Sampled token ids, the final stop token included.
    pub ids: Vec<u32>,
}

impl Stat {
    pub fn line(&self) -> String {
        let n = |v: usize| Json::Number(v as f64);
        let ms = |v: f64| Json::Number((v * 1000.0).round() / 1000.0);
        let ids = self.ids.iter().map(|&t| Json::Number(t as f64)).collect();
        let shared = self.shared_from.map_or(0, |_| self.cached_tokens);
        Json::obj([
            ("time", ms(self.unix)),
            ("seq", n(self.seq)),
            ("prompt_tokens", n(self.prompt_tokens)),
            ("cached_tokens", n(self.cached_tokens)),
            ("shared_tokens", n(shared)),
            ("shared_from", self.shared_from.map_or(Json::Null, n)),
            ("completion_tokens", n(self.completion_tokens)),
            ("finish", Json::str(self.finish)),
            ("draft_proposed", n(self.draft_proposed)),
            ("draft_checked", n(self.draft_checked)),
            ("draft_accepted", n(self.draft_accepted)),
            ("prefill_ms", ms(self.prefill_ms)),
            ("decode_ms", ms(self.decode_ms)),
            ("ids", Json::Array(ids)),
        ])
        .to_string()
    }
}

/// Opens `path` for appending and starts the thread that writes each
/// [`Stat`] sent on the returned channel as one line.
pub fn open(path: &Path) -> io::Result<Sender<Stat>> {
    let file = OpenOptions::new().create(true).append(true).open(path)?;
    let (tx, rx) = channel::<Stat>();
    thread::spawn(move || {
        let mut w: BufWriter<File> = BufWriter::new(file);
        while let Ok(first) = rx.recv() {
            let mut ok = writeln!(w, "{}", first.line()).is_ok();
            while let Ok(s) = rx.try_recv() {
                ok &= writeln!(w, "{}", s.line()).is_ok();
            }
            if !ok || w.flush().is_err() {
                eprintln!("zetna: stats log write failed");
            }
        }
    });
    Ok(tx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_has_counts_and_ids_only() {
        let s = Stat {
            unix: 1700000000.5,
            seq: 2,
            prompt_tokens: 40,
            cached_tokens: 32,
            shared_from: Some(1),
            completion_tokens: 3,
            finish: "stop",
            draft_proposed: 6,
            draft_checked: 4,
            draft_accepted: 3,
            prefill_ms: 12.25,
            decode_ms: 30.0,
            ids: vec![5, 9, 151645],
        };
        assert_eq!(
            s.line(),
            r#"{"time":1700000000.5,"seq":2,"prompt_tokens":40,"cached_tokens":32,"shared_tokens":32,"shared_from":1,"completion_tokens":3,"finish":"stop","draft_proposed":6,"draft_checked":4,"draft_accepted":3,"prefill_ms":12.25,"decode_ms":30,"ids":[5,9,151645]}"#
        );
    }
}
