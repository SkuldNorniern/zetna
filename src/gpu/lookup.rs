use super::ngram::UNKNOWN;

/// Longest suffix, `most` down to `least` tokens, matched in `history`.
pub(super) const LEAST: usize = 2;
pub(super) const MOST: usize = 4;
/// Suffix length past which a match drafts even against the MTP head.
pub(super) const TRUST: usize = 3;

/// Record `tokens` in `history` as the tokens from `pos` on.
pub(super) fn remember(history: &mut Vec<u32>, pos: usize, tokens: &[u32]) {
    history.truncate(pos);
    history.resize(pos, UNKNOWN);
    history.extend_from_slice(tokens);
}

/// Up to `k` tokens that followed the latest earlier match of the longest
/// suffix of `history`, between `least` and `most` tokens long, and that
/// suffix's length; empty when none matches.
pub(super) fn prompt_lookup(
    history: &[u32],
    least: usize,
    most: usize,
    k: usize,
) -> (Vec<u32>, usize) {
    let len = history.len();
    for n in (least..=most.min(len.saturating_sub(1))).rev() {
        let tail = &history[len - n..];
        if tail.contains(&UNKNOWN) {
            continue;
        }
        if let Some(i) = (0..len - n).rev().find(|&i| &history[i..i + n] == tail) {
            let after: Vec<u32> = history[i + n..len.min(i + n + k)]
                .iter()
                .copied()
                .take_while(|&t| t != UNKNOWN)
                .collect();
            if !after.is_empty() {
                return (after, n);
            }
        }
    }
    (Vec::new(), 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_takes_latest_longest_match() {
        let h = [1, 2, 3, 9, 1, 2, 3, 4, 5, 7, 2, 3];
        assert_eq!(prompt_lookup(&h, 2, 4, 3), (vec![4, 5, 7], 2));
        let h = [5, 1, 2, 3, 8, 1, 2, 3];
        assert_eq!(prompt_lookup(&h, 2, 4, 2), (vec![8, 1], 3));
        assert_eq!(prompt_lookup(&[1, 2, 3, 4], 2, 4, 3), (vec![], 0));
        assert_eq!(
            prompt_lookup(&[UNKNOWN, UNKNOWN, 7, UNKNOWN, UNKNOWN], 2, 4, 3),
            (vec![], 0)
        );
    }
}
