use std::slice::Iter;
#[cfg(feature = "gpu")]
use std::str::FromStr;

use super::CliError;

/// Flags and positionals of one command, read front to back.
pub struct Args<'a> {
    command: &'static str,
    rest: Iter<'a, String>,
    positional: Vec<&'a str>,
}

impl<'a> Args<'a> {
    pub fn new(command: &'static str, rest: &'a [String]) -> Self {
        Self {
            command,
            rest: rest.iter(),
            positional: Vec::new(),
        }
    }

    /// The next flag; positionals met on the way are kept for [`Args::positional`].
    pub fn flag(&mut self) -> Option<&'a str> {
        for arg in self.rest.by_ref() {
            match arg.strip_prefix("--") {
                Some(_) => return Some(arg),
                None if arg == "-h" => return Some("--help"),
                None => self.positional.push(arg),
            }
        }
        None
    }

    /// The value after `flag`.
    #[cfg(feature = "gpu")]
    pub fn value(&mut self, flag: &'static str) -> Result<&'a str, CliError> {
        self.rest
            .next()
            .map(String::as_str)
            .ok_or(CliError::MissingValue(self.command, flag))
    }

    /// The value after `flag`, parsed.
    #[cfg(feature = "gpu")]
    pub fn number<T: FromStr>(&mut self, flag: &'static str) -> Result<T, CliError> {
        let v = self.value(flag)?;
        v.parse()
            .map_err(|_| CliError::BadNumber(self.command, flag, v.to_string()))
    }

    pub fn unknown(&self, flag: &str) -> CliError {
        CliError::UnknownFlag(self.command, flag.to_string())
    }

    pub fn positional(&self) -> &[&'a str] {
        &self.positional
    }

    pub fn missing(&self, what: &'static str) -> CliError {
        CliError::Missing(self.command, what)
    }
}
