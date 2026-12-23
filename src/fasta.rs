// Copyright (c) 2026 The Hiller Lab at the Senckenberg Gesellschaft für Naturforschung
// Distributed under the terms of the GNU General Public License, Version 3.0.

// Author : Alejandro Gonzales-Irribarren
// Github : alejandrogzi
// Email  : alejandrxgzi@gmail.com

//! A plain FASTA file read by many threads.

use crate::sequence::Format;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Mutex;

/// Bytes of the file that a thread takes at a time.
const PIECE: u64 = 1 << 20;

/// `f` of every job, in the jobs' order, on up to `threads` threads that take one job after the
/// other, each with a buffer of its own.
fn each<J: Send, T: Send>(
    threads: usize,
    jobs: Vec<J>,
    f: impl Fn(&mut Vec<u8>, J) -> io::Result<T> + Sync,
) -> io::Result<Vec<T>> {
    let workers = threads.clamp(1, jobs.len().max(1));
    let jobs = Mutex::new(jobs.into_iter().enumerate());
    let work = || -> io::Result<Vec<(usize, T)>> {
        let (mut buffer, mut done) = (Vec::new(), Vec::new());
        loop {
            let next = jobs.lock().unwrap_or_else(|e| e.into_inner()).next();
            let Some((i, job)) = next else {
                return Ok(done);
            };
            done.push((i, f(&mut buffer, job)?));
        }
    };
    let parts = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..workers).map(|_| scope.spawn(work)).collect();
        let join = |w: std::thread::ScopedJoinHandle<'_, _>| w.join().expect("FASTA reader thread");
        workers
            .into_iter()
            .map(join)
            .collect::<io::Result<Vec<_>>>()
    })?;
    let mut done: Vec<(usize, T)> = parts.into_iter().flatten().collect();
    done.sort_unstable_by_key(|(i, _)| *i);
    Ok(done.into_iter().map(|(_, t)| t).collect())
}

/// The bytes `from..to` of a file.
fn read<'a>(file: &File, buffer: &'a mut Vec<u8>, from: u64, to: u64) -> io::Result<&'a [u8]> {
    let len = usize::try_from(to - from).map_err(io::Error::other)?;
    buffer.resize(len, 0);
    file.read_exact_at(buffer, from)?;
    Ok(buffer)
}

/// Whether the ends of lines are the only blanks, as in most files.
fn only_line_ends(text: &[u8]) -> bool {
    memchr::memchr3(b' ', b'\t', b'\r', text).is_none() && memchr::memchr(b'\x0c', text).is_none()
}

fn count_bases(text: &[u8]) -> usize {
    if only_line_ends(text) {
        text.len() - memchr::memchr_iter(b'\n', text).count()
    } else {
        text.iter().filter(|b| !b.is_ascii_whitespace()).count()
    }
}

/// Copy the bases of `text` to `to`, which has room for exactly these, or give an error.
fn copy_bases(text: &[u8], to: &mut [u8]) -> io::Result<()> {
    let mut at = 0;
    let mut put = |bases: &[u8]| -> io::Result<()> {
        let room = to.get_mut(at..at + bases.len()).ok_or_else(changed)?;
        room.copy_from_slice(bases);
        at += bases.len();
        Ok(())
    };
    if only_line_ends(text) {
        let mut line = 0;
        for end in memchr::memchr_iter(b'\n', text) {
            put(&text[line..end])?;
            line = end + 1;
        }
        put(&text[line..])?;
    } else {
        for b in text.iter().filter(|b| !b.is_ascii_whitespace()) {
            put(std::slice::from_ref(b))?;
        }
    }
    if at == to.len() {
        Ok(())
    } else {
        Err(changed())
    }
}

/// The records of a plain FASTA file, name and bases, read by up to `threads` threads: those that
/// one thread gets line by line. `None` for what is no regular file or not plain text.
///
/// The bases of a record are all bytes between its header's line and the next header except ASCII
/// whitespace. So the text between two headers can be cut anywhere, and only a `>` must know the
/// byte before it.
#[allow(clippy::type_complexity)]
pub fn read_fasta(path: &Path, threads: usize) -> Result<Option<Vec<(String, Vec<u8>)>>, String> {
    let err = |e: io::Error| format!("{}: {e}", path.display());
    let file = File::open(path).map_err(err)?;
    let meta = file.metadata().map_err(err)?;
    if !meta.is_file() || Format::detect(path)? != Format::Fasta {
        return Ok(None);
    }
    let records = pieces(&file, meta.len(), threads, PIECE).map_err(err)?;
    // It is read more than once, so it has to stay what it was.
    let after = file.metadata().map_err(err)?;
    if (meta.len(), meta.modified().ok()) != (after.len(), after.modified().ok()) {
        return Err(err(changed()));
    }
    Ok(Some(records))
}

fn changed() -> io::Error {
    io::Error::other("changed while it was read")
}

/// [`read_fasta`] of a file's first `len` bytes in pieces of `piece` bytes.
fn pieces(file: &File, len: u64, threads: usize, piece: u64) -> io::Result<Vec<(String, Vec<u8>)>> {
    let cut = |from: u64, to: u64| {
        (from..to)
            .step_by(piece as usize)
            .map(move |a| (a, to.min(a + piece)))
    };
    // Where a header begins.
    let headers = each(threads, cut(0, len).collect(), |buffer, (from, to)| {
        let before = from.min(1);
        let text = read(file, buffer, from - before, to)?;
        let begins = |&i: &usize| {
            if i == 0 {
                from == 0
            } else {
                text[i - 1] == b'\n'
            }
        };
        let place = |i: usize| from - before + i as u64;
        Ok(memchr::memchr_iter(b'>', text)
            .filter(begins)
            .map(place)
            .collect::<Vec<_>>())
    })?;
    let headers: Vec<u64> = headers.into_iter().flatten().collect();
    let next = headers.iter().skip(1).copied().chain([len]);
    let records: Vec<(u64, u64)> = headers.iter().copied().zip(next).collect();

    // Its line: the name, and where the bases begin.
    let names = each(threads, records.clone(), |line, (from, to)| {
        let (mut end, mut block) = (from, 256);
        line.clear();
        let length = loop {
            let have = line.len();
            let more = to.min(end + block);
            line.resize(have + (more - end) as usize, 0);
            file.read_exact_at(&mut line[have..], end)?;
            if let Some(i) = memchr::memchr(b'\n', &line[have..]) {
                break have + i;
            }
            if more == to {
                break line.len();
            }
            (end, block) = (more, 2 * block);
        };
        let name = line[1..length]
            .split(|b| b.is_ascii_whitespace())
            .find(|t| !t.is_empty())
            .unwrap_or(b"");
        let name = String::from_utf8_lossy(name).into_owned();
        Ok((name, to.min(from + length as u64 + 1)))
    })?;

    // The bases, piece by piece: first how many, then each to its place.
    let parts = |(record, (_, bases)): (&(u64, u64), &(String, u64))| cut(*bases, record.1);
    let parts: Vec<Vec<(u64, u64)>> = records
        .iter()
        .zip(&names)
        .map(|r| parts(r).collect())
        .collect();
    let counts = each(threads, parts.concat(), |buffer, (from, to)| {
        Ok(count_bases(read(file, buffer, from, to)?))
    })?;
    let mut counts = counts.into_iter();
    let counts: Vec<Vec<usize>> = parts
        .iter()
        .map(|p| counts.by_ref().take(p.len()).collect())
        .collect();
    let mut bases: Vec<Vec<u8>> = counts.iter().map(|c| vec![0; c.iter().sum()]).collect();
    let mut copies = Vec::with_capacity(parts.iter().map(Vec::len).sum());
    for ((mut rest, parts), counts) in bases
        .iter_mut()
        .map(|b| &mut b[..])
        .zip(&parts)
        .zip(&counts)
    {
        for (&part, &count) in parts.iter().zip(counts) {
            let (here, after) = rest.split_at_mut(count);
            copies.push((part, here));
            rest = after;
        }
    }
    each(threads, copies, |buffer, ((from, to), place)| {
        copy_bases(read(file, buffer, from, to)?, place)
    })?;
    Ok(names.into_iter().map(|(name, _)| name).zip(bases).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the file says, line by line.
    fn by_line(text: &[u8]) -> Vec<(String, Vec<u8>)> {
        let mut out: Vec<(String, Vec<u8>)> = Vec::new();
        for line in text.split(|&b| b == b'\n') {
            if let Some(header) = line.strip_prefix(b">") {
                let mut words = header.split(u8::is_ascii_whitespace);
                let name = words.find(|w| !w.is_empty()).unwrap_or(b"");
                out.push((String::from_utf8_lossy(name).into_owned(), Vec::new()));
            } else if let Some((_, bases)) = out.last_mut() {
                bases.extend(line.iter().filter(|b| !b.is_ascii_whitespace()));
            }
        }
        out
    }

    struct Temp(std::path::PathBuf);
    impl Temp {
        fn new(name: &str) -> Self {
            let name = format!("hspz-fasta-{}-{name}", std::process::id());
            Self(std::env::temp_dir().join(name))
        }
        fn check(&self, text: &[u8], threads: usize, sizes: &[u64]) {
            std::fs::write(&self.0, text).unwrap();
            let file = File::open(&self.0).unwrap();
            let want = by_line(text);
            for &piece in sizes {
                let got = pieces(&file, text.len() as u64, threads, piece).unwrap();
                assert!(
                    got == want,
                    "pieces of {piece}: {text:?}\n{got:?}\n{want:?}"
                );
            }
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn random(seed: u64) -> impl FnMut(usize) -> usize {
        let mut x = seed;
        move |below| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) as usize % below
        }
    }

    #[test]
    fn many_threads_read_what_the_lines_say() {
        let alphabet = b">>>>\n\n\n\n\r\r  \t\t\x0b\x0cACGTACGTacgtnNxx\xc3\xa9\x80\x00";
        let file = Temp::new("random");
        let mut random = random(0x9E37_79B9_7F4A_7C15);
        for case in 0..3_000 {
            let n = random(90);
            let text: Vec<u8> = (0..n).map(|_| alphabet[random(alphabet.len())]).collect();
            file.check(&text, 1 + case % 3, &[1, 2, 3, 7, 64, 1_000]);
        }
    }

    #[test]
    fn lines_of_every_length() {
        let file = Temp::new("long");
        let mut random = random(77);
        let mut text = b"what comes before the first header\n".to_vec();
        for record in 0..30 {
            text.extend(format!(">{}{record}", "n".repeat(random(900))).bytes());
            text.extend(" with > a long text".repeat(random(40)).bytes());
            text.push(b'\n');
            let width = [1, 60, 61, 100_000][random(4)];
            let end = if record % 7 == 3 { "\r\n" } else { "\n" };
            let bases: Vec<u8> = (0..random(20_000)).map(|_| b"ACGTN"[random(5)]).collect();
            for line in bases.chunks(width) {
                text.extend(line);
                text.extend(end.bytes());
            }
        }
        file.check(&text, 5, &[100, 255, 256, 257, 4_096, PIECE]);
        text.pop();
        file.check(&text, 5, &[4_096, PIECE]);
    }

    #[test]
    fn what_is_not_read_here_and_what_is_an_error() {
        let file = Temp::new("short");
        std::fs::write(&file.0, b">a\nACGT\n").unwrap();
        assert_eq!(
            read_fasta(&file.0, 2).unwrap(),
            Some(vec![("a".to_owned(), b"ACGT".to_vec())])
        );
        // As if it had been longer when it was opened.
        assert!(pieces(&File::open(&file.0).unwrap(), 100, 2, 8).is_err());
        std::fs::write(&file.0, [0x1f, 0x8b, 8, 0]).unwrap();
        assert_eq!(read_fasta(&file.0, 2).unwrap(), None);
        assert_eq!(read_fasta(Path::new("/dev/null"), 2).unwrap(), None);
        assert!(read_fasta(Path::new("/nonexistent.fa"), 2).is_err());
        // The second pass finds other bases than the first one counted.
        let mut room = [0; 4];
        assert!(copy_bases(b"AC\nGT\n", &mut room).is_ok() && &room == b"ACGT");
        assert!(copy_bases(b"AC\nG\n\n", &mut room).is_err());
        assert!(copy_bases(b"AC\nGTA", &mut room).is_err());
        assert!(copy_bases(b"AC G TA", &mut room).is_err());
    }
}
