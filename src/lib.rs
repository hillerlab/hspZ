// Copyright (c) 2026 The Hiller Lab at the Senckenberg Gesellschaft für Naturforschung
// Distributed under the terms of the GNU General Public License, Version 3.0.

// Author : Alejandro Gonzales-Irribarren
// Github : alejandrogzi
// Email  : alejandrxgzi@gmail.com

//! hspZ — KegAlign's GPU Seed + Filter stage, reimplemented in Rust on
//! cuda-oxide.
//!
//! # What hspZ is
//!
//! A standalone, drop-in replacement for the HSP-finding half of KegAlign
//! (C++/CUDA). It seeds spaced k-mers, extends seed hits with X-drop, applies
//! the entropy-aware score gate, and emits `.segments` files under KegAlign's
//! own naming scheme (`tmp<n>.block<q>.r<r>.{plus,minus}.segments`). At a
//! matched plan and `MAX_HITS` the output is byte-identical to the C++ oracle;
//! LASTZ, gapped extension, chaining and AXT/PSL remain out of scope.
//!
//! The port grew well beyond the original single-block stage:
//!
//! * **Inputs** — FASTA, FASTA.gz and 2bit, detected by magic bytes, all
//!   decoding to the same packed representation (`sequence.rs`, round 16).
//! * **Planning** — whole chromosomes are binned by the planner (`plan.rs`);
//!   reference and query block targets are independent (`-B` /
//!   `--query-block-size`), and `--kegalign-bins` reproduces KegAlign's
//!   sequential fill for matched-granularity benchmarking.
//! * **Execution** — one or more GPU workers (`--gpus W`), reference bins
//!   assigned by deterministic LPT, output replayed in ordinal order so it
//!   never depends on which GPU finished first. Above one worker the seeds are
//!   generated on the device, and the seed upload runs on a second stream
//!   overlapped with the previous batch's compute (rounds 29–30).
//! * **Output** — in-memory diagonal partitioning (`-D`, a port of
//!   `diagonal_partition.py` with exact counts instead of byte estimates) and
//!   reproducible `.tar.gz` archives (`-Z`, mtime pinned); both are
//!   byte-identical 1-GPU vs N-GPU.
//!
//! # CLI
//!
//! ```text
//! hspZ run        -r REF -q QRY [-o OUT] [flags]    seed + filter + emit
//! hspZ index      -r REF --index DIR [layout/seed]  write reference bin tables
//! hspZ benchmark  -r REF -q QRY [run flags] [-i N]  timed cold/warm oracle
//! hspZ compare    -r REF -q QRY [-k KEGALIGN]       vs the C++ oracle
//! ```
//!
//! Notable `run` flags and defaults (the full surface is `cli.rs`): `-B`
//! block target 500 Mbp (the KegAlign-matched digest layout),
//! `--query-block-size` (defaults to `-B`), `--max-hits` derived as
//! `4194304 * device GiB`, `-G/--gpus 1`, `-S` strand, `-x` X-drop 910,
//! `-H` HSP threshold 3000, `-D`, `-Z`, `-y/--time` (phase ledger with CUDA
//! events), `-u/--cpu-only`, `--threads 0` = available parallelism, split
//! across workers when `--gpus > 1`. `HSPZ_DEVICE_SEEDS` forces the seeder so
//! 1-GPU vs N-GPU wall is a matched scaling number.
//!
//! # Quick benchmark data
//!
//! * **Parity** — byte-identical to the C++ oracle wherever plan and
//!   `MAX_HITS` match: apple/orange 1,226 HSPs, A 4,248, B 8,908, chr1
//!   155,195, multi5 726,559, whole hg38 x mm39 ~15.16 M HSPs.
//! * **vs KegAlign** — 2.13–2.23x faster HSP generation on one NVIDIA L4
//!   (whole-genome pipeline 37.3 s vs 17.5 s), ~2.2x end to end.
//! * **Multi-GPU** — whole hg38 x mm39 in 11.9 min on 4x RTX 4090
//!   (`-B 400 Mbp`, R=8, round 79); matched-seeder scaling 3.587x of 4 =
//!   89.7% efficiency.
//! * **Single-GPU native** — L4 A 447 ms / B 386 ms (6.8x over the original
//!   ZLUDA baseline); score gate at 1.23 ns/hit; the kernel cycle is closed
//!   (round 78).
//! * **Exactness caveat** — block layout and `--max-hits` set the dedup
//!   scope, so different layouts produce different (not wrong) HSP sets;
//!   keep a frozen digest per layout.
//!
//! # Library and binary
//!
//! The crate is a library with a thin binary. Its public items are
//! [`run_cli_from`], which runs one command in the calling process and
//! returns its error instead of exiting, [`cli_main`], which runs that
//! command line and ends the process, and [`Fallible`], the error type
//! those functions return. The engine underneath is private.

mod benchmark;
mod census;
mod cli;
mod compare;
// Only the join of several blocks shares the query.
#[cfg_attr(
    not(all(
        feature = "find-hits-groups",
        feature = "ref-loc-buckets",
        feature = "gate-sieve"
    )),
    allow(dead_code)
)]
mod deal;
mod fasta;
mod gpu;
mod hits_estimate;
mod hsp;
mod index;
mod paired;
mod partition;
mod plan;
mod run;
mod scoring;
mod seed;
mod sequence;
mod sink;
mod timing;

use clap::{CommandFactory, Parser};
use cli::{Cli, Command};
use std::ffi::OsString;
use std::time::Instant;

/// The error type every command returns: anything boxed, printed as `error: {e}`.
pub type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

/// Whether any of the `run`-only join flags is present on a
/// `benchmark` command line, by clap's value source:
/// `--join-merge 0` and `--join-windows 0` count as present though their
/// values are the defaults. The parsed values are the fallback if the
/// matches cannot be rebuilt from the same argv.
fn benchmark_join_present(argv: &[OsString], run: &cli::RunArgs) -> bool {
    if run.join
        || run.no_join
        || run.join_merge > 0
        || run.join_windows > 0
        || run.join_deal.is_some()
    {
        return true;
    }
    let Ok(matches) = Cli::command().try_get_matches_from(argv.iter().cloned()) else {
        return false;
    };
    let Some(matches) = matches.subcommand_matches("benchmark") else {
        return false;
    };
    ["join", "no_join", "join_merge", "join_windows", "join_deal"]
        .iter()
        .any(|id| {
            matches.contains_id(id)
                && matches.value_source(id) == Some(clap::parser::ValueSource::CommandLine)
        })
}

/// Whether `--join-merge`, `--join-windows` and `--join-deal` were written on
/// this `run` command line, by clap's value source (the way
/// [`benchmark_join_present`] reads it): `--join-merge 0` and
/// `--join-windows 0` count as given though their values are the defaults.
/// A command line the matches cannot be rebuilt from gives all `false`.
fn join_given_marks(argv: &[OsString]) -> (bool, bool, bool) {
    let Ok(matches) = Cli::command().try_get_matches_from(argv.iter().cloned()) else {
        return (false, false, false);
    };
    let Some(matches) = matches.subcommand_matches("run") else {
        return (false, false, false);
    };
    let given = |id: &str| {
        matches.contains_id(id)
            && matches.value_source(id) == Some(clap::parser::ValueSource::CommandLine)
    };
    (
        given("join_merge"),
        given("join_windows"),
        given("join_deal"),
    )
}

/// Run the standalone `hspZ` CLI from an explicit argument iterator (argv[0] included).
/// A clap error (help and version requests included) is returned as the `Err`
/// value; this function never exits the process.
pub fn run_cli_from<I, T>(args: I) -> Fallible<()>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let started = Instant::now();
    let pre_main_ms = timing::since_process_start_ms().unwrap_or(0.0);
    let argv: Vec<OsString> = args.into_iter().map(Into::into).collect();
    let cli = Cli::try_parse_from(argv.clone())
        .map_err(|e| -> Box<dyn std::error::Error> { Box::new(e) })?;
    match cli.command {
        Command::Run(mut args) => {
            // The join options settle before anything is read or opened.
            // The given marks follow the command line exactly
            // (a `--join-windows 0` counts as given).
            let (merge_given, windows_given, deal_given) = join_given_marks(&argv);
            args.join_merge_given = merge_given;
            args.join_windows_given = windows_given;
            args.join_deal_given = deal_given;
            args.settle_join_options()?;
            run::run(&args, pre_main_ms, started).map(|_| ())
        }
        Command::Index(args) => index::run(&args).map(|_| ()),
        Command::Benchmark(args) => {
            // Hidden in `benchmark --help` (see `cli::Command::Benchmark`):
            // refused here by command-line presence, as `benchmark` itself
            // refuses `--paired` (`--join-merge 0` and
            // `--join-windows 0` are present too).
            if benchmark_join_present(&argv, &args.run) {
                return Err("--join, --no-join, --join-merge, --join-windows and --join-deal are not supported by benchmark"
                    .into());
            }
            benchmark::benchmark(&args, pre_main_ms)
        }
        Command::Compare(args) => compare::compare(&args),
        Command::HitsEstimate(args) => hits_estimate::run(&args).map(|_| ()),
    }
}

/// Entry point for the standalone `hspZ` binary.
pub fn cli_main() {
    if let Err(e) = run_cli_from(std::env::args_os()) {
        match e.downcast::<clap::Error>() {
            Ok(clap_err) => clap_err.exit(),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A clap error is returned, not exited on: a bad option and a version
    /// request both come back as `Err` holding a `clap::Error`, and reaching
    /// the assertions below is the process still being alive.
    #[test]
    fn run_cli_from_returns_clap_errors_without_exiting() {
        let err = run_cli_from(["hspZ", "run", "--no-such-option"]).unwrap_err();
        assert!(
            err.downcast_ref::<clap::Error>().is_some(),
            "a usage error must hold a clap error: {err}"
        );
        let err = run_cli_from(["hspZ", "--version"]).unwrap_err();
        assert_eq!(
            err.downcast_ref::<clap::Error>()
                .expect("a version request must hold a clap error")
                .kind(),
            clap::error::ErrorKind::DisplayVersion
        );
    }

    /// The given marks follow the command line
    /// exactly, `--join-windows 0` included. Pure argv reading, no device.
    #[test]
    fn join_given_marks_follow_the_command_line() {
        let marks = |extra: &[&str]| -> (bool, bool, bool) {
            let mut argv: Vec<OsString> = ["hspz", "run", "-r", "r.fa", "-q", "q.fa"]
                .iter()
                .map(OsString::from)
                .collect();
            argv.extend(extra.iter().map(OsString::from));
            join_given_marks(&argv)
        };
        assert_eq!(
            marks(&[
                "--join",
                "--join-merge",
                "13000",
                "--join-windows",
                "2",
                "--join-deal",
                "query"
            ]),
            (true, true, true)
        );
        assert_eq!(marks(&["--join"]), (false, false, false));
        assert_eq!(
            marks(&["--join", "--join-windows", "0"]),
            (false, true, false)
        );
        assert_eq!(marks(&["--join-deal", "reference"]), (false, false, true));
    }

    /// Each join option alone, at its default value or another, is refused
    /// by name without `--join`; with `--join` the settle step accepts it
    /// (the run then fails on the missing inputs, which is a different error).
    #[test]
    fn join_options_without_join_are_refused_by_the_command_line() {
        let text = "--join-merge, --join-windows and --join-deal need --join";
        for extra in [
            vec!["--join-merge", "0"],
            vec!["--join-merge", "5"],
            vec!["--join-windows", "0"],
            vec!["--join-windows", "2"],
            vec!["--join-deal", "reference"],
            vec!["--join-deal", "query"],
        ] {
            let mut argv = vec!["hspZ", "run", "-r", "r.fa", "-q", "q.fa"];
            argv.extend(extra.iter().copied());
            assert_eq!(
                run_cli_from(argv.clone()).unwrap_err().to_string(),
                text,
                "{argv:?}"
            );
        }
        for extra in [
            vec!["--join", "--join-merge", "0"],
            vec!["--join", "--join-merge", "5"],
            vec!["--join", "--join-windows", "0"],
            vec!["--join", "--join-windows", "2"],
            vec!["--join", "--join-deal", "reference"],
            vec!["--join", "--join-merge", "5", "--join-deal", "query"],
        ] {
            let mut argv = vec!["hspZ", "run", "-r", "r.fa", "-q", "q.fa"];
            argv.extend(extra.iter().copied());
            let err = run_cli_from(argv.clone()).unwrap_err().to_string();
            assert_ne!(err, text, "{argv:?} must pass the settle step: {err}");
        }
    }

    /// `benchmark` refuses each of the five `run`-only
    /// flags by command-line presence, `--join-merge 0` and `--join-windows 0`
    /// included, before anything is read.
    #[test]
    fn benchmark_refuses_the_join_options_by_presence() {
        let text = "--join, --no-join, --join-merge, --join-windows and --join-deal are not supported by benchmark";
        for extra in [
            vec!["--join"],
            vec!["--no-join"],
            vec!["--join-merge", "5"],
            vec!["--join-merge", "0"],
            vec!["--join-windows", "2"],
            vec!["--join-windows", "0"],
            vec!["--join-deal", "query"],
        ] {
            let mut argv = vec!["hspZ", "benchmark", "-r", "r.fa", "-q", "q.fa"];
            argv.extend(extra);
            assert_eq!(
                run_cli_from(argv.clone()).unwrap_err().to_string(),
                text,
                "{argv:?}"
            );
        }
    }

    /// A list of several queries with `--join-merge` is
    /// refused by name once the list is read, before an output is made. A list of one
    /// query is not refused there. This goes through the real settle step, so it
    /// expects `HSPZ_ANCHOR_CENSUS` unset (and no `counters` feature, whose build
    /// the settle step refuses `--join` in).
    #[cfg(all(
        feature = "find-hits-groups",
        feature = "ref-loc-buckets",
        feature = "gate-sieve",
        not(feature = "counters")
    ))]
    #[test]
    fn join_merge_takes_one_query_of_a_list() {
        let dir = std::env::temp_dir().join(format!("hspz-merge-list-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("list.txt"), "a.fa\n# a comment\nb.fa\n").unwrap();
        let (reference, list, out) = (dir.join("r.fa"), dir.join("list.txt"), dir.join("out"));
        let argv = [
            "hspZ".as_ref(),
            "run".as_ref(),
            "-r".as_ref(),
            reference.as_os_str(),
            "--query-list".as_ref(),
            list.as_os_str(),
            "-o".as_ref(),
            out.as_os_str(),
            "-B".as_ref(),
            "5000".as_ref(),
            "--join".as_ref(),
            "--join-merge".as_ref(),
            "100".as_ref(),
        ];
        assert_eq!(
            run_cli_from(argv).unwrap_err().to_string(),
            "--join-merge takes one query: the list has 2"
        );
        assert!(!out.exists(), "an output was made before the refusal");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
