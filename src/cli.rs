// Copyright (c) 2026 The Hiller Lab at the Senckenberg Gesellschaft für Naturforschung
// Distributed under the terms of the GNU General Public License, Version 3.0.

// Author : Alejandro Gonzales-Irribarren
// Github : alejandrogzi
// Email  : alejandrxgzi@gmail.com

//! Command-line surface: `Cli`, the per-subcommand argument structs, and the
//! `Tuning` group that `CompareArgs` flattens. Every argument carries a short
//! flag where a letter survives clap's reserved `-h`/`-V`, so every
//! subcommand keeps a terse form.

use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "hspZ",
    bin_name = "hspZ",
    version = env!("CARGO_PKG_VERSION"),
    about = "GPU-accelerated high-scoring ungapped alignment pair backend",
    author = env!("CARGO_PKG_AUTHORS")
)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) command: Command,
}

/// The five subcommands hspZ accepts.
#[derive(Subcommand)]
pub(crate) enum Command {
    /// Seed, extend and filter one reference/query pair.
    Run(RunArgs),
    /// Write one reference's per-bin seed tables to an on-disk index.
    Index(IndexArgs),
    /// Cold/warm benchmark: timed runs against wall clock.
    // `BenchArgs` flattens `RunArgs`, but benchmark never takes `--index`
    // (it errors at startup): restore the original `-r` (required, no help)
    // and `--index` texts so `benchmark --help` stays byte-identical to what
    // it was before `run` made `-r` optional. The inherited
    // `required_unless_present("index")` is reset first: clap's debug
    // assertions reject `required` together with `required_unless*`. The
    // lossless-join flags are hidden the same way as `paired`: they are
    // `run` flags, and `run_cli_from` refuses them for `benchmark` before
    // anything runs.
    #[command(
        mut_arg("reference", |a| a
            .required_unless_present(clap::builder::Resettable::<clap::Id>::Reset)
            .required(true)
            .help(None)
            .long_help(None)),
        mut_arg("paired", |a| a.hide(true)),
        mut_arg("join", |a| a.hide(true)),
        mut_arg("no_join", |a| a.hide(true)),
        mut_arg("join_merge", |a| a.hide(true)),
        mut_arg("join_windows", |a| a.hide(true)),
        mut_arg("join_deal", |a| a.hide(true)),
        mut_arg("index", |a| a
            .help("Load per-bin reference tables from an on-disk index written by `hspZ index` \
                instead of rebuilding them. The run still parses the reference and plans as \
                usual, then requires the planned reference bins to equal the index's, or it \
                errors naming the mismatch")
            .long_help(None))
    )]
    Benchmark(BenchArgs),
    /// Run the C++ CUDA reference and this implementation back to back and
    /// compare runtime and HSP output.
    Compare(CompareArgs),
    /// Exact per-unit seed-hit estimates before any GPU work (CPU-only).
    HitsEstimate(HitsEstimateArgs),
}

#[derive(Args, Clone)]
pub(crate) struct RunArgs {
    /// Reference FASTA. Optional with `--index`: the index then supplies the
    /// records, and a FASTA given here is verified against the index in the
    /// background; no output is written until it matches.
    #[arg(short, long, required_unless_present = "index")]
    pub(crate) reference: Option<PathBuf>,
    #[arg(
        short,
        long,
        required_unless_present = "query_list",
        conflicts_with = "query_list"
    )]
    pub(crate) query: Option<PathBuf>,
    /// One query FASTA path per line (blank lines and `#` comments ignored).
    /// Batch: one reference × many queries, spread over `--gpus` workers by the
    /// same unit partition as single queries (a slot position never becomes a
    /// query-bin id). All-or-nothing: a failing job aborts the batch, so
    /// partial per-job outputs (and a truncated `-Z` archive) may remain on disk.
    #[arg(long, conflicts_with = "query")]
    pub(crate) query_list: Option<PathBuf>,
    /// Compare record i of `-r` only with record i of `-q` (same names, same
    /// order), plus strand only (`-S plus`, `--step 1`), and write
    /// `OUT/paired.segments`: for each pair, exactly the bytes a standalone
    /// `run -S plus` of its two records writes, concatenated in pair order.
    /// Built for many small independent region pairs (chain gap filling).
    #[arg(long)]
    pub(crate) paired: bool,
    /// Directory to write `tmp<n>.block<q>.r<r>.{plus,minus}.segments` into.
    #[arg(short, long, default_value = ".")]
    pub(crate) output: PathBuf,

    /// plus / minus / both
    #[arg(short = 'S', long, default_value = "both")]
    pub(crate) strand: String,
    /// 12of19, 14of22, or an arbitrary pattern of 1s, 0s and Ts.
    #[arg(short, long, default_value = "12of19")]
    pub(crate) seed: String,
    #[arg(short = 'e', long, default_value_t = 1)]
    pub(crate) step: u32,
    /// Don't allow one transition in a seed hit.
    #[arg(short, long)]
    pub(crate) notransition: bool,

    #[arg(short, long, default_value_t = 910)]
    pub(crate) xdrop: i32,
    #[arg(short = 'H', long, default_value_t = 3000)]
    pub(crate) hspthresh: i32,
    /// Don't apply the entropy correction to low-scoring segment pairs.
    #[arg(short = 'E', long)]
    pub(crate) noentropy: bool,
    /// Ambiguous nucleotide handling: `n`, `iupac`, or `<field>,<reward>,<penalty>`.
    #[arg(short, long, default_value = "")]
    pub(crate) ambiguous: String,
    /// Substitution matrix in LASTZ score-set format.
    #[arg(short = 'c', long)]
    pub(crate) scoring: Option<PathBuf>,

    #[arg(short = 'T', long, default_value = "")]
    pub(crate) target_prefix: String,
    #[arg(short = 'Q', long, default_value = "")]
    pub(crate) query_prefix: String,

    /// Query positions per seed batch; must be positive.
    #[arg(short = 'C', long, default_value_t = 250_000, value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) wga_chunk_size: u32,
    /// LASTZ interval size on the query; must be positive.
    #[arg(short = 'I', long, default_value_t = 10_000_000, value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) lastz_interval_size: u32,
    /// Target bin size in bases (not a hard cut; chromosomes stay atomic).
    /// Default 500 Mbp is the KegAlign-matched digest, and it stays the
    /// multi-GPU default: with `--gpus W` the unit partition spreads its work
    /// units over the workers, while coarser layouts (down to one bin per
    /// worker) measured 17-22% slower on a 2-GPU test host. Any other target is
    /// a *different* HSP set. Never overwritten from `--gpus`; `-B 0` runs a
    /// printed automatic layout (opt-in, for per-machine measurement). See
    /// <https://hillerlab.github.io/hspZ/docs/gpus/>.
    #[arg(short = 'B', long, default_value_t = 500_000_000)]
    pub(crate) seq_block_size: u32,
    /// Bin target for the *query* side; defaults to `--seq-block-size`.
    /// Splitting the reference is what balances workers — splitting the query only
    /// multiplies work units (`R × Q`), and each unit costs a query swap and its own
    /// `MAX_HITS` chunk boundary on every worker. Raise this above `-B` to pick a
    /// reference layout without paying for a query one. Changes the plan, so it
    /// changes the HSP set: keep a digest per layout.
    #[arg(long)]
    pub(crate) query_block_size: Option<u32>,
    /// Semantic hits per GPU chunk (target H); 0 derives KegAlign's `4194304 * GiB` default. Physical capacity C>=H is derived from free VRAM and only affects success/failure, never successful output bytes.
    #[arg(short, long, default_value_t = 0)]
    pub(crate) max_hits: u32,
    /// Worker threads for seed generation; 0 uses available parallelism.
    #[arg(short, long, default_value_t = 0)]
    pub(crate) threads: usize,
    /// N8: `find_hsps` grid blocks; 0 uses the compiled-in optimum (16384).
    #[arg(short = 'b', long, default_value_t = 0)]
    pub(crate) hsp_blocks: u32,
    /// Stage seeds in pageable memory. The default stages them in pinned host
    /// memory, which measured -0.5..-0.8% on an L4 and is what makes the H->D
    /// copy a DMA; backends without `cuMemHostAlloc` fall back automatically.
    #[arg(short = 'P', long)]
    pub(crate) no_pinned_seeds: bool,
    /// Reallocate `d_seeds` / `d_hit_num` per batch. The default reuses them,
    /// worth -3.5% (A) / -3.8% (B) on an L4.
    #[arg(long)]
    pub(crate) no_persistent_seed_buffers: bool,
    /// Bin records the way KegAlign does — sequential fill in input order, closing
    /// a block once it exceeds `--seq-block-size` — instead of the balanced planner.
    /// For matched-granularity benchmarking only: it makes block membership, and so
    /// the dedup scope, identical on both sides. The planner will not shrink the
    /// block size to fit the GPU in this mode; it errors instead, because shrinking
    /// would unmatch the granularity.
    #[arg(long)]
    pub(crate) kegalign_bins: bool,
    /// Write the plan's bin membership to this file and continue: one
    /// `side<TAB>bin<TAB>record_name<TAB>bp` line per record. Matched-granularity
    /// benchmarking compares it against KegAlign's `{ref,query}_block*.name`, which
    /// is the only way to *show* both tools binned the input the same way.
    #[arg(long)]
    pub(crate) dump_plan: Option<PathBuf>,
    /// Write a frozen executable plan (GPU `run` only, same binary required for replay).
    /// A second node given `--from-manifest` will *validate fit and fail*, not replan.
    #[arg(long)]
    pub(crate) dump_manifest: Option<PathBuf>,
    /// Replay a frozen plan from `--dump-manifest` (GPU `run` only). Requires the
    /// same binary, inputs, resolved scoring matrix, strand and record prefixes.
    /// The planner will not shrink bins or the hit cap.
    #[arg(long)]
    pub(crate) from_manifest: Option<PathBuf>,
    /// GPUs to run on; at most one worker per work unit under the unit
    /// partition (`HSPZ_WORKER_CAP=bins`: one per reference bin). With one
    /// worker per device and every device the same class (SM count, L2, clocks
    /// within 10%), the plan's work units are split across workers by estimated
    /// cost (reference bp x query bp per unit), falling back to count quotas
    /// unless that models at least 3% lighter (`HSPZ_UNIT_COST=count` forces count
    /// quotas, `hits:PATH` weighs units by a `hits-estimate` table); otherwise each
    /// worker owns whole reference bins by deterministic LPT
    /// (`HSPZ_UNIT_PARTITION=0|1` forces either). Output follows
    /// `WorkUnit.ordinal`, so it depends neither on the split nor on which GPU
    /// finished first. More workers than devices time-slices one GPU: a
    /// correctness configuration, not a performance one. Batch mode
    /// (`--query-list`) uses the same policy over `(job, unit)` slots.
    #[arg(short = 'G', long, default_value_t = 1)]
    pub(crate) gpus: usize,
    /// Wait for the GPU after every stage instead of enqueueing the whole
    /// per-batch chain. The default enqueues and waits only where the host needs a
    /// device result; on its own that was neutral (round 29), but together with the
    /// overlapped seed upload it is worth -1.51% on an L4 with disjoint ranges over
    /// six paired rounds (round 30).
    #[arg(long)]
    pub(crate) no_async_stages: bool,
    /// Upload each batch's seeds with a blocking copy at the point of use. The
    /// default uploads on a second stream one batch ahead, so the DMA overlaps the
    /// previous batch's kernels: exposed `H->D seeds` 5,734 -> 72 ms on an L4.
    /// The overlap needs pinned staging and the persistent seed buffers, and turns
    /// itself off when either is missing (ZLUDA has no `cuMemHostAlloc`, and an
    /// async copy from pageable memory blocks anyway).
    #[arg(long)]
    pub(crate) no_async_seed_copy: bool,
    /// Build each reference bin only when its turn comes. The default builds the
    /// next bin's pack + seed table on a worker thread while the current bin's
    /// work units run on the GPU; that build is the largest host cost the GPU
    /// cannot otherwise hide (7.1% of an L4 multi5 run).
    #[arg(long)]
    pub(crate) no_ref_prefetch: bool,

    /// Load per-bin reference tables from an on-disk index written by
    /// `hspZ index` instead of rebuilding them. The index MANIFEST supplies
    /// the reference records for planning, so `-r` is optional; a reference
    /// given with `-r` is verified against the index in the background
    /// before any output is written. The planned reference bins must equal
    /// the index's, or it errors naming the mismatch.
    #[arg(long)]
    pub(crate) index: Option<PathBuf>,

    /// Report the full wall-time accounting.
    #[arg(short = 'y', long)]
    pub(crate) time: bool,
    /// Report the hits-per-seed distribution.
    #[arg(short = 'd', long)]
    pub(crate) hit_stats: bool,
    /// Extend a run of score-gate survivors on one diagonal once instead of
    /// once per seed. For close genomes (a primate against a primate), where
    /// every seed of an aligned stretch extends to the same HSP; nothing to
    /// gain between distant ones. The output is the same; `#raw HSPs` then
    /// counts the records made, which is fewer. With an `--hspthresh` below 0
    /// the option is refused where the table would be used, which it is not
    /// with `--dump-raw` or `--hit-stats`.
    #[arg(long)]
    pub(crate) diagonal_runs: bool,
    /// Require the lossless join: a run that cannot use it stops and says why.
    /// Without `--join` and `--no-join` the join is used wherever it applies and its
    /// tables fit the device; where it does not, the run says so in one line and takes
    /// the path without it. Only hits that provably fail the score gate are dropped,
    /// so the same segment files are written either way. With the join, `#raw HSPs`
    /// counts the records made, which is fewer.
    #[arg(long, help_heading = "Lossless join")]
    pub(crate) join: bool,
    /// Never use the lossless join. The same segment files are written.
    #[arg(long, help_heading = "Lossless join", conflicts_with = "join")]
    pub(crate) no_join: bool,
    /// This run's join was chosen by the program, not asked for.
    #[arg(skip)]
    pub(crate) join_auto: bool,
    /// Why the program did not choose the join for this run.
    #[arg(skip)]
    pub(crate) join_auto_off: Option<String>,
    /// With `--join`: consecutive reference blocks of up to this many bases are
    /// joined as one (0, the default: every block by itself). The same segment files are written.
    /// When a run finds that merged blocks could let an extension's score pass 2^31
    /// (it says so in one line), it runs with unmerged blocks and without windows; the output is the same.
    #[arg(
        long,
        help_heading = "Lossless join",
        default_value_t = 0,
        value_name = "BASES"
    )]
    pub(crate) join_merge: u64,
    /// With several GPUs: `reference` (the default) is the usual scheduling, which
    /// may split a reference block's units between workers; `query` gives every
    /// worker the whole reference (in merged blocks) and a share of the query's
    /// chunks, and needs `--join-merge`. With `--gpus 1` the option changes nothing.
    /// The same segment files are written.
    #[arg(long = "join-deal", help_heading = "Lossless join", value_parser = ["reference", "query"], value_name = "reference|query")]
    pub(crate) join_deal: Option<String>,
    /// Set when `--join-deal query` is given: with `join_merge` and several
    /// workers, each holds the whole reference and joins a share of the query's chunks. The
    /// same output.
    #[arg(skip)]
    pub(crate) join_deal_query: bool,
    /// With `--join`: hold the reference's stored bases for one of this many windows
    /// of seed words at a time (0 or 1, the default: the whole reference); at most
    /// 64. The same segment files are written.
    /// When a run finds that merged blocks could let an extension's score pass 2^31
    /// (it says so in one line), it runs with unmerged blocks and without windows; the output is the same.
    #[arg(
        long,
        help_heading = "Lossless join",
        default_value_t = 0,
        value_name = "W"
    )]
    pub(crate) join_windows: u32,
    /// Whether the user gave the join-merge value on the command line, set
    /// from that command line, so that a value given without `--join` is
    /// refused even when it is the default.
    #[arg(skip)]
    pub(crate) join_merge_given: bool,
    /// Whether the user gave the join-windows value on the command line, set
    /// from that command line, so that a value given without `--join` is
    /// refused even when it is the default.
    #[arg(skip)]
    pub(crate) join_windows_given: bool,
    /// Whether the user gave the join-deal value on the command line, set
    /// from that command line, so it is refused by name without `--join`.
    #[arg(skip)]
    pub(crate) join_deal_given: bool,
    /// Set in the effective arguments of a run that asked for merged blocks
    /// and runs with unmerged blocks instead: the proof-tables refusal
    /// reads it, so it advises for this run's merge state alone.
    #[arg(skip)]
    #[cfg_attr(
        not(all(
            feature = "find-hits-groups",
            feature = "ref-loc-buckets",
            feature = "gate-sieve"
        )),
        allow(dead_code)
    )]
    pub(crate) blocks_not_merged: bool,
    /// Stop after CPU preprocessing and report seed/hit counts. Needs no GPU.
    #[arg(short = 'u', long)]
    pub(crate) cpu_only: bool,
    /// Write every pre-dedup HSP to this file as
    /// `strand ref_start query_start len score`.
    #[arg(long)]
    pub(crate) dump_raw: Option<PathBuf>,

    /// Split each output file along its diagonal, KegAlign-style, emitting
    /// `*.split1.segments` onward instead of one file. Partitions the HSP
    /// structs directly — no unsplit file is written first.
    #[arg(short = 'D', long)]
    pub(crate) diagonal_partition: bool,
    /// Write output into one `.tar.gz` instead of a directory. Without a path,
    /// `<output>.tar.gz` is used. Archived directly from the formatted bytes.
    /// In batch mode (`--query-list`) one archive per job is written
    /// (`OUT/000001.tar.gz` …) and a custom path value is ignored (a note is
    /// printed).
    #[arg(short = 'Z', long, num_args = 0..=1, default_missing_value = "-", require_equals = false)]
    pub(crate) tarball: Option<PathBuf>,
}

/// Whether the lossless join's seed gate refuses this seed pattern:
/// `gpu::context::free_positions` errors on more than 32 bases or 15 care
/// positions. The `#[cfg]` pairs mirror the gate on `gpu::context` itself
/// (`gpu/mod.rs`), so a build without the join's features never names the
/// module; there the settle step's not-in-this-build refusal below is the
/// one that fires for `--join`.
#[cfg(all(
    feature = "find-hits-groups",
    feature = "ref-loc-buckets",
    feature = "gate-sieve"
))]
fn join_seed_refused(seed: &str) -> bool {
    matches!(
        crate::seed::Shape::parse(seed),
        Ok(shape) if crate::gpu::context::free_positions(shape.size, &shape.pos).is_err()
    )
}

#[cfg(not(all(
    feature = "find-hits-groups",
    feature = "ref-loc-buckets",
    feature = "gate-sieve"
)))]
fn join_seed_refused(_seed: &str) -> bool {
    false
}

/// The `(reward, penalty)` the `N` row of the substitution matrix gets from
/// `--ambiguous`, when the first field is `n` or `iupac` (so the row is built
/// from these values at all; `None` otherwise, and when a triplet does not
/// parse — `build_sub_mat` refuses that later, before any output). Mirrors
/// `scoring::build_sub_mat`: a three-field value parses reward and negated
/// penalty; the bare `n`/`iupac` score 0; any other shape scores -100/-100.
fn ambiguous_n_scores(ambiguous: &str) -> Option<(i32, i32)> {
    let fields: Vec<&str> = ambiguous.split(',').collect();
    if fields[0] != "n" && fields[0] != "iupac" {
        return None;
    }
    if fields.len() == 3 {
        let reward = fields[1].parse::<i32>().ok()?;
        let penalty = fields[2].parse::<i32>().ok()?.checked_neg()?;
        Some((reward, penalty))
    } else if ambiguous == "n" || ambiguous == "iupac" {
        Some((0, 0))
    } else {
        Some((-100, -100))
    }
}

impl RunArgs {
    /// Settles the command line's lossless-join options: refuses the
    /// combinations by name (in the order below) and derives
    /// `join_deal_query`, which the parser never fills. Called before
    /// anything is read or opened.
    pub(crate) fn settle_join_options(&mut self) -> Result<(), String> {
        let env: Vec<(String, String)> = std::env::vars_os()
            .map(|(name, value)| {
                (
                    name.to_string_lossy().into_owned(),
                    value.to_string_lossy().into_owned(),
                )
            })
            .collect();
        self.settle_join_options_with_env(
            crate::census::SurvivorAudit::enabled(),
            cfg!(all(
                feature = "find-hits-groups",
                feature = "ref-loc-buckets",
                feature = "gate-sieve"
            )),
            cfg!(feature = "counters"),
            &env,
        )
    }

    /// [`Self::settle_join_options`] with the census switch and the build
    /// features given, so a test can name those refusals without setting the
    /// process environment or building another feature set. The environment
    /// passed here is empty: the check-of-the-path-without-the-join reason
    /// never fires through this entry point.
    #[cfg(test)]
    fn settle_join_options_with(
        &mut self,
        census: bool,
        join_built: bool,
        counters: bool,
    ) -> Result<(), String> {
        self.settle_join_options_with_env(census, join_built, counters, &[])
    }

    /// [`Self::settle_join_options_with`] with the process environment given
    /// as name/value pairs, for the check-of-the-path-without-the-join reason.
    /// With neither `--join` nor `--no-join`, the strict condition list runs
    /// on a copy with `join` set: a refusal switches the automatic join off
    /// with that refusal as the reason, and a pass switches it on. An
    /// explicit `--join` keeps the refusal as an error and ignores the
    /// environment reason; `--no-join` settles with the join off.
    fn settle_join_options_with_env(
        &mut self,
        census: bool,
        join_built: bool,
        counters: bool,
        env: &[(String, String)],
    ) -> Result<(), String> {
        if !self.join
            && (self.join_merge_given
                || self.join_merge > 0
                || self.join_windows_given
                || self.join_windows > 0
                || self.join_deal_given
                || self.join_deal.is_some())
        {
            return Err("--join-merge, --join-windows and --join-deal need --join".into());
        }
        if self.no_join {
            self.join = false;
            self.join_auto = false;
            self.join_auto_off = None;
            self.join_deal_query = false;
            return Ok(());
        }
        if self.join {
            self.join_strict_refusal(census, join_built, counters)?;
            self.join_auto = false;
            self.join_auto_off = None;
            self.join_deal_query = self.join_deal.as_deref() == Some("query");
            return Ok(());
        }
        let mut probe = self.clone();
        probe.join = true;
        if let Err(text) = probe.join_strict_refusal(census, join_built, counters) {
            self.join = false;
            self.join_auto = false;
            self.join_auto_off = Some(text);
            self.join_deal_query = false;
            return Ok(());
        }
        if let Some(reason) = plain_path_check_reason(env) {
            self.join = false;
            self.join_auto = false;
            self.join_auto_off = Some(reason);
            self.join_deal_query = false;
            return Ok(());
        }
        self.join = true;
        self.join_auto = true;
        self.join_auto_off = None;
        self.join_deal_query = false;
        Ok(())
    }

    /// The strict request's condition list, in its settled order: the first
    /// refusal as an error text, or a pass.
    fn join_strict_refusal(
        &self,
        census: bool,
        join_built: bool,
        counters: bool,
    ) -> Result<(), String> {
        if self.join && self.index.is_some() {
            return Err("--join cannot be combined with --index (an index does not hold the reference's soft-masked bases)".into());
        }
        if !self.join
            && (self.join_merge_given
                || self.join_merge > 0
                || self.join_windows_given
                || self.join_windows > 0
                || self.join_deal_given
                || self.join_deal.is_some())
        {
            return Err("--join-merge, --join-windows and --join-deal need --join".into());
        }
        if self.join_deal.as_deref() == Some("query") && self.join_merge == 0 {
            return Err("--join-deal query needs --join-merge".into());
        }
        if self.join_windows > 64 {
            return Err("--join-windows takes at most 64 windows".into());
        }
        // Combinations the engine refuses only after
        // outputs are opened, ignores, or sends to another engine are refused
        // here, before anything is read or opened.
        if self.join && self.hit_stats {
            return Err("--join cannot be combined with --hit-stats".into());
        }
        if self.join && self.dump_raw.is_some() {
            return Err("--join cannot be combined with --dump-raw".into());
        }
        if self.join && self.paired {
            return Err("--join cannot be combined with --paired".into());
        }
        if self.join && self.cpu_only {
            return Err("--join cannot be combined with --cpu-only".into());
        }
        if self.join && census {
            return Err("--join cannot be combined with HSPZ_ANCHOR_CENSUS".into());
        }
        if self.join && join_seed_refused(&self.seed) {
            return Err(format!(
                "--join cannot be combined with --seed {} (the join takes seeds of up to 32 bases and 15 care positions)",
                self.seed
            ));
        }
        if self.join && !join_built {
            return Err("--join is not in this build (it needs the find-hits-groups, ref-loc-buckets and gate-sieve features)".into());
        }
        if self.join && counters {
            return Err("--join cannot be combined with a build that has `counters`".into());
        }
        if self.join_merge > 0 && self.xdrop <= 0 {
            return Err("--join-merge cannot be combined with --xdrop 0 or less (the merge is ignored there)".into());
        }
        // Scoring settings the lossless proof
        // refuses in `proof::maxima` (a mismatch maximum above zero) that are
        // knowable from the arguments alone, refused here before anything is
        // read or opened. Exactly two rows of the substitution matrix are
        // rebuilt from the arguments alone, independent of a `--scoring`
        // file and of whether either sequence holds an `X` (`scoring.rs`):
        // the separator row scores `-10 * xdrop` against every symbol, so
        // a negative X-drop in the range `build_sub_mat` can form makes the
        // transition and transversion maxima positive (a more negative
        // X-drop is already refused by `build_sub_mat` before any output);
        // and the `N` row scores its reward against an `N` and its penalty
        // against a base, pairs `maxima` always includes, so a positive
        // reward or penalty does the same. The scoring file's own block and
        // the presence of `X` symbols depend on files read later, so they
        // are not knowable here and keep their later refusal.
        if self.join && self.xdrop < 0 && self.xdrop >= i32::MIN / 10 {
            return Err(format!(
                "--join cannot be combined with --xdrop {} (its separator would score -10 x xdrop, a positive mismatch score the lossless proof refuses)",
                self.xdrop
            ));
        }
        if self.join
            && let Some((reward, penalty)) = ambiguous_n_scores(&self.ambiguous)
            && (reward > 0 || penalty > 0)
        {
            return Err(format!(
                "--join cannot be combined with --ambiguous {} (an N would score above zero against an N or a base, a positive mismatch score the lossless proof refuses)",
                self.ambiguous
            ));
        }
        if self.join_deal.as_deref() == Some("query") && self.query_list.is_some() {
            return Err("--join-deal query cannot be combined with --query-list".into());
        }
        // `--join-merge` with `--query-list` is not refused here: a list of
        // one job merges exactly as a single `--query` does. A list of more
        // than one job is refused by name in `run_batch`, where the read
        // list's length is known, before any output is opened.
        Ok(())
    }
}

/// The reason a check of the path without the join switches the automatic
/// join off, from environment name/value pairs: a name under `HSPZ_` outside
/// `HSPZ_JOIN_` with the value `check` or a value starting `check:`, or with
/// a name ending `_CHECK` and a value other than `0` (an empty value counts
/// as asked). A sieve count report asked for with
/// `HSPZ_GATE_SIEVE_COUNT=1` — the value the sieve reads as asking for its
/// count (`gpu::GateSieve::new` sets its count when the variable is `1`) —
/// switches it off with its own reason.
fn plain_path_check_reason(env: &[(String, String)]) -> Option<String> {
    env.iter().find_map(|(name, value)| {
        if name == "HSPZ_GATE_SIEVE_COUNT" && value == "1" {
            return Some(format!(
                "a report of the path without the join is asked for ({name}={value})"
            ));
        }
        let qualifies = name.starts_with("HSPZ_")
            && !name.starts_with("HSPZ_JOIN_")
            && (value == "check"
                || value.starts_with("check:")
                || (name.ends_with("_CHECK") && value != "0"));
        qualifies
            .then(|| format!("a check of the path without the join is asked for ({name}={value})"))
    })
}

#[derive(Args)]
pub(crate) struct IndexArgs {
    /// Reference FASTA (or FASTA.gz / 2bit) to index.
    #[arg(short, long)]
    pub(crate) reference: PathBuf,
    /// Directory to write the index into. Required; must not exist yet
    /// (no --force: delete it or pick another path).
    #[arg(long)]
    pub(crate) index: PathBuf,
    /// 12of19, 14of22, or an arbitrary pattern of 1s, 0s and Ts.
    #[arg(short, long, default_value = "12of19")]
    pub(crate) seed: String,
    #[arg(short = 'e', long, default_value_t = 1)]
    pub(crate) step: u32,
    /// Target bin size in bases, as in `run` (`-B 0` rejected: the automatic
    /// layout is device-dependent and cannot be frozen into an index).
    #[arg(short = 'B', long, default_value_t = 500_000_000)]
    pub(crate) seq_block_size: u32,
    /// Bin records the way KegAlign does — sequential fill in input order —
    /// instead of the balanced planner. Must match the `run` side.
    #[arg(long)]
    pub(crate) kegalign_bins: bool,
    /// Worker threads for seed generation; 0 uses available parallelism.
    #[arg(short, long, default_value_t = 0)]
    pub(crate) threads: usize,
    /// Report per-bin build/write timings and payload sizes.
    #[arg(short = 'y', long)]
    pub(crate) time: bool,
    /// Rejected: the index stores unprefixed names; pass --target-prefix on run.
    #[arg(short = 'T', long, hide = true)]
    pub(crate) target_prefix: Option<String>,
}

#[derive(Args)]
pub(crate) struct BenchArgs {
    #[command(flatten)]
    pub(crate) run: RunArgs,
    /// Timed Seed + Filter iterations after the warmup.
    #[arg(short, long, default_value_t = 20)]
    pub(crate) iterations: u32,
    /// Untimed iterations first.
    #[arg(short, long, default_value_t = 3)]
    pub(crate) warmup: u32,
    /// Launches used to price ZLUDA's per-launch overhead.
    #[arg(short = 'l', long, default_value_t = 200)]
    pub(crate) launch_probe: u32,

    /// Append one JSON record per warm iteration to this file.
    #[arg(short = 'j', long)]
    pub(crate) json: Option<PathBuf>,
    /// Variant label recorded in each JSON record (e.g. `nvidia-segment-align16`).
    #[arg(short = 'v', long, default_value = "baseline")]
    pub(crate) variant: String,
    /// Workload label recorded in each JSON record (e.g. `A`).
    #[arg(short = 'k', long, default_value = "unnamed")]
    pub(crate) workload: String,
    /// A JSON object merged into each record's `environment`. The runner fills
    /// this with the things a shell knows and this binary should not shell out
    /// for: git commit, rustc/cargo versions, GPU name, Slurm ids.
    #[arg(short = 'f', long, default_value = "{}")]
    pub(crate) env_json: String,
}

#[derive(Args)]
pub(crate) struct CompareArgs {
    #[arg(short, long)]
    pub(crate) reference: PathBuf,
    #[arg(short, long)]
    pub(crate) query: PathBuf,
    /// The C++ CUDA oracle.
    #[arg(short = 'k', long, default_value = "/tmp/kegalign/build/kegalign")]
    pub(crate) kegalign: PathBuf,
    /// `LD_PRELOAD` for the oracle process. Empty (the default) inherits this
    /// process's environment. Running the Thrust/CUB reference under ZLUDA needs a
    /// legacy-stream shim here, so a ZLUDA host must pass its own path.
    #[arg(short = 'L', long, default_value = "")]
    pub(crate) ld_preload: String,
    /// `LD_LIBRARY_PATH` for the oracle process. Empty (the default) inherits this
    /// process's environment rather than clearing it.
    #[arg(short = 'l', long, default_value = "")]
    pub(crate) ld_library_path: String,
    /// Where to keep both runs' output. Defaults to a fresh temp directory.
    #[arg(short = 'w', long)]
    pub(crate) workdir: Option<PathBuf>,
    #[command(flatten)]
    pub(crate) tuning: Tuning,
}

/// CPU-only exact seed-hit estimator (R92 PR1): same planning inputs as
/// `run` (bins/blocks identical to what `run` would freeze), no CUDA.
#[derive(Args, Clone)]
pub(crate) struct HitsEstimateArgs {
    #[arg(short, long)]
    pub(crate) reference: PathBuf,
    #[arg(short, long)]
    pub(crate) query: PathBuf,
    /// Target bin size in bases, as in `run` (`-B 0` resolves to the default).
    #[arg(short = 'B', long, default_value_t = 500_000_000)]
    pub(crate) seq_block_size: u32,
    /// Bin target for the query side; defaults to `--seq-block-size`.
    #[arg(long)]
    pub(crate) query_block_size: Option<u32>,
    /// Bin records the way KegAlign does (sequential fill, not LPT).
    #[arg(long)]
    pub(crate) kegalign_bins: bool,
    /// 12of19, 14of22, or an arbitrary pattern of 1s, 0s and Ts (k<=12).
    #[arg(long, default_value = "12of19")]
    pub(crate) seed: String,
    #[arg(short = 'e', long, default_value_t = 1)]
    pub(crate) step: u32,
    /// Don't allow one transition in a seed hit.
    #[arg(long)]
    pub(crate) notransition: bool,
    /// plus / minus / both
    #[arg(short = 'S', long, default_value = "both")]
    pub(crate) strand: String,
    /// Worker threads for histogram passes; 0 uses available parallelism.
    #[arg(short, long, default_value_t = 0)]
    pub(crate) threads: usize,
    /// LASTZ interval size, as in `run` (`-I`): interval boundaries decide
    /// which shared window starts the pipeline seeds once and which twice.
    #[arg(short = 'I', long, default_value_t = 10_000_000)]
    pub(crate) lastz_interval_size: u32,
    /// Query seed chunk size, as in `run` (`-C`): the interval schedule
    /// (`seed::chunks`) is part of the count, so this must match `run`.
    #[arg(short = 'C', long, default_value_t = 250_000)]
    pub(crate) wga_chunk_size: u32,
    /// Count every S-th query window start and scale by S (approximation).
    #[arg(long, default_value_t = 1)]
    pub(crate) stride: u32,
    /// Write the plan's bin membership to this file and continue.
    #[arg(long)]
    pub(crate) dump_plan: Option<PathBuf>,
}

#[derive(Args, Clone)]
pub(crate) struct Tuning {
    #[arg(short, long, default_value = "12of19")]
    pub(crate) seed: String,
    #[arg(short, long, default_value_t = 910)]
    pub(crate) xdrop: i32,
    #[arg(short = 'H', long, default_value_t = 3000)]
    pub(crate) hspthresh: i32,
    #[arg(short = 'c', long)]
    pub(crate) scoring: Option<PathBuf>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The short flags must parse without collisions — clap errors at parse
    /// time if two args in one subcommand share a letter, so this exercises
    /// every grouped flag set at least once.
    #[test]
    fn short_flags_parse() {
        match Cli::try_parse_from(["hspz", "run", "-r", "r.fa", "-q", "q.fa", "-o", "out"])
            .unwrap()
            .command
        {
            Command::Run(args) => {
                assert_eq!(args.reference, Some(PathBuf::from("r.fa")));
                assert_eq!(args.query, Some(PathBuf::from("q.fa")));
                assert_eq!(args.output, PathBuf::from("out"));
            }
            _ => panic!("wrong subcommand"),
        }
        match Cli::try_parse_from(["hspz", "benchmark", "-r", "r.fa", "-q", "q.fa", "-i", "5"])
            .unwrap()
            .command
        {
            Command::Benchmark(args) => assert_eq!(args.iterations, 5),
            _ => panic!("wrong subcommand"),
        }
        match Cli::try_parse_from([
            "hspZ", "compare", "-r", "r.fa", "-q", "q.fa", "-k", "keg", "-w", "wd",
        ])
        .unwrap()
        .command
        {
            Command::Compare(args) => {
                assert_eq!(args.kegalign, PathBuf::from("keg"));
                assert_eq!(args.workdir, Some(PathBuf::from("wd")));
            }
            _ => panic!("wrong subcommand"),
        }
        // Bare `-Z` must parse (optional value, clap's `-` sentinel), and
        // `-Z <path>` must still take the path.
        match Cli::try_parse_from(["hspz", "run", "-r", "r.fa", "-q", "q.fa", "-Z", "o.tgz"])
            .unwrap()
            .command
        {
            Command::Run(args) => assert_eq!(args.tarball, Some(PathBuf::from("o.tgz"))),
            _ => panic!("wrong subcommand"),
        }
        // `--query-list` is mutually exclusive with `-q/--query`, and `-q`
        // becomes optional so one of the two must be present.
        assert!(
            Cli::try_parse_from(["hspz", "run", "-r", "r.fa", "-o", "out"]).is_err(),
            "one of -q/--query-list is required"
        );
        match Cli::try_parse_from([
            "hspz",
            "run",
            "-r",
            "r.fa",
            "--query-list",
            "q.txt",
            "-o",
            "out",
        ])
        .unwrap()
        .command
        {
            Command::Run(args) => {
                assert_eq!(args.query, None);
                assert_eq!(args.query_list, Some(PathBuf::from("q.txt")));
            }
            _ => panic!("wrong subcommand"),
        }
        assert!(
            Cli::try_parse_from([
                "hspz",
                "run",
                "-r",
                "r.fa",
                "-q",
                "q.fa",
                "--query-list",
                "q.txt",
            ])
            .is_err(),
            "-q and --query-list must conflict"
        );
        // A zero interval or chunk size never reaches the seeder: `-I 0` used to
        // loop forever in `sequence::intervals`.
        for flag in ["-I", "-C"] {
            assert!(
                Cli::try_parse_from(["hspz", "run", "-r", "r.fa", "-q", "q.fa", flag, "0"])
                    .is_err(),
                "{flag} 0 must be rejected"
            );
        }
    }

    /// With `--index` the reference comes from the MANIFEST, so `-r` is
    /// optional; without it, the run still requires `-r`.
    #[test]
    fn reference_optional_only_with_index() {
        match Cli::try_parse_from(["hspz", "run", "--index", "idx", "-q", "q.fa"])
            .unwrap()
            .command
        {
            Command::Run(args) => {
                assert_eq!(args.reference, None);
                assert_eq!(args.index, Some(PathBuf::from("idx")));
            }
            _ => panic!("wrong subcommand"),
        }
        assert!(
            Cli::try_parse_from(["hspz", "run", "-q", "q.fa"]).is_err(),
            "-r is required without --index"
        );
    }

    /// Parses a `run` command line carrying `extra` past the required pair.
    fn parsed_run(extra: &[&str]) -> RunArgs {
        let mut argv = vec!["hspz", "run", "-r", "r.fa", "-q", "q.fa"];
        argv.extend_from_slice(extra);
        match Cli::try_parse_from(argv).unwrap().command {
            Command::Run(args) => args,
            _ => panic!("wrong subcommand"),
        }
    }

    /// Renders one subcommand's long `--help` text.
    fn subcommand_help(name: &str) -> String {
        use clap::CommandFactory;
        let mut cmd = Cli::command();
        cmd.find_subcommand_mut(name)
            .expect("subcommand exists")
            .render_long_help()
            .to_string()
    }

    /// Each lossless-join flag sets its field at parse time; the derived
    /// field (`join_deal_query`) moves only in the settle step.
    #[test]
    fn join_parse_and_settle() {
        let mut args = parsed_run(&[
            "--join",
            "--join-merge",
            "13000",
            "--join-windows",
            "2",
            "--join-deal",
            "query",
        ]);
        assert!(args.join);
        assert_eq!(args.join_merge, 13_000);
        assert_eq!(args.join_windows, 2);
        assert_eq!(args.join_deal.as_deref(), Some("query"));
        assert!(
            !args.join_deal_query,
            "join_deal_query is derived by the settle step"
        );
        args.settle_join_options_with(false, true, false).unwrap();
        assert!(args.join_deal_query);

        let mut args = parsed_run(&["--join", "--join-deal", "reference"]);
        args.settle_join_options_with(false, true, false).unwrap();
        assert!(!args.join_deal_query);

        assert!(
            Cli::try_parse_from([
                "hspz",
                "run",
                "-r",
                "r.fa",
                "-q",
                "q.fa",
                "--join-deal",
                "bogus",
            ])
            .is_err(),
            "only `reference` and `query` are dealt"
        );
    }

    /// Every refusal of the settle step, with its whole text, in order.
    #[test]
    fn join_option_refusals_name_the_conflict() {
        let err = |mut args: RunArgs| {
            args.settle_join_options_with(false, true, false)
                .unwrap_err()
        };

        let with_index =
            match Cli::try_parse_from(["hspz", "run", "--index", "idx", "-q", "q.fa", "--join"])
                .unwrap()
                .command
            {
                Command::Run(args) => args,
                _ => panic!("wrong subcommand"),
            };
        assert_eq!(
            err(with_index),
            "--join cannot be combined with --index (an index does not hold the reference's soft-masked bases)"
        );

        assert_eq!(
            err(parsed_run(&["--join-merge", "5"])),
            "--join-merge, --join-windows and --join-deal need --join"
        );
        assert_eq!(
            err(parsed_run(&["--join", "--join-deal", "query"])),
            "--join-deal query needs --join-merge"
        );
        assert_eq!(
            err(parsed_run(&["--join-windows", "2"])),
            "--join-merge, --join-windows and --join-deal need --join"
        );
        assert_eq!(
            err(parsed_run(&["--join", "--join-windows", "65"])),
            "--join-windows takes at most 64 windows"
        );
        // The combined refusal precedes the deal refusal.
        assert_eq!(
            err(parsed_run(&["--join-merge", "5", "--join-deal", "query"])),
            "--join-merge, --join-windows and --join-deal need --join"
        );
    }

    /// Every other by-name refusal of the settle step,
    /// with its whole text. The census and build-feature refusals go through
    /// the inner settle with those switches given (no process environment, no
    /// second feature set).
    #[test]
    fn join_option_refusals_cover_the_engine_conflicts() {
        let err = |mut args: RunArgs| {
            args.settle_join_options_with(false, true, false)
                .unwrap_err()
        };
        let parsed_list = |extra: &[&str]| -> RunArgs {
            let mut argv = vec!["hspz", "run", "-r", "r.fa", "--query-list", "q.txt"];
            argv.extend_from_slice(extra);
            match Cli::try_parse_from(argv).unwrap().command {
                Command::Run(args) => args,
                _ => panic!("wrong subcommand"),
            }
        };

        assert_eq!(
            err(parsed_run(&["--join", "--hit-stats"])),
            "--join cannot be combined with --hit-stats"
        );
        assert_eq!(
            err(parsed_run(&["--join", "--dump-raw", "raw.txt"])),
            "--join cannot be combined with --dump-raw"
        );
        assert_eq!(
            err(parsed_run(&["--join", "--paired"])),
            "--join cannot be combined with --paired"
        );
        assert_eq!(
            err(parsed_run(&["--join", "--cpu-only"])),
            "--join cannot be combined with --cpu-only"
        );
        let mut census = parsed_run(&["--join"]);
        assert_eq!(
            census
                .settle_join_options_with(true, true, false)
                .unwrap_err(),
            "--join cannot be combined with HSPZ_ANCHOR_CENSUS"
        );
        // 12 care positions in 33 bases: `free_positions` refuses size > 32.
        // This one needs the join's features, which gate `gpu::context`.
        #[cfg(all(
            feature = "find-hits-groups",
            feature = "ref-loc-buckets",
            feature = "gate-sieve"
        ))]
        {
            let long_seed = format!("{}{}", "1".repeat(12), "0".repeat(21));
            assert_eq!(
                err(parsed_run(&["--join", "--seed", long_seed.as_str()])),
                format!(
                    "--join cannot be combined with --seed {long_seed} (the join takes seeds of up to 32 bases and 15 care positions)"
                )
            );
        }
        let mut unbuilt = parsed_run(&["--join"]);
        assert_eq!(
            unbuilt
                .settle_join_options_with(false, false, false)
                .unwrap_err(),
            "--join is not in this build (it needs the find-hits-groups, ref-loc-buckets and gate-sieve features)"
        );
        let mut counters = parsed_run(&["--join"]);
        assert_eq!(
            counters
                .settle_join_options_with(false, true, true)
                .unwrap_err(),
            "--join cannot be combined with a build that has `counters`"
        );
        for tail in [&["--xdrop", "0"][..], &["--xdrop=-5"][..]] {
            let mut argv: Vec<&str> = vec!["--join", "--join-merge", "100"];
            argv.extend_from_slice(tail);
            assert_eq!(
                err(parsed_run(&argv)),
                "--join-merge cannot be combined with --xdrop 0 or less (the merge is ignored there)"
            );
        }
        // `--join-merge` with a list is settled here: the count is checked
        // where the list is read (`run_batch`), so a one-job list merges.
        let mut one_job_list = parsed_list(&["--join", "--join-merge", "100"]);
        one_job_list
            .settle_join_options_with(false, true, false)
            .unwrap();
        assert_eq!(
            err(parsed_list(&[
                "--join",
                "--join-merge",
                "100",
                "--join-deal",
                "query",
            ])),
            "--join-deal query cannot be combined with --query-list"
        );
    }

    /// The scoring settings the lossless proof
    /// refuses (`proof::maxima`: a mismatch maximum above zero) that are
    /// knowable from the arguments alone — a negative X-drop (its separator
    /// row), and an `--ambiguous` whose `N` reward or penalty is positive
    /// (its `N` row) — each refused by name in the settle step.
    #[test]
    fn join_scoring_refusals_name_the_proof_maxima() {
        let err = |mut args: RunArgs| {
            args.settle_join_options_with(false, true, false)
                .unwrap_err()
        };

        assert_eq!(
            err(parsed_run(&["--join", "--xdrop=-1"])),
            "--join cannot be combined with --xdrop -1 (its separator would score -10 x xdrop, a positive mismatch score the lossless proof refuses)"
        );
        assert_eq!(
            err(parsed_run(&["--join", "--ambiguous", "iupac,5,20"])),
            "--join cannot be combined with --ambiguous iupac,5,20 (an N would score above zero against an N or a base, a positive mismatch score the lossless proof refuses)"
        );
        assert_eq!(
            err(parsed_run(&["--join", "--ambiguous", "n,0,-5"])),
            "--join cannot be combined with --ambiguous n,0,-5 (an N would score above zero against an N or a base, a positive mismatch score the lossless proof refuses)"
        );
        // The boundaries the proof does not refuse settle fine: X-drop 0 with
        // no merge (the separator scores 0), and `N` scores of 0 or less.
        for extra in [
            &["--join", "--xdrop", "0"][..],
            &["--join", "--ambiguous", "n"][..],
            &["--join", "--ambiguous", "iupac,0,0"][..],
            &["--join", "--ambiguous", "n,-5,20"][..],
        ] {
            let mut args = parsed_run(extra);
            args.settle_join_options_with(false, true, false).unwrap();
        }
    }

    /// A parsed plain `run` leaves all the join fields at their defaults;
    /// settling switches its join on as the program's choice.
    #[test]
    fn join_fields_default_to_off() {
        let mut args = parsed_run(&[]);
        assert!(!args.join);
        assert!(!args.no_join);
        assert!(!args.join_auto);
        assert_eq!(args.join_auto_off, None);
        assert_eq!(args.join_merge, 0);
        assert_eq!(args.join_deal, None);
        assert!(!args.join_deal_query);
        assert_eq!(args.join_windows, 0);
        assert!(!args.join_merge_given);
        assert!(!args.join_windows_given);
        assert!(!args.join_deal_given);
        assert!(!args.blocks_not_merged);
        args.settle_join_options_with(false, true, false).unwrap();
        assert!(args.join && args.join_auto);
        assert_eq!(args.join_auto_off, None);
        assert!(!args.join_deal_query);
    }

    /// `--join-deal` with either value and
    /// without `--join` is refused by name.
    #[test]
    fn join_deal_without_join_is_refused() {
        let err = |mut args: RunArgs| {
            args.settle_join_options_with(false, true, false)
                .unwrap_err()
        };
        for value in ["reference", "query"] {
            assert_eq!(
                err(parsed_run(&["--join-deal", value])),
                "--join-merge, --join-windows and --join-deal need --join",
                "{value} without --join"
            );
        }
        // The combined refusal still precedes the deal refusal.
        assert_eq!(
            err(parsed_run(&["--join-merge", "5", "--join-deal", "query"])),
            "--join-merge, --join-windows and --join-deal need --join"
        );
    }

    /// Each join option alone, at its default value or another, is refused
    /// by name without `--join` when its given mark is set (the mark the
    /// command line sets; `--join-merge 0` and `--join-windows 0` count);
    /// with `--join` the settle step accepts each.
    #[test]
    fn join_options_at_default_values_without_join_are_refused() {
        let text = "--join-merge, --join-windows and --join-deal need --join";
        for (extra, mark) in [
            (&["--join-merge", "0"][..], "merge"),
            (&["--join-merge", "5"][..], "merge"),
            (&["--join-windows", "0"][..], "windows"),
            (&["--join-windows", "2"][..], "windows"),
            (&["--join-deal", "reference"][..], "deal"),
            (&["--join-deal", "query"][..], "deal"),
        ] {
            let mut args = parsed_run(extra);
            match mark {
                "merge" => args.join_merge_given = true,
                "windows" => args.join_windows_given = true,
                _ => args.join_deal_given = true,
            }
            assert_eq!(
                args.settle_join_options_with(false, true, false)
                    .unwrap_err(),
                text,
                "{extra:?} without --join"
            );
        }
        for (extra, mark) in [
            (&["--join", "--join-merge", "0"][..], "merge"),
            (&["--join", "--join-merge", "5"][..], "merge"),
            (&["--join", "--join-windows", "0"][..], "windows"),
            (&["--join", "--join-windows", "2"][..], "windows"),
            (&["--join", "--join-deal", "reference"][..], "deal"),
            (
                &["--join", "--join-merge", "5", "--join-deal", "query"][..],
                "deal",
            ),
        ] {
            let mut args = parsed_run(extra);
            match mark {
                "merge" => args.join_merge_given = true,
                "windows" => args.join_windows_given = true,
                _ => args.join_deal_given = true,
            }
            args.settle_join_options_with(false, true, false).unwrap();
        }
    }

    /// A `run` with neither join option settles to the program's choice.
    #[test]
    fn plain_run_settles_to_the_automatic_join() {
        let mut args = parsed_run(&[]);
        args.settle_join_options_with_env(false, true, false, &[])
            .unwrap();
        assert!(args.join && args.join_auto);
        assert!(!args.no_join);
        assert_eq!(args.join_auto_off, None);
    }

    /// `--no-join` settles with the join off and no reason, and the two
    /// options refuse each other at parse time.
    #[test]
    fn no_join_settles_off_and_conflicts_with_join() {
        let mut args = parsed_run(&["--no-join"]);
        args.settle_join_options_with_env(false, true, false, &[])
            .unwrap();
        assert!(!args.join && !args.join_auto && args.no_join);
        assert_eq!(args.join_auto_off, None);
        assert!(
            Cli::try_parse_from([
                "hspz",
                "run",
                "-r",
                "r.fa",
                "-q",
                "q.fa",
                "--join",
                "--no-join",
            ])
            .is_err(),
            "--join and --no-join must conflict"
        );
    }

    /// Each strict refusal switches the automatic join off with that refusal
    /// as its reason: both outcomes asserted here, from the same arguments.
    #[test]
    #[allow(clippy::type_complexity)]
    fn automatic_join_off_reason_matches_the_strict_refusal() {
        let strict = |extra: &[&str], census: bool, built: bool, counters: bool| {
            let mut args = parsed_run(extra);
            args.settle_join_options_with_env(census, built, counters, &[])
                .unwrap_err()
        };
        let auto = |extra: &[&str], census: bool, built: bool, counters: bool| {
            let mut args = parsed_run(extra);
            args.settle_join_options_with_env(census, built, counters, &[])
                .unwrap();
            assert!(!args.join && !args.join_auto, "{extra:?}");
            args.join_auto_off
        };
        let cases: Vec<(&[&str], &[&str], bool, bool, bool)> = vec![
            (
                &["--join", "--index", "idx"],
                &["--index", "idx"],
                false,
                true,
                false,
            ),
            (
                &["--join", "--hit-stats"],
                &["--hit-stats"],
                false,
                true,
                false,
            ),
            (
                &["--join", "--dump-raw", "raw.txt"],
                &["--dump-raw", "raw.txt"],
                false,
                true,
                false,
            ),
            (&["--join", "--paired"], &["--paired"], false, true, false),
            (
                &["--join", "--cpu-only"],
                &["--cpu-only"],
                false,
                true,
                false,
            ),
            (&["--join"], &[], true, true, false),
            (&["--join"], &[], false, false, false),
            (&["--join"], &[], false, true, true),
            (
                &["--join", "--xdrop=-1"],
                &["--xdrop=-1"],
                false,
                true,
                false,
            ),
            (
                &["--join", "--ambiguous", "iupac,5,20"],
                &["--ambiguous", "iupac,5,20"],
                false,
                true,
                false,
            ),
        ];
        for (with_join, without, census, built, counters) in cases {
            assert_eq!(
                auto(without, census, built, counters),
                Some(strict(with_join, census, built, counters)),
                "{without:?}"
            );
        }
        #[cfg(all(
            feature = "find-hits-groups",
            feature = "ref-loc-buckets",
            feature = "gate-sieve"
        ))]
        {
            let long_seed = format!("{}{}", "1".repeat(12), "0".repeat(21));
            assert_eq!(
                auto(&["--seed", long_seed.as_str()], false, true, false),
                Some(strict(
                    &["--join", "--seed", long_seed.as_str()],
                    false,
                    true,
                    false
                ))
            );
        }
    }

    /// A check of the path without the join in the environment switches the
    /// automatic join off by name; an explicit `--join` ignores it.
    #[test]
    fn check_of_the_plain_path_environment_switches_the_automatic_join_off() {
        let env = |pairs: &[(&str, &str)]| -> Vec<(String, String)> {
            pairs
                .iter()
                .map(|(name, value)| (name.to_string(), value.to_string()))
                .collect()
        };
        let off = |pairs: &[(&str, &str)]| {
            let mut args = parsed_run(&[]);
            args.settle_join_options_with_env(false, true, false, &env(pairs))
                .unwrap();
            assert!(!args.join && !args.join_auto, "{pairs:?}");
            args.join_auto_off
        };
        assert_eq!(
            off(&[("HSPZ_FOLD", "check")]),
            Some("a check of the path without the join is asked for (HSPZ_FOLD=check)".into())
        );
        assert_eq!(
            off(&[("HSPZ_GATE_SIEVE_CHECK", "1")]),
            Some(
                "a check of the path without the join is asked for (HSPZ_GATE_SIEVE_CHECK=1)"
                    .into()
            )
        );
        assert_eq!(
            off(&[("HSPZ_HITS_BUCKETED", "check:3")]),
            Some(
                "a check of the path without the join is asked for (HSPZ_HITS_BUCKETED=check:3)"
                    .into()
            )
        );
        assert_eq!(
            off(&[("HSPZ_BUCKET_ORDER_CHECK", "")]),
            Some(
                "a check of the path without the join is asked for (HSPZ_BUCKET_ORDER_CHECK=)"
                    .into()
            )
        );
        assert_eq!(
            off(&[("HSPZ_GATE_SIEVE_COUNT", "1")]),
            Some(
                "a report of the path without the join is asked for (HSPZ_GATE_SIEVE_COUNT=1)"
                    .into()
            )
        );
        for pairs in [
            &[("HSPZ_GATE_SIEVE_CHECK", "0")][..],
            &[("HSPZ_JOIN_PROOF", "check")][..],
            &[("HSPZ_JOIN_WINDOWS_CHECK", "1")][..],
            &[("OTHER_CHECK", "1")][..],
            &[("HSPZ_FOLD", "1")][..],
            &[("HSPZ_HITS_BUCKETED", "1")][..],
            &[("HSPZ_GATE_SIEVE_COUNT", "0")][..],
        ] {
            let mut args = parsed_run(&[]);
            args.settle_join_options_with_env(false, true, false, &env(pairs))
                .unwrap();
            assert!(args.join && args.join_auto, "{pairs:?}");
            assert_eq!(args.join_auto_off, None, "{pairs:?}");
        }
        let mut args = parsed_run(&["--join"]);
        args.settle_join_options_with_env(false, true, false, &env(&[("HSPZ_FOLD", "check")]))
            .unwrap();
        assert!(args.join && !args.join_auto);
        assert_eq!(args.join_auto_off, None);
    }

    /// The join sub-options given without `--join` stay refusals, together
    /// with `--no-join` as without any join option.
    #[test]
    fn join_suboptions_without_join_are_refused_with_no_join_too() {
        let text = "--join-merge, --join-windows and --join-deal need --join";
        for extra in [
            &["--no-join", "--join-merge", "5"][..],
            &["--no-join", "--join-windows", "2"][..],
            &["--no-join", "--join-deal", "reference"][..],
            &["--no-join", "--join-deal", "query"][..],
            &["--join-merge", "5"][..],
            &["--join-windows", "2"][..],
            &["--join-deal", "query"][..],
        ] {
            let mut args = parsed_run(extra);
            assert_eq!(
                args.settle_join_options_with_env(false, true, false, &[])
                    .unwrap_err(),
                text,
                "{extra:?}"
            );
        }
    }

    /// `run --help` lists the lossless-join group; `benchmark --help` and
    /// `compare --help` list none of the new flags.
    #[test]
    fn run_help_lists_join_options_other_subcommands_do_not() {
        let flags = [
            "--join",
            "--no-join",
            "--join-merge",
            "--join-windows",
            "--join-deal",
        ];
        let run = subcommand_help("run");
        for flag in flags {
            // At the start of its help line: `--join-merge` alone must not
            // satisfy the check for `--join`.
            let listed = run.lines().any(|line| {
                let line = line.trim_start();
                line.starts_with(flag)
                    && line[flag.len()..]
                        .chars()
                        .next()
                        .is_none_or(|c| c == ' ' || c == '=')
            });
            assert!(listed, "{flag} missing from run help:\n{run}");
        }
        assert!(run.contains("Lossless join"), "join group missing:\n{run}");
        // All five join flags promise the same segment files (not whole-output
        // byte identity, which e.g. a query list's measured times break).
        let flat: String = run.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(
            flat.matches("same segment files").count(),
            5,
            "join help does not promise the same segment files five times:\n{run}"
        );
        for sub in ["benchmark", "compare"] {
            let help = subcommand_help(sub);
            for flag in flags {
                assert!(!help.contains(flag), "{flag} in {sub} help:\n{help}");
            }
        }
    }
}
