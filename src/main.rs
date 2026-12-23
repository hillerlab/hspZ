// Copyright (c) 2026 The Hiller Lab at the Senckenberg Gesellschaft für Naturforschung
// Distributed under the terms of the GNU General Public License, Version 3.0.

// Author : Alejandro Gonzales-Irribarren
// Github : alejandrogzi
// Email  : alejandrxgzi@gmail.com

//! The `hspZ` binary: a thin wrapper around the library crate (`src/lib.rs`).

fn main() {
    hspz_gpu::cli_main();
}
