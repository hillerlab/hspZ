> [!IMPORTANT]
> - **If you use this tool or the data provided in our public repositories, do not forget to cite:** [A Gonzales-Irribarren, N T Mu, B Kirilenko, PF Stadler, M Hiller. Rapid and robust pairwise genome alignment with high sensitivity. bioRxiv 2026.12.12.773488; doi: https://doi.org/10.64898/2026.12.12.773488]

> [!TIP]
> - **Visit our public WGA databases for**: [latest T2T genomes](https://genome.senckenberg.de/download/T2TAlignmentChains/) covering more than 7k alignments for mammals, birds, turtles and fishes!

<p align="center">
  <p align="center">
    <img width=100 align="center" src="./assets/figures/hz.png" >
  </p>

<p align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="./assets/figures/hillerlab-dark.png"
    >
    <source
      media="(prefers-color-scheme: light)"
      srcset="./assets/figures/hillerlab-light.png"
    >
    <img
      width="200"
      alt="Hiller Lab"
      src="./assets/figures/hillerlab-light.png"
    >
  </picture>
</p>

  <span>
    <h1 align="center">
        <code>hspZ</code>
    </h1>
  </span>

  <p align="center">
    <samp>
    <span> GPU-accelerated HSPs backend </span>
    <br>
    <span> The Hiller Lab at the Senckenberg Research Institute </span>
    <br>
    <br>
    <a href="https://hillerlab.github.io/hspZ/">docs</a>
    · <a href="https://hillerlab.github.io/hspZ/docs/install/">install</a>
    · <a href="https://hillerlab.github.io/hspZ/docs/algorithm/tour/">algorithm</a>
    · <a href="https://hillerlab.com">us</a>
    </samp>
  </p>

  <p align="center">
    <a href="https://github.com/hillerlab/hspZ" target="_blank">
      <img alt="GitHub License" src="https://img.shields.io/github/license/hillerlab/hspZ?color=blue">
    </a>
  </p>
</p>

## What it does

hspZ finds the stretches that two genomes share, on one or more GPUs. It writes them as HSPs
(high-scoring segment pairs, the ungapped matches that LASTZ builds its alignments from) to
`.segments` files, which `lastz --segments` reads. In a LASTZ, chain and net pipeline it takes over
seeding and ungapped extension. Gapped extension, chaining and netting stay as they are.

## Your first run

```bash
docker pull ghcr.io/hillerlab/hspz:0.2.0
docker run --rm --gpus all -v "$PWD:/data" ghcr.io/hillerlab/hspz:0.2.0 \
  hspZ run --reference /data/reference.2bit --query /data/query.2bit --output /data/segments
```

You need an NVIDIA GPU of the Turing generation or newer. AMD GPUs run through the
`:0.2.0-zluda` image. The [docs](https://hillerlab.github.io/hspZ/) show how to
[install](https://hillerlab.github.io/hspZ/docs/install/) hspZ, how to
[pass the files to LASTZ](https://hillerlab.github.io/hspZ/docs/quick-start/), how to use several
GPUs, and when two runs write identical files.
