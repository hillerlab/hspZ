export const navigation = [
  {
    label: "Start here",
    links: [
      ["What hspZ does", "docs/what-hspz-does/"],
      ["Install", "docs/install/"],
      ["Your first run", "docs/quick-start/"],
    ],
  },
  {
    label: "Guides",
    links: [
      ["Align two whole genomes", "docs/whole-genomes/"],
      ["Run on several GPUs", "docs/gpus/"],
      ["Many queries, one reference", "docs/many-queries/"],
      ["Small pairs of regions", "docs/paired/"],
      ["The lossless join", "docs/join/"],
      ["Same output every time", "docs/exactness/"],
    ],
  },
  {
    label: "How it works",
    links: [
      ["The idea in one figure", "docs/algorithm/tour/"],
      ["A. Input and plan", "docs/algorithm/input-plan/"],
      ["B. The seed table", "docs/algorithm/spaced-index/"],
      ["C. Finding seed hits", "docs/algorithm/hit-discovery/"],
      ["D. The score gate", "docs/algorithm/score-gate/"],
      ["E. Extension", "docs/algorithm/materialize/"],
      ["F. Entropy", "docs/algorithm/entropy/"],
      ["G. Output", "docs/algorithm/output-path/"],
      ["H. Several GPUs at once", "docs/algorithm/execution/"],
      ["I. The join", "docs/algorithm/join/"],
    ],
  },
  {
    label: "Reference",
    links: [
      ["Output files", "docs/outputs/"],
      ["Options", "docs/cli/"],
      ["Tuning variables", "docs/tuning/"],
      ["Glossary", "docs/glossary/"],
    ],
  },
] as const
