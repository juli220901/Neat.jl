# Neat.jl

[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://juli220901.github.io/Neat.jl/dev/)
[![CI](https://github.com/juli220901/Neat.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/juli220901/Neat.jl/actions/workflows/CI.yml)

A Julia implementation of **NEAT** (NeuroEvolution of Augmenting Topologies, [Stanley & Miikkulainen, 2002](https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf)). NEAT evolves the *structure* and the *weights* of neural networks together. It starts from minimal networks and adds connections and hidden nodes only where they improve fitness.

<p align="center">
  <img src="docs/src/assets/best_genome.png" alt="Network evolved for XOR: two inputs, six hidden nodes, one output" width="62%">
  <img src="docs/src/assets/fitness_history.png" alt="Best fitness per generation, rising from -1.0 to about -0.05 over 100 generations" width="36%">
</p>

*A network evolved for XOR. Blue connections have positive weights, red ones negative, and line width shows the weight's magnitude. Right: best fitness per generation (negative squared error, 0 is perfect).*

## Features

- **Complete NEAT loop:** weight and structural mutation, crossover aligned by innovation numbers, speciation with fitness sharing, offspring allocation per species, and elitism.
- **Global innovation tracking**, for connections and for hidden nodes, so the same structural change means the same thing in every genome.
- **Feed-forward by construction:** new connections that would close a cycle are rejected, and networks are evaluated in topological order.
- **Visualisation:** fitness curves and layered drawings of genomes, built on Plots.jl.
- **Configurable:** sensible defaults, optionally overridden by a `neat_config.toml`.
- **Tested:** 318 tests cover every module. CI runs them on GitHub Actions.

## Quick start

Requires Julia 1.11 or newer.

```julia
using Pkg
Pkg.add(url="https://github.com/juli220901/Neat.jl")
```

```julia
using Neat, Random

Random.seed!(16)
population, history = train(pop_size=150, n_generations=100)

best = argmax(g -> g.fitness, population)
forward_pass(best, [1.0, 0.0])[3]   # ≈ 0.89, node 3 is the output

plot_fitness_history(history)       # fitness_history.png
visualize_genome(best)              # genome.png
```

`train` accepts every hyperparameter as a keyword, e.g. `ds_name="PARITY3_DATA", input_size=3` for 3-bit parity or `target_fitness=-0.05` to stop early. The [documentation](https://juli220901.github.io/Neat.jl/dev/) has a [Getting Started guide](https://juli220901.github.io/Neat.jl/dev/getting_started/) that walks through the API, an [Overview](https://juli220901.github.io/Neat.jl/dev/overview/) of how one generation works, and the full [API reference](https://juli220901.github.io/Neat.jl/dev/api/).

## Results on XOR

20 independent runs, 150 genomes, 100 generations each:

| Version | Mean best fitness | XOR classified correctly | Runtime (20 runs) |
|---|---|---|---|
| Team version (July 2025) | −0.316 | 18 / 20 | 21.1 s |
| This fork | **−0.127** | **20 / 20** | **6.7 s** |

"Classified correctly" means all four outputs fall on the right side of 0.5. Both versions were timed on the same machine, including Julia's compilation on the first run.

## What changed in this fork

Neat.jl began as a group project at TU Berlin ([MusaOzcetin/Neat.jl](https://github.com/MusaOzcetin/Neat.jl)). This fork continues it:

- **Package loads again.** The last merge in the original repository left two functions unclosed and called a function that had been reverted.
- **Fitness sharing with negative fitness.** Fitness is a negative error, and dividing it by species size *raised* it. Large, poor species were favoured as a result. Fitness is now shifted to be non-negative before sharing.
- **Offspring allocation** uses largest-remainder rounding. Counts are never negative and always add up to the population size.
- **Elitism.** Species champions are carried over unchanged, following the paper's rule of only doing this for species with at least 5 members. Copying every champion let an empty network (constant output 0.5, fitness exactly −1.0) lock in.
- **Global hidden-node ids.** Previously every genome numbered new nodes `max + 1`, so crossover could merge unrelated nodes.
- **Crossover never returns a parent object.** Before, the fallback child was then mutated in place, which also changed the parent.
- **Configuration** is read once and cached, instead of re-reading the TOML file on every function call. Loading the package no longer writes files to the working directory.
- **Genome visualisation** restored, without the Cairo/Fontconfig dependencies. Unused dependencies (CSV, Graphs, GraphRecipes, Flux in tests) were removed.

## Project layout

```
src/
  Neat.jl            module entry point and exports
  genome.jl          Node, Connection, Genome
  innovation.jl      global innovation numbers and node ids
  create_genome.jl   minimal genomes
  create_population.jl
  forward_pass.jl    topological sort and evaluation
  fitness.jl         XOR and 3-bit parity data sets
  mutation.jl        weight, connection and node mutations
  crossover.jl
  speciation.jl      compatibility distance, fitness sharing, offspring allocation
  training.jl        the evolutionary loop
  visualize.jl       plots
  config.jl          hyperparameters
test/                one test file per module
docs/                Documenter.jl site
```

Run the tests with:

```bash
julia --project -e 'using Pkg; Pkg.test()'
```

## License

MIT, see [LICENSE](LICENSE).
