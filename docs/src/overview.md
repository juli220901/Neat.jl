# Overview

NEAT (NeuroEvolution of Augmenting Topologies, [Stanley & Miikkulainen, 2002](https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf)) is an evolutionary algorithm that evolves both the **structure** and the **weights** of neural networks. Every network starts minimal, with inputs wired directly to outputs and no hidden nodes. Mutations add connections and nodes over the generations, so complexity only grows where it pays off.

## Building blocks

| Module | Main functions | What it does |
|---|---|---|
| `Types` | `Node`, `Connection`, `Genome` | A genome is a dictionary of nodes (`:input`, `:hidden`, `:output`) and of directed, weighted connections. Every connection carries an *innovation number*. |
| `CreateGenome` | `create_genome(n_in, n_out)` | A minimal genome: every input connected to every output, random weights, no hidden nodes. |
| `Population` | `initialize_population(n, n_in, n_out)` | `n` such genomes. |
| `ForwardPass` | `forward_pass(genome, x)` | Evaluates the network in topological order with sigmoid activations and returns the activation of every node. |
| `Fitness` | `evaluate_fitness(genome; ds_name)` | Negative sum of squared errors on `XOR_DATA` or `PARITY3_DATA` (0 is perfect). |
| `Innovation` | `get_innovation_number`, `get_split_node_id` | Global bookkeeping. The same structural change gets the same number in every genome, so genes can be lined up between genomes. |
| `Mutation` | `mutate(genome)` | Perturbs or replaces weights, adds connections (never creating cycles) and splits connections into new hidden nodes. |
| `Crossover` | `crossover(p1, p2)` | Matching genes come from either parent at random; disjoint and excess genes come from the fitter parent. |
| `Speciation` | `assign_species!`, `adjust_fitness!`, `compute_offspring_counts` | Groups similar genomes into species, applies fitness sharing and splits the next generation between species. |
| `NeatTrain` | `train(; kwargs...)` | The full evolutionary loop. |
| `Visualize` | `plot_fitness_history`, `visualize_genome` | Fitness curve and a layered drawing of a genome. |
| `NeatConfig` | `get_config`, `reload_config!`, `write_default_config` | Hyperparameters with defaults tuned for XOR, optionally overridden by a `neat_config.toml`. |

## One generation

1. **Evaluate** every genome on the data set.
2. **Speciate:** a genome joins the first species whose representative is within the compatibility distance
   ``\delta = c_1 \frac{E}{N} + c_2 \frac{D}{N} + c_3 \bar{W}``
   (excess genes ``E``, disjoint genes ``D``, mean weight difference of matching genes ``\bar{W}``). Otherwise it founds a new species.
3. **Share fitness:** fitness is shifted so that the worst genome is at 0, then divided by the size of the genome's species. This protects new structures, which usually perform poorly at first, from being crowded out.
4. **Allocate offspring** to species in proportion to their shared fitness.
5. **Reproduce:** the champion of every species with at least 5 members is copied unchanged (elitism). The rest are children of the species' best members, produced by crossover and mutation.

## Design notes

- **Hidden node ids are global.** Splitting the connection `a → b` creates the same node id in every genome, as in the original paper. Crossover therefore never mixes up two unrelated hidden nodes that happen to share a local number.
- **Networks stay feed-forward.** `add_connection!` rejects connections that would close a cycle. If re-enabling genes during crossover would create one, the child falls back to a copy of the fitter parent.
- **Elitism only for species with at least 5 members.** Copying every species' champion lets a degenerate early network lock in. On XOR this is a network without any enabled connection, which always outputs 0.5 and scores exactly −1.0. With the paper's rule, 20 of 20 test runs solve XOR (see the README for the comparison).
