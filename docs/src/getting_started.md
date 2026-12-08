# Getting Started

## Installation

Neat.jl requires Julia 1.11 or newer. It is not registered, so install it from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/juli220901/Neat.jl")
```

To work on the code instead:

```bash
git clone https://github.com/juli220901/Neat.jl.git
cd Neat.jl
julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

## Evolve a network for XOR

```julia
using Neat, Random

Random.seed!(16)
population, history = train(pop_size=150, n_generations=100)

best = argmax(g -> g.fitness, population)
for x in ([0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0])
    println(x, " => ", round(forward_pass(best, x)[3]; digits=2))  # node 3 is the output
end
```

```
[0.0, 0.0] => 0.09
[0.0, 1.0] => 0.92
[1.0, 0.0] => 0.89
[1.0, 1.0] => 0.14
```

`train` prints the best fitness of every generation (`verbose=false` turns that off). It returns the final population and the best fitness per generation. A few useful keywords:

- `target_fitness = -0.05`: stop as soon as the best genome is this good.
- `ds_name = "PARITY3_DATA"`: the 3-bit parity problem instead of XOR. Use it together with `input_size = 3`.
- `save_plots = true`: also write `fitness_history.png` and `best_genome.png`.

## Plot the results

```julia
plot_fitness_history(history; filename="fitness_history.png")
visualize_genome(best; filename="best_genome.png")
```

![Best fitness per generation](assets/fitness_history.png)

![The evolved network](assets/best_genome.png)

## Use the building blocks directly

```julia
genome = create_genome(2, 1)   # 2 inputs, 1 output, fully connected
genome.fitness = evaluate_fitness(genome)

child = crossover(genome, create_genome(2, 1))
mutate(child)                  # may change weights, add a connection or a hidden node
```

## Configuration

Every keyword of `train` defaults to the active configuration. To change the defaults permanently, write them to a file and edit it:

```julia
write_default_config()   # creates neat_config.toml in the working directory
# ... edit the file ...
reload_config!()         # picks up the changes
```

A `neat_config.toml` only needs the values you want to change. Everything else keeps its default.
