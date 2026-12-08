module Visualize

using Plots
using ..Types: Genome
using ..ForwardPass: topological_sort

export plot_fitness_history, visualize_genome

"""
    plot_fitness_history(best_fitness_history; filename="fitness_history.png")

Create and save a line plot of the best fitness values over generations.

# Arguments
- `best_fitness_history::Vector{Float64}`: History of best fitness per generation.
- `filename::String`: Output file path (defaults to "fitness_history.png").
"""
function plot_fitness_history(best_fitness_history::Vector{Float64}; filename::String="fitness_history.png")
    p = plot(
        best_fitness_history;
        xlabel="Generation",
        ylabel="Best fitness",
        title="Evolution of the best genome",
        legend=false,
        linewidth=2,
        seriestype=:line,
    )
    savefig(p, filename)
    return p
end

"""
    node_layers(genome::Genome) -> Dict{Int,Int}

Assign every node a layer for drawing: inputs are layer 0, hidden nodes sit one layer after
their deepest predecessor, and all outputs share the last layer.
"""
function node_layers(genome::Genome)
    order, enabled = topological_sort(genome)
    layer = Dict{Int,Int}()
    for id in order
        preds = [c.in_node for c in enabled if c.out_node == id]
        layer[id] = genome.nodes[id].nodetype == :input || isempty(preds) ? 0 : 1 + maximum(layer[p] for p in preds)
    end
    hidden = [id for (id, n) in genome.nodes if n.nodetype == :hidden]
    for id in hidden
        layer[id] = max(layer[id], 1)  # a hidden node without enabled inputs still goes between the columns
    end
    output_layer = 1 + maximum((layer[id] for id in hidden); init=0)
    for (id, node) in genome.nodes
        node.nodetype == :output && (layer[id] = output_layer)
    end
    return layer
end

"""
    visualize_genome(genome::Genome; filename="genome.png", show_disabled=false, size=(700, 450))

Draw the network encoded by `genome` and save it as an image.

Inputs are on the left, outputs on the right and hidden nodes in between. Connection width
shows the weight's magnitude, colour its sign (blue positive, red negative). Disabled
connections are hidden unless `show_disabled=true`, in which case they are drawn dashed.
"""
function visualize_genome(
    genome::Genome;
    filename::String="genome.png",
    show_disabled::Bool=false,
    size=(700, 450),
    title::String="Genome $(genome.id)",
)
    layer = node_layers(genome)

    # Spread the nodes of each layer evenly along the y axis
    pos = Dict{Int,Tuple{Float64,Float64}}()
    for l in unique(values(layer))
        ids = sort([id for (id, nl) in layer if nl == l])
        # A lone node alternates above/below the centre line so that edges along a chain stay visible
        offset = length(ids) == 1 && 0 < l < maximum(values(layer)) ? (isodd(l) ? 0.3 : -0.3) : 0.0
        for (i, id) in enumerate(ids)
            pos[id] = (Float64(l), (length(ids) + 1) / 2 - i + offset)
        end
    end

    p = plot(; size=size, legend=:outertopright, axis=false, grid=false, ticks=false,
        title="$title: $(count(n -> n.nodetype == :hidden, values(genome.nodes))) hidden nodes")

    max_w = maximum((abs(c.weight) for c in values(genome.connections)); init=1.0)
    for c in values(genome.connections)
        (c.enabled || show_disabled) || continue
        (x1, y1), (x2, y2) = pos[c.in_node], pos[c.out_node]
        plot!(p, [x1, x2], [y1, y2];
            color=c.weight >= 0 ? :steelblue : :firebrick,
            linewidth=0.5 + 4 * abs(c.weight) / max_w,
            linestyle=c.enabled ? :solid : :dash,
            alpha=c.enabled ? 0.8 : 0.3,
            label=false)
    end

    for (type, colour, label) in ((:input, :seagreen, "input"), (:hidden, :gray60, "hidden"), (:output, :darkorange, "output"))
        ids = sort([id for (id, n) in genome.nodes if n.nodetype == type])
        isempty(ids) && continue
        scatter!(p, [pos[i][1] for i in ids], [pos[i][2] for i in ids];
            markersize=14, color=colour, markerstrokecolor=:white, label=label,
            series_annotations=text.(string.(ids), 8, :white))
    end

    savefig(p, filename)
    return p
end

end # module Visualize
