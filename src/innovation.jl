module Innovation

export get_innovation_number, get_split_node_id, reset_innovation_counter!

# Global innovation tracking, shared by all genomes of a run.
const innovation_counter = Ref(1)
const connection_innovations = Dict{Tuple{Int,Int},Int}()

# Hidden nodes get globally unique ids, so that "node 7" means the same thing in every genome.
const node_counter = Ref(0)
const split_nodes = Dict{Tuple{Int,Int},Int}()

"""
    get_innovation_number(in_node, out_node) -> Int

Return the innovation number for the connection `in_node → out_node`.

The first genome that creates this connection gets a new number; every later genome that
creates the same connection gets the same number. Crossover and speciation rely on this to
line up matching genes.
"""
function get_innovation_number(in_node::Int, out_node::Int)
    return get!(connection_innovations, (in_node, out_node)) do
        v = innovation_counter[]
        innovation_counter[] += 1
        return v
    end
end

"""
    get_split_node_id(in_node, out_node, existing_ids) -> Int

Return the id for a hidden node created by splitting the connection `in_node → out_node`.

As in the original NEAT paper, splitting the same connection in different genomes produces
the same node id. If the genome already contains that node (it split the same connection
before), a fresh id is assigned instead.
"""
function get_split_node_id(in_node::Int, out_node::Int, existing_ids)
    known = get(split_nodes, (in_node, out_node), nothing)
    if known !== nothing && !(known in existing_ids)
        return known
    end
    node_counter[] = max(node_counter[], maximum(existing_ids)) + 1
    known === nothing && (split_nodes[(in_node, out_node)] = node_counter[])
    return node_counter[]
end

"""
    reset_innovation_counter!()

Forget all innovation numbers and node ids (useful between independent runs and in tests).
"""
function reset_innovation_counter!()
    innovation_counter[] = 1
    empty!(connection_innovations)
    node_counter[] = 0
    empty!(split_nodes)
    return nothing
end

end
