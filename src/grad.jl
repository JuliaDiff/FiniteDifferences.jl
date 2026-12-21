"""
    jacobian(fdm, f, x...)

Approximate the Jacobian of `f` at `x` using `fdm`. Results will be returned as a
`Matrix{<:Real}` of `size(length(y_vec), length(x_vec))` where `x_vec` is the flattened
version of `x`, and `y_vec` the flattened version of `f(x...)`. Flattening performed by
[`to_vec`](@ref).
"""
function _output_length_error(n, n_out, n_seen)
    return ArgumentError(
        "the output of `f` changed length when `x[$n]` was perturbed: " *
        "`to_vec(f(x))` returned $n_out elements for one perturbation and $n_seen for " *
        "another. `jacobian` requires `f` to return the same shape and type for every " *
        "perturbation. If `f` can return both real and complex values, convert its output " *
        "to a consistent type, for example `complex(f(x))`.",
    )
end

function jacobian(fdm, f, x::AbstractVector{<:Real}; len=nothing)
    len !== nothing && Base.depwarn(
        "`len` keyword argument to `jacobian` is no longer required " *
        "and will not be permitted in the future.",
         :jacobian
    )
    idxs = eachindex(x)
    ẏs = map(idxs) do n
        n_out = Ref{Union{Nothing, Int}}(nothing)
        return fdm(zero(eltype(x))) do ε
            xn = x[n]
            try
                x[n] = xn + ε
                ẏ = copy(first(to_vec(f(x))))  # copy required incase `f(x)` returns something that aliases `x`
                # `jacobian` needs `to_vec(f(x))` to keep the same length for every
                # perturbation. A function that returns real values for some perturbations
                # and complex values for others breaks that, and the finite difference
                # stencil then fails with a bare `DimensionMismatch` that says nothing
                # about `f`.
                if n_out[] === nothing
                    n_out[] = length(ẏ)
                elseif length(ẏ) != n_out[]
                    throw(_output_length_error(n, n_out[], length(ẏ)))
                end
                return ẏ
            finally
                x[n] = xn  # Can't do `x[n] -= ϵ` as floating-point math is not associative
            end
        end
    end
    # Columns can also disagree with each other if `f`'s output type depends on which
    # entry is perturbed.
    if !isempty(ẏs)
        n_out = length(first(ẏs))
        i = findfirst(ẏ -> length(ẏ) != n_out, ẏs)
        if i !== nothing
            throw(_output_length_error(collect(idxs)[i], n_out, length(ẏs[i])))
        end
    end
    return (reduce(hcat, ẏs), )
end

function jacobian(fdm, f, x; len=nothing)
    x_vec, from_vec = to_vec(x)
    return jacobian(fdm, f ∘ from_vec, x_vec; len=len)
end

function jacobian(fdm, f, xs...; len=nothing)
    return ntuple(length(xs)) do k
        jacobian(fdm, x->f(replace_arg(x, xs, k)...), xs[k]; len=len)[1]
    end
end

replace_arg(x, xs::Tuple, k::Int) = ntuple(p -> p == k ? x : xs[p], length(xs))

"""
    _jvp(fdm, f, x::AbstractVector{<:Real}, ẋ::AbstractVector{<:Real})

Convenience function to compute `jacobian(f, x) * ẋ`.
"""
function _jvp(fdm, f, x::AbstractVector{<:Real}, ẋ::AbstractVector{<:Real})
    return fdm(ε -> f(x .+ ε .* ẋ), zero(eltype(x)))
end

"""
    jvp(fdm, f, xẋs::Tuple{Any, Any}...)

Compute a Jacobian-vector product with any types of arguments for which [`to_vec`](@ref)
is defined. Each 2-`Tuple` in `xẋs` contains the value `x` and its tangent `ẋ`.
"""
function jvp(fdm, f, (x, ẋ)::Tuple{Any, Any})
    x_vec, vec_to_x = to_vec(x)
    _, vec_to_y = to_vec(f(x))
    return vec_to_y(_jvp(fdm, x_vec->to_vec(f(vec_to_x(x_vec)))[1], x_vec, to_vec(ẋ)[1]))
end
function jvp(fdm, f, xẋs::Tuple{Any, Any}...)
    x, ẋ = collect(zip(xẋs...))
    return jvp(fdm, xs->f(xs...), (x, ẋ))
end

"""
    j′vp(fdm, f, ȳ, x...)

Compute an adjoint with any types of arguments `x` for which [`to_vec`](@ref) is defined.

Return tuple of gradients, one for each argument.
"""
function j′vp(fdm, f, ȳ, x)
    x_vec, vec_to_x = to_vec(x)
    ȳ_vec, _ = to_vec(ȳ)
    return (vec_to_x(_j′vp(fdm, x -> first(to_vec(f(vec_to_x(x)))), ȳ_vec, x_vec)), )
end

j′vp(fdm, f, ȳ, xs...) = j′vp(fdm, xs->f(xs...), ȳ, xs)[1]

function _j′vp(fdm, f, ȳ::AbstractVector{<:Real}, x::AbstractVector{<:Real})
    isempty(x) && return eltype(ȳ)[] # if x is empty, then so is the jacobian and x̄
    return transpose(first(jacobian(fdm, f, x))) * ȳ
end

"""
    grad(fdm, f, xs...)

Compute the gradient of `f` for any `xs` for which [`to_vec`](@ref) is defined.

Return tuple of gradients, one for each argument.
"""
grad(fdm, f, xs...) = j′vp(fdm, f, 1, xs...)  # `j′vp` with seed of 1
