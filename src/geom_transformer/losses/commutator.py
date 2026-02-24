"""Algorithm 6: Layerwise commutator-energy probe.

For each block, compute MSE(T1(T2(x)) - T2(T1(x))) for each pair of
sub-operators. This measures how far the learned sub-operators are from
commuting -- the "Cech obstruction" proxy.
"""

import itertools

import jax.numpy as jnp


def model_commutator_energy(model, params, token_ids, rngs, deterministic=True):
    """Compute total commutator energy across all blocks in the model.

    Embeds the input, then for each block measures the commutator energy
    of its sub-operators applied to that block's input representation.

    Returns:
        total: Scalar total commutator energy.
        per_block: List of (block_idx, total_energy, pair_energies) tuples.
    """
    # Get embedded representation and iterate through blocks
    def _embed(mdl, ids):
        B, L = ids.shape
        positions = jnp.arange(L)[None, :]
        return mdl.token_emb(ids) + mdl.pos_emb(positions)

    h = model.apply(params, token_ids, method=_embed)

    total = 0.0
    per_block = []

    bound = model.bind(params)
    blocks = bound.get_blocks()

    for i, block in enumerate(blocks):
        op_names = block.get_sub_operator_names()
        pairs = list(itertools.combinations(op_names, 2))

        block_energy = 0.0
        pair_energies = {}

        for n1, n2 in pairs:
            # Apply sub-operators in both orders via model.apply + method
            def _compose_12(mdl, z):
                blk = mdl.get_blocks()[i]
                ops = blk.get_sub_operators()
                return ops[n1](ops[n2](z, deterministic=deterministic),
                               deterministic=deterministic)

            def _compose_21(mdl, z):
                blk = mdl.get_blocks()[i]
                ops = blk.get_sub_operators()
                return ops[n2](ops[n1](z, deterministic=deterministic),
                               deterministic=deterministic)

            t1_t2 = model.apply(params, h, rngs=rngs, method=_compose_12)
            t2_t1 = model.apply(params, h, rngs=rngs, method=_compose_21)

            energy = jnp.mean((t1_t2 - t2_t1) ** 2)
            pair_energies[(n1, n2)] = energy
            block_energy = block_energy + energy

        per_block.append((i, block_energy, pair_energies))
        total = total + block_energy

        # Advance h through this block for next block's input
        def _apply_block_i(mdl, z):
            return mdl.get_blocks()[i](z, deterministic=deterministic)

        h = model.apply(params, h, rngs=rngs, method=_apply_block_i)

    return total, per_block
