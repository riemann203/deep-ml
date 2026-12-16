def alpha_beta_pruning(tree, is_maximizing=True):
    """
    Perform alpha-beta pruning on a game tree.

    Args:
        tree: A nested list representing the game tree. Leaf nodes are numbers,
              internal nodes are lists of children.
        is_maximizing: Whether the root node is a maximizing player.

    Returns:
        A tuple (value, nodes_evaluated) where value is the optimal minimax
        value and nodes_evaluated is the number of leaf nodes examined.
    """
    leaf_count = 0

    def search(node, alpha, beta, maximizing):
        nonlocal leaf_count

        if isinstance(node, (int, float)):
            leaf_count += 1
            return node

        if maximizing:
            value = float("-inf")

            for child in node:
                value = max(
                    value,
                    search(child, alpha, beta, False)
                )

                alpha = max(alpha, value)

                if alpha >= beta:
                    break

            return value

        else:
            value = float("inf")

            for child in node:
                value = min(
                    value,
                    search(child, alpha, beta, True)
                )

                beta = min(beta, value)

                if alpha >= beta:
                    break

            return value

    result = search(
        tree,
        float("-inf"),
        float("inf"),
        is_maximizing
    )

    return result, leaf_count