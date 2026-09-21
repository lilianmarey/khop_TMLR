# Author: Maarten Buyl
# Contact: maarten.buyl@ugent.be
# Date: 17/07/2020
# Author: Maarten Buyl
# Contact: maarten.buyl@ugent.be
# Date: 17/07/2020
#
# The code is based on the original implementation of:
# Conditional Network Embeddings (CNE) (Copyright (c) Ghent University)
# by Bo Kang (bo.kang@ugent.be)

# Author: Maarten Buyl
# Contact: maarten.buyl@ugent.be
# Date: 17/07/2020
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

# Author: Maarten Buyl
# Contact: maarten.buyl@ugent.be
# Date: 17/07/2020


# Author: Maarten Buyl
# Contact: maarten.buyl@ugent.be
# Date: 17/07/2020


import time
import numpy as np
from tqdm import tqdm


class BgDistBuilder:
    @staticmethod
    def build(prior_type):
        """
        :param prior_type: prior type.
        :return: the desired background distribution object (unfitted).
        """
        if prior_type == "density":
            return BgDistDensity()

        if prior_type == "degree":
            from bg_dist_eco import BgDistDegreeEco

            return BgDistDegreeEco()

        if prior_type == "biased_degree":
            return BgDistBiasedDegree()

        raise ValueError("Prior {:s} is not implemented".format(prior_type))


class BgDist:
    def __init__(self, **kwargs):
        self.__nb_nodes = None
        self.__block_mask = None
        self.__dist_per_block = None
        self.__row_id_to_block_idx = None
        self.__col_id_to_block_idx = None
        self.__undirected = None

    def fit(self, A, block_mask=None, undirected=True, **kwargs):
        """
        Find the maximum entropy distribution for the given adjacency matrix, subject to the constraints of the
        subclass.
        :param A: adjacency matrix, preferably CSR (compressed sparse row) matrix.
        :param block_mask: if given, distributions are created for every 'block' in the adjacency matrix, which are
        defined by the block (the partition) that each node belongs to. It should be an array of size n, where the value
        at index i designates the ordinal 'block number' of node i. For example, block_mask = [0, 1, 1, 0, 0, 2] defines
        3 node types for n = 6 nodes, implying 9 submatrices of A. For each submatrix, a different distribution is
        calculated.
        :param undirected: if the graph is undirected, then significant performance gain can be achieved when there
        are multiple blocks, because off-diagonal blocks are mirrored around the diagonal.
        :param kwargs: any additional arguments that should be passed to the subclass. For example: node attributes.
        """
        self.__nb_nodes = A.shape[0]
        self.__undirected = undirected

        # If no block structure is given, then simply treat this class as the only distribution.
        if block_mask is None:
            self._fit(A, **kwargs)
            return

        block_types = np.unique(block_mask)
        nb_blocks = block_types.shape[0]
        if not np.all(block_types == np.arange(nb_blocks)):
            raise ValueError("Block mask did not contain 0-indexed ordinal values!")

        # If there is only one block, treat the problem as if there are no blocks.
        if nb_blocks == 1:
            self._fit(A, **kwargs)
            return

        self.__block_mask = block_mask
        self.__row_id_to_block_idx = np.empty_like(block_mask, dtype=np.int)
        self.__col_id_to_block_idx = np.empty_like(block_mask, dtype=np.int)

        # Block types were detected. Construct a distribution for every block. Note that if graph is undirected, the
        # prior is symmetric. We then only compute the upper triangle of the blocked matrix.
        self.__dist_per_block = np.empty((nb_blocks, nb_blocks), dtype=np.object)
        for type_i in range(nb_blocks):
            row_mask = block_mask == type_i

            if undirected:
                j_range = range(type_i, nb_blocks)
            else:
                j_range = range(nb_blocks)

            for type_j in j_range:
                col_mask = block_mask == type_j
                self.__row_id_to_block_idx[row_mask] = np.arange(
                    np.sum(row_mask), dtype=np.int
                )
                self.__col_id_to_block_idx[col_mask] = np.arange(
                    np.sum(col_mask), dtype=np.int
                )
                sub_A = A[np.ix_(row_mask, col_mask)]

                if sub_A.count_nonzero() == 0:
                    sub_dist = BgDistZero()
                else:
                    # Fit this distribution over the submatrices defined by row_mask and col_mask.
                    sub_dist: BgDist = self.__class__(
                        row_mask=row_mask, col_mask=col_mask
                    )

                sub_dist._fit(sub_A, **kwargs)
                self.__dist_per_block[type_i, type_j] = sub_dist

    def _fit(self, A, **kwargs):
        """
        Fit function of the subclass.
        """
        raise NotImplementedError

    def get_row_probability(self, row_id, col_ids):
        """
        Compute probability for the elements specified by row_id and col_ids.
        :param row_id: (integer) The row index of the requested probabilities.
        :param col_ids: The column indices of the requested probabilities.
        In the future, re-indexing may be implemented to enforce this.
        """
        row_id = np.array(row_id)
        col_ids = np.array(col_ids)

        if self.__block_mask is not None:
            row_block = self.__block_mask[row_id]
            probs = np.empty_like(col_ids, dtype=float)

            col_blocks = self.__block_mask[col_ids]
            col_block_types = np.unique(col_blocks)

            # For every type of block in the col ids, get the relevant background distribution.
            for col_block in col_block_types:
                where_col_block = col_blocks == col_block

                block_row_id = self.__row_id_to_block_idx[row_id]
                block_col_ids = self.__col_id_to_block_idx[col_ids[where_col_block]]

                use_symmetric_dist = self.__undirected and row_block > col_block
                if not use_symmetric_dist:
                    bg_dist: BgDist = self.__dist_per_block[row_block, col_block]
                    probs[where_col_block] = np.squeeze(
                        bg_dist._get_probability(block_row_id, block_col_ids)
                    )
                else:
                    # Use symmetry in probability matrix.
                    bg_dist: BgDist = self.__dist_per_block[col_block, row_block]
                    probs[where_col_block] = np.squeeze(
                        bg_dist._get_probability(block_col_ids, block_row_id)
                    )

            return probs
        else:
            return np.squeeze(self._get_probability(row_id, col_ids))

    def _get_probability(self, row_ids, col_ids):
        """
        get_row_probability for the subclass.
        """
        raise NotImplementedError

    def get_full_P_matrix(self):
        """
        Mainly for debugging purposes: compute the entire probability matrix.
        """
        n = self.__nb_nodes
        prob_rows = np.empty((n, n), dtype=float)
        for row_id in range(n):
            prob_rows[row_id] = self.get_row_probability(row_id, np.arange(n))
        return prob_rows

    def string_code(self):
        raise NotImplementedError


class BgDistZero(BgDist):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.__shape = None

    def _fit(self, A, **kwargs):
        self.__shape = A.shape

    def _get_probability(self, row_ids, col_ids):
        nb_rows = row_ids.shape[0] if len(row_ids.shape) > 0 else 1
        nb_cols = col_ids.shape[0] if len(col_ids.shape) > 0 else 1
        return np.zeros((nb_rows, nb_cols), dtype=np.int)

    def string_code(self):
        return "zero"


class BgDistDensity(BgDist):
    # Constraint(s): total block sum.
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.__density = None

    def _fit(self, A, **kwargs):
        n, m = A.shape
        self.__density = A.count_nonzero() / (n * m)

    def _get_probability(self, row_ids, col_ids):
        nb_rows = row_ids.shape[0] if len(row_ids) > 1 else 1
        nb_cols = col_ids.shape[0] if len(col_ids) > 1 else 1
        return np.ones((nb_rows, nb_cols), dtype=np.int) * self.__density

    def string_code(self):
        return "uni"


class BgDistBiasedDegree(BgDist):
    def __init__(self, row_mask=None, col_mask=None, **kwargs):
        """
        Implements the degree constraint. If attributes are given, it is the biased degree constraint.
        :param row_mask: the rows over which constraints may be taken. If None, all rows are used.
        :param col_mask: the columns over which constraints may be taken. If None, all cols are used.
        """
        super().__init__(**kwargs)

        self.__row_mask = row_mask
        self.__col_mask = col_mask

        self.__lambdas = None

    def _fit(self, A, attributes=None, **kwargs):
        """
        Find the maximum entropy distribution, subject to the density constraint.
        :param A: the adjacency matrix, preferably CSR (compressed sparse row) matrix.
        :param attributes: a list of arrays with length |attribute_types| that map nodes to the corresponding attribute
        values. For example, if 'age' is the 2nd attribute type, then node i has age 'attributes[1][i]'.
        """
        # Lamdas aggregator keeps track of several 'lambdas' objects.
        lambdas = LambdasAggregator(A.shape, batch_size=1000)

        # Define some functions to easily construct row and column lambdas.
        def construct_row_lambdas(attributes_col_mask):
            sub_A = A[:, attributes_col_mask]

            # Compute the row sum for the given submatrix. The expected row sum will have to match the actual sum.
            row_sums = sub_A.sum(axis=1).squeeze()

            row_lambdas = RowDegreeLambdas(row_sums, attributes_col_mask)
            lambdas.add_lambdas_object(row_lambdas)

        def construct_col_lambdas(attributes_row_mask):
            sub_A = A[attributes_row_mask, :]

            # The col_sums are computed in a similar way.
            col_sums = sub_A.sum(axis=0).squeeze()

            col_lambdas = ColumnDegreeLambdas(col_sums, attributes_row_mask)
            lambdas.add_lambdas_object(col_lambdas)

        if attributes is None:
            # If there are no attributes, simply construct one row and one column constraint over all of A.
            construct_row_lambdas(np.ones(A.shape[0], dtype=bool))
            construct_col_lambdas(np.ones(A.shape[1], dtype=bool))
        else:
            already_full_row_constraint, already_full_col_constraint = False, False
            for attribute_array in attributes.values():
                col_attributes = (
                    attribute_array[self.__col_mask]
                    if self.__col_mask is not None
                    else attribute_array
                )
                for attribute_val in np.unique(col_attributes):
                    # Find which columns have the given attribute value and construct a row constraint over them.
                    attr_col_mask = col_attributes == attribute_val
                    if np.all(attr_col_mask):
                        if already_full_col_constraint:
                            continue
                        else:
                            already_full_col_constraint = True
                    construct_row_lambdas(attr_col_mask)

                row_attributes = (
                    attribute_array[self.__row_mask]
                    if self.__row_mask is not None
                    else attribute_array
                )
                for attribute_val in np.unique(row_attributes):
                    attr_row_mask = row_attributes == attribute_val
                    if np.all(attr_row_mask):
                        if already_full_row_constraint:
                            continue
                        else:
                            already_full_row_constraint = True
                    construct_col_lambdas(attr_row_mask)

        # Find lambda values using Newton optimization.
        newton_optimization(lambdas, nit=100)

        self.__lambdas = lambdas

    def _get_probability(self, row_ids, col_ids):
        return self.__lambdas.probability(row_ids, col_ids)

    def string_code(self):
        return "bias-deg"


def newton_optimization(lambdas, nit=100, tol=1e-8):
    alpha = 1.0
    prev_alpha = alpha
    start_time = time.time()
    for k in range(nit):
        # For the current lambdas, evaluate the lagrangian for the lambdas and compute the gradient.
        lagrangian = lambdas.forward(with_grad=True)
        grad = lambdas.get_grad()
        delta_la = lambdas.get_delta_la()

        # Find the largest alpha that satisfies the first Wolfe condition.
        # This is done by halving alpha until it happens.
        while True:
            # Step in direction of gradient.
            lambdas.try_step(alpha)

            # Compute lagrangian with this alpha. The gradient should not be recomputed.
            lagrangian_try = lambdas.forward(with_grad=False)

            # Check first Wolfe condition.
            if lagrangian_try <= lagrangian + 1e-4 * alpha * (delta_la.dot(grad)):
                # Condition is satisfied. Wipe the previous gradient.
                lambdas.zero_grad()

                # Note: the lagrangian of the next iteration is actually equal to lagrangian_try. However, recomputing
                # this is fairly inexpensive, since we need to calculate almost all necessary intermediate values
                # anyway. One further optimization could be to maintain these intermediate values, but this would ruin
                # the interface with the LambdasAggregator class.
                break
            else:
                alpha /= 2
                if alpha < 1e-8:
                    # print(
                    #     "Low alpha reached before optimizing step. We probably entered an infinite loop!"
                    # )
                    break

        # Some stop conditions.
        if np.linalg.norm(grad) / grad.shape[0] < tol or k >= nit - 1 or alpha < 1e-8:
            time_diff = time.time() - start_time
            # print(
            #     "Computed the prior in "
            #     + str(k + 1)
            #     + " iterations ("
            #     + str(int(time_diff / 60))
            #     + "m "
            #     + str(int(time_diff % 60))
            #     + "s) "
            #     + "for a matrix with size "
            #     + str(lambdas.shape)
            # )
            break

        # If the previous best alpha was the same as the current best alpha, then increase alpha.
        if prev_alpha == alpha:
            prev_alpha = alpha
            alpha = min(1.0, alpha * 2)
        else:
            prev_alpha = alpha


class Lambdas:
    """
    General class for Lagrange multipliers or 'lambdas'.
    """

    def __init__(self, constraints):
        self.constraints = constraints
        self.la = np.zeros_like(self.constraints, dtype=float)

        self.grad = None
        self.grad_second_order = None
        self.delta_la = None
        self.__backup_la = None

        self.zero_grad()

    def exponent_term(self, row_idx, col_idx):
        raise NotImplementedError

    def compute_grad(self, P, E_div_Z_sqr, row_idx):
        raise NotImplementedError

    def prepare_delta_la(self):
        if self.grad is None or self.grad_second_order is None:
            raise ValueError("Trying to prepare delta_la while no gradient is stored!")
        self.delta_la = -self.grad / (
            self.grad_second_order + 1e-10 * self.grad_second_order.shape[0]
        )

    def lagrangian_term(self):
        return np.sum(self.la * self.constraints)

    def try_step(self, alpha):
        if self.delta_la is None:
            raise ValueError(
                "Cannot try a step if delta_la is not finalized first by calling prepare_delta_la()!"
            )
        if self.__backup_la is None:
            self.__backup_la = self.la
        self.la = self.__backup_la + alpha * self.delta_la

    def zero_grad(self):
        self.grad = np.zeros_like(self.la)
        self.grad_second_order = np.zeros_like(self.grad)
        self.delta_la = None
        self.__backup_la = None


class RowDegreeLambdas(Lambdas):
    """
    For the constraint where the expected row sum (for the submatrix specified by row_mask and col_mask) is equal to the
    actual sum.
    """

    def __init__(self, row_sums, col_mask):
        super().__init__(constraints=row_sums)
        self._col_mask = col_mask

        if self._col_mask is not None:
            # Initialization based on heuristics.
            P_estimate = (row_sums + 1) / (np.sum(col_mask) + 1)
            self.la = np.log(P_estimate / (1 - P_estimate)) / 2

    def exponent_term(self, row_idx=None, col_idx=None):
        las = self.la
        if row_idx is not None:
            las = las[row_idx]
        cols = self._col_mask
        if col_idx is not None:
            cols = cols[col_idx]
        return np.outer(las, cols)

    def compute_grad(self, P, E_div_Z_sqr, row_idx):
        # Check that the size of the given intermediate vars matches the given row index bounds.
        assert P.shape[0] == E_div_Z_sqr.shape[0] == row_idx.shape[0]
        self.grad[row_idx] = (P.dot(self._col_mask)) - self.constraints[row_idx]
        self.grad_second_order[row_idx] = E_div_Z_sqr.dot(self._col_mask)


class ColumnDegreeLambdas(Lambdas):
    """
    For the constraint where the expected column sum (for the submatrix specified by row_mask and col_mask) is equal to
    the actual sum.
    """

    def __init__(self, col_sums, row_mask):
        super().__init__(constraints=col_sums)
        self._row_mask = row_mask

        if self._row_mask is not None:
            # Initialization based on heuristics.
            P_estimate = (col_sums + 1) / (np.sum(row_mask) + 1)
            self.la = np.log(P_estimate / (1 - P_estimate)) / 2

    def exponent_term(self, row_idx=None, col_idx=None):
        rows = self._row_mask
        if row_idx is not None:
            rows = rows[row_idx]
        las = self.la
        if col_idx is not None:
            las = self.la[col_idx]
        return np.outer(rows, las)

    def compute_grad(self, P, E_div_Z_sqr, row_idx):
        # Check that the size of the given intermediate vars matches the given row index bounds.
        assert P.shape[0] == E_div_Z_sqr.shape[0] == row_idx.shape[0]

        # To compute this gradient, we only require the current P matrix col sums to be a fraction of the total,
        # because we only sum over (i_e - i_s) rows in this iteration.
        self.grad += P.T.dot(self._row_mask[row_idx]) - self.constraints * (
            row_idx.shape[0] / self._row_mask.shape[0]
        )
        self.grad_second_order += E_div_Z_sqr.T.dot(self._row_mask[row_idx])


class LambdasAggregator:
    """
    Perform aggregation operations on the lambdas objects. It is assumed that every element follows an independent
    Bernoulli distribution.
    """

    def __init__(self, A_shape, batch_size=None):
        # Shape of the adjacency matrix.
        self.shape = A_shape

        # The number of rows that are evaluated per batch. Decrease if memory runs out!
        # If batch_size is 'None', then there is no batching.
        self.batch_size = batch_size

        self._lambdas_list = []
        self._grad_is_zero = True

    def add_lambdas_object(self, lambdas):
        # assert isinstance(lambdas, Lambdas)
        self._lambdas_list.append(lambdas)

    def E(self, **kwargs):
        exponent = 0
        for lambdas in self._lambdas_list:
            exp_term = lambdas.exponent_term(**kwargs)
            exponent = exponent + exp_term
        return np.exp(exponent)

    @staticmethod
    def _Z(E):
        return 1 + E

    def grad(self, P, E_div_Z_sqr, row_idx=None):
        [
            lambdas.compute_grad(P, E_div_Z_sqr, row_idx)
            for lambdas in self._lambdas_list
        ]

    def prepare_delta_la(self):
        [lambdas.prepare_delta_la() for lambdas in self._lambdas_list]

    def forward(self, with_grad=False):
        batch_size = self.batch_size
        if batch_size is None:
            batch_size = self.shape[0] + 1

        if with_grad:
            if not self._grad_is_zero:
                raise ValueError(
                    "Call 'zero_grad()' before calling forward with 'with_grad=True'!"
                )
            else:
                self._grad_is_zero = False

        # Initialize a part of the lagrangian.
        log_partition = 0
        for batch_i in range((self.shape[0] // batch_size) + 1):
            batch_start = batch_i * batch_size
            batch_end = min((batch_i + 1) * batch_size, self.shape[0])
            batch_range = np.arange(batch_start, batch_end)

            # Compute E: the exponential of the sum of lambdas for indices (i,j).
            E = self.E(row_idx=batch_range)

            # Compute Z: the partition function.
            Z = self._Z(E)

            # Compute the contribution of this batch's log-partition function to the lagrangian.
            log_partition_batch = np.sum(np.log(Z))
            log_partition += log_partition_batch

            if with_grad:
                # For computing the gradient and curvature information, we use two intermediate variables:
                P = E / Z
                E_div_Z_sqr = P / Z
                self.grad(P, E_div_Z_sqr, row_idx=batch_range)

        if with_grad:
            # Now that gradients are computed for all rows, set the delta_la for all lambdas.
            if with_grad:
                self.prepare_delta_la()

        # Add the contribution of the constraints individually to the lagrangian.
        lagrangian = log_partition
        for lambdas in self._lambdas_list:
            lagrangian -= lambdas.lagrangian_term()
        return lagrangian

    def try_step(self, alpha):
        for lambdas in self._lambdas_list:
            lambdas.try_step(alpha)

    def zero_grad(self):
        for lambdas in self._lambdas_list:
            lambdas.zero_grad()
        self._grad_is_zero = True

    def get_grad(self):
        return np.concatenate([lambdas.grad for lambdas in self._lambdas_list])

    def get_delta_la(self):
        return np.concatenate([lambdas.delta_la for lambdas in self._lambdas_list])

    def probability(self, row_idx, col_idx):
        """
        Compute the probability for rows row_idx and columns col_idx.
        """
        E = self.E(row_idx=row_idx, col_idx=col_idx)
        return E / self._Z(E)


import numpy as np


class BgDistDegreeEco(BgDist):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.__lambdas = None

    def _fit(self, A, **kwargs):
        # Lamdas aggregator keeps track of several 'lambdas' objects.
        lambdas = LambdasAggregatorEco(A.shape)

        # Compute the row sum for the matrix. The expected row sum will have to match the actual sum.
        row_sums = A.sum(axis=1).squeeze()

        # Construct Lambdas object for the row degree prior.
        row_lambdas = RowDegreeLambdasEco(row_sums)

        # The col_sums are computed in a similar way.
        col_sums = A.sum(axis=0).squeeze()

        # Construct Lambdas object for the column degree prior.
        col_lambdas = ColumnDegreeLambdasEco(col_sums)

        lambdas.add_lambdas_object(row_lambdas)
        lambdas.add_lambdas_object(col_lambdas)
        lambdas.compile()

        # print(
        #     "Using economical lambdas calculation, condensed a "
        #     + str(A.shape)
        #     + " matrix to "
        #     + str((row_lambdas.la.shape[0], col_lambdas.la.shape[0]))
        # )

        newton_optimization(lambdas, nit=500)

        self.__lambdas = lambdas

    def _get_probability(self, row_ids, col_ids):
        return self.__lambdas.probability(row_ids, col_ids)

    def string_code(self):
        return "deg"


class LambdasEco(Lambdas):
    """
    General class for Lagrange multipliers or 'lambdas'.
    """

    def __init__(self, constraints):
        # Find unique constraints.
        uni_cs, idx_to_uni, cs_counts = np.unique(
            constraints, return_inverse=True, return_counts=True
        )

        super().__init__(uni_cs)
        self.idx_to_uni = idx_to_uni
        self.multip = cs_counts

        self._row_multip = None
        self._col_multip = None

    def set_multiplicators(self, row_multip, col_multip):
        self._row_multip = row_multip
        self._col_multip = col_multip

    def exponent_term(self, row_idx, col_idx):
        raise NotImplementedError

    def compute_grad(self, P, E_div_Z_sqr, row_idx):
        raise NotImplementedError


class RowDegreeLambdasEco(RowDegreeLambdas, LambdasEco):
    def __init__(self, row_sums):
        super().__init__(row_sums, col_mask=None)

    def set_multiplicators(self, row_multip, col_multip):
        super().set_multiplicators(row_multip, col_multip)
        self._col_mask = np.ones_like(col_multip, dtype=bool)

    def lagrangian_term(self):
        return np.sum(self.la * self.constraints * self._row_multip)

    def compute_grad(self, P, E_div_Z_sqr, _row_idx):
        # Ignore _row_idx, since we do not expect batching for this class.
        self.grad = P.dot(self._col_multip) - self.constraints
        self.grad_second_order = E_div_Z_sqr.dot(self._col_multip)


class ColumnDegreeLambdasEco(ColumnDegreeLambdas, LambdasEco):
    def __init__(self, col_sums):
        super().__init__(col_sums, row_mask=None)

    def set_multiplicators(self, row_multip, col_multip):
        super().set_multiplicators(row_multip, col_multip)
        self._row_mask = np.ones_like(row_multip, dtype=bool)

    def lagrangian_term(self):
        return np.sum(self.la * self.constraints * self._col_multip)

    def compute_grad(self, P, E_div_Z_sqr, _row_idx):
        self.grad = P.T.dot(self._row_multip) - self.constraints
        self.grad_second_order = E_div_Z_sqr.T.dot(self._row_multip)


class LambdasAggregatorEco(LambdasAggregator):
    """
    Perform aggregation operations on the lambdas objects. It is assumed that every element follows an independent
    Bernoulli distribution.
    """

    def __init__(self, A_shape, _batch_size=None):
        super().__init__(A_shape, batch_size=None)

        self._row_multip = None
        self._col_multip = None

        self._row_idx_to_uni = None
        self._col_idx_to_uni = None

    def compile(self):
        self._row_multip = self._lambdas_list[0].multip
        self._col_multip = self._lambdas_list[1].multip
        for lambdas in self._lambdas_list:
            lambdas.set_multiplicators(self._row_multip, self._col_multip)

        self._row_idx_to_uni = self._lambdas_list[0].idx_to_uni
        self._col_idx_to_uni = self._lambdas_list[1].idx_to_uni

    def forward(self, with_grad=False):
        if with_grad:
            if not self._grad_is_zero:
                raise ValueError(
                    "Call 'zero_grad()' before calling forward with 'with_grad=True'!"
                )
            else:
                self._grad_is_zero = False

        E = self.E()
        Z = self._Z(E)

        lagrangian = self._row_multip.dot(np.log(Z)).dot(self._col_multip)
        for lambdas in self._lambdas_list:
            lagrangian -= lambdas.lagrangian_term()

        if with_grad:
            P = E / Z
            E_div_Z_sqr = P / Z
            self.grad(P, E_div_Z_sqr)
            self.prepare_delta_la()

        return lagrangian

    def probability(self, row_idx, col_idx):
        """
        Compute the probability for rows row_idx and columns col_idx.
        """
        mapped_row_idx = self._row_idx_to_uni[row_idx]
        mapped_col_idx = self._col_idx_to_uni[col_idx]
        E = self.E(row_idx=mapped_row_idx, col_idx=mapped_col_idx)
        return E / self._Z(E)


import time
import numpy as np
from tqdm import tqdm


class BgDistBuilder:
    @staticmethod
    def build(prior_type):
        """
        :param prior_type: prior type.
        :return: the desired background distribution object (unfitted).
        """
        if prior_type == "density":
            return BgDistDensity()

        if prior_type == "degree":
            return BgDistDegreeEco()

        if prior_type == "biased_degree":
            return BgDistBiasedDegree()

        raise ValueError("Prior {:s} is not implemented".format(prior_type))


class BgDist:
    def __init__(self, **kwargs):
        self.__nb_nodes = None
        self.__block_mask = None
        self.__dist_per_block = None
        self.__row_id_to_block_idx = None
        self.__col_id_to_block_idx = None
        self.__undirected = None

    def fit(self, A, block_mask=None, undirected=True, **kwargs):
        """
        Find the maximum entropy distribution for the given adjacency matrix, subject to the constraints of the
        subclass.
        :param A: adjacency matrix, preferably CSR (compressed sparse row) matrix.
        :param block_mask: if given, distributions are created for every 'block' in the adjacency matrix, which are
        defined by the block (the partition) that each node belongs to. It should be an array of size n, where the value
        at index i designates the ordinal 'block number' of node i. For example, block_mask = [0, 1, 1, 0, 0, 2] defines
        3 node types for n = 6 nodes, implying 9 submatrices of A. For each submatrix, a different distribution is
        calculated.
        :param undirected: if the graph is undirected, then significant performance gain can be achieved when there
        are multiple blocks, because off-diagonal blocks are mirrored around the diagonal.
        :param kwargs: any additional arguments that should be passed to the subclass. For example: node attributes.
        """
        self.__nb_nodes = A.shape[0]
        self.__undirected = undirected

        # If no block structure is given, then simply treat this class as the only distribution.
        if block_mask is None:
            self._fit(A, **kwargs)
            return

        block_types = np.unique(block_mask)
        nb_blocks = block_types.shape[0]
        if not np.all(block_types == np.arange(nb_blocks)):
            raise ValueError("Block mask did not contain 0-indexed ordinal values!")

        # If there is only one block, treat the problem as if there are no blocks.
        if nb_blocks == 1:
            self._fit(A, **kwargs)
            return

        self.__block_mask = block_mask
        self.__row_id_to_block_idx = np.empty_like(block_mask, dtype=np.int)
        self.__col_id_to_block_idx = np.empty_like(block_mask, dtype=np.int)

        # Block types were detected. Construct a distribution for every block. Note that if graph is undirected, the
        # prior is symmetric. We then only compute the upper triangle of the blocked matrix.
        self.__dist_per_block = np.empty((nb_blocks, nb_blocks), dtype=np.object)
        for type_i in range(nb_blocks):
            row_mask = block_mask == type_i

            if undirected:
                j_range = range(type_i, nb_blocks)
            else:
                j_range = range(nb_blocks)

            for type_j in j_range:
                col_mask = block_mask == type_j
                self.__row_id_to_block_idx[row_mask] = np.arange(
                    np.sum(row_mask), dtype=np.int
                )
                self.__col_id_to_block_idx[col_mask] = np.arange(
                    np.sum(col_mask), dtype=np.int
                )
                sub_A = A[np.ix_(row_mask, col_mask)]

                if sub_A.count_nonzero() == 0:
                    sub_dist = BgDistZero()
                else:
                    # Fit this distribution over the submatrices defined by row_mask and col_mask.
                    sub_dist: BgDist = self.__class__(
                        row_mask=row_mask, col_mask=col_mask
                    )

                sub_dist._fit(sub_A, **kwargs)
                self.__dist_per_block[type_i, type_j] = sub_dist

    def _fit(self, A, **kwargs):
        """
        Fit function of the subclass.
        """
        raise NotImplementedError

    def get_row_probability(self, row_id, col_ids):
        """
        Compute probability for the elements specified by row_id and col_ids.
        :param row_id: (integer) The row index of the requested probabilities.
        :param col_ids: The column indices of the requested probabilities.
        In the future, re-indexing may be implemented to enforce this.
        """
        row_id = np.array(row_id)
        col_ids = np.array(col_ids)

        if self.__block_mask is not None:
            row_block = self.__block_mask[row_id]
            probs = np.empty_like(col_ids, dtype=float)

            col_blocks = self.__block_mask[col_ids]
            col_block_types = np.unique(col_blocks)

            # For every type of block in the col ids, get the relevant background distribution.
            for col_block in col_block_types:
                where_col_block = col_blocks == col_block

                block_row_id = self.__row_id_to_block_idx[row_id]
                block_col_ids = self.__col_id_to_block_idx[col_ids[where_col_block]]

                use_symmetric_dist = self.__undirected and row_block > col_block
                if not use_symmetric_dist:
                    bg_dist: BgDist = self.__dist_per_block[row_block, col_block]
                    probs[where_col_block] = np.squeeze(
                        bg_dist._get_probability(block_row_id, block_col_ids)
                    )
                else:
                    # Use symmetry in probability matrix.
                    bg_dist: BgDist = self.__dist_per_block[col_block, row_block]
                    probs[where_col_block] = np.squeeze(
                        bg_dist._get_probability(block_col_ids, block_row_id)
                    )

            return probs
        else:
            return np.squeeze(self._get_probability(row_id, col_ids))

    def _get_probability(self, row_ids, col_ids):
        """
        get_row_probability for the subclass.
        """
        raise NotImplementedError

    def get_full_P_matrix(self):
        """
        Mainly for debugging purposes: compute the entire probability matrix.
        """
        n = self.__nb_nodes
        prob_rows = np.empty((n, n), dtype=float)
        for row_id in range(n):
            prob_rows[row_id] = self.get_row_probability(row_id, np.arange(n))
        return prob_rows

    def string_code(self):
        raise NotImplementedError


class BgDistZero(BgDist):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.__shape = None

    def _fit(self, A, **kwargs):
        self.__shape = A.shape

    def _get_probability(self, row_ids, col_ids):
        nb_rows = row_ids.shape[0] if len(row_ids.shape) > 0 else 1
        nb_cols = col_ids.shape[0] if len(col_ids.shape) > 0 else 1
        return np.zeros((nb_rows, nb_cols), dtype=np.int)

    def string_code(self):
        return "zero"


class BgDistDensity(BgDist):
    # Constraint(s): total block sum.
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.__density = None

    def _fit(self, A, **kwargs):
        n, m = A.shape
        self.__density = A.count_nonzero() / (n * m)

    def _get_probability(self, row_ids, col_ids):
        nb_rows = row_ids.shape[0] if len(row_ids) > 1 else 1
        nb_cols = col_ids.shape[0] if len(col_ids) > 1 else 1
        return np.ones((nb_rows, nb_cols), dtype=np.int) * self.__density

    def string_code(self):
        return "uni"


class BgDistBiasedDegree(BgDist):
    def __init__(self, row_mask=None, col_mask=None, **kwargs):
        """
        Implements the degree constraint. If attributes are given, it is the biased degree constraint.
        :param row_mask: the rows over which constraints may be taken. If None, all rows are used.
        :param col_mask: the columns over which constraints may be taken. If None, all cols are used.
        """
        super().__init__(**kwargs)

        self.__row_mask = row_mask
        self.__col_mask = col_mask

        self.__lambdas = None

    def _fit(self, A, attributes=None, **kwargs):
        """
        Find the maximum entropy distribution, subject to the density constraint.
        :param A: the adjacency matrix, preferably CSR (compressed sparse row) matrix.
        :param attributes: a list of arrays with length |attribute_types| that map nodes to the corresponding attribute
        values. For example, if 'age' is the 2nd attribute type, then node i has age 'attributes[1][i]'.
        """
        # Lamdas aggregator keeps track of several 'lambdas' objects.
        lambdas = LambdasAggregator(A.shape, batch_size=1000)

        # Define some functions to easily construct row and column lambdas.
        def construct_row_lambdas(attributes_col_mask):
            sub_A = A[:, attributes_col_mask]

            # Compute the row sum for the given submatrix. The expected row sum will have to match the actual sum.
            row_sums = sub_A.sum(axis=1).squeeze()

            row_lambdas = RowDegreeLambdas(row_sums, attributes_col_mask)
            lambdas.add_lambdas_object(row_lambdas)

        def construct_col_lambdas(attributes_row_mask):
            sub_A = A[attributes_row_mask, :]

            # The col_sums are computed in a similar way.
            col_sums = sub_A.sum(axis=0).squeeze()

            col_lambdas = ColumnDegreeLambdas(col_sums, attributes_row_mask)
            lambdas.add_lambdas_object(col_lambdas)

        if attributes is None:
            # If there are no attributes, simply construct one row and one column constraint over all of A.
            construct_row_lambdas(np.ones(A.shape[0], dtype=bool))
            construct_col_lambdas(np.ones(A.shape[1], dtype=bool))
        else:
            already_full_row_constraint, already_full_col_constraint = False, False
            for attribute_array in attributes.values():
                col_attributes = (
                    attribute_array[self.__col_mask]
                    if self.__col_mask is not None
                    else attribute_array
                )
                for attribute_val in np.unique(col_attributes):
                    # Find which columns have the given attribute value and construct a row constraint over them.
                    attr_col_mask = col_attributes == attribute_val
                    if np.all(attr_col_mask):
                        if already_full_col_constraint:
                            continue
                        else:
                            already_full_col_constraint = True
                    construct_row_lambdas(attr_col_mask)

                row_attributes = (
                    attribute_array[self.__row_mask]
                    if self.__row_mask is not None
                    else attribute_array
                )
                for attribute_val in np.unique(row_attributes):
                    attr_row_mask = row_attributes == attribute_val
                    if np.all(attr_row_mask):
                        if already_full_row_constraint:
                            continue
                        else:
                            already_full_row_constraint = True
                    construct_col_lambdas(attr_row_mask)

        # Find lambda values using Newton optimization.
        newton_optimization(lambdas, nit=100)

        self.__lambdas = lambdas

    def _get_probability(self, row_ids, col_ids):
        return self.__lambdas.probability(row_ids, col_ids)

    def string_code(self):
        return "bias-deg"


def newton_optimization(lambdas, nit=100, tol=1e-8):
    alpha = 1.0
    prev_alpha = alpha
    start_time = time.time()
    for k in range(nit):
        # For the current lambdas, evaluate the lagrangian for the lambdas and compute the gradient.
        lagrangian = lambdas.forward(with_grad=True)
        grad = lambdas.get_grad()
        delta_la = lambdas.get_delta_la()

        # Find the largest alpha that satisfies the first Wolfe condition.
        # This is done by halving alpha until it happens.
        while True:
            # Step in direction of gradient.
            lambdas.try_step(alpha)

            # Compute lagrangian with this alpha. The gradient should not be recomputed.
            lagrangian_try = lambdas.forward(with_grad=False)

            # Check first Wolfe condition.
            if lagrangian_try <= lagrangian + 1e-4 * alpha * (delta_la.dot(grad)):
                # Condition is satisfied. Wipe the previous gradient.
                lambdas.zero_grad()

                # Note: the lagrangian of the next iteration is actually equal to lagrangian_try. However, recomputing
                # this is fairly inexpensive, since we need to calculate almost all necessary intermediate values
                # anyway. One further optimization could be to maintain these intermediate values, but this would ruin
                # the interface with the LambdasAggregator class.
                break
            else:
                alpha /= 2
                if alpha < 1e-8:
                    # print(
                    #     "Low alpha reached before optimizing step. We probably entered an infinite loop!"
                    # )
                    break

        # Some stop conditions.
        if np.linalg.norm(grad) / grad.shape[0] < tol or k >= nit - 1 or alpha < 1e-8:
            time_diff = time.time() - start_time
            # print(
            #     "Computed the prior in "
            #     + str(k + 1)
            #     + " iterations ("
            #     + str(int(time_diff / 60))
            #     + "m "
            #     + str(int(time_diff % 60))
            #     + "s) "
            #     + "for a matrix with size "
            #     + str(lambdas.shape)
            # )
            break

        # If the previous best alpha was the same as the current best alpha, then increase alpha.
        if prev_alpha == alpha:
            prev_alpha = alpha
            alpha = min(1.0, alpha * 2)
        else:
            prev_alpha = alpha


class Lambdas:
    """
    General class for Lagrange multipliers or 'lambdas'.
    """

    def __init__(self, constraints):
        self.constraints = constraints
        self.la = np.zeros_like(self.constraints, dtype=float)

        self.grad = None
        self.grad_second_order = None
        self.delta_la = None
        self.__backup_la = None

        self.zero_grad()

    def exponent_term(self, row_idx, col_idx):
        raise NotImplementedError

    def compute_grad(self, P, E_div_Z_sqr, row_idx):
        raise NotImplementedError

    def prepare_delta_la(self):
        if self.grad is None or self.grad_second_order is None:
            raise ValueError("Trying to prepare delta_la while no gradient is stored!")
        self.delta_la = -self.grad / (
            self.grad_second_order + 1e-10 * self.grad_second_order.shape[0]
        )

    def lagrangian_term(self):
        return np.sum(self.la * self.constraints)

    def try_step(self, alpha):
        if self.delta_la is None:
            raise ValueError(
                "Cannot try a step if delta_la is not finalized first by calling prepare_delta_la()!"
            )
        if self.__backup_la is None:
            self.__backup_la = self.la
        self.la = self.__backup_la + alpha * self.delta_la

    def zero_grad(self):
        self.grad = np.zeros_like(self.la)
        self.grad_second_order = np.zeros_like(self.grad)
        self.delta_la = None
        self.__backup_la = None


class RowDegreeLambdas(Lambdas):
    """
    For the constraint where the expected row sum (for the submatrix specified by row_mask and col_mask) is equal to the
    actual sum.
    """

    def __init__(self, row_sums, col_mask):
        super().__init__(constraints=row_sums)
        self._col_mask = col_mask

        if self._col_mask is not None:
            # Initialization based on heuristics.
            P_estimate = (row_sums + 1) / (np.sum(col_mask) + 1)
            self.la = np.log(P_estimate / (1 - P_estimate)) / 2

    def exponent_term(self, row_idx=None, col_idx=None):
        las = self.la
        if row_idx is not None:
            las = las[row_idx]
        cols = self._col_mask
        if col_idx is not None:
            cols = cols[col_idx]
        return np.outer(las, cols)

    def compute_grad(self, P, E_div_Z_sqr, row_idx):
        # Check that the size of the given intermediate vars matches the given row index bounds.
        assert P.shape[0] == E_div_Z_sqr.shape[0] == row_idx.shape[0]
        self.grad[row_idx] = (P.dot(self._col_mask)) - self.constraints[row_idx]
        self.grad_second_order[row_idx] = E_div_Z_sqr.dot(self._col_mask)


class ColumnDegreeLambdas(Lambdas):
    """
    For the constraint where the expected column sum (for the submatrix specified by row_mask and col_mask) is equal to
    the actual sum.
    """

    def __init__(self, col_sums, row_mask):
        super().__init__(constraints=col_sums)
        self._row_mask = row_mask

        if self._row_mask is not None:
            # Initialization based on heuristics.
            P_estimate = (col_sums + 1) / (np.sum(row_mask) + 1)
            self.la = np.log(P_estimate / (1 - P_estimate)) / 2

    def exponent_term(self, row_idx=None, col_idx=None):
        rows = self._row_mask
        if row_idx is not None:
            rows = rows[row_idx]
        las = self.la
        if col_idx is not None:
            las = self.la[col_idx]
        return np.outer(rows, las)

    def compute_grad(self, P, E_div_Z_sqr, row_idx):
        # Check that the size of the given intermediate vars matches the given row index bounds.
        assert P.shape[0] == E_div_Z_sqr.shape[0] == row_idx.shape[0]

        # To compute this gradient, we only require the current P matrix col sums to be a fraction of the total,
        # because we only sum over (i_e - i_s) rows in this iteration.
        self.grad += P.T.dot(self._row_mask[row_idx]) - self.constraints * (
            row_idx.shape[0] / self._row_mask.shape[0]
        )
        self.grad_second_order += E_div_Z_sqr.T.dot(self._row_mask[row_idx])


class LambdasAggregator:
    """
    Perform aggregation operations on the lambdas objects. It is assumed that every element follows an independent
    Bernoulli distribution.
    """

    def __init__(self, A_shape, batch_size=None):
        # Shape of the adjacency matrix.
        self.shape = A_shape

        # The number of rows that are evaluated per batch. Decrease if memory runs out!
        # If batch_size is 'None', then there is no batching.
        self.batch_size = batch_size

        self._lambdas_list = []
        self._grad_is_zero = True

    def add_lambdas_object(self, lambdas):
        # assert isinstance(lambdas, Lambdas)
        self._lambdas_list.append(lambdas)

    def E(self, **kwargs):
        exponent = 0
        for lambdas in self._lambdas_list:
            exp_term = lambdas.exponent_term(**kwargs)
            exponent = exponent + exp_term
        return np.exp(exponent)

    @staticmethod
    def _Z(E):
        return 1 + E

    def grad(self, P, E_div_Z_sqr, row_idx=None):
        [
            lambdas.compute_grad(P, E_div_Z_sqr, row_idx)
            for lambdas in self._lambdas_list
        ]

    def prepare_delta_la(self):
        [lambdas.prepare_delta_la() for lambdas in self._lambdas_list]

    def forward(self, with_grad=False):
        batch_size = self.batch_size
        if batch_size is None:
            batch_size = self.shape[0] + 1

        if with_grad:
            if not self._grad_is_zero:
                raise ValueError(
                    "Call 'zero_grad()' before calling forward with 'with_grad=True'!"
                )
            else:
                self._grad_is_zero = False

        # Initialize a part of the lagrangian.
        log_partition = 0
        for batch_i in range((self.shape[0] // batch_size) + 1):
            batch_start = batch_i * batch_size
            batch_end = min((batch_i + 1) * batch_size, self.shape[0])
            batch_range = np.arange(batch_start, batch_end)

            # Compute E: the exponential of the sum of lambdas for indices (i,j).
            E = self.E(row_idx=batch_range)

            # Compute Z: the partition function.
            Z = self._Z(E)

            # Compute the contribution of this batch's log-partition function to the lagrangian.
            log_partition_batch = np.sum(np.log(Z))
            log_partition += log_partition_batch

            if with_grad:
                # For computing the gradient and curvature information, we use two intermediate variables:
                P = E / Z
                E_div_Z_sqr = P / Z
                self.grad(P, E_div_Z_sqr, row_idx=batch_range)

        if with_grad:
            # Now that gradients are computed for all rows, set the delta_la for all lambdas.
            if with_grad:
                self.prepare_delta_la()

        # Add the contribution of the constraints individually to the lagrangian.
        lagrangian = log_partition
        for lambdas in self._lambdas_list:
            lagrangian -= lambdas.lagrangian_term()
        return lagrangian

    def try_step(self, alpha):
        for lambdas in self._lambdas_list:
            lambdas.try_step(alpha)

    def zero_grad(self):
        for lambdas in self._lambdas_list:
            lambdas.zero_grad()
        self._grad_is_zero = True

    def get_grad(self):
        return np.concatenate([lambdas.grad for lambdas in self._lambdas_list])

    def get_delta_la(self):
        return np.concatenate([lambdas.delta_la for lambdas in self._lambdas_list])

    def probability(self, row_idx, col_idx):
        """
        Compute the probability for rows row_idx and columns col_idx.
        """
        E = self.E(row_idx=row_idx, col_idx=col_idx)
        return E / self._Z(E)


from collections import defaultdict

import numpy as np
import scipy.sparse as sparse
from tqdm import tqdm


class ConditionalNetworkEmbedding:
    def __init__(
        self,
        prior,
        d=8,
        s1=1,
        s2=2,
        nb_epochs=1,
        learning_rate=1e-3,
        k_subsample=None,
        sampling_correction=True,
    ):
        self.prior = prior
        self.d = d
        self.s1 = s1
        self.s2 = s2
        self.nb_epochs = nb_epochs
        self.learning_rate = learning_rate
        self.k_subsample = k_subsample
        self.sampling_correction = sampling_correction

        self.__embedding = None

    def fit(self, A):
        self.__presample_ids(A)

        n = A.shape[0]

        # print("Fitting CNE embeddings.")
        init_X = np.random.randn(n, self.d)
        embedding = self.__optimizer_adam(
            init_X, A, num_epochs=self.nb_epochs, alpha=self.learning_rate
        )

        self.__embedding = embedding

    def get_embeddings(self):
        return self.__embedding

    def set_embeddings(self, embedding):
        self.__embedding = embedding

    def __presample_ids(self, A):
        # print("Starting neighbourhood sampling.")

        self.__sample_ids = []
        self.__sample_masks = []
        self.__sample_corrections = []
        n = A.shape[0]

        for i in range(n):
            # Get possible positive neighbours.
            pos_ids = sparse.find(A[[i], :])[1]

            # If the node is completely unconnected, then our prior will be zero anyway. Therefore, it is not useful to
            # evaluate anything for this node at all.
            if pos_ids.shape[0] == 0:
                self.__sample_ids.append(None)
                self.__sample_masks.append(None)
                self.__sample_corrections.append(None)
                continue

            # Get possible negative neighbours.
            neighbour_row = A[i]
            preliminary_neg_mask = neighbour_row.toarray().ravel() == 0
            preliminary_neg_mask[i] = False

            # Look for edges where the prior is approximately zero and make sure that we don't sample them.
            preliminary_neg_ids = np.arange(n)[preliminary_neg_mask]
            priors = self.prior.get_row_probability(i, preliminary_neg_ids)
            zero_prior_indices = preliminary_neg_ids[np.where(priors < 1e-8)[0]]
            preliminary_neg_mask[zero_prior_indices] = False

            # Get the final possible negative neighbours.
            neg_ids = np.arange(n)[preliminary_neg_mask]

            if self.k_subsample and pos_ids.shape[0] > self.k_subsample:
                pos_samples = np.random.choice(pos_ids, self.k_subsample, replace=False)
            else:
                pos_samples = pos_ids
            pos_sample_correction = pos_ids.shape[0] / pos_samples.shape[0]

            if (
                self.k_subsample
                and neg_ids.shape[0] > 2 * self.k_subsample - pos_samples.shape[0]
            ):
                neg_samples = np.random.choice(
                    neg_ids, 2 * self.k_subsample - pos_samples.shape[0], replace=False
                )
            else:
                neg_samples = neg_ids

                # Check if there are any negative nodes at all. Note that this could not be the case if either the other
                # priors are all too low, or if the node is connected to everything.
                if neg_samples.shape[0] == 0:
                    raise ValueError("Node {} has no negative neighbours!".format(i))
            neg_sample_correction = neg_ids.shape[0] / neg_samples.shape[0]

            self.__sample_ids.append(np.hstack((pos_samples, neg_samples)))
            self.__sample_masks.append(
                np.hstack(
                    (
                        np.ones_like(pos_samples, dtype=bool),
                        np.zeros_like(neg_samples, dtype=bool),
                    )
                )
            )
            self.__sample_corrections.append(
                np.hstack(
                    (
                        np.ones_like(pos_samples, dtype=float) * pos_sample_correction,
                        np.ones_like(neg_samples, dtype=float) * neg_sample_correction,
                    )
                )
            )

    def __optimizer_adam(
        self, X, A, num_epochs=100, alpha=0.001, beta_1=0.9, beta_2=0.9999, eps=1e-8
    ):
        m_prev = np.zeros_like(X)
        v_prev = np.zeros_like(X)

        s_diff = 1 / self.s1**2 - 1 / self.s2**2
        s_div = self.s1 / self.s2

        for epoch in range(num_epochs):
            obj, grad = self.__eval_obj_grad(X, A, s_diff, s_div)
            obj = -obj
            grad = -grad

            # Adam optimizer
            m = beta_1 * m_prev + (1 - beta_1) * grad
            v = beta_2 * v_prev + (1 - beta_2) * grad**2

            m_prev = m.copy()
            v_prev = v.copy()

            m = m / (1 - beta_1 ** (epoch + 1))
            v = v / (1 - beta_2 ** (epoch + 1))
            X -= alpha * m / (v**0.5 + eps)

            grad_norm = np.sum(grad**2) ** 0.5
            # if num_epochs >= 50 and epoch % int(num_epochs / 50) == 0:
            # tqdm.write('epoch: {:d}/{:d}, gradient norm: {:.4f}, obj: {:.4f}'
            #            .format(epoch, num_epochs, grad_norm, obj))
        return X

    def __eval_obj_grad(self, X, A, s_diff, s_div):
        obj = 0.0
        n = A.shape[0]
        grad = np.zeros_like(X)
        for i in range(n):
            sample_ids = self.__sample_ids[i]
            if sample_ids is None:
                continue
            sample_masks = self.__sample_masks[i]
            sample_corrections = self.__sample_corrections[i]

            P_aij_X = self.__compute_posterior(i, sample_ids, s_diff, s_div, X=X)
            grad_i = (
                2
                * s_diff
                * ((P_aij_X - sample_masks) * (X[i, :] - X[sample_ids, :]).T).T
            )
            if self.sampling_correction:
                grad_i *= sample_corrections[:, np.newaxis]
            grad[i, :] += np.sum(grad_i, axis=0)
            grad[sample_ids, :] -= grad_i

            obj += np.sum(np.log(P_aij_X[sample_masks])) + np.sum(
                np.log(1 - P_aij_X[~sample_masks])
            )

        return obj, grad

    def __compute_posterior(self, row_id, col_ids, s_diff, s_div, X=None):
        if X is None:
            X = self.__embedding
        prior = self.prior.get_row_probability(row_id, col_ids)
        dist = self.__compute_squared_dist(X, row_id, col_ids)

        # See CNE paper supplement 2: Deriving the log probability of posterior P(G|X).
        likelihood_div = s_div * np.exp(s_diff * dist / 2)
        prior_div = (1 - prior) / prior

        posterior = 1.0 / (1 + likelihood_div * prior_div)
        return posterior

    @staticmethod
    def __compute_squared_dist(X, target_ids, sample_ids):
        # return np.sum((X[target_id, :] - X[sample_ids, :]) ** 2, axis=1).T
        dist = X[target_ids] - X[sample_ids]
        return np.einsum("ij,ij->i", dist, dist)

    def predict(self, edges):
        edge_dict = defaultdict(list)
        ids_dict = defaultdict(list)
        for i, edge in enumerate(edges):
            edge_dict[edge[0]].append(edge[1])
            ids_dict[edge[0]].append(i)

        predictions = []
        ids = []
        for u in edge_dict.keys():
            neighbours = np.array(edge_dict[u])
            u_predictions = np.empty(neighbours.shape[0], dtype=float)

            tiny_priors = np.where(
                self.prior.get_row_probability(u, edge_dict[u]) < 1e-10
            )[0]
            u_predictions[tiny_priors] = 0.0

            not_tiny = np.ones_like(u_predictions, dtype=bool)
            not_tiny[tiny_priors] = False

            s_diff = 1 / self.s1**2 - 1 / self.s2**2
            s_div = self.s1 / self.s2
            u_predictions[not_tiny] = self.__compute_posterior(
                u, neighbours[not_tiny], s_diff, s_div
            )

            predictions.extend(u_predictions)
            ids.extend(ids_dict[u])

        return [p for _, p in sorted(zip(ids, predictions))]


import networkx as nx
import numpy as np
import pickle
from natsort import natsorted
from os.path import join, abspath, dirname

# from CNE_modified import ConditionalNetworkEmbedding
# from bg_dist import BgDistBuilder


class DeBayes:
    def __init__(
        self,
        dimension=8,
        s1=None,
        s2=None,
        subsample=100,
        learning_rate=1e-1,
        nb_epochs=1000,
        training_prior_type="biased_degree",
        eval_prior_type="degree",
        sensitive_attributes=None,
        dump_pickles=False,
        load_pickles=False,
        dataset_name="",
    ):
        """
        The class for the DeBayes algorithm. DeBayes works in two phases. First: the embeddings are trained using the
        Conditional Network Embedding (CNE) method, with a biased prior distribution. Second: the prior distribution
        is swapped for an oblivious prior for evaluation. Both priors can be trained separately, and this is done before
        the two phases.
        :param dimension: the dimensionality of the embeddings.
        :param s1: a factor that controls how close embeddings of connected nodes should be. Since it merely fixes the
        scale of the embedding space, this factor can be left at value 1 permanently.
        :param s2: a factor that controls how close embeddings of disconnected nodes should be. This should be tuned
        per dataset. Good values range from 2 to 64, so trying various powers of 2 is a good idea. S2 should be higher
        than s1.
        :param subsample: if not None then the neighbourhood of every node is subsampled in CNE, according to this
        value. For example, if subsample = k then for every node, only k negative neighbours are sampled.
        :param learning_rate: the learning rate of the CNE algorithm.
        :param nb_epochs: the number of epochs that the CNE algorithm may run.
        :param training_prior_type: a string that designates the type of prior to use during training. The options are:
        'density', 'degree' or 'biased_degree'. For debiasing embeddings, 'biased_degree' should be used.
        :param eval_prior_type: a string that designates the type of prior to use during training. The options are:
        'density', 'degree' or 'biased_degree'. For debiasing predictions, 'biased_degree' should NOT be used.
        :param sensitive_attributes:
        :param dump_pickles: if True, write embeddings and the prior distribution to a pickle file. They will be written
        to the "cne_dump" folder.
        :param load_pickles: if True, load embeddings and the prior distribution from a pickle file.
        :param dataset_name: some identifier string for the dataset. This identifier is used to specify the pickle
        files.
        """

        super().__init__()

        self.dimension = dimension
        self.s1 = s1
        self.s2 = s2
        self.subsample = subsample
        self.learning_rate = learning_rate
        self.nb_epochs = nb_epochs
        self.sensitive_attributes = sensitive_attributes
        self.training_prior_type = training_prior_type
        self.eval_prior_type = eval_prior_type
        self.dump_pickles = dump_pickles
        self.load_pickles = load_pickles
        self.dataset_name = dataset_name

        self.__G = None
        self.__partition_mask = None
        self.__label_to_index = None
        self.__index_to_label = None

        self.__training_bg_dist = None
        self.__eval_bg_dist = None
        self.__cne = None

    def fit(self, train_data, attributes, random_seed=None):
        """
        Fit the DeBayes algorithm using the current parameters.
        :param train_data: the data that may be used for fitting.
        :param attributes: a dict that maps nodes to their 'attributes', which are also organized as a dict. For example
        for a user in the Movielens dataset, you would have
        'attributes[user_id] = {gender: "M", age: 18, occupation: artist, partition: 0}'. The 'partition' attribute
        is especially important, since this can be used to specify types of nodes in the graph. In Movielens there are
        users and movies, so there you would also have 'attributes[movie_id] = {partition: 1}'. By specifying these
        partitions, the prior can be made much more efficient and informative.
        :param random_seed: an integer that specifies the random seed that was used to generate the training data.
        :return:
        """

        if (self.dump_pickles or self.load_pickles) and random_seed is None:
            raise ValueError("To load or dump pickles, a random seed should be given!")

        # Build graph from training edges.
        self.__G = nx.Graph()
        for row in train_data:
            self.__G.add_edge(row[0], row[1])

        # Get all known entities and add their ids as disconnected nodes to the graph.
        self.__G.add_nodes_from(attributes.keys())

        # Give each label an index and keep track of the old_label -> new_index mapping.
        new_idx = np.arange(len(self.__G.nodes()))
        self.__label_to_index = dict(list(zip(natsorted(self.__G.nodes()), new_idx)))
        self.__index_to_label = dict(list(zip(new_idx, natsorted(self.__G.nodes()))))
        prepped_graph = nx.relabel_nodes(self.__G, mapping=self.__label_to_index)

        # Using the integer-indexed graph, build an adjacency matrix with the same indices.
        A = nx.adjacency_matrix(
            prepped_graph, nodelist=sorted(prepped_graph.nodes()), weight=None
        )

        # Extend adjacency matrix with partition mask, which indicates which partition a node belongs to.
        self.__partition_mask = np.zeros(A.shape[0], dtype=np.uint8)
        for node in self.__G.nodes():
            if node not in attributes:
                raise ValueError(
                    "Node "
                    + node
                    + " has no attributes! It should at least be given an empty dict!"
                )
            if "partition" in attributes[node]:
                self.__partition_mask[self.__label_to_index[node]] = attributes[node][
                    "partition"
                ]

        # For everything that we dump to a pickle, generate the base path.
        pickle_path = join(
            dirname(abspath(__file__)),
            "cne_dump",
            "{}_seed_{}".format(self.dataset_name, random_seed),
        )

        # Fit the training and evaluation prior.
        self.__training_bg_dist = self.__fit_prior(
            A, attributes, self.training_prior_type, pickle_path
        )

        # training_P = self.__training_bg_dist.get_full_P_matrix()
        self.__eval_bg_dist = self.__fit_prior(
            A, attributes, self.eval_prior_type, pickle_path
        )

        # CNE arguments:
        self.__cne = ConditionalNetworkEmbedding(
            prior=self.__training_bg_dist,
            d=self.dimension,
            s1=self.s1,
            s2=self.s2,
            nb_epochs=self.nb_epochs,
            learning_rate=self.learning_rate,
            k_subsample=self.subsample,
            sampling_correction=False,
        )

        # Attempt to load matching embeddings from previous runs.
        embeddings_path = (
            pickle_path
            + "_dim_"
            + str(self.dimension)
            + "_trp_"
            + self.__training_bg_dist.string_code()
            + ".emb"
        )
        embeddings = None
        if self.load_pickles:
            try:
                embeddings = pickle.load(open(embeddings_path, "rb"))
            except FileNotFoundError:
                embeddings = None

        # If embeddings could be loaded, use those. Else, fit CNE!
        if embeddings is not None:
            self.__cne.set_embeddings(embeddings)
        else:
            self.__cne.fit(A)
            if self.dump_pickles:
                try:
                    pickle.dump(
                        self.__cne.get_embeddings(), open(embeddings_path, "wb")
                    )
                except FileNotFoundError:
                    print(
                        "Tried to dump embeddings to "
                        + embeddings_path
                        + " but the folder does not exist. "
                        "Therefore, not dumping!"
                    )

        # Switch the prior for CNE to the evaluation prior.
        self.__cne.prior = self.__eval_bg_dist

    def __fit_prior(self, A, attributes, prior_type, pickle_path=None):
        bg_dist = BgDistBuilder.build(prior_type)
        prior_path = pickle_path + "_" + bg_dist.string_code() + ".prior"

        if self.load_pickles:
            try:
                bg_dist = pickle.load(open(prior_path, "rb"))
                return bg_dist
            except FileNotFoundError:
                pass

        # print("Computing a background distribution of type: " + prior_type + ".")
        if "biased" in prior_type:
            attributes_formatted = self.__format_attribute_values(attributes)
            bg_dist.fit(
                A, block_mask=self.__partition_mask, attributes=attributes_formatted
            )
        else:
            bg_dist.fit(A, block_mask=self.__partition_mask)

        if self.dump_pickles:
            pickle.dump(bg_dist, open(prior_path, "wb"))
        return bg_dist

    def get_embeddings(self, ids):
        all_embeddings = self.__cne.get_embeddings()
        requested_embeddings = []
        for node_id in ids:
            requested_embeddings.append(all_embeddings[self.__label_to_index[node_id]])
        return np.array(requested_embeddings)

    def predict(self, edges):
        edges = self.__edges_to_adjacency_index(edges)
        scores = self.__cne.predict(edges)
        return scores

    def __edges_to_adjacency_index(self, edge_list):
        edge_array = np.empty((len(edge_list), 2), dtype=np.int)
        for i, edge in enumerate(edge_list):
            edge_start = self.__label_to_index[edge[0]]
            edge_end = self.__label_to_index[edge[1]]
            edge_array[i, :] = [edge_start, edge_end]
        return edge_array

    def __format_attribute_values(self, attributes):
        # Generate a dict of attribute value arrays. "N/A" signifies that this attribute was not given for this
        # node. Each element in the dict corresponds with a type of sensitive attribute.
        attribute_values = {}
        for sensitive_attribute in self.sensitive_attributes:
            attribute_values[sensitive_attribute] = [
                "N/A" for _ in range(len(self.__G))
            ]

        # Iterate over all nodes and fill in the relevant attribute value.
        for node in self.__G.nodes():
            node_data = attributes[node]
            for sensitive_attribute in self.sensitive_attributes:
                try:
                    attribute_val = node_data[sensitive_attribute]
                except KeyError:
                    continue
                attribute_values[sensitive_attribute][
                    self.__label_to_index[node]
                ] = attribute_val

        # Convert the attribute value lists to arrays.
        for sensitive_attribute, attribute_array in attribute_values.items():
            attribute_values[sensitive_attribute] = np.array(attribute_array)
        return attribute_values

    def filename(self):
        return (
            self.__class__.__name__
            + "_trp_"
            + self.__training_bg_dist.string_code()
            + "_evp_"
            + self.__eval_bg_dist.string_code()
        )
