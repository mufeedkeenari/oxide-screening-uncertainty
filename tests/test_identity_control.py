import numpy as np
from scipy.sparse import csr_matrix

from oxide_screening.models.graph import SPECIES_WIDTH
from oxide_screening.models.identity_control import center_only


def test_mask_changes_only_neighbor_channels():
    rows = np.arange(4)
    columns = np.array([0, SPECIES_WIDTH - 1, SPECIES_WIDTH, 2 * SPECIES_WIDTH])
    matrix = csr_matrix((rows + 1.0, (rows, columns)), shape=(4, 5 * SPECIES_WIDTH))
    result = center_only(matrix)
    assert result.shape == matrix.shape
    np.testing.assert_array_equal(
        result[:, :SPECIES_WIDTH].toarray(), matrix[:, :SPECIES_WIDTH].toarray()
    )
    assert result[:, SPECIES_WIDTH:].nnz == 0
    assert matrix.nnz == 4
