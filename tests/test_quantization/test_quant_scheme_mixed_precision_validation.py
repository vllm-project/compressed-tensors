# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from compressed_tensors.config import CompressionFormat
from compressed_tensors.quantization import QuantizationScheme


def test_quantization_scheme_rejects_mixed_precision_format():
    with pytest.raises(ValueError, match="mixed-precision"):
        QuantizationScheme(
            targets=["Linear"],
            format=CompressionFormat.mixed_precision.value,
        )
