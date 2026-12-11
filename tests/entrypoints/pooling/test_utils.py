# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi.responses import JSONResponse

from vllm.entrypoints.pooling.utils import (
    MeteorJSONResponse,
    encode_pooling_output_float_or_ndarray,
    get_json_response_cls,
)


def _pooling_output(data):
    return SimpleNamespace(outputs=SimpleNamespace(data=data))


def test_encode_pooling_output_float_or_ndarray_returns_numpy_array():
    output = _pooling_output(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32))

    encoded = encode_pooling_output_float_or_ndarray(output)

    assert isinstance(encoded, np.ndarray)
    np.testing.assert_allclose(encoded, [1.0, 2.0, 3.0])


@pytest.fixture
def uncached_json_response_cls():
    get_json_response_cls.cache_clear()
    yield
    get_json_response_cls.cache_clear()


def test_meteorjson_serializes_numpy_array(uncached_json_response_cls):
    meteorjson = pytest.importorskip("meteorjson")
    output = _pooling_output(torch.tensor([0.1, 2.0, 3.0], dtype=torch.float32))
    encoded = encode_pooling_output_float_or_ndarray(output)

    assert get_json_response_cls() is MeteorJSONResponse
    response = get_json_response_cls()(content={"embedding": encoded, 1: "café"})
    assert response.body == meteorjson.dumps(
        {"embedding": encoded, 1: "café"},
        option=meteorjson.OPT_NON_STR_KEYS | meteorjson.OPT_SERIALIZE_NUMPY,
    )
    assert response.headers["content-type"] == "application/json"
    body = json.loads(response.body)
    assert body["embedding"] == pytest.approx([0.1, 2.0, 3.0])
    assert body["1"] == "café"


def test_json_response_without_meteorjson(monkeypatch, uncached_json_response_cls):
    monkeypatch.setitem(sys.modules, "meteorjson", None)
    assert get_json_response_cls() is JSONResponse
    response = get_json_response_cls()(content={"embedding": [0.1, 2.0, 3.0]})
    assert json.loads(response.body) == {"embedding": [0.1, 2.0, 3.0]}


def test_encode_pooling_output_float_or_ndarray_falls_back_to_list():
    class DataWithUnsupportedNumpy:
        def is_contiguous(self):
            return True

        def numpy(self):
            raise TypeError("unsupported dtype")

        def tolist(self):
            return [1.0, 2.0, 3.0]

    output = _pooling_output(DataWithUnsupportedNumpy())

    assert encode_pooling_output_float_or_ndarray(output) == [1.0, 2.0, 3.0]
