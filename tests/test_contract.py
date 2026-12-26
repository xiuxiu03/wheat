"""无需网络或真实数据即可执行的模型契约测试。"""

import json
import unittest
from pathlib import Path

import numpy as np
import torch

from wheat.model import Forecast, objective
from wheat.prepare import neighbors, standardize
from wheat.risk import expected, spatial
from wheat.train import MODES


class Contract(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        torch.set_num_threads(1)
        self.c = json.loads(Path("settings.json").read_text())
        self.x = torch.randn(5, 12, 12)
        self.seen = torch.ones_like(self.x, dtype=torch.bool)
        self.s = torch.randn(5, 7)
        self.idx = torch.tensor([[0, 1], [1, 0], [2, 3], [3, 2], [4, 3]])
        self.km = torch.tensor([[0.0, 40.0]] * 5)
        self.args = [
            self.x,
            self.seen,
            self.s,
            self.idx,
            self.km,
            torch.arange(1, 13).expand(5, -1),
        ]

    def test_models(self):
        for mode in MODES[1:]:
            k = torch.randn(13, 6) if mode == "proposed" else None
            net = Forecast(self.c, 7, mode, 6 if k is not None else 0)
            p, aux = net(*self.args, k)
            self.assertEqual(tuple(p.shape), (5, 4))
            self.assertTrue((p[:, 1:].diff() > 0).all())
            loss = objective(p, torch.tensor([1.0, 2.0, float("nan"), 2.0, 3.0]), aux)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            if "ndvi_tau" in aux:
                self.assertGreater(
                    net.cross["ndvi"].delay.weight.grad.abs().sum().item(), 0
                )

    def test_direction_and_knowledge(self):
        net = Forecast(self.c, 7, "proposed", 6)
        self.seen[0, :, 10:] = False
        k = torch.randn(13, 6, requires_grad=True)
        p, a = net(*self.args, k)
        self.assertEqual(a["ndvi_attention"].tril(-1).abs().sum().item(), 0.0)
        self.assertEqual(a["ndvi_attention"][0].sum().item(), 0.0)
        p.sum().backward()
        self.assertGreater(k.grad.abs().sum().item(), 0.0)

    def test_dates(self):
        net = Forecast(self.c, 7, "proposed", 6).eval()
        k = torch.randn(13, 6)
        self.seen[:, :, 10:] = False
        self.seen[:, [1, 9], 10] = True
        self.seen[:, [3, 11], 11] = True
        self.args[-1] = self.args[-1].clone()
        self.args[-1][0, 10:] = 0
        p, a = net(*self.args, k)
        self.assertEqual(a["ndvi_days"][0].tolist(), [2, 10])
        self.assertEqual(a["fpar_days"][0].tolist(), [4, 0])
        self.assertEqual(a["ndvi_attention"][:, :, 2:, 0].sum().item(), 0)
        self.assertEqual(a["fpar_attention"][0, :, 4:].sum().item(), 0)
        self.x[0, 10:] += 50
        torch.testing.assert_close(p, net(*self.args, k)[0])
        z = net.knowledge(k, self.x, self.seen, self.s, self.args[-1] > 0)
        self.x[:, :, 0] += 20
        self.assertFalse(
            torch.allclose(
                z, net.knowledge(k, self.x, self.seen, self.s, self.args[-1] > 0)
            )
        )

    def test_daily_fusion(self):
        net = Forecast(self.c, 7, "proposed", 6).eval()
        k = torch.randn(13, 6)
        valid = self.args[-1] > 0
        valid[0, -1] = False

        def daily():
            return net.knowledge(k, self.x, self.seen, self.s, valid)

        original = daily()
        self.assertEqual(original.shape, (5, 12, 32))
        self.assertEqual(original[0, -1].abs().sum().item(), 0)
        self.x[:, 3, 0] += 10
        diff = (daily() - original).abs().sum((0, 2))
        self.assertEqual(diff.nonzero().flatten().tolist(), [3])
        self.assertEqual(net.head[0].in_features, self.c["hidden"] + 7)
        with self.assertRaises(ValueError):
            Forecast(self.c, 7, "proposed")

    def test_prior_reaches_both_branches(self):
        net = Forecast(self.c, 7, "proposed", 6).eval()
        k = torch.randn(13, 6, requires_grad=True)
        _, cold = net(*self.args, k)
        for name in net.cross:
            grad = torch.autograd.grad(
                cold[name + "_attention"][0, 0, 0, 0], k, retain_graph=True
            )[0]
            self.assertGreater(grad.abs().sum().item(), 0)
        # 预热期后，模拟滞后层已离开全零初始化。
        for branch in net.cross.values():
            torch.nn.init.normal_(branch.delay.weight, std=0.02)
        _, active = net(*self.args, k)
        _, warm = net(*self.args, k, warm=True)
        for name in net.cross:
            tau = active[name + "_tau"]
            grad = torch.autograd.grad(tau.sum(), k, retain_graph=True)[0]
            self.assertGreater(grad.abs().sum().item(), 0)
            self.assertTrue((warm[name + "_tau"] == 15).all())

    def test_api(self):
        from wheat.knowledge import build, vectors, CODES, FIELDS, INFO
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import os

        def mock(endpoint, body):
            if endpoint == "embeddings":
                rows = []
                for index, text in enumerate(body["input"]):
                    variable_index = next(
                        j
                        for j, row in enumerate(INFO)
                        if text.startswith(row[0] + "\n")
                    )

                    rows.append({
                        "index": index,
                        "embedding": np.eye(13)[variable_index].tolist(),
                    })

                # 故意打乱返回顺序，验证程序能够正确排序。
                return {"data": list(reversed(rows))}
                }
            i = next(
                i
                for i, c in enumerate(CODES)
                if '"variable_code": "' + c + '"' in body["messages"][1]["content"]
            )
            note = dict(
                variable_code=CODES[i],
                variable_name=INFO[i][0],
                **{f: "测试" * 32 for f in FIELDS},
            )
            return {"choices": [{"message": {"content": json.dumps(note)}}]}

        with (
            TemporaryDirectory() as folder,
            patch.dict(os.environ, WHEAT_CHAT_MODEL="mock", WHEAT_EMBED_MODEL="mock"),
            patch("wheat.knowledge.request", side_effect=mock) as api,
        ):
            root = Path(folder)
            build(root, "generate")
            build(root, "generate")
            build(root, "embed")
            self.assertEqual(api.call_count, 14)
            np.testing.assert_allclose(vectors(root), np.eye(13))

    def test_neighbors(self):
        net = Forecast(self.c, 7, "no_llm").eval()
        p = net(*self.args)[0][0]
        self.x[4] += 10
        torch.testing.assert_close(p, net(*self.args)[0][0])
        self.x[1] += 10
        self.assertFalse(torch.allclose(p, net(*self.args)[0][0]))

    def test_future(self):
        raw = np.ones((10, 5, 12, 12))
        mask = np.arange(10) < 8
        raw[~mask] = 100
        self.assertTrue((standardize(raw, mask)[1] == 1).all())
        ids = np.array(["US-08-001", "US-08-003"])
        y = np.ones((10, 2))
        y[8:] = 100
        self.assertTrue(np.allclose(expected(y, np.arange(10), ids, 7), 1))
        idx, km = neighbors(np.array([[0, 0], [0, 1], [0, 10]]), 1)
        self.assertAlmostEqual(km[0, 1], 111.195, places=2)
        self.assertEqual(idx[0, 1], 1)
        self.assertTrue(
            (
                spatial(np.ones(3), idx[:, 1:], 10, np.random.default_rng(2))[-1]
                == "NS"
            ).all()
        )
