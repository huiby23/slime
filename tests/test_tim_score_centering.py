"""CPU checks for the passive experiment SC audit (native loss stays intact)."""
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

from slime_plugins.tim.score_centering.audit import before_train_step


class AuditTests(unittest.TestCase):
    def test_audit_preserves_terms_and_step_and_resets_between_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            args = types.SimpleNamespace(use_score_centering=True, score_centering_top_k=128,
                use_tis=False, save=str(Path(directory)/'checkpoints'))
            fake = types.ModuleType('slime.backends.megatron_utils')
            fake.loss = types.SimpleNamespace(get_score_centering_terms=lambda a,b,z: dict(
                sc_correction=z*z, sc_sampler_head_mass=torch.ones_like(z)*.7,
                sc_train_head_mass=torch.ones_like(z)*.6))
            optimizer = types.SimpleNamespace(step=lambda: (True, 1., 0))
            with patch.dict(sys.modules, {'slime.backends.megatron_utils': fake}), patch(
                    'slime_plugins.tim.bf16.training_validation.before_train_step'):
                for index in range(2):
                    before_train_step(args,index,0,[],optimizer,None)
                    z = torch.tensor([.2,.4], requires_grad=True)
                    result = fake.loss.get_score_centering_terms(args,{},z)
                    result['sc_correction'].sum().backward()
                    torch.testing.assert_close(z.grad, 2*z.detach())
                    self.assertEqual(optimizer.step(), (True,1.,0))
                rows=[json.loads(line) for line in (Path(directory)/'score-centering-audit.jsonl').read_text().splitlines()]
                self.assertEqual([x['rollout_id'] for x in rows],[0,1])
                self.assertTrue(all(x['executed_term_calls']==1 and x['top_k']==128 and x['finite'] for x in rows))
                before_train_step(args,2,0,[],optimizer,None)
                with self.assertRaisesRegex(RuntimeError,'without executed SC'):
                    optimizer.step()


if __name__=='__main__':
    unittest.main()
