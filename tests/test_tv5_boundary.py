"""Offline real-tensor tests; tiny random encoder is NOT a trained PhoBERT."""
import tempfile
from pathlib import Path
import unittest
import json
import os
import subprocess
import sys

import torch
from transformers import BertConfig, BertModel, BertTokenizer

from src.models.boundary_phobert import PhoBERTBoundary, build_windows, epoch, build_optimizer, linear_schedule
from src.models.smoothing import step_decode


class BoundaryTests(unittest.TestCase):
    def test_optimizer_groups_and_warmup_decay(self):
        optimizer=build_optimizer(self.model,2e-5,1e-3,.01)
        self.assertEqual([g['lr'] for g in optimizer.param_groups],[2e-5,1e-3])
        ids=[id(p) for g in optimizer.param_groups for p in g['params']]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(set(ids),{id(p) for p in self.model.parameters()})
        scheduler=linear_schedule(optimizer,10,.2)
        rates=[optimizer.param_groups[1]['lr']]
        for _ in range(10):
            optimizer.step();scheduler.step();rates.append(optimizer.param_groups[1]['lr'])
        self.assertEqual(rates[0],0.)
        self.assertEqual(rates[2],1e-3)
        self.assertEqual(rates[-1],0.)
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        vocab = self.root/'vocab.txt'
        vocab.write_text('\n'.join(['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]','human','ai','text','.']), encoding='utf-8')
        self.tokenizer = BertTokenizer(vocab_file=str(vocab))
        encoder = BertModel(BertConfig(vocab_size=9, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                      intermediate_size=24, hidden_dropout_prob=0., attention_probs_dropout_prob=0.))
        self.model = PhoBERTBoundary(encoder, self.tokenizer, max_length=16, hidden_size=8, dropout=0., window_batch_size=2)

    def test_long_sentences_and_tail_are_covered(self):
        sentences = ['human '*40, 'ai text.', 'human text.', 'ai '*50]
        windows = build_windows(sentences,self.tokenizer,max_length=16,segment=lambda s:s)
        seen = set()
        for ids, indices in windows:
            self.assertLessEqual(len(ids),16)
            self.assertEqual(len(ids),len(indices))
            seen.update(i for i in indices if i >= 0)
        self.assertEqual(seen,set(range(4)))
        result = self.model.predict_sentences(sentences)
        self.assertEqual(result.sentences,sentences)
        self.assertEqual(len(result.sent_probs),4)
        self.assertTrue(all(0 <= p <= 1 for p in result.sent_probs))

    def test_gradient_reaches_encoder_and_lstm(self):
        logits = self.model(['human text.','ai text.','ai text.'])
        torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.tensor([0.,1.,1.])).backward()
        self.assertGreater(self.model.encoder.embeddings.word_embeddings.weight.grad.abs().sum().item(),0)
        self.assertGreater(self.model.lstm.weight_ih_l0.grad.abs().sum().item(),0)

    def test_window_batching_does_not_change_predictions(self):
        sentences = ['human text.','ai text.','human text.','ai text.']
        a = self.model.predict_sentences(sentences).sent_probs
        self.model.window_batch_size = 1
        b = self.model.predict_sentences(sentences).sent_probs
        torch.testing.assert_close(torch.tensor(a),torch.tensor(b),rtol=1e-5,atol=1e-6)

    def test_checkpoint_round_trip_without_network(self):
        sentences = ['human text.','ai text.']
        before = self.model.predict_sentences(sentences).sent_probs
        checkpoint = self.root/'checkpoint'/'best_model.pt'
        self.model.save_checkpoint(checkpoint,seed=42)
        # Simulate TV6 downloading only the .pt, without its tokenizer folder.
        import shutil
        shutil.rmtree(checkpoint.parent/'tokenizer')
        restored = PhoBERTBoundary.from_checkpoint(checkpoint)
        after = restored.predict_sentences(sentences).sent_probs
        torch.testing.assert_close(torch.tensor(before),torch.tensor(after))

    def test_tiny_training_reduces_loss_and_partial_accumulation(self):
        rows = [dict(sentences=['human text.','ai text.'],sentence_labels=[0,1])]*3
        before = epoch(self.model,rows)
        optimizer = torch.optim.AdamW(self.model.parameters(),lr=.02)
        for _ in range(8):
            epoch(self.model,rows,optimizer,accumulation=2)
        self.assertLess(epoch(self.model,rows),before)

    def test_input_and_decode_edge_cases(self):
        for sentences in ([],[''],['  ']):
            with self.assertRaises(ValueError):
                build_windows(sentences,self.tokenizer,segment=lambda s:s)
        self.assertEqual(step_decode([.01,.02]),2)
        self.assertEqual(step_decode([.99,.98]),0)

    def test_cli_debug_training_prediction_and_heldout_guard(self):
        backbone = self.root/'tiny_backbone'
        self.model.encoder.save_pretrained(backbone)
        self.tokenizer.save_pretrained(backbone)
        checkpoint = self.root/'trained'/'best_model.pt'
        environment = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        command = [sys.executable,'-m','src.models.boundary_phobert']
        result = subprocess.run(command+['train','--train','data/sample_debug.jsonl','--val','data/sample_debug.jsonl',
                                         '--backbone',str(backbone),'--checkpoint',str(checkpoint),'--device','cpu',
                                         '--epochs','1','--data-version','sample_debug'],env=environment,capture_output=True,text=True,encoding='utf-8')
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        output = self.root/'preds'
        result = subprocess.run(command+['predict','--data','data/sample_debug.jsonl','--checkpoint',str(checkpoint),
                                         '--device','cpu','--output-dir',str(output)],env=environment,capture_output=True,text=True,encoding='utf-8')
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        from src.features.io_utils import load_jsonl
        from src.evaluation.metrics import align
        data = load_jsonl(Path('data/sample_debug.jsonl'))
        predictions = load_jsonl(output/'phobert_boundary_step_sample_debug.jsonl')
        self.assertEqual(len(align(data,predictions,require_boundary=True)),20)
        heldout = dict(data[0],split='test')
        path = self.root/'heldout.jsonl'
        path.write_text(json.dumps(heldout),encoding='utf-8')
        result = subprocess.run(command+['train','--train',str(path),'--val','data/sample_debug.jsonl',
                                         '--backbone',str(backbone),'--checkpoint',str(checkpoint),'--device','cpu'],
                                env=environment,capture_output=True,text=True,encoding='utf-8')
        self.assertNotEqual(result.returncode,0)
        self.assertIn('Training inputs must contain only Train/Val core',result.stderr)


if __name__ == '__main__':
    unittest.main()
