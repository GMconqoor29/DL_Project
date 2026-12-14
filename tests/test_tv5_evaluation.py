"""Hand-computed metric cases and end-to-end C1/C3 CLI regression tests."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.evaluation.metrics import align, auc, boundary_metrics, doc_metrics, fit_thresholds
from src.evaluation.bootstrap import bootstrap


def row(name, b, n=4, split='test', subset='core'):
    return dict(sample_id=name, source_article_id=name, split=split, subset=subset, eval_track='test_id',
                sentences=['a.'] * n, sentence_labels=[int(i >= b) for i in range(n)],
                boundary_sentence_idx=b, doc_label=int(b < n), domain='news',
                doc_type='human' if b == n else 'ai' if b == 0 else 'mixed_human_ai')


def pred(r, score, probs=None, b=None):
    return dict(sample_id=r['sample_id'], doc_score=score, sent_probs=probs, b_hat=b)


class EvaluationTests(unittest.TestCase):
    def test_eval_track_keeps_ood_humans_and_rejects_ambiguous_core(self):
        from src.evaluation.evaluate import evaluation_track
        from src.evaluation.metrics import groups
        rows = [dict(row('id_h'+str(i),4),eval_track='test_id',is_ood_generator=False) for i in range(170)]
        rows += [dict(row('id_a'+str(i),0),eval_track='test_id',is_ood_generator=False) for i in range(219)]
        rows += [dict(row('ood_h'+str(i),4),eval_track='test_ood',is_ood_generator=False) for i in range(150)]
        rows += [dict(row('ood_a'+str(i),0),eval_track='test_ood',is_ood_generator=True) for i in range(698)]
        parts = groups([(r,pred(r,.1 if r['doc_label']==0 else .9)) for r in rows],evaluation_track)
        self.assertEqual({k:len(v) for k,v in parts.items()},{'ID':389,'OOD':848})
        for key,human_count in [('ID',170),('OOD',150)]:
            metrics=doc_metrics(parts[key],dict(youden=.5,low_fpr=.95))
            self.assertEqual(metrics['n_human'],human_count)
            self.assertEqual(metrics['auroc'],1.)
        for invalid in (None,'typo'):
            with self.assertRaises(ValueError):
                evaluation_track(dict(row('bad',4),eval_track=invalid))

    def test_auc_ties_and_absent_class(self):
        self.assertEqual(auc([0, 1, 0, 1], [0, 0, 1, 1]), .5)
        self.assertEqual(auc([0, 1, 1], [.1, .8, .9]), 1.)
        self.assertIsNone(auc([0], [.1]))

    def test_doc_metrics_known_confusion(self):
        rows = [row('h1', 4), row('h2', 4), row('a1', 0), row('m1', 2)]
        pairs = align(rows, [pred(r, s) for r, s in zip(rows, [.1, .8, .9, .2])], require_doc=True)
        m = doc_metrics(pairs, {'youden': .5, 'low_fpr': .85})
        self.assertEqual(m['accuracy'], .5)
        self.assertEqual(m['macro_f1'], .5)
        self.assertEqual(m['balanced_accuracy'], .5)
        self.assertEqual(m['auroc'], .75)
        self.assertEqual(m['tpr_low_fpr'], .5)
        self.assertEqual(m['fpr_low_fpr'], 0.)

    def test_raw_vs_step_sentence_f1(self):
        r = row('m', 2)
        p = pred(r, None, [.1, .9, .1, .9], 1)
        pairs = align([r], [p], require_boundary=True)
        self.assertEqual(boundary_metrics(pairs, False)['sentence_f1'], .5)
        self.assertEqual(boundary_metrics(pairs, True)['sentence_f1'], .8)
        self.assertEqual(boundary_metrics(pairs)['mae'], 1.)
        self.assertEqual(boundary_metrics(pairs)['acc_at_0'], 0.)
        self.assertIsNone(boundary_metrics(pairs)['pure_doc_accuracy'])

    def test_pure_accuracy_and_mixed_only_errors(self):
        rows = [row('h', 4), row('a', 0), row('m', 2)]
        pairs = align(rows, [pred(r, None, [.5]*4, b) for r, b in zip(rows, [4, 1, 2])], require_boundary=True)
        self.assertEqual(boundary_metrics(pairs)['mae'], 0.)
        self.assertEqual(boundary_metrics(pairs)['pure_doc_accuracy'], .5)

    def test_validation_rejects_bad_inputs(self):
        r = row('h', 4)
        for predictions in ([], [pred(r, 0), pred(r, 1)], [pred(r, float('nan'))], [pred(r, 0, [.1]*3, 4)], [pred(r, 0, [.1]*4, 5)]):
            with self.subTest(predictions=predictions), self.assertRaises(ValueError):
                align([r], predictions)
        bad = copy.deepcopy(r)
        bad['sentence_labels'][0] = 1
        with self.assertRaises(ValueError):
            align([bad], [pred(r, 0)])

    def test_calibration_ties_no_test_leakage(self):
        rows = [row('vh', 4, split='val'), row('va', 0, split='val')]
        val = align(rows, [pred(r, s) for r, s in zip(rows, [.1, .9])], require_doc=True)
        human = [row(f'c{i}', 4, split='val_calib', subset='calib') for i in range(100)]
        calib = align(human, [pred(r, .8 if i < 2 else .1) for i, r in enumerate(human)], require_doc=True)
        thresholds = fit_thresholds(val, calib)
        self.assertEqual(thresholds['youden'], .9)
        self.assertGreater(thresholds['low_fpr'], .8)
        val[0][0]['split'] = 'test'
        with self.assertRaises(ValueError):
            fit_thresholds(val, calib)

    def test_paired_bootstrap_zero_difference_and_reproducible(self):
        rows = [row('h', 4), row('a', 0), row('m', 2)]
        pairs = align(rows, [pred(r, s) for r, s in zip(rows, [.1, .9, .8])], require_doc=True)
        metric = lambda p: doc_metrics(p, dict(youden=.5, low_fpr=.95))
        result = bootstrap(pairs, metric, other=pairs, iterations=50)
        self.assertEqual(result['auroc']['ci95'], [0., 0.])
        self.assertEqual(result, bootstrap(pairs, metric, other=pairs, iterations=50))
        # Each comparator uses its OWN frozen threshold.
        different = lambda p: doc_metrics(p, dict(youden=.95, low_fpr=.95))
        result = bootstrap(pairs, metric, other=pairs, other_metric=different, iterations=10)
        self.assertAlmostEqual(result['accuracy']['estimate'], 2/3)
        with self.assertRaises(ValueError):
            bootstrap(pairs, metric, other=pairs[::-1])

    def test_cli_calibrate_evaluate_and_baselines(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def save(name, rows):
                path = root / name
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
                return str(path)
            def run(*args):
                subprocess.run([sys.executable, '-m', 'src.evaluation.evaluate', *args], check=True, capture_output=True, text=True)
            val = [row('v0', 4, split='val'), row('v1', 0, split='val')]
            calib = [row('c0', 4, split='val_calib', subset='calib')]
            threshold = str(root/'threshold.json')
            run('calibrate', '--val-data', save('v.jsonl', val), '--val-preds', save('vp.jsonl', [pred(r,s) for r,s in zip(val,[.1,.8])]),
                '--calib-data', save('c.jsonl',calib), '--calib-preds',save('cp.jsonl',[pred(calib[0],.2)]), '--output',threshold)
            test = [row('t0',4),row('t1',0),row('t2',2)]
            data = save('t.jsonl', test)
            predictions = save('tp.jsonl',[pred(r,s,[.1,.1,.9,.9],b) for r,s,b in zip(test,[.1,.9,.9],[4,0,2])])
            report = str(root/'report.json')
            run('evaluate','--task','doc','--data',data,'--preds',predictions,'--thresholds',threshold,'--bootstrap','20','--output',report)
            self.assertEqual(json.loads(Path(report).read_text())['overall']['auroc'],1.)
            # Generator/Mixed breakdowns need common Human references for AUROC.
            contents = json.loads(Path(report).read_text())
            self.assertEqual(contents['generator_doctype']['None / mixed_human_ai']['auroc'],1.)
            tc = [row('tc',4,split='test_calib',subset='calib')]
            token_counts = root/'counts.json'
            token_counts.write_text(json.dumps(dict(t0=100,t1=300,t2=500)),encoding='utf-8')
            run('evaluate','--task','doc','--data',data,'--preds',predictions,'--thresholds',threshold,
                '--test-calib-data',save('tc.jsonl',tc),'--test-calib-preds',save('tcp.jsonl',[pred(tc[0],.1)]),
                '--token-counts',str(token_counts),'--bootstrap','20','--output',report)
            contents = json.loads(Path(report).read_text())
            self.assertEqual(contents['combined_human_fpr']['n_human'],2)
            self.assertEqual(set(contents['length_tokens']),{'<250','250-450','>450'})
            stress = [dict(r,subset='stress',split='stress_test_rewriting',rewrite_stage='human' if r['doc_label']==0 else 'ai_original') for r in test]
            run('evaluate','--task','doc','--data',save('stress.jsonl',stress),'--preds',predictions,
                '--thresholds',threshold,'--bootstrap','20','--output',report)
            self.assertEqual(json.loads(Path(report).read_text())['rewriting_stages']['ai_original']['auroc'],1.)
            train = save('train.jsonl',[row('train',2,split='train')])
            run('evaluate','--task','boundary','--data',data,'--preds',predictions,'--train-data',train,'--bootstrap','20','--output',report)
            self.assertEqual(json.loads(Path(report).read_text())['baseline_train_median']['ratio'],.5)


if __name__ == '__main__':
    unittest.main()
