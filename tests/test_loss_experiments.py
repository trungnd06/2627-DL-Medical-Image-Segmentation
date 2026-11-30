"""Offline loss routing, artifact lifecycle, comparison controls and plots."""

import copy
import json
import unittest
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch
import yaml
from PIL import Image

from test_data_preparation import temporary_workspace
from src.comparison import find_completed_run
from src.datasets.common import file_sha256, save_csv
from src.loss_comparison import (compare_loss_runs, loss_runs, plot_loss_comparison,
                                 save_loss_predictions, validate_loss_configs)
from src.models.unet import UNet
from src.training import run_training
from src.utils import load_config

REPO = Path(__file__).resolve().parents[1]
CONFIGS = {'M2': 'pretrained_unet.yaml', 'L1': 'loss_dice.yaml',
           'L2': 'loss_focal.yaml', 'L3': 'loss_tversky.yaml'}


def saved_losses(root):
    (root/'splits').mkdir()
    for name, content in (('kvasir_train.txt','0\n1\n2\n'),('kvasir_val.txt','3\n4\n5\n6\n'),
                          ('kvasir_test.txt','7\n'),('clinicdb_external.txt','1\n')):
        (root/'splits'/name).write_text(content,encoding='utf-8')
    runs = {}
    values = {'M2':(.4,.7,.8,.9),'L1':(.5,.7,.8,.9),'L2':(.3,.65,.8,.9),'L3':(.5,.75,.85,.95)}
    for name, filename in CONFIGS.items():
        run = root/'results'/name/'20260101_full'
        run.mkdir(parents=True)
        config = copy.deepcopy(load_config(REPO/'configs'/filename))
        config['training'].update(device='cpu',amp=False)
        (run/'config.yaml').write_text(yaml.safe_dump(config),encoding='utf-8')
        rows = []
        for i,dice in enumerate(values[name]):
            rows.append(dict(image_id=f'Kvasir-SEG/{i+3}.jpg',dice=dice,iou=dice/(2-dice),
                             precision=.8+.05*i-(.02 if name=='L3' else 0),
                             recall=.5+.1*i+(.05 if name=='L3' else 0)))
        averages = {key:mean(row[key] for row in rows) for key in ('dice','iou','precision','recall')}
        history = {'epoch':1,'learning_rate':1e-4,'train_loss':.3,'val_loss':.4}
        for key,value in averages.items():
            history[f'train_{key}']=value
            history[f'val_{key}']=value
        save_csv(run/'history.csv',list(history),[history])
        save_csv(run/'best_val_metrics.csv',list(rows[0]),rows)
        metadata = dict(experiment_id=name,mode='full',status='complete',run_id=run.name,
            seed=42,counts={'train':3,'val':4},best_epoch=1,epochs_completed=1,best_dice=averages['dice'],
            parameters=24436369,elapsed_seconds=60,source_manifest_sha256='a'*64,
            split_sha256={p.name:file_sha256(p) for p in (root/'splits').glob('*.txt')},
            review_status={'ready_for_final_reporting':True}, model_provenance={
                'encoder_initial_sha256':'a'*64,'decoder_initial_sha256':'b'*64,'head_initial_sha256':'c'*64})
        (run/'metadata.json').write_text(json.dumps(metadata),encoding='utf-8')
        runs[name]=run
    return runs


class LossExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_planned_configs_and_three_real_gradient_updates_on_tiny_fixture(self):
        validate_loss_configs(REPO)
        with temporary_workspace() as root:
            (root/'README.md').touch();(root/'src/datasets').mkdir(parents=True);(root/'splits').mkdir()
            hashes={}
            for i in range(4):
                for kind,mode in (('images','RGB'),('masks','L')):
                    p=root/'data/Kvasir-SEG'/kind/f'{i}.jpg';p.parent.mkdir(parents=True,exist_ok=True)
                    Image.new(mode,(20,16),'white').save(p)
                    hashes[f'{kind}/{i}.jpg']=file_sha256(p)
            (root/'data/dataset_manifest.json').write_text(json.dumps({'datasets':{'Kvasir-SEG':{'files_sha256':hashes}}}),encoding='utf-8')
            for name,content in (('kvasir_train.txt','0\n1\n'),('kvasir_val.txt','2\n3\n'),
                                 ('kvasir_test.txt','4\n'),('clinicdb_external.txt','1\n')):
                (root/'splits'/name).write_text(content,encoding='utf-8')
            before={p.name:p.read_bytes() for p in (root/'splits').iterdir()}
            for name in ('L1','L2','L3'):
                config=copy.deepcopy(load_config(REPO/'configs'/CONFIGS[name]))
                config['data']['image_size']=[16,16];config['loader']['batch_size']=2
                config['training'].update(max_epochs=1,device='cpu',amp=False)
                (root/'config.yaml').write_text(yaml.safe_dump(config),encoding='utf-8')
                # Exercise the real engine/optimizer/artifacts without downloading
                # ImageNet or writing three large SMP optimizer checkpoints.
                tiny=UNet(channels=[2,4,8,16,32]);initial=copy.deepcopy(tiny.state_dict())
                with patch('src.training.build_model',return_value=tiny) as builder, \
                     patch('src.training._review_status',return_value={'ready_for_final_reporting':True}):
                    result=run_training(root,'config.yaml',mode='full',progress=False)
                self.assertEqual(builder.call_args.args[0]['encoder_weights'],'imagenet')
                self.assertEqual(result['run_dir'].parent.name,name)
                self.assertEqual(result['metadata']['loss_definition']['name'],config['training']['loss'])
                self.assertTrue(any(not torch.equal(value,initial[key]) for key,value in tiny.state_dict().items()))
                self.assertEqual(find_completed_run(root,name),result['run_dir'])
                checkpoint=torch.load(result['run_dir']/'best.pt',map_location='cpu',weights_only=True)
                self.assertEqual(checkpoint['config']['training']['loss'],config['training']['loss'])
                self.assertTrue((result['run_dir']/'learning_curves.png').is_file())
            self.assertEqual(before,{p.name:p.read_bytes() for p in (root/'splits').iterdir()})

    def test_report_deltas_plots_and_same_image_overlays(self):
        from torch import nn
        with temporary_workspace() as root:
            runs=saved_losses(root)
            report=compare_loss_runs(root,run_dirs=runs)
            self.assertEqual(report['missing'],[])
            self.assertIn('| L1 − M2 | +2.50 |',report['markdown'])
            self.assertIn('1 / 0 / 3',report['markdown'])
            self.assertTrue(plot_loss_comparison(root,run_dirs=runs).is_file())
            self.assertTrue((root/'results/tables/M2_L1_L2_L3_validation_per_image.csv').is_file())
            self.assertEqual(len(report['example_ids']),len(set(report['example_ids'])))
            (root/'README.md').touch();(root/'src/datasets').mkdir(parents=True)
            for i in range(7):
                for kind,mode in (('images','RGB'),('masks','L')):
                    folder=root/'data/Kvasir-SEG'/kind;folder.mkdir(parents=True,exist_ok=True)
                    Image.new(mode,(17,11),'white').save(folder/f'{i}.jpg')
            class Constant(nn.Module):
                def forward(self,x):return torch.zeros_like(x[:,:1])
            with patch('src.model_analysis.load_checkpoint_model',side_effect=lambda *args:Constant()) as loader:
                path=save_loss_predictions(root,run_dirs=runs)
            self.assertEqual(loader.call_count,4)
            with Image.open(path) as image:self.assertEqual(image.width,6*260)

    def test_mismatched_initialization_optimizer_and_metrics_are_rejected(self):
        with temporary_workspace() as root:
            runs=saved_losses(root)
            metadata_path=runs['L1']/'metadata.json'
            metadata=json.loads(metadata_path.read_text(encoding='utf-8'))
            metadata['model_provenance']['decoder_initial_sha256']='d'*64
            metadata_path.write_text(json.dumps(metadata),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'initial encoder/decoder/head'):loss_runs(root)
            metadata['model_provenance']['decoder_initial_sha256']='b'*64
            metadata['best_dice']=.99
            metadata_path.write_text(json.dumps(metadata),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'metrics disagree'):loss_runs(root)
            metadata['best_dice']=.725
            metadata_path.write_text(json.dumps(metadata),encoding='utf-8')
            config_path=runs['L1']/'config.yaml'
            config=yaml.safe_load(config_path.read_text(encoding='utf-8'))
            config['training']['learning_rate']=2e-4
            config_path.write_text(yaml.safe_dump(config),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'matching non-loss settings'):loss_runs(root)

    def test_missing_run_stays_missing_and_never_reuses_m2_as_l1(self):
        with temporary_workspace() as root:
            runs=saved_losses(root)
            p=runs['L1']/'config.yaml'
            config=yaml.safe_load(p.read_text(encoding='utf-8'));config['training']['loss']='bce_dice'
            p.write_text(yaml.safe_dump(config),encoding='utf-8')
            self.assertIsNone(find_completed_run(root,'L1'))
            report=compare_loss_runs(root)
            self.assertEqual(report['missing'],['L1'])
            self.assertEqual(report['example_ids'],[])
            with self.assertRaisesRegex(ValueError,'Missing completed full runs'):plot_loss_comparison(root)
