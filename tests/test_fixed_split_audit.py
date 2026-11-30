"""Regression checks for coverage, portable audit receipts and CLI equivalence."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from test_data_preparation import temporary_workspace, split_fixture
from src.datasets.audit import audit_fixed_splits, current_review_status, fixed_splits_exist
from src.datasets.common import file_sha256, save_csv
from src.datasets.duplicates import CANDIDATE_COLUMNS
from src.datasets.preparation import prepare_data


def fixture(root):
    ids = ['Kvasir-SEG/0.jpg','Kvasir-SEG/1.jpg','Kvasir-SEG/2.jpg','Kvasir-SEG/3.jpg','CVC-ClinicDB/1.png']
    manifest = {'datasets':{name:{'files_sha256':{}} for name in ('Kvasir-SEG','CVC-ClinicDB')}}
    for key in ids:
        ds,filename=key.split('/')
        for kind in ('images','masks'):
            p=root/'data'/ds/kind/filename
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes((key+kind).encode())
            manifest['datasets'][ds]['files_sha256'][kind+'/'+filename]=file_sha256(p)
    (root/'data/dataset_manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
    for name,text in {'kvasir_train.txt':'0\n1\n','kvasir_val.txt':'2\n','kvasir_test.txt':'3\n','clinicdb_external.txt':'1\n'}.items():
        p=root/'splits'/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(text,encoding='utf-8')
    save_csv(root/'splits/duplicate_review.csv',CANDIDATE_COLUMNS+['decision','note'],[])
    (root/'src/datasets').mkdir(parents=True)
    (root/'README.md').touch()
    return {k:{} for k in ids}


class FixedSplitTests(unittest.TestCase):
    def test_fixed_splits_recreate_statistics_without_changing_ids_or_review(self):
        import csv
        from PIL import Image
        from src.datasets.statistics import resolution_statistics
        from src.datasets.preparation import finalize_preparation
        with temporary_workspace() as root:
            fingerprints = fixture(root)
            # Three training masks are needed for the train-only tertile rule.
            (root/'splits/kvasir_train.txt').write_text('0\n1\n4\n', encoding='utf-8')
            fingerprints['Kvasir-SEG/4.jpg'] = {}
            for image_id in fingerprints:
                dataset, filename = image_id.split('/')
                for kind, mode in (('images', 'RGB'), ('masks', 'L')):
                    Image.new(mode, (20, 16), 'white').save(root/'data'/dataset/kind/filename)
            manifest = {'datasets': {name: {'files_sha256': {
                f'{kind}/{p.name}': file_sha256(p)
                for kind in ('images', 'masks') for p in (root/'data'/name/kind).iterdir()}}
                for name in ('Kvasir-SEG', 'CVC-ClinicDB')}}
            (root/'data/dataset_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            from src.datasets.statistics import scan_dataset
            rows = {name: scan_dataset(root/'data', name, suffix, count) for name, suffix, count in
                    (('Kvasir-SEG', '.jpg', 5), ('CVC-ClinicDB', '.png', 1))}
            before = {p.name: p.read_bytes() for p in (root/'splits').iterdir()}
            with patch('src.datasets.preparation.build_split_plan', side_effect=AssertionError('No repartition')):
                result = finalize_preparation(root, rows, resolution_statistics(rows), fingerprints, [], [])
            self.assertTrue(result['coverage_valid'])
            for name, content in before.items():
                self.assertEqual((root/'splits'/name).read_bytes(), content)
            for name in ('dataset_statistics.csv','resolution_counts.csv','polyp_size_counts.csv','split_statistics.csv'):
                self.assertTrue((root/'results/tables'/name).is_file())
            with (root/'results/tables/split_statistics.csv').open(encoding='utf-8-sig') as stream:
                counts = {row['split']: int(row['image_count']) for row in csv.DictReader(stream)}
            self.assertEqual(counts, {'train': 3, 'val': 1, 'test': 1, 'external': 1})

    def test_full_training_rejects_known_split_conflicts_before_model_creation(self):
        import yaml
        from src.training import run_training
        from src.utils import load_config
        with temporary_workspace() as root:
            fingerprints=fixture(root)
            reviews=[{'pair_id':'a','image_a':'Kvasir-SEG/2.jpg','image_b':'Kvasir-SEG/3.jpg',
                      'scope':'Kvasir-SEG','decision':'confirmed'}]
            save_csv(root/'splits/duplicate_review.csv',list(reviews[0]),reviews)
            audit_fixed_splits(root,fingerprints,[],reviews)
            config=load_config(Path(__file__).resolve().parents[1]/'configs/unet.yaml')
            (root/'config.yaml').write_text(yaml.safe_dump(config),encoding='utf-8')
            with patch('src.training.build_model',side_effect=AssertionError('Model must not be created')):
                with self.assertRaisesRegex(ValueError,'protected image groups'):
                    run_training(root,'config.yaml',mode='full',device='cpu',progress=False)


    def test_missing_id_and_manifest_coverage_rejected(self):
        with temporary_workspace() as root:
            fingerprints=fixture(root)
            path=root/'splits/kvasir_train.txt'
            path.write_text('0\n',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'coverage'):
                audit_fixed_splits(root,fingerprints,[],[])
            path.write_text('0\n1\n',encoding='utf-8')
            path=root/'data/dataset_manifest.json'
            data=json.loads(path.read_text())
            data['datasets']['Kvasir-SEG']['files_sha256'].pop('masks/0.jpg')
            path.write_text(json.dumps(data),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'manifest coverage'):
                audit_fixed_splits(root,fingerprints,[],[])

    def test_receipt_is_bound_to_inputs_and_partial_lists_fail(self):
        with temporary_workspace() as root:
            fingerprints=fixture(root)
            audit_fixed_splits(root,fingerprints,[],[])
            self.assertTrue(current_review_status(root)['ready_for_final_reporting'])
            (root/'splits/kvasir_train.txt').write_text('1\n0\n',encoding='utf-8')
            self.assertFalse(current_review_status(root)['ready_for_final_reporting'])
            (root/'splits/kvasir_test.txt').unlink()
            with self.assertRaisesRegex(ValueError,'Incomplete'):
                fixed_splits_exist(root)

    def test_pending_counts_and_protected_conflicts(self):
        with temporary_workspace() as root:
            fingerprints=fixture(root)
            reviews=[{'pair_id':'a','image_a':'Kvasir-SEG/2.jpg','image_b':'Kvasir-SEG/3.jpg',
                      'scope':'Kvasir-SEG','decision':'confirmed'},
                     {'pair_id':'b','image_a':'Kvasir-SEG/0.jpg','image_b':'Kvasir-SEG/1.jpg',
                      'scope':'Kvasir-SEG','decision':'pending'}]
            save_csv(root/'splits/duplicate_review.csv',list(reviews[0]),reviews)
            result=audit_fixed_splits(root,fingerprints,[],reviews)
            self.assertEqual(len(result['protected_component_conflicts']),1)
            self.assertEqual(current_review_status(root)['pending_internal_or_cross'],1)
            self.assertFalse(current_review_status(root)['ready_for_final_reporting'])

    def test_cli_reuses_same_audit_instead_of_repartition(self):
        with temporary_workspace() as root:
            fingerprints=fixture(root)
            expected=audit_fixed_splits(root,fingerprints,[],[])
            with patch('src.datasets.preparation.scan_datasets',return_value={}), \
                 patch('src.datasets.preparation.resolution_statistics',return_value=[]), \
                 patch('src.datasets.preparation.fingerprint_datasets',return_value=fingerprints), \
                 patch('src.datasets.preparation.screen_duplicates',return_value=([],[])), \
                 patch('src.datasets.preparation.load_review',return_value=[]), \
                 patch('src.datasets.preparation.save_confirmed_groups'), \
                 patch('src.datasets.preparation.write_statistics'), \
                 patch('src.datasets.preparation.build_split_plan',side_effect=AssertionError('Must not repartition')):
                self.assertEqual(prepare_data(root),expected)
