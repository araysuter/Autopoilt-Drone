import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

# Preparation and restore do not require numpy; validation uses the real package.
if importlib.util.find_spec('numpy') is None:
    sys.modules['numpy'] = types.ModuleType('numpy')
spec = importlib.util.spec_from_file_location('archive_approved_slam_v2', Path(__file__).resolve().parents[1] / 'scripts/archive-approved-slam-v2.py')
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


class ArchiveV2Test(unittest.TestCase):
    def test_immutable_v2_nas_restore_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root/'source'; (source/'drone_nav').mkdir(parents=True)
            (source/'drone_nav'/'hold.py').write_text('source-v2')
            catalog = root/'approved-routes.json'; catalog.write_text('{}')
            splits = {}
            for name in ('train', 'validation', 'development'):
                data = root/name; data.mkdir()
                (data/'manifest.json').write_text(json.dumps({'source_hashes': {'hold.py': archive.base.digest(source/'drone_nav'/'hold.py')}}))
                (data/'payload.bin').write_bytes((name+'-v2').encode())
                splits[name] = {'root': data, 'files': [archive.base.source_record(data, 'manifest.json'), archive.base.source_record(data, 'payload.bin')], 'episodes': 1, 'coverage': {}}
            stage = root/'stage'; nas = root/'nas'; nas.mkdir()
            with mock.patch.object(archive, 'SOURCE_ROOT', source), mock.patch.object(archive.base, 'mounted_nas', return_value=nas):
                prefix, manifest = archive.prepare(splits, catalog, archive.base.digest(catalog), stage)
                self.assertTrue(prefix.startswith('datasets/approved363-visualslam-v2/'))
                self.assertNotIn('approved363-visualslam-v1', prefix)
                receipt = archive.base.publish_nas(stage, nas, prefix, manifest)
                dest = Path(receipt['path'])
                for row in manifest['files']:
                    self.assertEqual(archive.base.digest(dest/row['path']), row['sha256'])
                self.assertEqual(archive.base.publish_nas(stage, nas, prefix, manifest)['status'], 'already_verified')
                (dest/'train/payload.bin').write_bytes(b'tampered')
                with self.assertRaisesRegex(ValueError, 'checksum differs'):
                    archive.base.publish_nas(stage, nas, prefix, manifest)


if __name__ == '__main__':
    unittest.main()

class ArchiveGateTest(unittest.TestCase):
    def test_requires_all_three_complete_and_rejects_failed_split(self):
        queue_spec = importlib.util.spec_from_file_location('v2_archive_queue', Path(__file__).resolve().parents[1] / 'scripts/campaign/archive-goalhold-v2-queue.py')
        queue = importlib.util.module_from_spec(queue_spec); queue_spec.loader.exec_module(queue)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, count in queue.COUNTS.items():
                path = root/'collection'/split/'manifest.json'; path.parent.mkdir(parents=True)
                path.write_text(json.dumps({'schema':queue.CONTRACT, 'split':split, 'status':'collecting', 'episodes':[], 'failures':[]}))
            self.assertFalse(queue.ready(root))
            for split, count in queue.COUNTS.items():
                path = root/'collection'/split/'manifest.json'
                path.write_text(json.dumps({'schema':queue.CONTRACT, 'split':split, 'status':'complete', 'episodes':[{}]*count, 'failures':[]}))
            self.assertTrue(queue.ready(root))
            path = root/'collection/train/manifest.json'; data=json.loads(path.read_text()); data['failures']=[{}]; path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'failed archive gate'):
                queue.ready(root)

class HFRestoreTest(unittest.TestCase):
    def test_pinned_restore_and_no_homepage_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage=Path(tmp).resolve()/'stage'; stage.mkdir()
            (stage/'payload.bin').write_bytes(b'verified-v2')
            manifest={'suite':archive.SUITE, 'files':[{'path':'payload.bin','bytes':11,'sha256':archive.base.digest(stage/'payload.bin')}]}
            marker=stage/'backup-manifest.json'; marker.write_bytes(archive.base.encoded(manifest))
            prefix='datasets/'+archive.SUITE+'/'+archive.base.digest(marker)
            remote={'README.md':b'existing homepage'}; commits=[]; downloads=[]
            class Add:
                def __init__(self, path_in_repo, path_or_fileobj):
                    self.path, self.src=path_in_repo,path_or_fileobj
            class API:
                def repo_info(self, *args, **kwargs): return types.SimpleNamespace(private=True, sha='a'*40)
                def list_repo_files(self, *args, **kwargs): return list(remote)
                def create_commit(self, **kwargs):
                    commits.append(kwargs)
                    for op in kwargs['operations']:
                        remote[op.path]=Path(op.src).read_bytes()
            def download(*,filename,local_dir,revision=None,**kwargs):
                downloads.append((filename,revision))
                path=Path(local_dir)/filename; path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(remote[filename]); return str(path)
            fake=types.ModuleType('huggingface_hub'); fake.HfApi=API; fake.CommitOperationAdd=Add; fake.hf_hub_download=download
            with mock.patch.dict(sys.modules, {'huggingface_hub':fake}):
                result=archive.upload(stage,prefix,manifest)
            self.assertEqual(result['revision'],'a'*40)
            self.assertEqual(result['status'],'complete_restore_verified')
            self.assertEqual(remote['README.md'],b'existing homepage')
            self.assertTrue(all(op.path.startswith(prefix+'/') for c in commits for op in c['operations']))
            self.assertIn((prefix+'/payload.bin','a'*40),downloads)
            self.assertIn((prefix+'/backup-manifest.json','a'*40),downloads)

class V1CompatibilityTest(unittest.TestCase):
    def test_original_preparation_and_repo_creation_remain_v1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve(); catalog=root/'catalog.json'; catalog.write_text('{}')
            splits={}
            for name in ('train','validation','development'):
                data=root/name; data.mkdir(); (data/'manifest.json').write_text('{}')
                splits[name]={'root':data,'files':[archive.base.source_record(data,'manifest.json')],'episodes':1,'coverage':{}}
            stage=root/'stage'
            prefix, manifest=archive.shared.prepare(splits,catalog,archive.base.digest(catalog),stage)
            self.assertTrue(prefix.startswith('datasets/approved363-visualslam-v1/'))
            self.assertFalse(any(row['path'].startswith('source/') for row in manifest['files']))
            remote={'README.md':b'original'}; created=[]
            class Add:
                def __init__(self,path_in_repo,path_or_fileobj): self.path,self.src=path_in_repo,path_or_fileobj
            class API:
                def create_repo(self,**kwargs): created.append(kwargs)
                def repo_info(self,*args,**kwargs): return types.SimpleNamespace(private=True,sha='b'*40)
                def list_repo_files(self,*args,**kwargs): return list(remote)
                def create_commit(self,**kwargs):
                    for op in kwargs['operations']: remote[op.path]=Path(op.src).read_bytes()
            def download(*,filename,local_dir,**kwargs):
                path=Path(local_dir)/filename; path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(remote[filename]); return str(path)
            fake=types.ModuleType('huggingface_hub'); fake.HfApi=API; fake.CommitOperationAdd=Add; fake.hf_hub_download=download
            with mock.patch.dict(sys.modules,{'huggingface_hub':fake}):
                result=archive.shared.upload(stage,prefix,manifest)
            self.assertTrue(created[0]['private']); self.assertEqual(result['status'],'complete_restore_verified')
            self.assertEqual(remote['README.md'],b'original')

class RuntimeCommandTest(unittest.TestCase):
    def test_queue_passes_verify_flag_before_publishing(self):
        queue_spec=importlib.util.spec_from_file_location('v2_archive_queue_runtime', Path(__file__).resolve().parents[1]/'scripts/campaign/archive-goalhold-v2-queue.py')
        queue=importlib.util.module_from_spec(queue_spec); queue_spec.loader.exec_module(queue)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve(); calls=[]
            def run(command, **kwargs):
                calls.append(command)
                if len(calls)==2: raise RuntimeError('stop before publication')
            with mock.patch.object(queue,'ready',return_value=True), mock.patch.object(queue.subprocess,'run',side_effect=run):
                with self.assertRaisesRegex(RuntimeError,'stop before publication'):
                    queue.run(root,Path('/python'),Path('/hf'))
            self.assertEqual(calls[0],[str(root/'verify-native-runtime.sh'),'--verify'])
