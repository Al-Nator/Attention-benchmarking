"""Small controlled LR sweep. Select on validation only, then evaluate on fresh data."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('results/lr'))
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    for arch in ['gla','full_mha','linear','swa','nsa']:
        for task in ('mqar','overwrite'):
            base=args.out/f'{arch}-{task}'
            runs=[]
            for lr in ('0.001','0.0003','0.0001'):
                cmd=[sys.executable,'-m','training.train','--architecture',arch,'--task',task,
                     '--seed','42','--width','1024','--lr',lr,'--epochs','10',
                     '--train-examples','4096','--eval-examples','640','--validation-only']
                if args.dry_run:
                    print(*cmd)
                    continue
                base.mkdir(exist_ok=True,parents=True)
                output=base/(lr+'.jsonl')
                pt=base/(lr+'.pt')
                if not output.exists() or not pt.exists():
                    tmp=output.with_suffix('.partial')
                    with tmp.open('w') as stream:
                        subprocess.run(cmd,stdout=stream,check=True,env=dict(
                            os.environ,FLA_DISABLE_BACKEND_DISPATCH='1',RECALL_SAVE_WEIGHTS=str(pt)))
                    tmp.replace(output)
                val=json.loads(output.read_text().splitlines()[-1])
                runs.append((val['best_loss'],lr,pt))
            if args.dry_run:
                continue
            from training.train import evaluate, TASKS, RecallModel
            _,lr,pt=min(runs)
            state=torch.load(pt,map_location='cpu',weights_only=True)
            conf=state['settings']['config']
            model=RecallModel(arch,conf['vocab_size'],1024,2).cuda()
            model.load_state_dict(state['model'])
            data=TASKS[task](num_examples=1280,seed=104,**conf)
            test=evaluate(model,DataLoader(TensorDataset(*data),batch_size=64),task)
            result=dict(architecture=arch,task=task,lr=lr,epoch=state['epoch'],test_seed=104,test=test)
            (base/'selected.json').write_text(json.dumps(result)+'\n')
            print(result,flush=True)


if __name__=='__main__':
    main()
