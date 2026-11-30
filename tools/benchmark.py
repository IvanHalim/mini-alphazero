"""Reproduce the starter model evaluation; these outcomes never feed training."""
import argparse
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mini_alphazero.models import load_model,PolicyValueNet
from mini_alphazero.factory import make_agent
from mini_alphazero.evaluation import arena


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/tictactoe.pt')
    parser.add_argument('--games',type=int,default=100)
    parser.add_argument('--output',type=Path,default=ROOT/'benchmarks/arena.json')
    args=parser.parse_args()
    torch.set_num_threads(1)
    game,trained,metadata=load_model(args.checkpoint)
    torch.manual_seed(7)
    untrained=PolicyValueNet(game.size,game.action_size,trained.hidden)
    experiments=[('untrained_policy','policy',untrained,'random'),
                 ('trained_policy','policy',trained,'random'),
                 ('untrained_puct','neural',untrained,'minimax'),
                 ('trained_puct','neural',trained,'minimax'),
                 ('trained_policy','policy',trained,'minimax'),
                 ('classical_uct','uct',None,'minimax'),
                 ('trained_puct','neural',trained,'random')]
    rows=[]
    for name,kind,model,opponent in experiments:
        start=time.perf_counter()
        result=arena(game,lambda seed:make_agent(game,kind,seed,64,model),
                     lambda seed:make_agent(game,opponent,seed,64),args.games,seed=20000)
        result.update(agent=name,opponent=opponent,simulations=64 if kind in ('neural','uct') else 0,
                      seconds=round(time.perf_counter()-start,3))
        rows.append(result)
        print(json.dumps(result),flush=True)
    report={'game':game.name,'checkpoint':str(args.checkpoint.name),'metadata':metadata,
            'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,
            'device':'cpu','threads':1,'results':rows,
            'limitations':['One training seed; small finite benchmark, not a proof of optimal play.',
                           'Evaluation seeds differ from training. No evaluation outcomes used for gradients.',
                           'Same simulation budget is not the same time/compute budget.',
                           'Relative Elo is descriptive per matchup, not a calibrated rating.',
                           'Othello supports the pipeline but has no strength-trained supplied checkpoint.']}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
